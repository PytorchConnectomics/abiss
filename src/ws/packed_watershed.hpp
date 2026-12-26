#pragma once

#include "types.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace packed {

using Id = uint32_t;
using Half = uint16_t;
constexpr Id queued = 64;
constexpr Id strong = 128;
constexpr Id done = watershed_traits<Id>::high_bit;

// Positive binary16 bit patterns have the same order as the decoded scores.
// Search the table so thresholds are compared at ABISS precision, never rounded to half.
struct Scores {
    std::array<aff_t, 0x3c01> values;
    Half foreground, connect;

    Scores(aff_t low, aff_t high) {
        if (!(0 <= low && low < high && high <= 1))
            throw std::invalid_argument("expected 0 <= low < high <= 1");
        for (int i = 0; i <= 0x3c00; ++i) {
            const int exponent = i >> 10;
            values[i] = std::ldexp(aff_t((i & 1023) + (exponent ? 1024 : 0)),
                                  std::max(1, exponent) - 25);
        }
        foreground = std::upper_bound(values.begin(), values.end(), low) - values.begin();
        connect = std::lower_bound(values.begin(), values.end(), high) - values.begin();
    }
};

struct Components {
    std::vector<Id> parent = std::vector<Id>(strong);

    Id create() {
        if (parent.size() >= done) throw std::overflow_error("too many strong components");
        const Id id = parent.size();
        parent.push_back(id);
        return id;
    }

    Id root(Id i) {
        while (i != parent[i]) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    }

    Id link(Id a, Id b) {
        if (!a || a == b) return b;
        a = root(a);
        b = root(b);
        return parent[std::max(a, b)] = std::min(a, b);
    }
};

struct Shape {
    size_t x, y, z;
    size_t area() const { return x * y; }
};

// One bit per run start and a rank directory for random access during weak-path BFS.
struct Block {
    uint64_t starts;
    uint64_t base;
};

struct Plane {
    Block* blocks;
    Id* runs;

    Id& at(size_t i) const {
        const auto& block = blocks[i / 64];
        const uint64_t through = UINT64_MAX >> (63 - i % 64);
        return runs[block.base + std::popcount(block.starts & through) - 1];
    }

    template<class F>
    void each_run(size_t area, F visit) const {
        size_t rank = 0;
        for (size_t i = 0; i < area; i += 64)
            for (auto m = blocks[i / 64].starts; m; m &= m - 1)
                visit(i + std::countr_zero(m), runs[rank++]);
    }

    void expand(size_t area, Id* out) const {
        size_t start = 0;
        Id label = 0;
        each_run(area, [&](size_t i, Id value) {
            std::fill(out + start, out + i, label);
            start = i;
            label = value & ~done;
        });
        std::fill(out + start, out + area, label);
    }
};

struct LocalPlane {
    std::vector<Id> pixels;
    std::vector<Block> blocks;
    std::vector<Id> runs;
    Id components = 0;

    // Input channels store each edge at its lower-coordinate endpoint.
    void build(Shape shape, const Half* a, const Half* previous_z, const Scores& scores) {
        const auto n = shape.area();
        const auto b = a + n, c = b + n;
        Components local;
        pixels.resize(n);
        blocks.resize((n + 63) / 64);
        for (size_t i = 0; i < n; ++i) {
            const Half l = i ? a[i-1] : 0, r = a[i];
            const Half u = i >= shape.x ? b[i-shape.x] : 0, v = b[i];
            const Half f = previous_z[i], g = c[i];
            const Half m = std::max({l, r, u, v, f, g});
            Id id = 0;
            if (m >= scores.connect) {
                if (l >= scores.connect) id = pixels[i-1];
                if (u >= scores.connect) id = local.link(id, pixels[i-shape.x]);
                if (!id) id = local.create();
            } else if (m >= scores.foreground) {
                id = (l == m) | ((u == m) << 1) | ((f == m) << 2)
                   | ((r == m) << 3) | ((v == m) << 4) | ((g == m) << 5);
            }
            pixels[i] = id;
            if (i % 64 == 0) blocks[i/64] = {0, runs.size()};
            if (i == 0 || ((id || pixels[i-1]) && l < scores.connect)) {
                blocks[i/64].starts |= uint64_t(1) << (i % 64);
                runs.push_back(id);
            }
        }
        // Links always point to a smaller ID, so compact in one forward pass.
        for (Id i = strong; i < local.parent.size(); ++i) {
            Id& p = local.parent[i];
            p = p == i ? strong + components++ : local.parent[p];
        }
        for (auto& id : pixels) if (id >= strong) id = local.parent[id];
        for (auto& id : runs) if (id >= strong) id = local.parent[id];
    }
};

// Edges >= high are reciprocal. Contract them before the ordered scan, but assign
// basin IDs only when the reference traversal first encounters each component.
inline size_t resolve(Shape shape, const std::vector<Plane>& planes, Components& components) {
    for (Id i = strong; i < components.parent.size(); ++i)
        components.parent[i] = components.root(i);
    std::vector<Id> anchors(components.parent.size());
    Id next = 1;
    auto create = [&] {
        if (next >= done - 1) throw std::overflow_error("watershed: segment ids exhausted");
        return done | next++;
    };
    auto anchor = [&](Id i) {
        Id& id = anchors[components.parent[i]];
        if (!id) id = create();
        return id;
    };

    const auto bits = std::bit_width(shape.area() - 1);
    const size_t stride = size_t(1) << bits;
    const size_t step[] = {size_t(-1), -shape.x, -stride, 1, shape.x, stride};
    auto at = [&](size_t pos) -> Id& {
        return planes[pos >> bits].at(pos & (stride - 1));
    };
    std::vector<size_t> queue;
    for (size_t z = 0; z < shape.z; ++z) {
        planes[z].each_run(shape.area(), [&](size_t i, Id& value) {
            if (!value || value >= done) return;
            if (value >= strong) {
                value = anchor(value);
                return;
            }
            queue.clear();
            queue.push_back((z << bits) | i);
            value |= queued;
            Id label = 0;
            size_t cursor = 0;
            while (cursor < queue.size() && !label) {
                const auto p = queue[cursor++];
                Id mask = at(p) & 63;
                while (mask) {
                    const int d = std::countr_zero(mask);
                    mask &= mask - 1;
                    const auto q = p + step[d];
                    Id& other = at(q);
                    if (other >= strong) {
                        label = other >= done ? other : anchor(other);
                        break;
                    }
                    if (other & queued) continue;
                    other |= queued;
                    queue.push_back(q);
                    if (!(other & (1u << ((d + 3) % 6)))) {
                        cursor = queue.size() - 1;
                        break;
                    }
                }
            }
            if (!label) label = create();
            for (auto p : queue) at(p) = label;
        });
    }
    return next - 1;
}

} // namespace packed
