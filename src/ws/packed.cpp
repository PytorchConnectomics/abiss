#include "agglomeration.hpp"
#include "packed_watershed.hpp"

#include <charconv>
#include <cstdio>
#include <filesystem>
#include <omp.h>
#include <string_view>

namespace packed {

template<class T>
T number(std::string_view s) {
    T value;
    auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), value);
    if (error != std::errc() || end != s.data() + s.size())
        throw std::invalid_argument("invalid number: " + std::string(s));
    return value;
}

// The last channel of the preceding plane supplies negative Z edges.
template<class F>
void scan(Shape shape, F process) {
    const size_t n = shape.area();
    const size_t batch = std::min<size_t>(shape.z, omp_get_max_threads());
    std::ifstream input("aff.raw", std::ios::binary);
    input.exceptions(std::ios::badbit | std::ios::failbit);
    std::vector<Half> buffer((3 * batch + 1) * n);
    for (size_t z = 0; z < shape.z; z += batch) {
        const auto count = std::min(batch, shape.z - z);
        auto data = buffer.data() + n;
        input.read(reinterpret_cast<char*>(data), 3 * count * n * sizeof(Half));
        process(z, count, data);
        std::copy_n(buffer.data() + 3 * count * n, n, buffer.data());
    }
}

template<class F>
void parallel_planes(size_t count, F process) {
    std::exception_ptr failure;
    #pragma omp parallel for num_threads(count)
    for (size_t k = 0; k < count; ++k) {
        try {
            process(k);
        } catch (...) {
            #pragma omp critical
            if (!failure) failure = std::current_exception();
        }
    }
    if (failure) std::rethrow_exception(failure);
}

struct PackedVolume {
    bio::mapped_file file;
    std::vector<Plane> planes;

    size_t watershed(Shape shape, const Scores& scores) {
        const size_t n = shape.area();
        std::ofstream out("runs.bin", std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        std::vector<size_t> offsets;
        Components global;
        std::vector<Id> previous;
        Id previous_base = 0;
        scan(shape, [&](size_t z, size_t count, const Half* data) {
            std::vector<LocalPlane> local(count);
            parallel_planes(count, [&](size_t k) {
                const Half* a = data + 3 * k * n;
                if (*std::max_element(a, a + 3*n) > 0x3c00)
                    throw std::invalid_argument("invalid half affinity");
                for (size_t i = shape.x - 1; i < n; i += shape.x)
                    if (a[i]) throw std::invalid_argument("nonzero X boundary");
                if (std::any_of(a + 2*n - shape.x, a + 2*n, [](Half h){ return h; })
                    || (z+k+1 == shape.z && std::any_of(a + 2*n, a + 3*n, [](Half h){ return h; })))
                    throw std::invalid_argument("nonzero Y or Z boundary");
                local[k].build(shape, a, a - n, scores);
            });
            for (size_t k = 0; k < count; ++k) {
                auto& p = local[k];
                const Id base = global.parent.size() - strong;
                for (Id i = 0; i < p.components; ++i) global.create();
                if (z + k) {
                    const Half* links = data + 3*k*n - n;
                    Id last_a = 0, last_b = 0;
                    for (size_t i = 0; i < n; ++i) {
                        if (links[i] < scores.connect) continue;
                        Id a = p.pixels[i] + base, b = previous[i] + previous_base;
                        if (a != last_a || b != last_b) global.link(a, b);
                        last_a = a;
                        last_b = b;
                    }
                }
                previous = std::move(p.pixels);
                previous_base = base;
                for (auto& id : p.runs) if (id >= strong) id += base;
                offsets.push_back(out.tellp());
                out.write(reinterpret_cast<char*>(p.blocks.data()), p.blocks.size() * sizeof(Block));
                if (p.runs.size() % 2) p.runs.push_back(0); // Align the next directory.
                out.write(reinterpret_cast<char*>(p.runs.data()), p.runs.size() * sizeof(Id));
            }
        });
        out.close();
        free_container(previous);
        file.open("runs.bin", bio::mapped_file::mapmode::readwrite);
        for (auto offset : offsets) {
            auto blocks = reinterpret_cast<Block*>(file.data() + offset);
            planes.push_back({blocks, reinterpret_cast<Id*>(blocks + (n+63)/64)});
        }
        std::cerr << "Packed bytes: " << file.size() << '\n';
        return resolve(shape, planes, global);
    }
};

// Preserve the first contact even if it scores below the merge threshold.
// A later contact can raise the maximum into a tie with another edge.
struct MaxGraph {
    struct Edge { Id a, b; Half score; };
    static constexpr uint32_t empty = UINT32_MAX;
    std::vector<uint32_t> slots = std::vector<uint32_t>(256, empty);
    std::vector<Edge> edges;

    uint32_t& slot(Id a, Id b) {
        size_t i = HashFunction<id_pair<Id>>{}({a, b}) & (slots.size() - 1);
        while (slots[i] != empty) {
            const auto& edge = edges[slots[i]];
            if (edge.a == a && edge.b == b) break;
            i = (i + 1) & (slots.size() - 1);
        }
        return slots[i];
    }

    void add(Id a, Id b, Half value) {
        if (!b || a == b) return;
        if (a > b) std::swap(a, b);
        if (edges.size() * 4 >= slots.size() * 3) {
            slots.assign(slots.size() * 2, empty);
            for (size_t i = 0; i < edges.size(); ++i)
                slot(edges[i].a, edges[i].b) = i;
        }
        auto& index = slot(a, b);
        if (index == empty) {
            if (edges.size() >= empty) throw std::overflow_error("too many region contacts");
            index = edges.size();
            edges.push_back({a, b, value});
        } else {
            auto& score = edges[index].score;
            score = std::max(score, value);
        }
    }

    region_graph<Id, aff_t> sorted(const Scores& scores) {
        free_container(slots);
        std::vector<size_t> offset(scores.values.size());
        for (const auto& edge : edges) ++offset[edge.score];
        size_t begin = 0;
        for (size_t i = offset.size(); i-- > 0;) {
            const auto count = offset[i];
            offset[i] = begin;
            begin += count;
        }
        region_graph<Id, aff_t> ordered(edges.size());
        for (auto [a, b, score] : edges)
            ordered[offset[score]++] = {scores.values[score], a, b};
        return ordered;
    }
};

region_graph<Id, aff_t> graph(Shape shape, const Scores& scores,
                             const std::vector<Plane>& planes, std::vector<size_t>& counts) {
    const size_t n = shape.area();
    MaxGraph global;
    std::vector<Id> previous(n);
    scan(shape, [&](size_t z, size_t count, const Half* data) {
        std::vector<std::vector<Id>> labels(count);
        std::vector<MaxGraph> local(count);
        parallel_planes(count, [&](size_t k) {
            labels[k].resize(n);
            planes[z+k].expand(n, labels[k].data());
        });
        parallel_planes(count, [&](size_t k) {
            const auto& plane = labels[k];
            const auto& prev = k ? labels[k-1] : previous;
            const Half* a = data + 3*k*n;
            for (size_t i = 0; i < n; ++i) {
                const Id id = plane[i];
                if (!id) continue;
                if (i % shape.x) local[k].add(id, plane[i-1], a[i-1]);
                if (i >= shape.x) local[k].add(id, plane[i-shape.x], a[n+i-shape.x]);
                if (z+k) local[k].add(id, prev[i], (a-n)[i]);
            }
            free_container(local[k].slots);
        });
        for (size_t k = 0; k < count; ++k) {
            for (Id id : labels[k]) ++counts[id];
            for (auto [a, b, score] : local[k].edges) global.add(a, b, score);
        }
        previous = std::move(labels.back());
    });
    return global.sorted(scores);
}

void decode(Shape shape, const Scores& scores, size_t size, aff_t merge, size_t dust) {
    size_t voxels;
    if (!shape.x || !shape.y || !shape.z ||
        !watershed_size_valid(shape.x, shape.y, shape.z, voxels) ||
        voxels > PTRDIFF_MAX / 6 || std::filesystem::file_size("aff.raw") != voxels * 6)
        throw std::invalid_argument("invalid shape or affinity file size");
    if (!(0 <= merge && merge <= 1)) throw std::invalid_argument("invalid merge threshold");
    const auto start = omp_get_wtime();
    PackedVolume volume;
    auto basins = volume.watershed(shape, scores);
    std::cerr << "Basins: " << basins << '\n';
    const auto resolved = omp_get_wtime();
    std::cerr << "Watershed seconds: " << resolved - start << '\n';
    memory_marker("packed watershed");
    std::vector<size_t> counts(basins + 1);
    auto edges = graph(shape, scores, volume.planes, counts);
    std::cerr << "Edges: " << edges.size() << '\n';
    std::cerr << "Graph seconds: " << omp_get_wtime() - resolved << '\n';
    memory_marker("packed graph");
    auto [lut, dend] = compute_merge(edges, counts, size, merge, dust, 0);
    free_container(edges);
    seg_t offset = 0;
    write_counts(counts, offset, "packed");
    free_container(counts);
    write_vector("dend_packed.data", dend);
    free_container(dend);
    std::vector<Id> labels(shape.area());
    for (auto plane : volume.planes) {
        plane.expand(labels.size(), labels.data());
        for (auto& id : labels) id = lut[id];
        if (std::fwrite(labels.data(), sizeof(Id), labels.size(), stdout) != labels.size())
            throw std::runtime_error("short label write");
    }
    if (std::fflush(stdout)) throw std::runtime_error("label flush failed");
}

} // namespace packed

int main(int argc, char** argv) try {
    using namespace packed;
    if (argc != 9)
        throw std::invalid_argument("usage: ws_packed X Y Z high low size merge dust");
    static_assert(std::endian::native == std::endian::little);
    std::cout.rdbuf(std::cerr.rdbuf()); // Reserve stdout for the binary label stream.
    decode({number<size_t>(argv[1]), number<size_t>(argv[2]), number<size_t>(argv[3])},
           Scores(number<aff_t>(argv[5]), number<aff_t>(argv[4])),
           number<size_t>(argv[6]), number<aff_t>(argv[7]), number<size_t>(argv[8]));
    return 0;
} catch (const std::exception& error) {
    std::cerr << "ws_packed: " << error.what() << '\n';
    return 1;
}
