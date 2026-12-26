#pragma once

#include "edge_score.hpp"
#include "types.hpp"
#include "utils.hpp"

template<typename ID, typename F>
region_graph<ID,F> get_region_graph(const affinity_graph<F>& aff, const volume<ID>& seg,
                                    size_t basins, const std::array<bool,6>& flags,
                                    const EdgeScoreConfig& cfg)
{
    region_graph<ID,F> edges;
    const auto shape = seg.shape();
    memory_marker("graph: fill begin");

    // Link hash collisions by index so edges stay in first-contact order for ties.
    auto fill = [&]<typename Index>() {
        constexpr Index end = std::numeric_limits<Index>::max();
        std::vector<Index> heads(2 * basins + 1, end), next;
        std::vector<size_t> counts;
        std::vector<std::vector<F>> samples;

        auto add = [&](ID a, ID b, F value) {
            if (!b || a == b) return;
            if (a > b) std::swap(a, b);
            auto& head = heads[HashFunction<id_pair<ID>>{}({a, b}) % heads.size()];
            Index i = head;
            while (i != end && (std::get<1>(edges[i]) != a || std::get<2>(edges[i]) != b))
                i = next[i];

            if (i == end) {
                i = static_cast<Index>(edges.size());
                next.push_back(head);
                head = i;
                edges.emplace_back(cfg.mode == EdgeScoreMode::MAX ? value : F(0), a, b);
                if (cfg.mode == EdgeScoreMode::MEAN) counts.push_back(0);
                if (cfg.mode == EdgeScoreMode::PERCENTILE) samples.emplace_back();
            }
            auto& score = std::get<0>(edges[i]);
            switch (cfg.mode) {
                case EdgeScoreMode::MAX: score = std::max(score, value); break;
                case EdgeScoreMode::MEAN: score += value; ++counts[i]; break;
                case EdgeScoreMode::PERCENTILE: samples[i].push_back(value); break;
            }
        };

        for (size_t z = 1; z < shape[2]-1; ++z)
            for (size_t y = 1; y < shape[1]-1; ++y)
                for (size_t x = 1; x < shape[0]-1; ++x) {
                    const ID a = seg[x][y][z];
                    if (!a) continue;
                    if (x > flags[0]) add(a, seg[x-1][y][z], aff[x][y][z][0]);
                    if (y > flags[1]) add(a, seg[x][y-1][z], aff[x][y][z][1]);
                    if (z > flags[2]) add(a, seg[x][y][z-1], aff[x][y][z][2]);
                }

        memory_marker("graph: fill end / score begin");
        for (size_t i = 0; i < counts.size(); ++i)
            std::get<0>(edges[i]) /= static_cast<F>(counts[i]);
        for (size_t i = 0; i < samples.size(); ++i)
            std::get<0>(edges[i]) = percentile_score(samples[i], cfg.percentile);
    };

    // Each voxel contributes at most three contacts. The end sentinel needs one slot.
    if (seg.num_elements() <= UINT32_MAX / 3)
        fill.template operator()<uint32_t>();
    else
        fill.template operator()<size_t>();

    std::cout << "Region graph size: " << edges.size() << std::endl;
    memory_marker("graph: sort begin");
    std::stable_sort(edges.begin(), edges.end(), [](const auto& a, const auto& b) {
        return std::get<0>(a) > std::get<0>(b);
    });
    memory_marker("graph: sort end");
    return edges;
}
