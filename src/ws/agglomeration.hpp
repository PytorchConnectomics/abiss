#pragma once

#include "types.hpp"
#include "utils.hpp"

#include <boost/pending/disjoint_sets.hpp>
#include <vector>
#include <iostream>

template<typename C, typename S, typename T>
inline bool try_merge(C & counts, S & sets, T s1, T s2, size_t size_threshold)
{
    using traits = watershed_traits<T>;
    auto real_size_s1 = counts[s1]&(~traits::on_border);
    auto real_size_s2 = counts[s2]&(~traits::on_border);
    if ( (real_size_s1 >= size_threshold) && (real_size_s2 >= size_threshold) ) {
        return false;
    }
    if (((traits::on_border&(counts[s1]|counts[s2]))==0)
          || (real_size_s1 >= size_threshold && counts[s2] < size_threshold)
          || (real_size_s2 >= size_threshold && counts[s1] < size_threshold)) {
        counts[s1] += counts[s2]&(~traits::on_border);
        counts[s1] |= counts[s2]&traits::on_border;
        counts[s2]  = 0;
        sets.link(s1, s2);
        T s = sets.find_set(s1);
        std::swap(counts[s], counts[s1]);
        return true;
    }
    else {
        counts[s1] |= counts[s2]&traits::on_border;
        counts[s2] |= counts[s1]&traits::on_border;
        return false;
    }
}

template<typename ID, typename F>
std::pair<std::vector<ID>, region_graph<seg_t,F>>
compute_merge(const region_graph<ID,F>& rg, std::vector<size_t>& counts,
              size_t size_threshold, F threshold, size_t dust, seg_t offset)
{
    memory_marker("merge: union begin");
    std::vector<uint8_t> rank(counts.size());
    std::vector<ID> parent(counts.size());
    boost::disjoint_sets<uint8_t*, ID*> sets(rank.data(), parent.data());
    for (ID i = 0; i < counts.size(); ++i) sets.make_set(i);

    for (const auto& [score, a, b] : rg) {
        if (!(score > threshold)) break;
        ID u = sets.find_set(a), v = sets.find_set(b);
        if (u != v) try_merge(counts, sets, u, v, size_threshold);
    }

    memory_marker("merge: union end / lut begin");
    std::vector<ID> lut(counts.size());
    ID next_id = 1;
    for (ID id = 1; id < counts.size(); ++id) {
        const size_t size = counts[id] & ~watershed_traits<ID>::on_border;
        if (size && counts[id] >= dust) {
            lut[id] = next_id;
            counts[next_id++] = size;
        }
    }
    counts.resize(next_id);
    for (ID id = 1; id < lut.size(); ++id)
        lut[id] = lut[sets.find_set(id)];
    memory_marker("merge: lut end");

    memory_marker("merge: new graph begin");
    for (ID i = 0; i < next_id; ++i) sets.make_set(i);
    region_graph<seg_t,F> dend;
    for (const auto& [score, a, b] : rg) {
        if (!(score > threshold)) continue;
        const ID u = lut[a], v = lut[b];
        if (!u || !v || u == v) continue;
        ID r = sets.find_set(u), s = sets.find_set(v);
        if (r != s) {
            sets.link(r, s);
            dend.emplace_back(score, offset + std::min(u, v), offset + std::max(u, v));
        }
    }
    memory_marker("merge: new graph end");
    return {std::move(lut), std::move(dend)};
}
