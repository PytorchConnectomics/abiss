#include "agglomeration.hpp"
#include "region_graph.hpp"
#include "basic_watershed.hpp"
#include "types.hpp"
#include "utils.hpp"
#include "mmap_array.hpp"

#include <iostream>
#include <fstream>
#include <cstddef>
#include <cstdint>
#include <cctype>
#include <algorithm>
#include <tuple>
#include <string>
#include <vector>
#include <ctime>
#include <boost/format.hpp>

#ifdef WS_INTERNAL_SEG64
using internal_seg_t = uint64_t;
#else
using internal_seg_t = uint32_t;
#endif

int main(int argc, char* argv[]) try
{
    if (argc < 8) {
        std::cerr << "Usage: ws param aff high low size dust tag [merge_func] [thresholds...] [--seg-dtype=uint32|uint64]" << std::endl;
        return 2;
    }
    bool output_u32 = false, dtype_seen = false;
    int retained = 8;
    for (int i = 8; i < argc; ++i) {
        std::string token(argv[i]);
        if (token.rfind("--seg-dtype=", 0) == 0) {
            if (dtype_seen || (token != "--seg-dtype=uint32" && token != "--seg-dtype=uint64")) {
                std::cerr << "Invalid or duplicate --seg-dtype token: " << token << std::endl;
                return 2;
            }
            dtype_seen = true;
            output_u32 = token == "--seg-dtype=uint32";
        } else {
            argv[retained++] = argv[i];
        }
    }
    argc = retained;

    size_t xdim = 0, ydim = 0, zdim = 0;
    seg_t offset = 0;
    std::ifstream param_file(argv[1]);
    std::string ht(argv[3]);
    std::string lt(argv[4]);
    std::string st(argv[5]);
    std::string dt(argv[6]);
    const char * tag = argv[7];

    std::vector<aff_t> merge_thresholds;
    auto high_threshold = read_affinity(ht);
    auto low_threshold = read_affinity(lt);
    auto size_threshold = std::stoi(st);
    auto dust_threshold = std::stoi(dt);

    EdgeScoreConfig score_cfg;
    int merge_thresh_start = 8;

    if (argc > 8 && std::isalpha(static_cast<unsigned char>(argv[8][0]))) {
        std::string merge_func_str(argv[8]);
        score_cfg = parse_edge_score_config(merge_func_str);
        merge_thresh_start = 9;
        std::cout << "merge function: " << merge_func_str << std::endl;
    }

    for (int i = merge_thresh_start; i < argc; ++i)
        merge_thresholds.push_back(read_affinity(argv[i]));
    if (merge_thresholds.empty()) merge_thresholds.push_back(low_threshold);

    std::cout << "thresholds: " << ht << " " << lt << " " << st << " " << dt
              << " merge=[";
    for (size_t i = 0; i < merge_thresholds.size(); i++) {
        if (i > 0) std::cout << ",";
        std::cout << merge_thresholds[i];
    }
    std::cout << "]" << std::endl;

    size_t chunk_size;
    if (!(param_file >> xdim >> ydim >> zdim)
        || !watershed_size_valid(xdim, ydim, zdim, chunk_size)) {
        std::cerr << "Invalid chunk size for ws" << sizeof(internal_seg_t)*8
                  << ": dimension product overflows or exceeds PTRDIFF_MAX" << std::endl;
        return 2;
    }
    std::cout << "Chunk size check passed: " << chunk_size << std::endl;
    if (xdim < 3 || ydim < 3 || zdim < 3) {
        std::cerr << "Each dimension must include an interior and two halo voxels" << std::endl;
        return 2;
    }
    std::cout << xdim << " " << ydim << " " << zdim << std::endl;

#ifdef USE_MIMALLOC
    size_t huge_pages = xdim * ydim * zdim * 4 * 3 * 4 / 1024 / 1024 / 1024 + 1;
    auto mi_ret = mi_reserve_huge_os_pages_interleave(huge_pages, 0, 0);
    if (mi_ret == ENOMEM) {
       std::cout << "failed to reserve 1GB huge pages" << std::endl;
    }
#endif

    std::array<bool,6> flags;
    for (size_t i = 0; i != 6; i++) {
        int flag;
        if (!(param_file >> flag)) throw std::runtime_error("Missing boundary flag");
        flags[i] = (flag > 0);
        if (flags[i]) {
            std::cout << "real boundary: " << i << std::endl;
        }
    }
    param_file >> offset;
    std::cout << "supervoxel id offset:" << offset << std::endl;

    clock_t begin = clock();
    std::array<size_t, 4> aff_dim({xdim,ydim,zdim,3});
    MMArray<aff_t, 4> aff_data(argv[2], aff_dim);
    const auto aff = aff_data.data();
    clock_t end = clock();
    double elapsed_secs = double(end - begin) / CLOCKS_PER_SEC;
    std::cout << "loaded affinity map in " << elapsed_secs << " seconds" << std::endl;

    begin = clock();
    memory_marker("watershed: begin");
    volume<internal_seg_t> seg(boost::extents[xdim][ydim][zdim], boost::fortran_storage_order());
    auto counts = bfs_fits_u32(chunk_size)
        ? watershed<uint32_t>(aff, seg, low_threshold, high_threshold, flags)
        : watershed<std::ptrdiff_t>(aff, seg, low_threshold, high_threshold, flags);
    memory_marker("watershed: end");
    end = clock();
    elapsed_secs = double(end - begin) / CLOCKS_PER_SEC;
    std::cout << "finished watershed in " << elapsed_secs << " seconds" << std::endl;
    begin = clock();
    auto rg = get_region_graph(aff, seg, counts.size()-1, flags, score_cfg);
    end = clock();
    elapsed_secs = double(end - begin) / CLOCKS_PER_SEC;
    std::cout << "finished region graph in " << elapsed_secs << " seconds" << std::endl;

    if (merge_thresholds.size() > 1)
        std::cout << "Multi-threshold mode: " << merge_thresholds.size()
                  << " merge thresholds" << std::endl;
    for (size_t mi = 0; mi < merge_thresholds.size(); ++mi) {
        const clock_t mt_begin = clock();
        begin = clock();
        memory_marker("merge: counts copy begin");
        auto merged_counts = mi + 1 == merge_thresholds.size() ? std::move(counts) : counts;
        auto [lut, dend] = compute_merge(rg, merged_counts, size_threshold,
                                         merge_thresholds[mi], dust_threshold, offset);
        elapsed_secs = double(clock() - begin) / CLOCKS_PER_SEC;
        std::cout << "finished agglomeration in " << elapsed_secs << " seconds" << std::endl;
        const size_t max_id = merged_counts.size()-1;
        const seg_t limit = output_u32 ? UINT32_MAX : UINT64_MAX;
        if (offset > limit || max_id > limit - offset) {
            std::cerr << (output_u32 ? "uint32" : "uint64") << " segmentation overflow at threshold " << mi
                      << ": offset=" << offset << " max_id=" << max_id << std::endl;
            return 3;
        }
        std::string out_tag = merge_thresholds.size() == 1 ? std::string(tag)
                              : str(boost::format("%1%_%2%") % tag % mi);
        auto transform = [&lut, offset](internal_seg_t id) -> seg_t {
            const seg_t v = lut[id];
            return v == 0 ? 0 : v + offset;
        };
        memory_marker("write: begin");
        auto c = write_counts(merged_counts, offset, out_tag.c_str());
        free_container(merged_counts);
        auto d = write_vector(str(boost::format("dend_%1%.data") % out_tag), dend);
        free_container(dend);
        const auto filename = str(boost::format("seg_%1%.data") % out_tag);
        begin = clock();
        if (output_u32) write_volume<uint32_t>(filename, seg, transform);
        else write_volume<seg_t>(filename, seg, transform);
        memory_marker("write: volume end / faces begin");
        write_chunk_boundaries(seg, aff, flags, out_tag.c_str(), transform);
        std::vector<size_t> meta({xdim,ydim,zdim,c,d,0});
        write_vector(str(boost::format("meta_%1%.data") % out_tag), meta);
        memory_marker("write: end");
        std::cout << "num of sv:" << c << std::endl;
        std::cout << "size of rg:" << d << std::endl;
        elapsed_secs = double(clock() - begin) / CLOCKS_PER_SEC;
        std::cout << "finished writing in " << elapsed_secs << " seconds" << std::endl;
        if (merge_thresholds.size() > 1) {
            const double mt_secs = double(clock() - mt_begin) / CLOCKS_PER_SEC;
            std::cout << "merge threshold " << mi << " (" << merge_thresholds[mi]
                      << "): sv=" << c << " rg=" << d
                      << " in " << mt_secs << " seconds" << std::endl;
        }
    }

    return 0;
}
catch (const std::exception& error)
{
    std::cerr << "ws runtime error: " << error.what() << std::endl;
    return 4;
}
