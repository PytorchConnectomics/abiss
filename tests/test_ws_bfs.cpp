#include "../src/ws/basic_watershed.hpp"
#include "../src/ws/region_graph.hpp"
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<typename ID>
void queues() {
    std::mt19937 rng(21);
    std::vector<float> data(22*26*18*3);
    affinity_graph<float> aff(
        data.data(), boost::extents[22][26][18][3], boost::fortran_storage_order());
    for (int fixture = 0; fixture < 4; ++fixture) {
        for (auto& a : data) a = fixture == 0 ? 0 : float(rng()%11)/10;
        if (fixture == 2) std::fill(data.begin(), data.end(), 0.6f);
        std::array<bool,6> flags;
        for (size_t i = 0; i < flags.size(); ++i) flags[i] = fixture == 3 ? i%2 : fixture != 2;
        volume<ID> narrow(boost::extents[22][26][18], boost::fortran_storage_order());
        volume<ID> wide(boost::extents[22][26][18], boost::fortran_storage_order());
        auto counts = watershed<uint32_t>(aff, narrow, 0.05f, 0.95f, flags);
        check(counts == watershed<std::ptrdiff_t>(aff, wide, 0.05f, 0.95f, flags), "queue counts differ");
        check(narrow == wide, "queue labels differ");
    }
}

void scores() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (auto values : std::vector<std::vector<float>>{
             {0.1f,0.2f,0.3f,1e-7f,0.1f,1e-7f}, {1e20f,1,-1e20f,0.3f},
             {-0.0f,0.0f}, {0.0f,-0.0f}, {nan,1,2}, {1,nan,2}, {2,1,nan}}) {
        const auto shape = boost::extents[4][values.size()+2][3];
        volume<uint32_t> seg(shape);
        std::vector<float> data(3 * seg.num_elements());
        affinity_graph<float> aff(data.data(), boost::extents[4][values.size()+2][3][3]);
        for (size_t i = 0; i < values.size(); ++i) {
            seg[1][i+1][1] = 2;
            seg[2][i+1][1] = 1;
            aff[2][i+1][1][0] = values[i];
        }
        for (auto mode : {EdgeScoreMode::MAX, EdgeScoreMode::MEAN}) {
            auto edges = get_region_graph(aff, seg, 2, {}, {mode});
            check(edges.size() == 1, "duplicate contacts");
            auto [score, a, b] = edges.front();
            float expected = mode == EdgeScoreMode::MAX ? *std::max_element(values.begin(), values.end())
                : std::accumulate(values.begin(), values.end(), 0.0f) / values.size();
            check(a == 1 && b == 2, "edge endpoints");
            check(std::memcmp(&score, &expected, sizeof(float)) == 0, "score field bytes differ");
        }
    }
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--dend-layout") {
        region_graph<seg_t,aff_t>::value_type t;
        const auto base = reinterpret_cast<const char*>(&t);
        std::cout << "{\"size\":" << sizeof(t)
                  << ",\"score\":" << reinterpret_cast<const char*>(&std::get<0>(t))-base
                  << ",\"id1\":" << reinterpret_cast<const char*>(&std::get<1>(t))-base
                  << ",\"id2\":" << reinterpret_cast<const char*>(&std::get<2>(t))-base
                  << "}" << std::endl;
        return 0;
    }
    try {
        const size_t limit = size_t(1)<<32;
        check(bfs_fits_u32(limit-1) && bfs_fits_u32(limit) && !bfs_fits_u32(limit+1), "queue cutoff");
        size_t p;
        // No voxel cap at 2^31: uint32 bounds segment ids, not voxel positions.
        check(watershed_size_valid(limit>>1,1,1,p), "past old 2^31 voxel cap");
        check(watershed_size_valid(limit+1,1,1,p), "past 2^32 voxels");
        const size_t high64 = size_t(1)<<63;
        check(watershed_size_valid(high64-1,1,1,p), "PTRDIFF_MAX");
        check(!watershed_size_valid(high64,1,1,p), "PTRDIFF_MAX+1");
        check(!watershed_size_valid(SIZE_MAX,2,2,p), "product overflow");
        queues<uint32_t>();
        queues<uint64_t>();
        scores();
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
