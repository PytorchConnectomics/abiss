#include "types.hpp"
#include "utils.hpp"
#include "agglomeration.hpp"
#include "mmap_array.hpp"
#include "../seg/SlicedOutput.hpp"
#include <vector>
#include <tuple>
#include <boost/pending/disjoint_sets.hpp>
#include <ctime>
#include <filesystem>
#include <cstdlib>
#include <boost/format.hpp>
#include <execution>

template<typename T>
std::vector<T> consume(const char* path, size_t count)
{
    if (!count) return {};
    MMArray<T, 1> file(path, {count});
    const auto data = file.data();
    std::vector<T> records(data.begin(), data.end());
    std::filesystem::remove(path);
    return records;
}

template<typename ID, typename F>
std::tuple<std::vector<std::pair<ID, ID>>, size_t, size_t>
process_chunk_borders(size_t face_size, std::vector<std::pair<ID, size_t> > & size_pairs, size_t dend_size, auto high_threshold, auto low_threshold, auto size_threshold, auto dust_threshold, const std::string & tag, size_t remap_size, size_t ac_offset)
{
    std::vector<size_t> sizes;
    std::vector<ID> segids;
    sizes.reserve(size_pairs.size() + 1);
    segids.reserve(size_pairs.size() + 1);
    segids.push_back(0);
    sizes.push_back(0);
    std::stable_sort(std::execution::par, std::begin(size_pairs), std::end(size_pairs), [](auto & a, auto & b) { return a.first < b.first; });
    clock_t begin = clock();
    std::cout << size_pairs.size() << " supervoxels to populate" << std::endl;
    for (auto & kv : size_pairs) {
        if (kv.first == 0 || kv.second == 0) {
            std::cerr << "Impossible segid: " << kv.first << " or size: " << kv.second << std::endl;
            std::abort();
        }
        segids.push_back(kv.first);
        sizes.push_back(kv.second);
    }
    free_container(size_pairs);
    clock_t end = clock();
    double elapsed_secs = double(end - begin) / CLOCKS_PER_SEC;
    std::cout << "populate maps in " << elapsed_secs << " seconds" << std::endl;

    using traits = watershed_traits<ID>;
    std::vector<uint8_t> rank(sizes.size());
    std::vector<ID> parent(sizes.size());
    boost::disjoint_sets<uint8_t*, ID*> sets(rank.data(), parent.data());

    std::vector<F> descent(sizes.size(), high_threshold);

    for (size_t i = 0; i != segids.size(); i++) {
        sets.make_set(i);
    }

    std::vector<id_pair<size_t> > same;
    MapContainer<id_pair<ID>, F, HashFunction<id_pair<ID> > > edges;

    begin = clock();
    auto local_id = [&segids](ID id) -> ID {
        const auto it = std::lower_bound(segids.begin(), segids.end(), id);
        if (it == segids.end() || *it != id) {
            std::cerr << "Missing segment size for " << id << std::endl;
            std::abort();
        }
        return it - segids.begin();
    };
    auto load_face = [&](const char* file) {
        MMArray<ID, 1> face(file, {face_size});
        const auto data = face.data();
        std::vector<ID> ids(face_size);
        std::transform(std::execution::par, data.begin(), data.end(), ids.begin(), local_id);
        return ids;
    };
    {
        const auto fi = load_face("seg_fi.data");
        const auto fo = load_face("seg_fo.data");
        const auto bi = load_face("seg_bi.data");
        const auto bo = load_face("seg_bo.data");
        MMArray<F, 1> affinities("aff_b.data", {face_size});
        const auto conn = affinities.data();
        for (size_t i = 0; i < face_size; ++i) {
            if (!fi[i] || !bi[i] || !(conn[i] >= low_threshold)) continue;
            const id_pair<ID> pair = std::minmax(fi[i], bi[i]);
            if (conn[i] >= high_threshold) {
                if (fi[i] != fo[i] || bi[i] != bo[i])
                    throw std::runtime_error("Inconsistent plateau across chunk faces");
                same.push_back(pair);
                continue;
            }
            if (fo[i] || bo[i]) {
                const ID inner = fo[i] ? fi[i] : bi[i];
                const ID outer = fo[i] ? fo[i] : bo[i];
                if (inner != outer || (descent[inner] != high_threshold && descent[inner] != conn[i]))
                    throw std::runtime_error("Inconsistent descent across chunk faces");
                descent[inner] = conn[i];
            }
            auto& weight = edges[pair];
            weight = std::max(weight, conn[i]);
        }
    }
    end = clock();
    elapsed_secs = double(end - begin) / CLOCKS_PER_SEC;

    std::cout << "merge faces in " << elapsed_secs << " seconds" << std::endl;

    std::cout << edges.size() << " edges and " << same.size() << " mergers" << std::endl;
    begin = clock();
    auto rg = consume<std::tuple<F, ID, ID>>("dend.data", dend_size);
    end = clock();
    elapsed_secs = double(end - begin) / CLOCKS_PER_SEC;
    std::cout << "load dend in " << elapsed_secs << " seconds" << std::endl;

    std::for_each(std::execution::par, rg.begin(), rg.end(), [&](auto& edge) {
        std::get<1>(edge) = local_id(std::get<1>(edge));
        std::get<2>(edge) = local_id(std::get<2>(edge));
    });

    begin = clock();
    for (auto & kv : edges) {
        auto & p = kv.first;
        rg.emplace_back(kv.second, p.first, p.second);
    }
    free_container(edges);
    end = clock();
    elapsed_secs = double(end - begin) / CLOCKS_PER_SEC;
    std::cout << "populate region graph in " << elapsed_secs << " seconds" << std::endl;

    begin = clock();
    std::stable_sort(std::execution::par, std::begin(rg), std::end(rg), [](auto & a, auto & b) { return std::get<0>(a) > std::get<0>(b); });
    end = clock();
    elapsed_secs = double(end - begin) / CLOCKS_PER_SEC;
    std::cout << "sort region graph in " << elapsed_secs << " seconds" << std::endl;
    begin = clock();
    for (auto & p : same) {
        const ID v1 = sets.find_set( p.first );
        const ID v2 = sets.find_set( p.second );
        if (v1 != v2) {
            sets.link(v1,v2);
            const ID vr = sets.find_set(v1);
            sizes[v1] += sizes[v2]&(~traits::on_border);
            sizes[v1] |= sizes[v2]&traits::on_border;
            sizes[v2]  = 0;
            std::swap( sizes[vr], sizes[v1] );
            descent[vr] = high_threshold;
        }
    }
    free_container(same);
    end = clock();
    elapsed_secs = double(end - begin) / CLOCKS_PER_SEC;
    std::cout << "merge plateau in " << elapsed_secs << " seconds" << std::endl;

    begin = clock();
    size_t n_merger = 0;
    for (auto & t : rg) {
        const F val = std::get<0>(t);
        const ID v1 = sets.find_set( std::get<1>(t) );
        const ID v2 = sets.find_set( std::get<2>(t) );

        if (val < low_threshold) {
            break;
        }

        if (v1 == v2) {
            continue;
        }

        if ( descent[v1] == val || descent[v2] == val ) {
            sets.link(v1,v2);
            const ID vr = sets.find_set(v1);
            sizes[v1] += sizes[v2]&(~traits::on_border);
            sizes[v1] |= sizes[v2]&traits::on_border;
            sizes[v2]  = 0;
            std::swap( sizes[vr], sizes[v1] );
            descent[vr] = std::max( descent[v1], descent[v2] );
            n_merger += 1;
            if ( descent[vr] != val )
            {
                descent[vr] = high_threshold;
            }
        }
    }
    free_container(descent);
    end = clock();
    elapsed_secs = double(end - begin) / CLOCKS_PER_SEC;
    std::cout << "merge descent in " << elapsed_secs << " seconds" << std::endl;
    std::cout << n_merger << " mergers" << std::endl;

    std::cout << "merge" << std::endl;
    begin = clock();
    n_merger = 0;
    region_graph<ID,F> res_rg;
    for (auto & t : rg) {
        const F val = std::get<0>(t);
        const ID v1 = sets.find_set( std::get<1>(t) );
        const ID v2 = sets.find_set( std::get<2>(t) );

        if (val < low_threshold) {
            break;
        }

        if ( v1 != v2 && v1 && v2 ) {
            if (try_merge(sizes, sets, v1, v2, size_threshold)) {
                n_merger += 1;
            }
            else {
                res_rg.push_back(t);
            }
        }
    }
    end = clock();
    elapsed_secs = double(end - begin) / CLOCKS_PER_SEC;
    std::cout << "rg size: " << rg.size() << std::endl;
    std::cout << "res rg size: " << res_rg.size() << std::endl;
    free_container(rg);
    std::cout << "merge region graph in " << elapsed_secs << " seconds" << std::endl;
    std::cout << n_merger << " mergers" << std::endl;

    std::vector<size_t> remaps(sizes.size(), 0);

    ID next_id = 0;

    begin = clock();

    for (size_t v = 0; v != sizes.size(); v++) {
        size_t size = sizes[v];
        const ID s = sets.find_set(v);
        if (sizes[s] >= dust_threshold) {
            remaps[v] = s;
        }

        if ( (size & (~traits::on_border)) && size >= dust_threshold  ) {
            if (s != v) {
                std::cout << "s("<<s<<") != v("<<v<<")" << std::endl;
            }
            ++next_id;
        }
    }

    end = clock();
    elapsed_secs = double(end - begin) / CLOCKS_PER_SEC;
    std::cout << "generate remap in " << elapsed_secs << " seconds" << std::endl;

    region_graph<ID,F> new_rg;

    begin = clock();

    std::for_each(std::execution::par, std::begin(res_rg), std::end(res_rg), [&remaps](auto & a) {
            auto mm = std::minmax(remaps[std::get<1>(a)], remaps[std::get<2>(a)]);
            std::get<1>(a) = mm.first;
            std::get<2>(a) = mm.second;
            });

    std::stable_sort(std::execution::par, std::begin(res_rg), std::end(res_rg), [](auto & a, auto & b) {
            return (std::get<1>(a) < std::get<1>(b)) \
            || ((std::get<1>(a) == std::get<1>(b)) && (std::get<2>(a) < std::get<2>(b))) \
            || ((std::get<1>(a) == std::get<1>(b)) && (std::get<2>(a) == std::get<2>(b)) && (std::get<0>(a) > std::get<0>(b))); });

    auto last = std::unique(res_rg.begin(), res_rg.end(), [](const auto& a, const auto& b) {
        return std::get<1>(a) == std::get<1>(b) && std::get<2>(a) == std::get<2>(b);
    });
    res_rg.erase(last, res_rg.end());
    std::stable_sort(std::execution::par, res_rg.begin(), res_rg.end(),
                     [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });

    for (const auto& it : res_rg)
    {
        ID s1 = std::get<1>(it);
        ID s2 = std::get<2>(it);
        ID a1 = sets.find_set(s1);
        ID a2 = sets.find_set(s2);

        if ( a1 != a2 && a1 && a2 )
        {
            sets.link(a1, a2);
            if (((sizes[s1] & traits::on_border) && (sizes[s2] & traits::on_border)))
            {
                new_rg.emplace_back(std::get<0>(it), segids[s1], segids[s2]);
            }
        }
    }

    auto d = write_vector(str(boost::format("dend_%1%.data") % tag), new_rg);
    free_container(res_rg);
    free_container(new_rg);
    free_container(rank);
    free_container(parent);

    end = clock();
    elapsed_secs = double(end - begin) / CLOCKS_PER_SEC;
    std::cout << "generate MST in " << elapsed_secs << " seconds" << std::endl;

    begin = clock();
    std::vector<std::pair<ID, size_t> > counts;
    for (size_t v = 0; v != sizes.size(); v++) {
        if (sizes[v] & traits::on_border) {
            counts.emplace_back(segids[v],sizes[v]&(~traits::on_border));
        }
    }

    auto c = write_vector(str(boost::format("counts_%1%.data") % tag), counts);
    free_container(counts);
    end = clock();
    elapsed_secs = double(end - begin) / CLOCKS_PER_SEC;
    std::cout << "write supervoxel sizes in " << elapsed_secs << " seconds" << std::endl;

    size_t current_ac = std::numeric_limits<std::size_t>::max();
    std::ofstream of_ongoing;
    of_ongoing.open(str(boost::format("ongoing_%1%.data") % tag));
    if (!of_ongoing.is_open()) {
        std::cerr << "Failed to open ongoing remap file for " << tag << std::endl;
        std::abort();
    }

    auto remap_vector = consume<std::pair<ID, ID>>("ongoing.data", remap_size);
    std::stable_sort(std::execution::par, remap_vector.begin(), remap_vector.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });
    std::for_each(std::execution::par, remap_vector.begin(), remap_vector.end(),
                  [&](auto& pair) { pair.second = local_id(pair.second); });

    MapContainer<ID, ID> reps;

    begin = clock();

    SlicedOutput<std::pair<ID, ID>, ID> remap_output(str(boost::format("done_pre_%1%.data") % tag));

    for (size_t i = 0; i != remap_vector.size(); i++) {
        auto & s = remap_vector[i].first;
        if (current_ac != (s - (s % ac_offset))) {
            remap_output.flushChunk(current_ac);
            reps.clear();
            current_ac = s - (s % ac_offset);
        }
        const auto seg = remaps[remap_vector[i].second];
        const auto size = sizes[seg];
        if (size & traits::on_border) {
            if (reps.count(seg) == 0) {
                of_ongoing.write(reinterpret_cast<const char *>(&(s)), sizeof(ID));
                of_ongoing.write(reinterpret_cast<const char *>(&(segids[seg])), sizeof(ID));
                reps[seg] = s;
            } else {
                remap_output.addPayload(std::make_pair(s, reps.at(seg)));
            }
        } else {
            remap_output.addPayload(std::make_pair(s, segids[seg]));
        }
        if (of_ongoing.bad()) {
            std::cerr << "Error occurred when writing ongoing remap file for " << tag << " " << current_ac << std::endl;
            std::abort();
        }
    }

    remap_output.flushChunk(current_ac);
    remap_output.flushIndex();

    free_container(remap_vector);

    end = clock();
    elapsed_secs = double(end - begin) / CLOCKS_PER_SEC;
    std::cout << "update remaps in " << elapsed_secs << " seconds" << std::endl;

    current_ac = std::numeric_limits<std::size_t>::max();

    SlicedOutput<std::pair<ID, ID>, ID> remap2_output(str(boost::format("done_post_%1%.data") % tag));

    begin = clock();
    for (size_t i = 1; i != segids.size(); i++) {
        auto s = segids[i];
        if (current_ac != (s - (s % ac_offset))) {
            remap2_output.flushChunk(current_ac);
            reps.clear();
            current_ac = s - (s % ac_offset);
        }
        if (s == 0) {
            std::cerr << "svid = 0, should not happen" << std::endl;
            std::abort();
        }
        const auto seg = remaps[i];
        const auto size = sizes[seg];
        if (size & traits::on_border) {
            if (reps.count(seg) == 0) {
                of_ongoing.write(reinterpret_cast<const char *>(&(s)), sizeof(ID));
                of_ongoing.write(reinterpret_cast<const char *>(&(segids[seg])), sizeof(ID));
                reps[seg] = s;
            } else {
                remap2_output.addPayload(std::make_pair(s, reps.at(seg)));
            }
        } else {
            remap2_output.addPayload(std::make_pair(s, segids[seg]));
        }
        if (of_ongoing.bad()) {
            std::cerr << "Error occurred when writing ongoing remap file for " << tag << " " << current_ac << std::endl;
            std::abort();
        }
    }

    remap2_output.flushChunk(current_ac);
    remap2_output.flushIndex();

    of_ongoing.close();

    end = clock();
    elapsed_secs = double(end - begin) / CLOCKS_PER_SEC;
    std::cout << "generate new remap in " << elapsed_secs << " seconds" << std::endl;

    std::cout << "number of supervoxels:" << remaps.size() << "," << next_id << std::endl;
    std::vector<std::pair<ID, ID> > remap_pairs;
    for (size_t i = 0; i != segids.size(); i++) {
        remap_pairs.push_back(std::make_pair(segids[i], segids[remaps[i]]));
    }
    return std::make_tuple(std::move(remap_pairs), c, d);
}

template<typename T>
void mark_border_supervoxels(std::vector<std::pair<T, size_t> > & sizes, const std::array<bool,6> & boundary_flags, const std::array<size_t, 6> & face_dims, const std::string & tag)
{
    for (size_t i = 0; i < 6; ++i) {
        if (boundary_flags[i]) continue;
        auto fn = str(boost::format("seg_i_%1%_%2%.data") % i % tag);
        MMArray<T, 1> face(fn, {face_dims[i]});
        const auto data = face.data();
        std::vector<T> ids(data.begin(), data.end());
        std::sort(std::execution::par, ids.begin(), ids.end());
        std::for_each(std::execution::par, sizes.begin(), sizes.end(), [&](auto& p) {
            if (p.first && std::binary_search(ids.begin(), ids.end(), p.first))
                p.second |= watershed_traits<T>::on_border;
        });
    }
}

template<typename T>
void update_border_supervoxels(const std::vector<std::pair<T, T>>& remaps,
                               const std::array<bool,6>& boundary_flags,
                               const std::array<size_t,6>& face_dims, const std::string& tag)
{
    for (size_t i = 0; i < 6; ++i) {
        if (boundary_flags[i]) continue;
        for (char side : {'i', 'o'}) {
            auto fn = str(boost::format("seg_%1%_%2%_%3%.data") % side % i % tag);
            MMArray<T, 1> face(fn, {face_dims[i]});
            auto data = face.data();
            std::for_each(std::execution::par, data.data(), data.data() + face_dims[i], [&](T& id) {
                auto it = std::lower_bound(remaps.begin(), remaps.end(), id,
                                           [](const auto& p, T value) { return p.first < value; });
                if (it != remaps.end() && it->first == id) id = it->second;
            });
        }
    }
}

int main(int argc, char* argv[])
{
    size_t xdim,ydim,zdim;
    int flag;
    size_t face_size, counts, dend_size, remap_size, ac_offset;
    std::ifstream param_file(argv[1]);
    std::string ht(argv[2]);
    std::string lt(argv[3]);
    std::string st(argv[4]);
    std::string dt(argv[5]);
    std::cout << "thresholds: "<< ht << " " << lt << " " << st << " " << dt << std::endl;
    const char * tag = argv[6];
    auto high_threshold = read_affinity(ht);
    auto low_threshold = read_affinity(lt);
    auto size_threshold = std::stoi(st);
    auto dust_threshold = std::stoi(dt);
    param_file >> xdim >> ydim >> zdim;
    std::cout << xdim << " " << ydim << " " << zdim << std::endl;
    std::array<bool,6> flags({true,true,true,true,true,true});
    for (size_t i = 0; i != 6; i++) {
        param_file >> flag;
        flags[i] = (flag > 0);
        if (flags[i]) {
            std::cout << "real boundary: " << i << std::endl;
        }
    }
    param_file >> face_size >> counts >> dend_size >> remap_size >> ac_offset;

#ifdef USE_MIMALLOC
    size_t huge_pages = (face_size + dend_size + counts) * (8 + 8 + 8) * 4 / 1024 / 1024 / 1024 + 1;
    auto mi_ret = mi_reserve_huge_os_pages_interleave(huge_pages, 0, 0);
    if (mi_ret == ENOMEM) {
       std::cout << "failed to reserve 1GB huge pages" << std::endl;
    }
#endif

    if (face_size == 0) {
        std::cout << "Nothing to merge, exit!" << std::endl;
        SlicedOutput<std::pair<seg_t, seg_t>, seg_t> remap_output(str(boost::format("done_pre_%1%.data") % tag));
        SlicedOutput<std::pair<seg_t, seg_t>, seg_t> remap2_output(str(boost::format("done_post_%1%.data") % tag));
        remap_output.flushIndex();
        remap2_output.flushIndex();
        return 0;
    }

    std::cout << "supervoxel id offset:" << face_size << " " << counts << " " << dend_size << std::endl;
    clock_t begin = clock();
    auto sizes = consume<std::pair<seg_t, size_t>>("counts.data", counts);
    clock_t end = clock();
    double elapsed_secs = double(end - begin) / CLOCKS_PER_SEC;
    std::cout << "load size in " << elapsed_secs << " seconds" << std::endl;
    begin = clock();
    mark_border_supervoxels(sizes, flags, std::array<size_t, 6>({ydim*zdim, xdim*zdim, xdim*ydim, ydim*zdim, xdim*zdim, xdim*ydim}), tag);
    end = clock();
    elapsed_secs = double(end - begin) / CLOCKS_PER_SEC;
    std::cout << "mark boundary supervoxels in " << elapsed_secs << " seconds" << std::endl;

    std::vector<std::pair<seg_t, seg_t> > remaps;
    size_t c = 0;
    size_t d = 0;

    std::tie(remaps, c, d) = process_chunk_borders<seg_t, aff_t>(face_size, sizes, dend_size, high_threshold, low_threshold, size_threshold, dust_threshold, tag, remap_size, ac_offset);
    update_border_supervoxels(remaps, flags, std::array<size_t, 6>({ydim*zdim, xdim*zdim, xdim*ydim, ydim*zdim, xdim*zdim, xdim*ydim}), tag);
    std::vector<size_t> meta({xdim,ydim,zdim,c,d,0});
    write_vector(str(boost::format("meta_%1%.data") % tag), meta);
    std::cout << "num of sv:" << c << std::endl;
    std::cout << "size of rg:" << d << std::endl;
}
