#pragma once

#include <boost/multi_array.hpp>
#include <boost/multi_array/types.hpp>

#include <limits>
#include <string>
#include <type_traits>
#include <vector>
#include <tuple>
#include <iostream>

#include "../global_types.h"

template<typename T>
struct watershed_traits
{
    static constexpr T high_bit = T{1} << (std::numeric_limits<T>::digits - 1);
    static constexpr T mask = high_bit - 1;
    static constexpr size_t on_border = size_t{1} << (std::numeric_limits<size_t>::digits - 1);
};

template < typename T >
using id_pair = std::pair<T, T>;

template < typename T >
using volume = boost::multi_array<T,3>;

template < typename T >
using affinity_graph = boost::multi_array_ref<T,4>;

template< typename ID, typename F >
using region_graph = std::vector<std::tuple<F,ID,ID>>;

inline aff_t read_affinity(const std::string& s)
{
    if constexpr (std::is_same_v<aff_t, float>) return std::stof(s);
    else return std::stod(s);
}
