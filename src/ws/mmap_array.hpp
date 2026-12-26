#pragma once

#include <boost/iostreams/device/mapped_file.hpp>
#include <boost/multi_array.hpp>
#include <filesystem>
#include <stdexcept>

template<typename T, int N>
class MMArray
{
    boost::iostreams::mapped_file file;
    std::array<size_t, N> shape;

public:
    MMArray(const std::string& path, const std::array<size_t, N>& dims) : shape(dims)
    {
        size_t bytes = sizeof(T);
        for (size_t dim : shape)
            if (__builtin_mul_overflow(bytes, dim, &bytes))
                throw std::overflow_error("Array size overflow: " + path);
        if (std::filesystem::file_size(path) < bytes)
            throw std::runtime_error("Short array: " + path);
        file.open(path, boost::iostreams::mapped_file::mapmode::readwrite, bytes);
    }

    boost::multi_array_ref<T, N> data()
    {
        return boost::multi_array_ref<T, N>{reinterpret_cast<T*>(file.data()), shape, boost::fortran_storage_order()};
    }
};
