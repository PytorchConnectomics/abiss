#pragma once

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>
#include <vector>

enum class EdgeScoreMode {
    MAX,
    MEAN,
    PERCENTILE,
};

struct EdgeScoreConfig {
    EdgeScoreMode mode = EdgeScoreMode::MAX;
    float percentile = 0.0f;  // [0,100], only used when mode == PERCENTILE
};

inline EdgeScoreConfig parse_edge_score_config(const std::string& s) {
    EdgeScoreConfig cfg;
    if (s == "max") {
        cfg.mode = EdgeScoreMode::MAX;
    } else if (s == "mean") {
        cfg.mode = EdgeScoreMode::MEAN;
    } else if (s.size() >= 2 && s[0] == 'p' && (std::isdigit(s[1]) || s[1] == '.')) {
        cfg.mode = EdgeScoreMode::PERCENTILE;
        cfg.percentile = std::stof(s.substr(1));
        if (cfg.percentile < 0.0f || cfg.percentile > 100.0f) {
            throw std::invalid_argument(
                "Percentile must be in [0, 100], got " + std::to_string(cfg.percentile));
        }
    } else {
        throw std::invalid_argument(
            "Unknown merge function: '" + s + "'. Use 'max', 'mean', or 'pNN' (e.g. 'p75').");
    }
    return cfg;
}

template<typename F>
F percentile_score(std::vector<F>& values, float percentile)
{
    const size_t last = values.size() - 1;
    const size_t k = static_cast<size_t>(percentile / 100.0f * static_cast<float>(last) + 0.5f);
    auto nth = values.begin() + std::min(k, last);
    std::nth_element(values.begin(), nth, values.end());
    return *nth;
}
