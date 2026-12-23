#ifndef ALPHABET_FINDER_HPP
#define ALPHABET_FINDER_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// The name of each element of a prepared alphabet is an integer code.
struct AlphabetArea {
    int area_id = 0;
    std::vector<int> source_codes;
    std::vector<std::vector<int>> intervals; // inclusive code bounds [L,R], quantitative only
    std::size_t n0 = 0;
    std::size_t n1 = 0;
    double mu_plus = 0;
    double mu_minus = 0;
};

struct AlphabetResult {
    bool valid = false;
    std::vector<int> alphabet; // aligned with FeatureAlphabetResult::source_codes
    double Hx = 0, Hy = 0, Hxy = 0, Ixy = 0;
    double R_y_given_x = 0; // I/H(Y)
    double R_x_given_y = 0; // I/H(X)
    std::vector<AlphabetArea> areas;
};

struct AlphabetAtK {
    int k = 0;
    std::uint64_t generated = 0;
    std::uint64_t accepted = 0;
    AlphabetResult best_by_y;
    AlphabetResult best_by_x;
};

struct FeatureAlphabetResult {
    int feature_index = 0;
    std::string feature_name;
    int feature_type = 0; // 1 quantitative, 2 categorical
    std::vector<int> source_codes;
    std::vector<int> unobserved_codes; // absent from the learning sample
    std::size_t n_observed_codes = 0;
    std::size_t n0 = 0, n1 = 0;
    double Hy = 0;
    std::string status;
    std::vector<AlphabetAtK> profile;
    // Zero means no valid result. Ties across k prefer the smaller k.
    int best_k_by_y = 0;
    int best_k_by_x = 0;
};

// Search on the prepared matrix (no discretization or selection of resolution).
// feature_mask: 0 excluded, 1 quantitative, 2 categorical. Y must be 0/1.
// max_groups=0: search every k >= 2. max_candidates: hard per-feature budget.
// source_alphabets: optional original code lists aligned with matrix columns.
// Quantitative lists must be contiguous 0..m-1; absent categorical codes
// are reported separately, never given a learned assignment without data.
std::vector<FeatureAlphabetResult> find_best_alphabets(
    const std::vector<std::vector<int>>& prepared_data,
    const std::vector<int>& feature_mask,
    int y_index,
    const std::vector<std::string>& feature_names,
    int max_groups = 0,
    std::uint64_t max_candidates = 5000000,
    const std::vector<std::vector<int>>& source_alphabets = {}
);

#endif
