#include "alphabet_finder.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <utility>

namespace {

constexpr double EPS = 1e-12;

struct Counts {
    std::size_t n0 = 0, n1 = 0;
    std::size_t total() const { return n0 + n1; }
};

double entropy_term(std::size_t count, std::size_t total) {
    if (!count) return 0.0;
    const double p = static_cast<double>(count) / static_cast<double>(total);
    return -p * std::log2(p);
}

using U64 = std::uint64_t;
// Saturate at cap+1, so a prohibitively large search is detected before running.
U64 bounded_add(U64 a, U64 b, U64 cap) {
    if (a > cap || b > cap || a > cap - b) return cap + 1;
    return a + b;
}
U64 bounded_mul(U64 a, U64 b, U64 cap) {
    if (!a || !b) return 0;
    if (a > cap || b > cap || a > cap / b) return cap + 1;
    return a * b;
}
void over_budget(const std::string& feature, U64 limit) {
    throw std::invalid_argument(feature +
        ": exhaustive search exceeds max_candidates=" + std::to_string(limit) +
        ". Reduce max_groups or initial alphabet size, or explicitly increase the budget.");
}
std::vector<U64> candidate_counts(std::size_t m, int kmax, bool quantitative,
                                  U64 cap, const std::string& name) {
    if (kmax < 2) return {};
    U64 binary = 0;
    if (quantitative) {
        U64 a = static_cast<U64>(m), b = a - 1;
        if (a % 2 == 0) a /= 2; else b /= 2;
        binary = bounded_mul(a, b, cap);
    } else {
        // S(m,2) = 2^(m-1)-1, computed without overflowing a shift.
        for (std::size_t n = 2; n <= m; ++n) {
            binary = bounded_add(bounded_mul(binary, 2, cap), 1, cap);
            if (binary > cap) break;
        }
    }
    if (binary > cap) over_budget(name, cap);
    std::vector<U64> out(static_cast<std::size_t>(kmax) + 1, 0);
    out[2] = binary;
    if (kmax == 2) return out;
    if (quantitative) {
        // C(m-1,k-1), for k>=3.
        std::vector<U64> row(static_cast<std::size_t>(kmax), 0);
        row[0] = 1;
        for (std::size_t n = 1; n < m; ++n) {
            int end = static_cast<int>(std::min(n, static_cast<std::size_t>(kmax-1)));
            for (int j = end; j >= 1; --j)
                row[j] = bounded_add(row[j], row[j-1], cap);
        }
        for (int k = 3; k <= kmax; ++k) out[k] = row[k-1];
    } else {
        // Stirling numbers of the second kind: S(n,k).
        std::vector<U64> row(static_cast<std::size_t>(kmax) + 1, 0);
        row[0] = 1;
        for (std::size_t n = 1; n <= m; ++n) {
            int end = static_cast<int>(std::min(n, static_cast<std::size_t>(kmax)));
            for (int k = end; k >= 1; --k)
                row[k] = bounded_add(bounded_mul(k, row[k], cap), row[k-1], cap);
            row[0] = 0;
        }
        for (int k = 3; k <= kmax; ++k) out[k] = row[k];
    }
    U64 total = 0;
    for (int k = 2; k <= kmax; ++k) {
        total = bounded_add(total, out[k], cap);
        if (total > cap) over_budget(name, cap);
    }
    return out;
}

// Score by aggregating the original joint counts; allocate a full result
// only when a new maximum is found. Hy is fixed over the entire search.
void consider(const FeatureAlphabetResult& f, const std::vector<Counts>& initial,
              const std::vector<int>& alphabet, AlphabetAtK& entry) {
    ++entry.generated;
    std::vector<Counts> groups(static_cast<std::size_t>(entry.k));
    for (std::size_t i = 0; i < alphabet.size(); ++i) {
        auto& g = groups[alphabet[i]];
        g.n0 += initial[i].n0;
        g.n1 += initial[i].n1;
    }
    double Hx = 0, Hxy = 0;
    const std::size_t N = f.n0 + f.n1;
    for (const auto& g : groups) {
        if (!g.total()) return;
        Hx += entropy_term(g.total(), N);
        Hxy += entropy_term(g.n0, N) + entropy_term(g.n1, N);
    }
    if (Hx <= 0.0 || f.Hy <= 0.0) return;
    ++entry.accepted;
    const double Ixy = std::max(0.0, std::min(std::min(Hx, f.Hy), Hx + f.Hy - Hxy));
    const double ry = Ixy / f.Hy, rx = Ixy / Hx;
    const bool improve_y = !entry.best_by_y.valid ||
                           ry > entry.best_by_y.R_y_given_x + EPS;
    const bool improve_x = !entry.best_by_x.valid ||
                           rx > entry.best_by_x.R_x_given_y + EPS;
    if (!improve_y && !improve_x) return;

    AlphabetResult r;
    r.valid = true; r.alphabet = alphabet;
    r.Hx = Hx; r.Hy = f.Hy; r.Hxy = Hxy; r.Ixy = Ixy;
    r.R_y_given_x = ry; r.R_x_given_y = rx;
    r.areas.resize(static_cast<std::size_t>(entry.k));
    for (int g = 0; g < entry.k; ++g) {
        auto& a = r.areas[g];
        a.area_id = g; a.n0 = groups[g].n0; a.n1 = groups[g].n1;
        a.mu_plus = static_cast<double>(a.n1) / groups[g].total();
        a.mu_minus = static_cast<double>(a.n0) / groups[g].total();
    }
    for (std::size_t i = 0; i < alphabet.size(); ++i) {
        auto& a = r.areas[alphabet[i]];
        int code = f.source_codes[i];
        a.source_codes.push_back(code);
        if (f.feature_type == 1) {
            if (a.intervals.empty() || a.intervals.back()[1] != code - 1)
                a.intervals.push_back({code, code});
            else
                a.intervals.back()[1] = code;
        }
    }
    if (improve_y) entry.best_by_y = r;
    if (improve_x) entry.best_by_x = std::move(r);
}

void search(FeatureAlphabetResult& f, const std::vector<Counts>& counts,
            int kmax, const std::vector<U64>& expected) {
    int m = static_cast<int>(f.source_codes.size());
    f.profile.resize(static_cast<std::size_t>(kmax - 1));
    for (int k = 2; k <= kmax; ++k) f.profile[k-2].k = k;
    std::vector<int> a(m, 0);
    auto evaluate = [&](int k) { consider(f, counts, a, f.profile[k-2]); };
    if (f.feature_type == 1) {
        // Binary: A and not A. Suffixes are complements of prefixes,
        // so only intervals ending before the final source bin are needed.
        for (int L = 0; L < m-1; ++L)
            for (int R = L; R < m-1; ++R) {
                for (int i = 0; i < m; ++i) a[i] = (L <= i && i <= R) ? 1 : 0;
                evaluate(2);
            }
        // Three or more regions: preserve k-1 of the m-1 boundaries.
        for (int k = 3; k <= kmax; ++k) {
            std::vector<int> cuts(static_cast<std::size_t>(m - 1), 0);
            std::fill(cuts.begin(), cuts.begin() + (k - 1), 1);
            do {
                a[0] = 0;
                for (int i = 1; i < m; ++i) a[i] = a[i-1] + cuts[i-1];
                evaluate(k);
            } while (std::prev_permutation(cuts.begin(), cuts.end()));
        }
    } else {
        // Restricted growth strings: unique partitions, no permutations of names.
        a[0] = 0;
        std::function<void(int,int)> visit = [&](int pos, int used) {
            if (pos == m) {
                if (used >= 2) evaluate(used);
                return;
            }
            for (int g = 0; g < used; ++g) {
                a[pos] = g;
                visit(pos+1, used);
            }
            if (used < kmax) {
                a[pos] = used;
                visit(pos+1, used+1);
            }
        };
        visit(1,1);
    }
    double best_y = -1.0, best_x = -1.0;
    for (const auto& p : f.profile) {
        if (p.generated != expected[p.k])
            throw std::logic_error("Internal error: unexpected partition count");
        if (!p.accepted) continue;
        if (p.best_by_y.R_y_given_x > best_y + EPS) {
            f.best_k_by_y = p.k;
            best_y = p.best_by_y.R_y_given_x;
        }
        if (p.best_by_x.R_x_given_y > best_x + EPS) {
            f.best_k_by_x = p.k;
            best_x = p.best_by_x.R_x_given_y;
        }
    }
    f.status = f.best_k_by_y ? "ok" : "no_valid_partition";
}

} // namespace

std::vector<FeatureAlphabetResult> find_best_alphabets(
    const std::vector<std::vector<int>>& data,
    const std::vector<int>& feature_mask,
    int y_index,
    const std::vector<std::string>& feature_names,
    int max_groups,
    U64 max_candidates,
    const std::vector<std::vector<int>>& declared) {

    if (data.empty() || data.front().empty())
        throw std::invalid_argument("prepared_data must be nonempty");
    const std::size_t cols = data.front().size();
    if (cols > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        feature_names.size() != cols || feature_mask.size() != cols)
        throw std::invalid_argument("feature_mask and feature_names must match columns");
    if (y_index < 0 || static_cast<std::size_t>(y_index) >= cols)
        throw std::invalid_argument("y_index out of range");
    if (max_groups < 0 || max_groups == 1)
        throw std::invalid_argument("max_groups must be 0 (all) or >=2");
    if (!max_candidates || max_candidates == std::numeric_limits<U64>::max())
        throw std::invalid_argument("max_candidates must be positive and below uint64 max");
    if (!declared.empty() && declared.size() != cols)
        throw std::invalid_argument("source_alphabets must match columns");
    for (int t : feature_mask) if (t < 0 || t > 2)
        throw std::invalid_argument("feature_mask values must be 0,1,2");
    if (feature_mask[y_index] != 0)
        throw std::invalid_argument("The target feature_mask entry must be 0");

    std::size_t n0 = 0, n1 = 0;
    for (const auto& row : data) {
        if (row.size() != cols) throw std::invalid_argument("Ragged prepared_data");
        if (row[y_index] == 0) ++n0;
        else if (row[y_index] == 1) ++n1;
        else throw std::invalid_argument("Y must contain binary 0/1 codes");
    }
    if (!n0 || !n1) throw std::invalid_argument("Both target classes must be present");
    const double Hy = entropy_term(n0, data.size()) + entropy_term(n1, data.size());

    std::vector<FeatureAlphabetResult> results;
    for (std::size_t col = 0; col < cols; ++col) {
        if (!feature_mask[col]) continue;
        FeatureAlphabetResult f;
        f.feature_index = static_cast<int>(col);
        f.feature_name = feature_names[col]; f.feature_type = feature_mask[col];
        f.n0 = n0; f.n1 = n1; f.Hy = Hy;
        std::set<int> observed;
        for (const auto& r : data) observed.insert(r[col]);
        f.n_observed_codes = observed.size();

        const std::vector<int> empty;
        const auto& original = declared.empty() ? empty : declared[col];
        std::size_t m = 0;
        if (f.feature_type == 1) {
            if (*observed.begin() < 0)
                throw std::invalid_argument(f.feature_name + ": quantitative codes must be nonnegative");
            m = static_cast<std::size_t>(*observed.rbegin()) + 1;
            if (!original.empty()) {
                for (std::size_t i = 0; i < original.size(); ++i)
                    if (original[i] < 0 || static_cast<std::size_t>(original[i]) != i)
                        throw std::invalid_argument(f.feature_name + ": quantitative source_alphabets must be 0..m-1");
                if (original.size() < m)
                    throw std::invalid_argument(f.feature_name + ": observed code not in source_alphabets");
                m = original.size();
            }
        } else {
            if (!original.empty()) {
                std::set<int> known(original.begin(), original.end());
                if (known.size() != original.size())
                    throw std::invalid_argument(f.feature_name + ": duplicate category code");
                for (int c : observed) if (!known.count(c))
                    throw std::invalid_argument(f.feature_name + ": observed category not in source_alphabets");
                for (int c : known) if (!observed.count(c)) f.unobserved_codes.push_back(c);
            }
            m = observed.size();
        }
        if (m > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument(f.feature_name + ": source alphabet too large");
        int kmax = max_groups ? std::min(max_groups, static_cast<int>(m)) : static_cast<int>(m);
        // Preflight before materializing an inferred potentially enormous code range.
        auto expected = candidate_counts(m, kmax, f.feature_type == 1, max_candidates, f.feature_name);

        if (f.feature_type == 1) {
            f.source_codes.resize(m);
            std::iota(f.source_codes.begin(), f.source_codes.end(), 0);
            for (int c : f.source_codes) if (!observed.count(c)) f.unobserved_codes.push_back(c);
        } else f.source_codes.assign(observed.begin(), observed.end());

        // Exactly one initial count table per feature.
        std::vector<Counts> counts(m);
        for (const auto& r : data) {
            std::size_t b = f.feature_type == 1 ? static_cast<std::size_t>(r[col]) :
                static_cast<std::size_t>(std::lower_bound(f.source_codes.begin(),
                    f.source_codes.end(), r[col]) - f.source_codes.begin());
            if (r[y_index] == 0) ++counts[b].n0;
            else ++counts[b].n1;
        }
        if (f.n_observed_codes < 2 || kmax < 2) {
            f.status = "constant";
        } else {
            search(f, counts, kmax, expected);
        }
        results.push_back(std::move(f));
    }
    return results;
}
