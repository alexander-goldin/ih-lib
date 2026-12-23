#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include "../include/rule_finder.hpp"
#include "../include/alphabet_finder.hpp"
#include "../include/entropy_core.hpp"
#include <vector>
#include <string>
#include <cstring>

namespace py = pybind11;

// ==================== CALCULATE ENTROPY ====================
double calculate_entropy_py(py::array_t<int> data, py::array_t<int> mask) {
    if (data.ndim() != 2) throw std::invalid_argument("Data must be 2D");
    if (mask.ndim() != 1) throw std::invalid_argument("Mask must be 1D");
    
    auto data_buf = data.request();
    auto mask_buf = mask.request();
    
    size_t n_rows = data_buf.shape[0];
    size_t n_cols = data_buf.shape[1];
    size_t mask_size = mask_buf.shape[0];
    
    if (n_cols != mask_size) {
        throw std::invalid_argument("Number of columns doesn't match mask size");
    }
    
    int* data_ptr = static_cast<int*>(data_buf.ptr);
    int* mask_ptr = static_cast<int*>(mask_buf.ptr);
    
    return calculate_entropy(data_ptr, n_rows, n_cols, mask_ptr, mask_size);
}

// ==================== НОВАЯ ФУНКЦИЯ FIND_BEST_RULES (новая сигнатура) ====================
py::list find_best_rules_py(
    py::array_t<int> prepared_data,
    std::vector<int> feature_mask,
    int y_index,
    std::vector<std::string> feature_names) {
    
    auto buf = prepared_data.request();
    if (buf.ndim != 2) throw std::invalid_argument("prepared_data must be 2D");
    
    size_t rows = buf.shape[0];
    size_t cols = buf.shape[1];
    int* ptr = static_cast<int*>(buf.ptr);
    
    // Конвертируем numpy array в vector<vector<int>>
    std::vector<std::vector<int>> data_vec(rows, std::vector<int>(cols));
    for (size_t i = 0; i < rows; i++) {
        for (size_t j = 0; j < cols; j++) {
            data_vec[i][j] = ptr[i * cols + j];
        }
    }
    
    // Вызываем C++ функцию с новой сигнатурой
    auto results = find_best_rules(data_vec, feature_mask, y_index, feature_names);
    
    // Конвертируем результаты в Python list of dicts
    py::list py_results;
    for (const auto& res : results) {
        py::dict d;
        d["Rxy"] = res.Rxy;
        d["L"] = res.L;
        d["R"] = res.R;
        d["inverted"] = res.inverted;
        d["Hx"] = res.Hx;
        d["Hy"] = res.Hy;
        d["Ixy"] = res.Ixy;
        d["class0"] = res.class0_count;
        d["class1"] = res.class1_count;
        d["interval_start"] = res.interval_start;
        d["interval_end"] = res.interval_end;
        d["feature_name"] = res.feature_name;
        d["rule_text"] = res.rule_text;
        d["category_mask"] = res.category_mask;  // для категориальных
        py_results.append(d);
    }
    
    return py_results;
}

// ==================== FIND_BEST_ALPHABETS ====================
py::object alphabet_result_to_py(const AlphabetResult& r) {
    if (!r.valid) return py::none();
    py::dict d;
    d["alphabet"] = r.alphabet;
    d["Hx"] = r.Hx;
    d["Hy"] = r.Hy;
    d["Hxy"] = r.Hxy;
    d["Ixy"] = r.Ixy;
    d["R_y_given_x"] = r.R_y_given_x;
    d["R_x_given_y"] = r.R_x_given_y;
    py::list areas;
    for (const auto& a : r.areas) {
        py::dict area;
        area["area_id"] = a.area_id;
        area["source_codes"] = a.source_codes;
        area["intervals"] = a.intervals;
        area["n0"] = a.n0;
        area["n1"] = a.n1;
        area["n"] = a.n0 + a.n1;
        area["mu_plus"] = a.mu_plus;
        area["mu_minus"] = a.mu_minus;
        areas.append(area);
    }
    d["areas"] = areas;
    return d;
}

py::list find_best_alphabets_py(
    py::array prepared_data,
    const std::vector<int>& feature_mask,
    int y_index,
    const std::vector<std::string>& feature_names,
    int max_groups,
    std::uint64_t max_candidates,
    const py::object& source_alphabets) {

    // Unlike the legacy wrappers, explicitly verify the integer dtype and
    // safely copy strided arrays. No implicit conversion of raw floats.
    if (prepared_data.ndim() != 2)
        throw std::invalid_argument("prepared_data must be 2D");
    if (!prepared_data.dtype().is(py::dtype::of<std::int32_t>()))
        throw std::invalid_argument("prepared_data must have native int32 dtype (from ih-prep)");
    static_assert(sizeof(int) == sizeof(std::int32_t), "IH requires 32-bit int");
    auto contiguous = py::array_t<int, py::array::c_style | py::array::forcecast>::ensure(prepared_data);
    if (!contiguous) throw std::invalid_argument("Cannot read prepared_data");
    auto buf = contiguous.request();
    size_t rows = static_cast<size_t>(buf.shape[0]);
    size_t cols = static_cast<size_t>(buf.shape[1]);
    if (rows == 0 || cols == 0)
        throw std::invalid_argument("prepared_data must be nonempty");
    // Byte copy also supports an int32 array whose buffer is not aligned.
    const auto* ptr = static_cast<const unsigned char*>(buf.ptr);
    std::vector<std::vector<int>> data_vec(rows, std::vector<int>(cols));
    const size_t row_bytes = cols * sizeof(int);
    for (size_t i = 0; i < rows; ++i)
        std::memcpy(data_vec[i].data(), ptr+i*row_bytes, row_bytes);
    std::vector<std::vector<int>> declared;
    if (!source_alphabets.is_none())
        declared = source_alphabets.cast<std::vector<std::vector<int>>>();

    std::vector<FeatureAlphabetResult> results;
    {
        py::gil_scoped_release release;
        results = find_best_alphabets(data_vec, feature_mask, y_index, feature_names,
                                      max_groups, max_candidates, declared);
    }

    py::list output;
    for (const auto& f : results) {
        py::dict d;
        d["feature_index"] = f.feature_index;
        d["feature_name"] = f.feature_name;
        d["feature_type"] = f.feature_type;
        d["source_codes"] = f.source_codes;
        d["unobserved_codes"] = f.unobserved_codes;
        d["n_observed_codes"] = f.n_observed_codes;
        d["n0"] = f.n0;
        d["n1"] = f.n1;
        d["Hy"] = f.Hy;
        d["status"] = f.status;
        d["best_k_by_y"] = f.best_k_by_y ? py::object(py::int_(f.best_k_by_y)) : py::none();
        d["best_k_by_x"] = f.best_k_by_x ? py::object(py::int_(f.best_k_by_x)) : py::none();
        py::list profile;
        for (const auto& p : f.profile) {
            py::dict entry;
            entry["k"] = p.k;
            entry["generated"] = p.generated;
            entry["accepted"] = p.accepted;
            entry["best_by_y"] = alphabet_result_to_py(p.best_by_y);
            entry["best_by_x"] = alphabet_result_to_py(p.best_by_x);
            profile.append(entry);
        }
        d["profile"] = profile;
        output.append(d);
    }
    return output;
}

// ==================== МОДУЛЬ ====================
PYBIND11_MODULE(_core, m) {
    m.doc() = "C++ core for IH library";
    
    m.def("calculate_entropy", &calculate_entropy_py,
          py::arg("data"), py::arg("mask"),
          "Calculate entropy for selected features");
    
    m.def("find_best_rules", &find_best_rules_py,
          py::arg("prepared_data"), py::arg("feature_mask"), 
          py::arg("y_index"), py::arg("feature_names"),
          "Find optimal binary rules for classification (prepared_data must be int32 from ih-prep)");
    m.def("find_best_alphabets", &find_best_alphabets_py,
          py::arg("prepared_data").noconvert(), py::arg("feature_mask"),
          py::arg("y_index"), py::arg("feature_names"),
          py::arg("max_groups") = 0, py::arg("max_candidates") = 5000000,
          py::arg("source_alphabets") = py::none(),
          "Find optimal prepared alphabets for every k by I/H(Y) and I/H(X).");
}
