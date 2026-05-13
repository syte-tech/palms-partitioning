/**
    bindings.cpp
    Purpose: Python bindings for PALMS (Image and Point Cloud solvers).
*/

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include "linewiseAffineMS.h"
#include "sparseSolverPositioned.h"

namespace py = pybind11;

// --- 1. Image Solver (Dense/Raster) ---
std::tuple<py::array_t<double>, py::array_t<double>, py::array_t<double>>
linewise_solver_py(
    py::array_t<double, py::array::f_style | py::array::forcecast> f_in,
    py::array_t<double, py::array::f_style | py::array::forcecast> a_data_in,
    py::array_t<double, py::array::f_style | py::array::forcecast> b_data_in,
    py::array_t<double, py::array::f_style | py::array::forcecast> dir_in,
    double gamma_s,
    double eta_s,
    py::array_t<double, py::array::f_style | py::array::forcecast> c_lin_in,
    py::array_t<double, py::array::f_style | py::array::forcecast> s_lin_in,
    py::array_t<double, py::array::f_style | py::array::forcecast> c_const_in,
    py::array_t<double, py::array::f_style | py::array::forcecast> s_const_in,
    int nr_threads
) {
    py::buffer_info f_buf = f_in.request();
    py::buffer_info dir_buf = dir_in.request();

    if (dir_buf.size != 2) {
        throw std::runtime_error("Direction vector must have length 2");
    }

    int m = f_buf.shape[0];
    int n = f_buf.shape[1];
    int nr_channels = (f_buf.ndim == 3) ? f_buf.shape[2] : 1;

    std::vector<ssize_t> shape;
    if (f_buf.ndim == 3) shape = {m, n, nr_channels};
    else shape = {m, n};

    auto u_out = py::array_t<double, py::array::f_style>(shape);
    auto a_out = py::array_t<double, py::array::f_style>(shape);
    auto b_out = py::array_t<double, py::array::f_style>(shape);

    ArmadilloConverter(
        static_cast<double*>(f_buf.ptr),
        static_cast<double*>(a_data_in.request().ptr),
        static_cast<double*>(b_data_in.request().ptr),
        static_cast<double*>(c_lin_in.request().ptr),
        static_cast<double*>(s_lin_in.request().ptr),
        static_cast<double*>(c_const_in.request().ptr),
        static_cast<double*>(s_const_in.request().ptr),
        static_cast<double*>(u_out.request().ptr),
        static_cast<double*>(a_out.request().ptr),
        static_cast<double*>(b_out.request().ptr),
        static_cast<double*>(dir_buf.ptr),
        gamma_s, eta_s,
        m, n, nr_channels, nr_threads
    );

    return std::make_tuple(u_out, a_out, b_out);
}

// --- 2. Point Cloud Solver (Sparse / Stripes / arbitrary positions) ---
//
// Each stripe is described by:
//   * (indices, data) for u_data, a_data, b_data — `data` has shape (1, n_stripe)
//     with row-major Fortran order (i.e. nr_channels=1 only)
//   * positions: 1D array of length n_stripe with the physical position of each
//     point along the stripe direction (units = same as input point coords)
//
// nr_channels MUST be 1; we throw otherwise. The previous Givens-precomputation
// arguments (c_lin, s_lin, c_const, s_const, dummy u/a/b inputs) are gone — the
// solver now uses direct normal-equations OLS with running sufficient stats.
std::tuple<py::array_t<double>, py::array_t<double>, py::array_t<double>>
sparse_solver_py(
    int num_points,
    int nr_channels,
    std::vector<std::pair<py::array_t<size_t>, py::array_t<double>>> stripes_u,
    std::vector<std::pair<py::array_t<size_t>, py::array_t<double>>> stripes_a,
    std::vector<std::pair<py::array_t<size_t>, py::array_t<double>>> stripes_b,
    std::vector<py::array_t<double>> stripe_positions,
    double gamma_s,
    double eta_s
) {
    if (nr_channels != 1) {
        throw std::runtime_error(
            "sparse_solver: nr_channels must be 1 (point-cloud path is single-channel only). "
            "Got nr_channels=" + std::to_string(nr_channels));
    }

    const std::size_t n_stripes = stripes_u.size();
    if (stripes_a.size() != n_stripes || stripes_b.size() != n_stripes ||
        stripe_positions.size() != n_stripes) {
        throw std::runtime_error(
            "sparse_solver: stripes_u, stripes_a, stripes_b, stripe_positions must all have the same length");
    }

    auto u_out = py::array_t<double, py::array::f_style>({num_points, 1, nr_channels});
    auto a_out = py::array_t<double, py::array::f_style>({num_points, 1, nr_channels});
    auto b_out = py::array_t<double, py::array::f_style>({num_points, 1, nr_channels});

    cube u_out_cube(static_cast<double*>(u_out.request().ptr), num_points, 1, nr_channels, false, true);
    cube a_out_cube(static_cast<double*>(a_out.request().ptr), num_points, 1, nr_channels, false, true);
    cube b_out_cube(static_cast<double*>(b_out.request().ptr), num_points, 1, nr_channels, false, true);

    auto convert_stripes = [&](const auto& py_stripes,
                               const std::vector<py::array_t<double>> *positions_list) {
        std::vector<Stripe> cpp_stripes;
        cpp_stripes.reserve(py_stripes.size());

        for (std::size_t k = 0; k < py_stripes.size(); ++k) {
            const auto &s = py_stripes[k];

            auto idx_buf = s.first.request();
            uvec indices(reinterpret_cast<uvec::elem_type*>(idx_buf.ptr), idx_buf.size, false, true);

            auto dat_buf = s.second.request();
            mat data(static_cast<double*>(dat_buf.ptr), nr_channels, idx_buf.size, false, true);

            if (positions_list != nullptr) {
                auto pos_buf = (*positions_list)[k].request();
                if (static_cast<std::size_t>(pos_buf.size) != idx_buf.size) {
                    throw std::runtime_error(
                        "sparse_solver: per-stripe positions length must match stripe indices length");
                }
                vec positions(static_cast<double*>(pos_buf.ptr), pos_buf.size, false, true);
                cpp_stripes.emplace_back(data, indices, positions);
            } else {
                cpp_stripes.emplace_back(data, indices);
            }
        }
        return cpp_stripes;
    };

    std::vector<Stripe> L_udata = convert_stripes(stripes_u, &stripe_positions);
    std::vector<Stripe> L_adata = convert_stripes(stripes_a, nullptr);
    std::vector<Stripe> L_bdata = convert_stripes(stripes_b, nullptr);

    RunSparseSolverPositioned(u_out_cube, a_out_cube, b_out_cube,
                              L_udata, L_adata, L_bdata,
                              gamma_s, eta_s);

    return std::make_tuple(u_out, a_out, b_out);
}

PYBIND11_MODULE(palms_cpp, m) {
    m.doc() = "Python bindings for PALMS";

    m.def("linewise_solver", &linewise_solver_py, "Dense Image Solver",
          py::arg("f"), py::arg("a_data"), py::arg("b_data"),
          py::arg("dir"), py::arg("gamma"), py::arg("eta"),
          py::arg("c_lin"), py::arg("s_lin"), py::arg("c_const"), py::arg("s_const"),
          py::arg("nr_threads") = 1);

    m.def("sparse_solver", &sparse_solver_py,
          "Sparse Point Cloud Solver (position-aware, single-channel)",
          py::arg("num_points"), py::arg("nr_channels"),
          py::arg("stripes_u"), py::arg("stripes_a"), py::arg("stripes_b"),
          py::arg("stripe_positions"),
          py::arg("gamma_s"), py::arg("eta_s"));
}
