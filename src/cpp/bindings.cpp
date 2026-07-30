/**
    bindings.cpp
    Purpose: Python bindings for PALMS (Image and Point Cloud solvers).
*/

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <utility>
#include "linewiseAffineMS.h"
#include <chrono>
#include <cstdio>
#include <stdexcept>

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

    // FIX: Use std::make_tuple (C++ syntax), not std.make_tuple (Python syntax)
    return std::make_tuple(u_out, a_out, b_out);
}

// --- 2. Point Cloud Solver (Sparse/Stripes) ---
std::tuple<py::array_t<double>, py::array_t<double>, py::array_t<double>> 
sparse_solver_py(
    int num_points, 
    int nr_channels,
    // Dummy inputs for shape/compatibility (content ignored if stripes provided)
    py::array_t<double, py::array::f_style> u_in,
    py::array_t<double, py::array::f_style> a_in,
    py::array_t<double, py::array::f_style> b_in,
    // Stripes: List of (indices, data) tuples
    std::vector<std::pair<py::array_t<size_t>, py::array_t<double>>> stripes_u,
    std::vector<std::pair<py::array_t<size_t>, py::array_t<double>>> stripes_a,
    std::vector<std::pair<py::array_t<size_t>, py::array_t<double>>> stripes_b,
    double gamma_s,
    double eta_s,
    py::array_t<double> c_lin,
    py::array_t<double> s_lin,
    py::array_t<double> c_const,
    py::array_t<double> s_const
) {
    using Clock = std::chrono::steady_clock;
    const auto t_total_start = Clock::now();

    // Outputs (N x 1 x C)
    auto u_out = py::array_t<double, py::array::f_style>({num_points, 1, nr_channels});
    auto a_out = py::array_t<double, py::array::f_style>({num_points, 1, nr_channels});
    auto b_out = py::array_t<double, py::array::f_style>({num_points, 1, nr_channels});

    // Wrap in Armadillo Cubes
    cube u_out_cube(static_cast<double*>(u_out.request().ptr), num_points, 1, nr_channels, false, true);
    cube a_out_cube(static_cast<double*>(a_out.request().ptr), num_points, 1, nr_channels, false, true);
    cube b_out_cube(static_cast<double*>(b_out.request().ptr), num_points, 1, nr_channels, false, true);

    // Helper to convert Python stripes to C++ Stripe objects
    auto convert_stripes = [&](const auto& py_stripes) {
        std::vector<Stripe> cpp_stripes;
        cpp_stripes.reserve(py_stripes.size());
        
        for (const auto& s : py_stripes) {
            // Indices
            auto idx_buf = s.first.request();
            
            // Cast to uvec::elem_type* to satisfy Armadillo on ARM64 macOS
            uvec indices(reinterpret_cast<uvec::elem_type*>(idx_buf.ptr), idx_buf.size, false, true);
            
            // Data (Must be transposed on Python side to be Channels x N_stripe here)
            auto dat_buf = s.second.request();
            mat data(static_cast<double*>(dat_buf.ptr), nr_channels, idx_buf.size, false, true);
            
            cpp_stripes.emplace_back(std::move(data), std::move(indices));
        }
        return cpp_stripes;
    };

    const auto t_conversion_start = Clock::now();

    std::vector<Stripe> L_udata = convert_stripes(stripes_u);
    std::vector<Stripe> L_adata = convert_stripes(stripes_a);
    std::vector<Stripe> L_bdata = convert_stripes(stripes_b);

    const auto t_conversion_end = Clock::now();
    const auto t_solver_start = Clock::now();

    // Rotation Matrices
    mat C_linear(static_cast<double*>(c_lin.request().ptr), c_lin.shape(0), c_lin.shape(1), false, true);
    mat S_linear(static_cast<double*>(s_lin.request().ptr), s_lin.shape(0), s_lin.shape(1), false, true);
    mat C_const(static_cast<double*>(c_const.request().ptr), c_const.shape(0), c_const.shape(1), false, true);
    mat S_const(static_cast<double*>(s_const.request().ptr), s_const.shape(0), s_const.shape(1), false, true);

    // Run Solver
    {
        py::gil_scoped_release release;
        RunSolverOnStripes(u_out_cube, a_out_cube, b_out_cube, nr_channels, 
                           L_udata, L_adata, L_bdata, gamma_s, eta_s, 
                           C_linear, S_linear, C_const, S_const);
    }

    const auto t_solver_end = Clock::now();
    const auto t_total_end = Clock::now();

    const double conversion_ms =
        std::chrono::duration<double, std::milli>(
            t_conversion_end - t_conversion_start
        ).count();

    const double solver_ms =
        std::chrono::duration<double, std::milli>(
            t_solver_end - t_solver_start
        ).count();

    const double total_ms =
        std::chrono::duration<double, std::milli>(
            t_total_end - t_total_start
        ).count();

    std::fprintf(
        stderr,
        "PALMS total %.3f ms | conversion %.3f ms | solver %.3f ms\n",
        total_ms,
        conversion_ms,
        solver_ms
    );

    // FIX: Use std::make_tuple
    return std::make_tuple(u_out, a_out, b_out);
}

std::tuple<py::array_t<double>, py::array_t<double>, py::array_t<double>>
sparse_solver_indexed_py(
    int num_points,
    int nr_channels,
    py::array_t<double, py::array::c_style | py::array::forcecast> u_in,
    py::array_t<double, py::array::c_style | py::array::forcecast> a_in,
    py::array_t<double, py::array::c_style | py::array::forcecast> b_in,
    const std::vector<py::array_t<size_t, py::array::c_style | py::array::forcecast>> &stripe_indices,
    double gamma_s,
    double eta_s,
    py::array_t<double> c_lin,
    py::array_t<double> s_lin,
    py::array_t<double> c_const,
    py::array_t<double> s_const
) {
    using Clock = std::chrono::steady_clock;
    const auto t_total_start = Clock::now();

    auto u_buf = u_in.request();
    auto a_buf = a_in.request();
    auto b_buf = b_in.request();

    if (u_buf.ndim != 2 || a_buf.ndim != 2 || b_buf.ndim != 2 ||
        u_buf.shape[0] != num_points || a_buf.shape[0] != num_points || b_buf.shape[0] != num_points ||
        u_buf.shape[1] != nr_channels || a_buf.shape[1] != nr_channels || b_buf.shape[1] != nr_channels) {
        throw std::runtime_error("Input arrays must have shape (num_points, nr_channels)");
    }

    auto u_out = py::array_t<double, py::array::f_style>({num_points, 1, nr_channels});
    auto a_out = py::array_t<double, py::array::f_style>({num_points, 1, nr_channels});
    auto b_out = py::array_t<double, py::array::f_style>({num_points, 1, nr_channels});

    cube u_out_cube(
        static_cast<double*>(u_out.request().ptr),
        num_points,
        1,
        nr_channels,
        false,
        true
    );
    cube a_out_cube(
        static_cast<double*>(a_out.request().ptr),
        num_points,
        1,
        nr_channels,
        false,
        true
    );
    cube b_out_cube(
        static_cast<double*>(b_out.request().ptr),
        num_points,
        1,
        nr_channels,
        false,
        true
    );

    const double *u_ptr = static_cast<const double*>(u_buf.ptr);
    const double *a_ptr = static_cast<const double*>(a_buf.ptr);
    const double *b_ptr = static_cast<const double*>(b_buf.ptr);

    const auto t_gather_start = Clock::now();

    std::vector<Stripe> L_udata;
    std::vector<Stripe> L_adata;
    std::vector<Stripe> L_bdata;

    L_udata.reserve(stripe_indices.size());
    L_adata.reserve(stripe_indices.size());
    L_bdata.reserve(stripe_indices.size());

    for (const auto &py_indices : stripe_indices) {
        auto idx_buf = py_indices.request();

        if (idx_buf.ndim != 1) {
            throw std::runtime_error("Each stripe index array must be one-dimensional");
        }

        const auto *idx_ptr = static_cast<const size_t*>(idx_buf.ptr);
        const size_t stripe_length = static_cast<size_t>(idx_buf.size);

        uvec indices(stripe_length);
        mat u_data(nr_channels, stripe_length, fill::none);
        mat a_data(nr_channels, stripe_length, fill::none);
        mat b_data(nr_channels, stripe_length, fill::none);

        for (size_t j = 0; j < stripe_length; ++j) {
            const size_t point_index = idx_ptr[j];

            if (point_index >= static_cast<size_t>(num_points)) {
                throw std::runtime_error("Stripe index out of range");
            }

            indices(j) = static_cast<uvec::elem_type>(point_index);

            const size_t row_offset =
                point_index * static_cast<size_t>(nr_channels);

            for (int ch = 0; ch < nr_channels; ++ch) {
                const size_t input_offset =
                    row_offset + static_cast<size_t>(ch);

                u_data(ch, j) = u_ptr[input_offset];
                a_data(ch, j) = a_ptr[input_offset];
                b_data(ch, j) = b_ptr[input_offset];
            }
        }

        L_udata.emplace_back(u_data, indices);
        L_adata.emplace_back(a_data, indices);
        L_bdata.emplace_back(std::move(b_data), std::move(indices));
    }

    const auto t_gather_end = Clock::now();

    auto c_lin_buf = c_lin.request();
    auto s_lin_buf = s_lin.request();
    auto c_const_buf = c_const.request();
    auto s_const_buf = s_const.request();

    mat C_linear(
        static_cast<double*>(c_lin_buf.ptr),
        c_lin_buf.shape[0],
        c_lin_buf.shape[1],
        false,
        true
    );
    mat S_linear(
        static_cast<double*>(s_lin_buf.ptr),
        s_lin_buf.shape[0],
        s_lin_buf.shape[1],
        false,
        true
    );
    mat C_const(
        static_cast<double*>(c_const_buf.ptr),
        c_const_buf.shape[0],
        c_const_buf.shape[1],
        false,
        true
    );
    mat S_const(
        static_cast<double*>(s_const_buf.ptr),
        s_const_buf.shape[0],
        s_const_buf.shape[1],
        false,
        true
    );

    const auto t_solver_start = Clock::now();

    {
        py::gil_scoped_release release;

        RunSolverOnStripes(
            u_out_cube,
            a_out_cube,
            b_out_cube,
            nr_channels,
            L_udata,
            L_adata,
            L_bdata,
            gamma_s,
            eta_s,
            C_linear,
            S_linear,
            C_const,
            S_const
        );
    }

    const auto t_solver_end = Clock::now();
    const auto t_total_end = Clock::now();

    const double gather_ms =
        std::chrono::duration<double, std::milli>(
            t_gather_end - t_gather_start
        ).count();

    const double solver_ms =
        std::chrono::duration<double, std::milli>(
            t_solver_end - t_solver_start
        ).count();

    const double total_ms =
        std::chrono::duration<double, std::milli>(
            t_total_end - t_total_start
        ).count();

    const double setup_ms = total_ms - gather_ms - solver_ms;

    std::fprintf(
        stderr,
        "PALMS indexed total %.3f ms | setup %.3f ms | gather %.3f ms | solver %.3f ms\n",
        total_ms,
        setup_ms,
        gather_ms,
        solver_ms
    );

    return std::make_tuple(u_out, a_out, b_out);
}

PYBIND11_MODULE(palms_cpp, m) {
    m.doc() = "Python bindings for PALMS";
    
    m.def("linewise_solver", &linewise_solver_py, "Dense Image Solver",
          py::arg("f"), py::arg("a_data"), py::arg("b_data"), 
          py::arg("dir"), py::arg("gamma"), py::arg("eta"),
          py::arg("c_lin"), py::arg("s_lin"), py::arg("c_const"), py::arg("s_const"),
          py::arg("nr_threads") = 1);
          
    m.def("sparse_solver", &sparse_solver_py, "Sparse Point Cloud Solver");
    m.def("sparse_solver_indexed", &sparse_solver_indexed_py, "Sparse Point Cloud Solver using full arrays and stripe indices");
    }