/**
    bindings.cpp
    Purpose: Python bindings for PALMS (Image and Point Cloud solvers).
*/

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <limits>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <utility>
#include <vector>
#include "linewiseAffineMS.h"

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

    std::vector<Stripe> L_udata = convert_stripes(stripes_u);
    std::vector<Stripe> L_adata = convert_stripes(stripes_a);
    std::vector<Stripe> L_bdata = convert_stripes(stripes_b);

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

    cube u_out_cube(static_cast<double*>(u_out.request().ptr), num_points, 1, nr_channels, false, true);
    cube a_out_cube(static_cast<double*>(a_out.request().ptr), num_points, 1, nr_channels, false, true);
    cube b_out_cube(static_cast<double*>(b_out.request().ptr), num_points, 1, nr_channels, false, true);

    const double *u_ptr = static_cast<const double*>(u_buf.ptr);
    const double *a_ptr = static_cast<const double*>(a_buf.ptr);
    const double *b_ptr = static_cast<const double*>(b_buf.ptr);

    std::vector<Stripe> L_udata;
    std::vector<Stripe> L_adata;
    std::vector<Stripe> L_bdata;
    L_udata.reserve(stripe_indices.size());
    L_adata.reserve(stripe_indices.size());
    L_bdata.reserve(stripe_indices.size());

    for (const auto &py_indices : stripe_indices) {
        auto idx_buf = py_indices.request();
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
            const size_t row_offset = point_index * static_cast<size_t>(nr_channels);
            for (int ch = 0; ch < nr_channels; ++ch) {
                u_data(ch, j) = u_ptr[row_offset + static_cast<size_t>(ch)];
                a_data(ch, j) = a_ptr[row_offset + static_cast<size_t>(ch)];
                b_data(ch, j) = b_ptr[row_offset + static_cast<size_t>(ch)];
            }
        }

        L_udata.emplace_back(std::move(u_data), indices);
        L_adata.emplace_back(std::move(a_data), indices);
        L_bdata.emplace_back(std::move(b_data), std::move(indices));
    }

    mat C_linear(static_cast<double*>(c_lin.request().ptr), c_lin.shape(0), c_lin.shape(1), false, true);
    mat S_linear(static_cast<double*>(s_lin.request().ptr), s_lin.shape(0), s_lin.shape(1), false, true);
    mat C_const(static_cast<double*>(c_const.request().ptr), c_const.shape(0), c_const.shape(1), false, true);
    mat S_const(static_cast<double*>(s_const.request().ptr), s_const.shape(0), s_const.shape(1), false, true);

    {
        py::gil_scoped_release release;
        RunSolverOnStripes(u_out_cube, a_out_cube, b_out_cube, nr_channels,
                           L_udata, L_adata, L_bdata, gamma_s, eta_s,
                           C_linear, S_linear, C_const, S_const);
    }

    return std::make_tuple(u_out, a_out, b_out);
}

// --- 3. Full point-cloud optimization loop (single Python -> C++ call) ---
py::tuple
palms_point_cloud_native_solver_py(
    py::array_t<double, py::array::c_style | py::array::forcecast> f_in,
    py::array_t<double, py::array::c_style | py::array::forcecast> directions_in,
    const std::vector<std::vector<py::array_t<size_t, py::array::c_style | py::array::forcecast>>> &all_stripe_indices,
    double gamma,
    int max_iter,
    int max_len,
    bool early_stopping,
    bool shadow_mode,
    int min_iter,
    int check_every,
    int patience,
    double abs_tol,
    double rel_tol
) {
    using Clock = std::chrono::steady_clock;
    const auto t_total_start = Clock::now();

    auto f_buf = f_in.request();
    auto dirs_buf = directions_in.request();

    if (f_buf.ndim != 2) {
        throw std::runtime_error("f must have shape (num_points, nr_channels)");
    }
    if (dirs_buf.ndim != 2 || dirs_buf.shape[1] != 2) {
        throw std::runtime_error("directions must have shape (nr_directions, 2)");
    }

    const int num_points = static_cast<int>(f_buf.shape[0]);
    const int nr_channels = static_cast<int>(f_buf.shape[1]);
    const int nr_dirs = static_cast<int>(dirs_buf.shape[0]);

    if (nr_dirs < 2) {
        throw std::runtime_error("At least two directions are required");
    }
    if (static_cast<int>(all_stripe_indices.size()) != nr_dirs) {
        throw std::runtime_error("Stripe direction count must match directions");
    }
    if (max_iter < 1) {
        throw std::runtime_error("max_iter must be positive");
    }
    if (min_iter < 1 || min_iter > max_iter) {
        throw std::runtime_error("min_iter must be in [1, max_iter]");
    }
    if (check_every < 1) {
        throw std::runtime_error("check_every must be positive");
    }
    if (patience < 1) {
        throw std::runtime_error("patience must be positive");
    }
    if (abs_tol < 0.0 || rel_tol < 0.0) {
        throw std::runtime_error("Convergence tolerances must be non-negative");
    }

    const double *f_ptr = static_cast<const double*>(f_buf.ptr);
    const double *dirs_ptr = static_cast<const double*>(dirs_buf.ptr);

    mat f(num_points, nr_channels, fill::none);
    for (int i = 0; i < num_points; ++i) {
        for (int ch = 0; ch < nr_channels; ++ch) {
            f(i, ch) = f_ptr[static_cast<size_t>(i) * nr_channels + ch];
        }
    }

    std::vector<double> cos_values(nr_dirs);
    std::vector<double> sin_values(nr_dirs);
    for (int s = 0; s < nr_dirs; ++s) {
        cos_values[s] = dirs_ptr[static_cast<size_t>(s) * 2];
        sin_values[s] = dirs_ptr[static_cast<size_t>(s) * 2 + 1];
    }

    // Convert immutable stripe indices once. Values are gathered each iteration.
    std::vector<std::vector<uvec>> stripe_indices(nr_dirs);
    for (int s = 0; s < nr_dirs; ++s) {
        stripe_indices[s].reserve(all_stripe_indices[s].size());
        for (const auto &py_indices : all_stripe_indices[s]) {
            auto idx_buf = py_indices.request();
            if (idx_buf.ndim != 1) {
                throw std::runtime_error("Each stripe index array must be one-dimensional");
            }
            const auto *idx_ptr = static_cast<const size_t*>(idx_buf.ptr);
            uvec indices(static_cast<uword>(idx_buf.size));
            for (ssize_t j = 0; j < idx_buf.size; ++j) {
                if (idx_ptr[j] >= static_cast<size_t>(num_points)) {
                    throw std::runtime_error("Stripe index out of range");
                }
                indices(static_cast<uword>(j)) = static_cast<uword>(idx_ptr[j]);
            }
            stripe_indices[s].emplace_back(std::move(indices));
        }
    }

    std::vector<mat> us(nr_dirs, f);
    std::vector<mat> as_(nr_dirs, mat(num_points, nr_channels, fill::zeros));
    std::vector<mat> bs(nr_dirs, mat(num_points, nr_channels, fill::zeros));

    std::vector<std::vector<mat>> lambdas(nr_dirs, std::vector<mat>(nr_dirs));
    std::vector<std::vector<mat>> taus(nr_dirs, std::vector<mat>(nr_dirs));
    std::vector<std::vector<mat>> rhos(nr_dirs, std::vector<mat>(nr_dirs));
    for (int s = 0; s < nr_dirs; ++s) {
        for (int t = s + 1; t < nr_dirs; ++t) {
            lambdas[s][t].zeros(num_points, nr_channels);
            taus[s][t].zeros(num_points, nr_channels);
            rhos[s][t].zeros(num_points, nr_channels);
        }
    }

    double mu = 1e-3;
    double nu = std::min(450.0 * gamma * mu, 1.0);

    const auto t_loop_start = Clock::now();
    double angles_ms = 0.0;
    double linewise_ms = 0.0;
    double gather_ms = 0.0;
    double solver_ms = 0.0;
    double writeback_ms = 0.0;
    double multipliers_ms = 0.0;
    double convergence_ms = 0.0;

    int iterations_run = max_iter;
    int stable_checks = 0;
    double final_abs_change = std::numeric_limits<double>::infinity();
    double final_rel_change = std::numeric_limits<double>::infinity();
    mat previous_u_mean;
    mat previous_a_mean;
    mat previous_b_mean;
    bool have_previous_means = false;

    bool shadow_candidate_captured = false;
    int shadow_candidate_iteration = -1;
    mat shadow_u_mean;
    mat shadow_a_mean;
    mat shadow_b_mean;

    {
        py::gil_scoped_release release;

        for (int iteration = 1; iteration <= max_iter; ++iteration) {
            const double pair_factor = static_cast<double>(nr_dirs * (nr_dirs - 1));
            const double eta = std::sqrt((2.0 + mu * pair_factor) / (nu * pair_factor));

            const auto t_angles_start = Clock::now();

            // Exact C++ translation of calc_givens_angles(max_len + 10, eta).
            const int n_angles = max_len + 10;
            mat A(2 * n_angles, 2, fill::zeros);
            for (int i = 0; i < n_angles; ++i) {
                const double index = static_cast<double>(i + 1);
                A(2 * i, 0) = eta * index;
                A(2 * i + 1, 0) = 1.0;
                A(2 * i, 1) = eta;
            }
            mat C_linear(A.n_rows, A.n_cols, fill::zeros);
            mat S_linear(A.n_rows, A.n_cols, fill::zeros);
            mat C_const(n_angles, 1, fill::zeros);
            mat S_const(n_angles, 1, fill::zeros);

            for (uword i = 1; i < A.n_rows; ++i) {
                const uword limit = std::min<uword>(2, i);
                for (uword j = 0; j < limit; ++j) {
                    if (A(i, j) == 0.0) continue;
                    const double sign = (A(j, j) > 0.0) - (A(j, j) < 0.0);
                    const double rho = sign * std::sqrt(A(j, j) * A(j, j) + A(i, j) * A(i, j));
                    const double c = A(j, j) / rho;
                    const double s_value = A(i, j) / rho;
                    C_linear(i, j) = c;
                    S_linear(i, j) = s_value;
                    rowvec Aj_old = A.row(j);
                    rowvec Ar_old = A.row(i);
                    A.row(j) = c * Aj_old + s_value * Ar_old;
                    A.row(i) = -s_value * Aj_old + c * Ar_old;
                }
            }

            vec B(n_angles, fill::ones);
            for (int i = 1; i < n_angles; ++i) {
                const double sign = (B(0) > 0.0) - (B(0) < 0.0);
                const double rho = sign * std::sqrt(B(0) * B(0) + B(i) * B(i));
                const double c = B(0) / rho;
                const double s_value = B(i) / rho;
                C_const(i, 0) = c;
                S_const(i, 0) = s_value;
                B(0) = c * B(0) + s_value * B(i);
            }

            angles_ms += std::chrono::duration<double, std::milli>(
                Clock::now() - t_angles_start
            ).count();

            for (int s = 0; s < nr_dirs; ++s) {
                const auto t_linewise_start = Clock::now();

                mat w_s(num_points, nr_channels, fill::zeros);
                mat y_s(num_points, nr_channels, fill::zeros);
                mat z_s(num_points, nr_channels, fill::zeros);

                for (int r = 0; r < s; ++r) {
                    w_s += us[r] + lambdas[r][s] / mu;
                    y_s += as_[r] + taus[r][s] / nu;
                    z_s += bs[r] + rhos[r][s] / nu;
                }
                for (int t = s + 1; t < nr_dirs; ++t) {
                    w_s += us[t] - lambdas[s][t] / mu;
                    y_s += as_[t] - taus[s][t] / nu;
                    z_s += bs[t] - rhos[s][t] / nu;
                }

                const double denom = 2.0 + mu * pair_factor;
                mat u_data = (2.0 * f + mu * nr_dirs * w_s) / denom;
                mat a_data = y_s / static_cast<double>(nr_dirs - 1);
                mat b_data = z_s / static_cast<double>(nr_dirs - 1);

                const double cos_t = cos_values[s];
                const double sin_t = sin_values[s];
                mat in_par = a_data * cos_t + b_data * sin_t;
                mat in_perp = -a_data * sin_t + b_data * cos_t;

                linewise_ms += std::chrono::duration<double, std::milli>(
                    Clock::now() - t_linewise_start
                ).count();

                const auto t_gather_start = Clock::now();

                std::vector<Stripe> L_udata;
                std::vector<Stripe> L_adata;
                std::vector<Stripe> L_bdata;
                const auto &direction_stripes = stripe_indices[s];
                L_udata.reserve(direction_stripes.size());
                L_adata.reserve(direction_stripes.size());
                L_bdata.reserve(direction_stripes.size());

                for (const uvec &indices : direction_stripes) {
                    const uword stripe_length = indices.n_elem;
                    mat stripe_u(nr_channels, stripe_length, fill::none);
                    mat stripe_a(nr_channels, stripe_length, fill::none);
                    mat stripe_b(nr_channels, stripe_length, fill::none);
                    for (uword j = 0; j < stripe_length; ++j) {
                        const uword point_index = indices(j);
                        for (int ch = 0; ch < nr_channels; ++ch) {
                            stripe_u(ch, j) = u_data(point_index, ch);
                            stripe_a(ch, j) = in_par(point_index, ch);
                            stripe_b(ch, j) = in_perp(point_index, ch);
                        }
                    }
                    L_udata.emplace_back(std::move(stripe_u), indices);
                    L_adata.emplace_back(std::move(stripe_a), indices);
                    L_bdata.emplace_back(std::move(stripe_b), indices);
                }

                gather_ms += std::chrono::duration<double, std::milli>(
                    Clock::now() - t_gather_start
                ).count();

                cube u_result(num_points, 1, nr_channels, fill::none);
                cube p_result(num_points, 1, nr_channels, fill::none);
                cube q_result(num_points, 1, nr_channels, fill::none);
                const double gamma_s = (2.0 * gamma) / (static_cast<double>(nr_dirs - 1) * nu);

                const auto t_solver_start = Clock::now();

                RunSolverOnStripes(
                    u_result, p_result, q_result, nr_channels,
                    L_udata, L_adata, L_bdata,
                    gamma_s, eta,
                    C_linear, S_linear, C_const, S_const
                );

                solver_ms += std::chrono::duration<double, std::milli>(
                    Clock::now() - t_solver_start
                ).count();

                const auto t_writeback_start = Clock::now();

                for (int ch = 0; ch < nr_channels; ++ch) {
                    for (int i = 0; i < num_points; ++i) {
                        const double u_value = u_result(i, 0, ch);
                        const double p_value = p_result(i, 0, ch);
                        const double q_value = q_result(i, 0, ch);
                        us[s](i, ch) = u_value;
                        as_[s](i, ch) = p_value * cos_t - q_value * sin_t;
                        bs[s](i, ch) = p_value * sin_t + q_value * cos_t;
                    }
                }

                writeback_ms += std::chrono::duration<double, std::milli>(
                    Clock::now() - t_writeback_start
                ).count();
            }

            const auto t_multipliers_start = Clock::now();

            for (int s = 0; s < nr_dirs; ++s) {
                for (int t = s + 1; t < nr_dirs; ++t) {
                    lambdas[s][t] += mu * (us[s] - us[t]);
                    taus[s][t] += nu * (as_[s] - as_[t]);
                    rhos[s][t] += nu * (bs[s] - bs[t]);
                }
            }

            multipliers_ms += std::chrono::duration<double, std::milli>(
                Clock::now() - t_multipliers_start
            ).count();

            bool stop_now = false;
            if (iteration % check_every == 0 || iteration == max_iter) {
                const auto t_convergence_start = Clock::now();

                mat current_u_mean(num_points, nr_channels, fill::zeros);
                mat current_a_mean(num_points, nr_channels, fill::zeros);
                mat current_b_mean(num_points, nr_channels, fill::zeros);
                for (int s = 0; s < nr_dirs; ++s) {
                    current_u_mean += us[s];
                    current_a_mean += as_[s];
                    current_b_mean += bs[s];
                }
                current_u_mean /= static_cast<double>(nr_dirs);
                current_a_mean /= static_cast<double>(nr_dirs);
                current_b_mean /= static_cast<double>(nr_dirs);

                if (have_previous_means) {
                    const double u_change = abs(current_u_mean - previous_u_mean).max();
                    const double a_change = abs(current_a_mean - previous_a_mean).max();
                    const double b_change = abs(current_b_mean - previous_b_mean).max();
                    final_abs_change = std::max(u_change, std::max(a_change, b_change));

                    const double current_scale = std::max(
                        1.0,
                        std::max(
                            abs(current_u_mean).max(),
                            std::max(abs(current_a_mean).max(), abs(current_b_mean).max())
                        )
                    );
                    final_rel_change = final_abs_change / current_scale;

                    const bool converged =
                        final_abs_change <= abs_tol || final_rel_change <= rel_tol;
                    stable_checks = converged ? stable_checks + 1 : 0;

                    const bool would_stop =
                        iteration >= min_iter && stable_checks >= patience;

                    if (would_stop && shadow_mode && !shadow_candidate_captured) {
                        shadow_u_mean = current_u_mean;
                        shadow_a_mean = current_a_mean;
                        shadow_b_mean = current_b_mean;
                        shadow_candidate_iteration = iteration;
                        shadow_candidate_captured = true;
                    }

                    if (would_stop && early_stopping) {
                        stop_now = true;
                        iterations_run = iteration;
                    }
                }

                previous_u_mean = std::move(current_u_mean);
                previous_a_mean = std::move(current_a_mean);
                previous_b_mean = std::move(current_b_mean);
                have_previous_means = true;

                convergence_ms += std::chrono::duration<double, std::milli>(
                    Clock::now() - t_convergence_start
                ).count();
            }

            if (stop_now) {
                break;
            }

            mu *= 1.3;
            nu *= 1.3;
        }
    }

    const auto t_loop_end = Clock::now();
    const auto t_output_start = Clock::now();

    mat u_mean(num_points, nr_channels, fill::zeros);
    mat a_mean(num_points, nr_channels, fill::zeros);
    mat b_mean(num_points, nr_channels, fill::zeros);
    for (int s = 0; s < nr_dirs; ++s) {
        u_mean += us[s];
        a_mean += as_[s];
        b_mean += bs[s];
    }
    u_mean /= static_cast<double>(nr_dirs);
    a_mean /= static_cast<double>(nr_dirs);
    b_mean /= static_cast<double>(nr_dirs);

    auto u_out = py::array_t<double>({num_points, nr_channels});
    auto a_out = py::array_t<double>({num_points, nr_channels});
    auto b_out = py::array_t<double>({num_points, nr_channels});
    double *u_ptr = static_cast<double*>(u_out.request().ptr);
    double *a_ptr = static_cast<double*>(a_out.request().ptr);
    double *b_ptr = static_cast<double*>(b_out.request().ptr);
    for (int i = 0; i < num_points; ++i) {
        for (int ch = 0; ch < nr_channels; ++ch) {
            const size_t offset = static_cast<size_t>(i) * nr_channels + ch;
            u_ptr[offset] = u_mean(i, ch);
            a_ptr[offset] = a_mean(i, ch);
            b_ptr[offset] = b_mean(i, ch);
        }
    }

    const auto t_total_end = Clock::now();

    const double setup_ms = std::chrono::duration<double, std::milli>(
        t_loop_start - t_total_start
    ).count();
    const double loop_ms = std::chrono::duration<double, std::milli>(
        t_loop_end - t_loop_start
    ).count();
    const double output_ms = std::chrono::duration<double, std::milli>(
        t_total_end - t_output_start
    ).count();
    const double total_ms = std::chrono::duration<double, std::milli>(
        t_total_end - t_total_start
    ).count();
    const double accounted_loop_ms =
        angles_ms + linewise_ms + gather_ms + solver_ms + writeback_ms +
        multipliers_ms + convergence_ms;
    const double other_loop_ms = std::max(0.0, loop_ms - accounted_loop_ms);

    std::fprintf(
        stderr,
        "PALMS native-loop total %.3f ms | setup %.3f ms | angles %.3f ms | "
        "linewise %.3f ms | gather %.3f ms | solver %.3f ms | writeback %.3f ms | "
        "multipliers %.3f ms | convergence %.3f ms | other-loop %.3f ms | output %.3f ms | "
        "iterations %d/%d | directions %d | early-stop %s | shadow %s | stable-checks %d | "
        "candidate-iteration %d | abs-change %.9g | rel-change %.9g\n",
        total_ms,
        setup_ms,
        angles_ms,
        linewise_ms,
        gather_ms,
        solver_ms,
        writeback_ms,
        multipliers_ms,
        convergence_ms,
        other_loop_ms,
        output_ms,
        iterations_run,
        max_iter,
        nr_dirs,
        early_stopping ? "on" : "off",
        shadow_mode ? "on" : "off",
        stable_checks,
        shadow_candidate_iteration,
        final_abs_change,
        final_rel_change
    );

    if (!shadow_mode) {
        py::tuple result(3);
        result[0] = std::move(u_out);
        result[1] = std::move(a_out);
        result[2] = std::move(b_out);
        return result;
    }

    py::object candidate_u = py::none();
    py::object candidate_a = py::none();
    py::object candidate_b = py::none();

    if (shadow_candidate_captured) {
        auto u_candidate_out = py::array_t<double>({num_points, nr_channels});
        auto a_candidate_out = py::array_t<double>({num_points, nr_channels});
        auto b_candidate_out = py::array_t<double>({num_points, nr_channels});
        double *uc_ptr = static_cast<double*>(u_candidate_out.request().ptr);
        double *ac_ptr = static_cast<double*>(a_candidate_out.request().ptr);
        double *bc_ptr = static_cast<double*>(b_candidate_out.request().ptr);
        for (int i = 0; i < num_points; ++i) {
            for (int ch = 0; ch < nr_channels; ++ch) {
                const size_t offset = static_cast<size_t>(i) * nr_channels + ch;
                uc_ptr[offset] = shadow_u_mean(i, ch);
                ac_ptr[offset] = shadow_a_mean(i, ch);
                bc_ptr[offset] = shadow_b_mean(i, ch);
            }
        }
        candidate_u = std::move(u_candidate_out);
        candidate_a = std::move(a_candidate_out);
        candidate_b = std::move(b_candidate_out);
    }

    py::tuple result(7);
    result[0] = std::move(u_out);
    result[1] = std::move(a_out);
    result[2] = std::move(b_out);
    result[3] = std::move(candidate_u);
    result[4] = std::move(candidate_a);
    result[5] = std::move(candidate_b);
    result[6] = shadow_candidate_iteration;
    return result;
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
    m.def(
        "palms_point_cloud_native_solver",
        &palms_point_cloud_native_solver_py,
        "Run the full PALMS point-cloud optimization loop in one native call",
        py::arg("f"), py::arg("directions"), py::arg("all_stripe_indices"),
        py::arg("gamma"), py::arg("max_iter"), py::arg("max_len"),
        py::arg("early_stopping") = false,
        py::arg("shadow_mode") = false,
        py::arg("min_iter") = 30,
        py::arg("check_every") = 5,
        py::arg("patience") = 3,
        py::arg("abs_tol") = 1e-5,
        py::arg("rel_tol") = 1e-5
    );
}