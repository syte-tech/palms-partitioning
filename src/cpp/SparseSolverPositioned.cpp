/**
    SparseSolverPositioned.cpp
    Purpose: Position-aware Mumford–Shah piecewise-affine solver for irregular
             1D point-cloud stripes. Replaces the unit-spacing assumption of
             the original sparse solver with per-stripe physical positions.

             Uses direct normal-equations OLS with running sufficient statistics
             (see IntervalPos) instead of precomputed Givens rotations. Same
             O(n^2) DP complexity per stripe as the original.

             Single-channel only.
*/

#include "sparseSolverPositioned.h"
#include "IntervalPos.h"

#include <omp.h>
#include <list>

using namespace arma;

// Approximation errors for prefix intervals [1, r] for r = 1..n-1.
// Returned vector has length n; entry r holds the residual after extending the
// interval to include the (1-based) r-th point. Entry 0 is left at 0 (single-
// point fit is exact).
static vec Compute1rErrorsPos(const vec &positions,
                              const mat &u_data, const mat &a_data, const mat &b_data,
                              double eta) {
    const int n = u_data.n_cols;
    vec eps1R = zeros(n);

    IntervalPos err(1, 1, eta, positions(0), u_data(0, 0), a_data(0, 0), b_data(0, 0));
    for (int r = 1; r < n; r++) {
        err.addPoint(positions(r), u_data(0, r), a_data(0, r), b_data(0, r));
        err.setR(r + 1);
        eps1R(r) = err.getEps();
    }
    return eps1R;
}

// Dynamic-programming search for the optimal piecewise-affine partition.
// Mirrors the structure of FindBest1DPartition (image PALMS) but operates on
// position-aware IntervalPos segments.
//
// L is filled with the last-changepoint indices: the optimal partition ending
// at point r has its rightmost segment starting at L(r-1)+1 (1-based).
static void FindBest1DPartitionPos(const vec &positions,
                                   const mat &u_data, const mat &a_data, const mat &b_data,
                                   int n, double gamma, double eta,
                                   const vec &eps_1r, ivec &L) {
    vec B = zeros(n);
    L(0) = 0;

    std::list<IntervalPos> segments;
    // First candidate segment starts at point 2 (1-based), i.e. data index 1 (0-based).
    segments.push_front(IntervalPos(2, 2, eta,
                                    positions(1), u_data(0, 1), a_data(0, 1), b_data(0, 1)));

    for (int r = 2; r <= n; r++) {
        // Initialise with the single-segment cost (l=1: no preceding jump → no gamma).
        B(r - 1) = eps_1r(r - 1);
        L(r - 1) = 0;

        for (auto it = segments.begin(); it != segments.end(); ++it) {
            IntervalPos &curr = *it;

            // Extend this candidate segment to include point r.
            while (curr.getR() < r) {
                int new_idx = curr.getR();  // 0-based index of the next point
                curr.addPoint(positions(new_idx),
                              u_data(0, new_idx), a_data(0, new_idx), b_data(0, new_idx));
                curr.setR(new_idx + 1);
            }

            const double seg_eps = curr.getEps();
            const double cand    = B(curr.getL() - 2) + gamma + seg_eps;
            if (cand <= B(r - 1)) {
                B(r - 1) = cand;
                L(r - 1) = curr.getL() - 1;
            }

            // Pruning: this iteration walks intervals from newest (smallest l, smallest n_pts)
            // to oldest (smallest l, largest n_pts). seg_eps is non-decreasing along this
            // order, so once seg_eps + gamma exceeds the current best total, no longer
            // segment can improve.
            if (seg_eps + gamma > B(r - 1)) {
                break;
            }
        }

        // Add a fresh single-point candidate segment starting at r+1.
        if (r <= n - 1) {
            int new_idx = r;  // 0-based
            segments.push_front(IntervalPos(r + 1, r + 1, eta,
                                            positions(new_idx),
                                            u_data(0, new_idx), a_data(0, new_idx), b_data(0, new_idx)));
        }
    }
}

// Walks backwards through L to materialise per-segment fits and writes the
// reconstructed (u, a, b) per point.
static void ReconstructionFromPartitionPos(const ivec &L, const vec &positions,
                                           const mat &u_data, const mat &a_data, const mat &b_data,
                                           int n, double eta,
                                           mat &u_out, mat &a_out, mat &b_out) {
    int r = n;
    while (true) {
        const int l = L(r - 1) + 1;

        // Re-fit this segment from scratch using the sufficient stats. Cheap (O(r-l)).
        IntervalPos seg(l, l, eta,
                        positions(l - 1), u_data(0, l - 1), a_data(0, l - 1), b_data(0, l - 1));
        for (int t = l + 1; t <= r; t++) {
            seg.addPoint(positions(t - 1), u_data(0, t - 1), a_data(0, t - 1), b_data(0, t - 1));
        }
        seg.setR(r);
        seg.recomputeFit();

        const double slope     = seg.getSlope();
        const double intercept = seg.getIntercept();
        const double slope_b   = seg.getSlopeB();

        for (int t = l; t <= r; t++) {
            u_out(0, t - 1) = slope * positions(t - 1) + intercept;
            a_out(0, t - 1) = slope;
            b_out(0, t - 1) = slope_b;
        }

        if (l == 1) break;
        r = l - 1;
    }
}

void RunSparseSolverPositioned(cube &u_out, cube &a_out, cube &b_out,
                               const std::vector<Stripe> &L_udata,
                               const std::vector<Stripe> &L_adata,
                               const std::vector<Stripe> &L_bdata,
                               double gamma_s, double eta_s) {
    #pragma omp parallel for schedule(dynamic)
    for (unsigned int iter = 0; iter < L_udata.size(); ++iter) {
        // .getData() returns a copy; that's what we want here so the OpenMP threads
        // each operate on their own buffers.
        mat u_data  = L_udata[iter].getData();
        mat a_data  = L_adata[iter].getData();
        mat b_data  = L_bdata[iter].getData();
        vec pos     = L_udata[iter].getPositions();
        uvec idx    = L_udata[iter].getIndices();

        const int stripe_length = u_data.n_cols;

        if (stripe_length < 2) {
            // Cannot fit a slope from one point — pass the input through.
            u_out.elem(idx) = u_data.t();
            a_out.elem(idx) = a_data.t();
            b_out.elem(idx) = b_data.t();
            continue;
        }

        ivec L(stripe_length);
        vec eps_1r = Compute1rErrorsPos(pos, u_data, a_data, b_data, eta_s);
        FindBest1DPartitionPos(pos, u_data, a_data, b_data, stripe_length, gamma_s, eta_s, eps_1r, L);

        mat u_curr = zeros(1, stripe_length);
        mat a_curr = zeros(1, stripe_length);
        mat b_curr = zeros(1, stripe_length);
        ReconstructionFromPartitionPos(L, pos, u_data, a_data, b_data, stripe_length, eta_s,
                                       u_curr, a_curr, b_curr);

        u_out.elem(idx) = u_curr.t();
        a_out.elem(idx) = a_curr.t();
        b_out.elem(idx) = b_curr.t();
    }
}
