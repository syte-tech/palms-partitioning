#ifndef SPARSE_SOLVER_POSITIONED_H
#define SPARSE_SOLVER_POSITIONED_H

#define ARMA_NO_DEBUG
#include <armadillo>
#include <vector>
#include "Stripe.h"

// Position-aware sparse PALMS solver: drop-in replacement for RunSolverOnStripes
// that respects each stripe's per-point physical positions instead of assuming
// unit-spacing.
//
// Single-channel only (asserted at the binding layer).
void RunSparseSolverPositioned(arma::cube &u_out, arma::cube &a_out, arma::cube &b_out,
                               const std::vector<Stripe> &L_udata,
                               const std::vector<Stripe> &L_adata,
                               const std::vector<Stripe> &L_bdata,
                               double gamma_s, double eta_s);

#endif
