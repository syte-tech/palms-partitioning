#ifndef INTERVAL_POS_H
#define INTERVAL_POS_H

#define ARMA_NO_DEBUG
#include <armadillo>

using namespace arma;

// Position-aware 1D segment for the sparse (point-cloud) PALMS solver.
//
// Maintains running sufficient statistics for the OLS problem
//   minimize  sum_k [ (eta * pos_k * a + eta * c - eta * z_k)^2
//                   + (a - a_data_k)^2
//                   + (b - b_data_k)^2 ]
// where (a, c) are the per-segment slope/intercept (along the stripe direction)
// and b is a single per-segment "perpendicular slope" (set to mean(b_data) on the
// segment, which is the optimum for a constant-b model).
//
// Single-channel only.
class IntervalPos {
private:
    int l, r;          // 1-based interval bounds [l, r]
    int n_pts;         // number of points currently in the interval
    double eta;

    // Running sums.
    double sum_pos, sum_pos2;
    double sum_z, sum_z2, sum_pos_z;
    double sum_a, sum_a2;
    double sum_b, sum_b2;

    // Cached fit (refresh via recomputeFit / lazy via getters).
    double slope, intercept;
    double slope_b;
    double eps;
    bool dirty;

public:
    IntervalPos();
    IntervalPos(int l_, int r_, double eta_, double pos, double z, double a, double b);

    void addPoint(double pos, double z, double a, double b);

    // Solve the 2x2 normal equations and update slope/intercept/slope_b/eps.
    void recomputeFit();

    int getL() const { return l; }
    int getR() const { return r; }
    int giveLength() const { return n_pts; }

    void setR(int new_r) { r = new_r; }

    // Lazy getters: refresh fit if dirty, then return cached value.
    double getEps();
    double getSlope();
    double getIntercept();
    double getSlopeB();
};

#endif
