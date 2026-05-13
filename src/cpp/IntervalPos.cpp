#include "IntervalPos.h"
#include <cmath>
#include <algorithm>

IntervalPos::IntervalPos()
    : l(0), r(0), n_pts(0), eta(1.0),
      sum_pos(0), sum_pos2(0),
      sum_z(0), sum_z2(0), sum_pos_z(0),
      sum_a(0), sum_a2(0),
      sum_b(0), sum_b2(0),
      slope(0), intercept(0), slope_b(0), eps(0), dirty(true) {}

IntervalPos::IntervalPos(int l_, int r_, double eta_, double pos, double z, double a, double b)
    : l(l_), r(r_), n_pts(1), eta(eta_),
      sum_pos(pos), sum_pos2(pos*pos),
      sum_z(z), sum_z2(z*z), sum_pos_z(pos*z),
      sum_a(a), sum_a2(a*a),
      sum_b(b), sum_b2(b*b),
      slope(0), intercept(0), slope_b(0), eps(0), dirty(true) {}

void IntervalPos::addPoint(double pos, double z, double a, double b) {
    n_pts++;
    sum_pos   += pos;
    sum_pos2  += pos * pos;
    sum_z     += z;
    sum_z2    += z * z;
    sum_pos_z += pos * z;
    sum_a     += a;
    sum_a2    += a * a;
    sum_b     += b;
    sum_b2    += b * b;
    dirty = true;
}

void IntervalPos::recomputeFit() {
    const double e2 = eta * eta;
    const double n  = static_cast<double>(n_pts);

    // Normal-equation matrix M = X^T X (2x2) and RHS r = X^T rhs (2x1)
    // for the system of 2*n_pts equations described in the header.
    //
    //   M[0,0] = eta^2 * sum_pos2 + n_pts   (slope eqs contribute +1 per point to (0,0))
    //   M[0,1] = eta^2 * sum_pos
    //   M[1,1] = eta^2 * n_pts
    //   r[0]   = eta^2 * sum_pos_z + sum_a
    //   r[1]   = eta^2 * sum_z
    const double M00 = e2 * sum_pos2 + n;
    const double M01 = e2 * sum_pos;
    const double M11 = e2 * n;
    const double r0  = e2 * sum_pos_z + sum_a;
    const double r1  = e2 * sum_z;

    const double det = M00 * M11 - M01 * M01;

    if (std::abs(det) < 1e-30) {
        // Degenerate: positions all identical (or eta=0). Fall back to using the
        // slope target average and the centroid.
        const double inv_n = 1.0 / std::max(n, 1.0);
        slope     = sum_a * inv_n;
        intercept = sum_z * inv_n - slope * (sum_pos * inv_n);
    } else {
        slope     = ( M11 * r0 - M01 * r1) / det;
        intercept = (-M01 * r0 + M00 * r1) / det;
    }

    // The constant-b fit on a segment: argmin sum (b - b_k)^2 is mean(b_k).
    slope_b = sum_b / std::max(n, 1.0);

    // Residual:
    //   eta^2 * sum((pos_k * slope + intercept - z_k)^2)
    //   + sum((slope - a_data_k)^2)
    //   + sum((slope_b - b_data_k)^2)
    double height_resid = sum_z2
                          - 2.0 * slope     * sum_pos_z
                          - 2.0 * intercept * sum_z
                          + slope     * slope     * sum_pos2
                          + 2.0 * slope * intercept * sum_pos
                          + intercept * intercept * n;
    double slope_resid  = sum_a2 - 2.0 * slope * sum_a + slope * slope * n;
    double b_resid      = sum_b2 - sum_b * sum_b / std::max(n, 1.0);

    // Numerical guards: these quantities are mathematically non-negative,
    // but cancellation in the closed form can produce tiny negatives.
    if (height_resid < 0) height_resid = 0;
    if (slope_resid  < 0) slope_resid  = 0;
    if (b_resid      < 0) b_resid      = 0;

    eps = e2 * height_resid + slope_resid + b_resid;
    if (eps < 0) eps = 0;

    dirty = false;
}

double IntervalPos::getEps()       { if (dirty) recomputeFit(); return eps;       }
double IntervalPos::getSlope()     { if (dirty) recomputeFit(); return slope;     }
double IntervalPos::getIntercept() { if (dirty) recomputeFit(); return intercept; }
double IntervalPos::getSlopeB()    { if (dirty) recomputeFit(); return slope_b;   }
