#include "linewiseAffineMS.h"
#include "Interval.h"

vec Compute1rErrors(const mat& u_scaled,
                    const mat& a_data,
                    const mat& b_data,
                    int nr_channels,
                    const mat& C_linear, const mat& S_linear,
                    const mat& C_const, const mat& S_const)
{
    const int n = static_cast<int>(u_scaled.n_cols);
    vec eps1R(n, fill::none);
    eps1R(0) = 0.0;

    Interval err(1, 1, nr_channels,
                 u_scaled.col(0), a_data.col(0), b_data.col(0));
    for (int r = 1; r < n; ++r) {
        err.addBottomDataPoint(nr_channels,
                               C_linear, S_linear, C_const, S_const,
                               u_scaled.col(r), a_data.col(r), b_data.col(r));
        eps1R(r) = err.getEps();
    }
    return eps1R;
}
