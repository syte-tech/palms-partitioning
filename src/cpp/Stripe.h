#ifndef STRIPE_H
#define STRIPE_H
#define ARMA_NO_DEBUG
#include <armadillo>
#include <utility>
using namespace arma;
class Stripe { mat data; uvec indices; public:
    const mat& getData() const noexcept { return data; } const uvec& getIndices() const noexcept { return indices; }
    void setData(mat x) { data=std::move(x); } void setIndices(uvec x) { indices=std::move(x); }
    ~Stripe() = default; Stripe(mat d,uvec i) : data(std::move(d)),indices(std::move(i)) {} Stripe() = default;
    int giveLength() const noexcept { return static_cast<int>(data.n_cols); }
};
#endif
