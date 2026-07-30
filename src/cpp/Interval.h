#ifndef INTERVAL_H
#define INTERVAL_H
#define ARMA_NO_DEBUG
#include <armadillo>
#include <utility>
using namespace arma;
using namespace std;
class Interval
{
private:
    int l;
    int r;
    double eps;
    mat u_data;
    mat a_data;
    mat b_data;
public:
    int getL() const noexcept { return l; }
    int getR() const noexcept { return r; }
    double getEps() const noexcept { return eps; }
    const mat& getUdata() const noexcept { return u_data; }
    const mat& getAdata() const noexcept { return a_data; }
    const mat& getBdata() const noexcept { return b_data; }
    void setEps(double e) noexcept { eps = e; }
    void setL(int left) noexcept { l = left; }
    void setR(int right) noexcept { r = right; }
    void setUdata(mat g) { u_data = std::move(g); }
    void setAdata(mat z) { a_data = std::move(z); }
    void setBdata(mat w) { b_data = std::move(w); }
    ~Interval() = default;
    Interval(int left,int right,const int nr_channels,mat g,mat z,mat w);
    int giveLength() const noexcept { return r-l+1; }
    void addBottomDataPoint(const int nr_channels,
                            const mat &C_linear,const mat &S_linear,
                            const mat &C_const, const mat &S_const,
                            vec udata_new, vec adata_new, vec bdata_new);
    void givensRotateLinearData(int w, const mat &C_linear, const mat &S_linear);
    void givensRotateConstData(int v, mat &C_const, mat &S_const);
};
#endif
