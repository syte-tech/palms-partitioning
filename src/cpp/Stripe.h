#ifndef STRIPE_H
#define STRIPE_H

#define ARMA_NO_DEBUG
#include <armadillo>

using namespace arma;

class Stripe
{
private:
    mat data;
    uvec indices; //for using .elem, i.e. linear ("idx" in matlab) indices
    vec positions; // physical positions along the stripe direction (per point); empty for image PALMS
public:
    //Getter
    mat getData() const;
    uvec getIndices() const;
    vec getPositions() const;
    //Setter
    void setData(mat data_new);
    void setIndices(uvec indices_new);
    void setPositions(vec positions_new);
    //Destructor
    ~Stripe();
    //Constructor
    Stripe(mat data_new,uvec indices_new);
    Stripe(mat data_new, uvec indices_new, vec positions_new);
    Stripe();
    //Give length
    int giveLength() const;
};

#endif
