#include "Stripe.h"

// Getter
mat Stripe::getData() const {
    return data;
}

uvec Stripe::getIndices() const {
    return indices;
}

vec Stripe::getPositions() const {
    return positions;
}
// Give Length
int Stripe::giveLength() const {
    return data.n_cols;
}

// Setter
void Stripe::setData(mat data_new){
    data = data_new;
}

void Stripe::setIndices(uvec indices_new){
    indices = indices_new;
}

void Stripe::setPositions(vec positions_new){
    positions = positions_new;
}
// Destructor
Stripe::~Stripe(){

}
// Constructor
Stripe::Stripe(mat data_new, uvec indices_new){
    data = data_new;
    indices = indices_new;
}

Stripe::Stripe(mat data_new, uvec indices_new, vec positions_new){
    data = data_new;
    indices = indices_new;
    positions = positions_new;
}

Stripe::Stripe(){}
