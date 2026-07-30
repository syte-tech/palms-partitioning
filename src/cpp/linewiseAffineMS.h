#ifndef LINEWISEAFFINEMS_H
#define LINEWISEAFFINEMS_H
#include <omp.h>
#include <vector>
#include <list>
#include <iterator>
#define ARMA_NO_DEBUG
#include <armadillo>
#include "Stripe.h"
using namespace std; using namespace arma;
void ArmadilloConverter(double*,double*,double*,double*,double*,double*,double*,double*,double*,double*,double*,const double,const double,const int,const int,const int,const int);
void LinewisePartitioning(cube&,cube&,cube&,const int,const int,const int,cube&,cube&,cube&,vec&,double,double,mat&,mat&,mat&,mat&);
void Extract1Dstripes(const cube&,const vec&,std::vector<Stripe>&,const int,const int,const int);
uvec GetIndexes(int,int,int,int,int,int);
void GenerateSystemMatrices(const int,double,mat&);
vec Compute1rErrors(mat,mat,mat,const int,const mat&,const mat&,const mat&,const mat&);
void FindBest1DPartition(const mat&,const mat&,const mat&,const int,const int,double,const mat&,const mat&,const mat&,const mat&,ivec&);
void ReconstructionFromPartition(const ivec&,const mat&,const mat&,const mat&,const mat&,const int,const int,double,const mat&,const mat&,mat&,mat&,mat&);
void RunSolverOnStripes(cube&,cube&,cube&,const int,const std::vector<Stripe>&,const std::vector<Stripe>&,const std::vector<Stripe>&,double,double,const mat&,const mat&,const mat&,const mat&);
#endif
