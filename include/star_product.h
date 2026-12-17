#pragma once

#include <complex>
#include <Eigen/Core>
#include <unsupported/Eigen/CXX11/Tensor>
#include "sym_Q.h"


// Raw orbit sums in the (m,n,k) layout of get_symQ. The product represents
// S(A) S(B), where S averages site permutations. Padding is ignored and
// returned as zero. Equal cubic shapes with side N+1 are required.
SymQTensor sym_Q_star_product(const SymQTensor& a, const SymQTensor& b);

template<typename A, typename B>
SymQTensor sym_Q_star_product(const Eigen::Tensor<A,3>& a, const Eigen::Tensor<B,3>& b) {
    return sym_Q_star_product(SymQTensor(a.template cast<std::complex<double>>()),
                              SymQTensor(b.template cast<std::complex<double>>()));
}
