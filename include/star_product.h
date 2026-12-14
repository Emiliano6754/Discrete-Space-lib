#pragma once

#include <complex>
#include <Eigen/Core>
#include <unsupported/Eigen/CXX11/Tensor>

using SymQTensor = Eigen::Tensor<std::complex<double>, 3>;

// Raw orbit sums in the (m,n,k) layout of get_symQ. The product represents
// S(A) S(B), where S averages site permutations. Padding is ignored and
// returned as zero. Equal cubic shapes with side N+1 are required.
SymQTensor sym_Q_star_product(const SymQTensor& a, const SymQTensor& b);

// i[H,B] in the same coordinates, H = coupling * (sum_j Z_j)^2, hbar = 1.
// Negate for the state equation. Uses two collective one-site actions.
SymQTensor sym_Q_twisting_heisenberg(const SymQTensor& b, double coupling);

template<typename A, typename B>
SymQTensor sym_Q_star_product(const Eigen::Tensor<A,3>& a, const Eigen::Tensor<B,3>& b) {
    return sym_Q_star_product(SymQTensor(a.template cast<std::complex<double>>()),
                              SymQTensor(b.template cast<std::complex<double>>()));
}

// Convert an arbitrary 2^N-square operator to raw orbit sums. Inverting the
// grid reconstructs its site-permutation average. Both use a dense workspace
// of O(4^N) and O(N 4^N) time; entries may be complex.
SymQTensor sym_Q_from_operator(Eigen::MatrixXcd matrix);
Eigen::MatrixXcd operator_from_sym_Q(const SymQTensor& q);

// Exact projected state after a single uninterrupted evolution from the
// invariant state encoded by q. U = exp(-i angle P), P = (-i)^popcount(alpha&beta)
// Z^alpha X^beta (Hermitian). Reapplying this map twirls between intervals.
// Uses the same dense workspace as reconstruction.
SymQTensor sym_Q_pauli_evolution(const SymQTensor& q, unsigned alpha,
                                 unsigned beta, double angle);
