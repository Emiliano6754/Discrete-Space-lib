#ifndef ORBIT_TRANSFORMS_H
#define ORBIT_TRANSFORMS_H

// Tools for permutation-invariant operators stored by orbits of their local letters.
//
// Conventions
// -----------
// A word over a four-letter local basis is grouped into orbits by its letter counts
// r = (r_0, r_1, r_2, r_3), |r| = N. Orbits are stored in an (N+1)^3 tensor at the grid index
//     (m, n, k) = (r_2 + r_3, r_1 + r_3, r_1 + r_2),
// the layout of get_symQ; entries outside the valid triples are padding (zero). The letter order of
// each basis is fixed by this map:
//     tetrahedral samples  (a, b) = 00, 01, 10, 11, with m = |α|, n = |β|, k = |α+β| (get_symQ)
//     Pauli letters        I, X, Z, Y: (p, q, r) = (Z weight, X weight, |γ+η|) of Z^γ X^η
//                          (the characteristic function layout; see pauli_orbits_from_operator)
//     matrix units         |0><0|, |0><1|, |1><1|, |1><0|, which are the letters ↑, +, ↓, - of the
//                          Ising notes: the generating function of |i><j| is (1+z)/2, (x+iy)/2,
//                          (1-z)/2 and (x-iy)/2 respectively
// The orbit size is M_r = N! / prod_a r_a!. An orbit tensor holds orbit sums A_r (raw), or a scaled
// version (OrbitScaling). In normalized coordinates A_r / sqrt(M_r) the Hilbert-Schmidt product is the
// plain dot product, so any local unitary change of basis acts unitarily on them; the letter-pair
// transforms below require normalized coordinates.

#include<array>
#include<complex>
#include<concepts>
#include<vector>
#include<Eigen/Dense>
#include<unsupported/Eigen/CXX11/Tensor>

#include "sym_function.h" // OrbitCounts, SymFunction

// Orbit tensors of complex operators (same type as SymQTensor in sym_Q.h)
using OrbitTensor = Eigen::Tensor<std::complex<double>, 3>;

// Letter counts of the orbit at grid index (m, n, k), and back
OrbitCounts orbit_counts(int n_qubits, int m, int n, int k);
std::array<int, 3> orbit_grid_index(OrbitCounts const &counts);

// log M_r, from cached log-factorials in long double
long double log_orbit_multiplicity(int n_qubits, OrbitCounts const &counts);
// sqrt(M_r) as a product of cached square roots of factorials (no exp per orbit), in long double
long double orbit_sqrt_multiplicity(int n_qubits, OrbitCounts const &counts);

// Number of qubits of an orbit tensor; throws std::invalid_argument unless its shape is (N+1)^3
int orbit_tensor_qubits(std::array<Eigen::Index, 3> const &dimensions);

enum class OrbitScaling {
    RawSum,     // A_r
    Normalized, // A_r / sqrt(M_r)
    Mean,       // A_r / M_r, the common value of every labelled word in the orbit
};

// Converts raw orbit sums to the given scaling and back. Padding is returned as zero
OrbitTensor scale_orbits(const OrbitTensor &raw, OrbitScaling scaling);
OrbitTensor unscale_orbits(const OrbitTensor &scaled, OrbitScaling scaling);
template<std::floating_point Real>
Eigen::Tensor<Real, 3> scale_orbits(const Eigen::Tensor<Real, 3> &raw, OrbitScaling scaling);
template<std::floating_point Real>
Eigen::Tensor<Real, 3> unscale_orbits(const Eigen::Tensor<Real, 3> &scaled, OrbitScaling scaling);
// Compact versions (SymFunction, sym_function.h); the tensor versions convert and call these. T is double,
// long double or their std::complex
template<class T>
SymFunction<T> scale_orbits(const SymFunction<T> &raw, OrbitScaling scaling);
template<class T>
SymFunction<T> unscale_orbits(const SymFunction<T> &scaled, OrbitScaling scaling);

// ---------------------------------------------------------------------------
// Collective one-site actions
// ---------------------------------------------------------------------------
// V(E) = sum_ab E(a,b) x_a d_b (eq. shift of the generating function notes): applies the local linear
// map E (entries (destination letter, source letter)) at one site, summed over the N sites. With E the
// left or right multiplication by a local operator, V(E) is the multiplication by its collective sum.
// Input and output in the given scaling
OrbitTensor collective_action(const OrbitTensor &orbits, const Eigen::Matrix4cd &E, OrbitScaling scaling = OrbitScaling::RawSum);
SymFunction<std::complex<double>> collective_action(const SymFunction<std::complex<double>> &orbits, const Eigen::Matrix4cd &E,
                                                    OrbitScaling scaling = OrbitScaling::RawSum);

// Left and right multiplication by the Pauli matrix of axis 0, 1, 2 (X, Y, Z) on the Pauli letters
// (I, X, Z, Y), entries (destination, source). For example sigma_z X = iY gives left(2)(Y, X) = i
Eigen::Matrix4cd pauli_left_multiplication(int axis);
Eigen::Matrix4cd pauli_right_multiplication(int axis);

// ---------------------------------------------------------------------------
// Letter-pair transforms
// ---------------------------------------------------------------------------
// A local change of basis that only mixes the letters first and second by the 2x2 matrix M (new
// coefficients (c_first, c_second) = M (c_first, c_second), other letters untouched) acts on the orbits
// with fixed counts of the other two letters by the symmetric powers of M: on normalized coordinates
// these are the Fock representations of M (Wigner D-matrices for unitary M), and the total count K of
// the pair is conserved.

// Symmetric powers of M for K = 0..max_total, as (K+1)x(K+1) matrices indexed by the count of the
// second letter (output, input). Built with a Risbo-type recursion, Sym^K(M) as the restriction of
// Sym^{K-1}(M) (x) M, whose weights are at most one: O(max_total^3), stable for unitary M
template<class Scalar>
std::vector<Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>>
letter_pair_symmetric_powers(const Eigen::Matrix<Scalar, 2, 2> &M, int max_total);

// Applies M to the letter pair (first, second) of normalized orbit coordinates, in place. Scalar is
// double, long double or their std::complex; a real tensor requires a real M
template<class Scalar>
void apply_letter_pair_transform(Eigen::Tensor<Scalar, 3> &normalized_orbits, int first, int second,
                                 const Eigen::Matrix<Scalar, 2, 2> &M);

// The same for the normalized Hadamard (1, 1; 1, -1) / sqrt2, whose symmetric powers are the
// normalized Kravchuk matrices of normalized_kravchuk_table (computed in long double and cached per
// N). This is the path the precision guide of sym_dynamics.h was measured on
template<class Scalar>
void apply_letter_pair_hadamard(Eigen::Tensor<Scalar, 3> &normalized_orbits, int first, int second);

// Compact versions (the tensor versions above convert and call these)
template<class Scalar>
void apply_letter_pair_transform(SymFunction<Scalar> &normalized_orbits, int first, int second,
                                 const Eigen::Matrix<Scalar, 2, 2> &M);
template<class Scalar>
void apply_letter_pair_hadamard(SymFunction<Scalar> &normalized_orbits, int first, int second);

#endif
