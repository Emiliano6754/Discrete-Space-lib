#ifndef ISING_DYNAMICS_H
#define ISING_DYNAMICS_H

// Symmetrized dynamics of Ising chains (analytical_results/ising_symmetrization.tex and
// ising_nonuniform_fields.tex), for permutation-invariant states such as product states:
//
//     H = - sum_j (g_j X_j + h_j Z_j) - sum_bonds J_jk Z_j Z_k,   hbar = 1,
//
// on an open chain (bonds (j, j+1)) or a ring (plus the bond (N, 1)). Two symmetrized evolutions:
//
// Projected, T(t) = P e^{tL} P (longitudinal fields only, g = 0): the exact evolution followed by the
//   permutation average. In matrix units (the letters ↑, +, ↓, - of the notes) every symmetric mode is
//   multiplied by the average A_n(t) of the phases of its placements (eq. phase), computed for the
//   chain with the transfer recurrence (eq. transfer) in O(N^4) per time, four times that for a ring.
//   It depends on the full field and bond profiles.
//
// Averaged, e^{t PLP}: the generator symmetrized first, i.e. the evolution under the collective
//   Hamiltonian PH = -g S_x - h S_z - J (S_z^2 - N) / 2 with the means g, h of the fields and J of the
//   bonds over all N(N-1)/2 pairs (S_a = sum_j sigma_a^(j)). Exact phases when the mean transverse field
//   vanishes (eq. meanfreq); otherwise RK4 with pauli_orbits_rk4_step and ising_averaged_hamiltonian.
//
// The two differ from second order in t by the leak P L (1 - P) L P (eq. leak); they agree only for
// permutation-invariant Hamiltonians. The exact evolution with transverse fields does not reduce.
// The projected and averaged functions share the Pauli <-> matrix-unit transforms of the exact
// twisting, with the precision guide of sym_dynamics.h (double up to N ~ 190, long double up to ~240).

#include<complex>
#include<concepts>
#include<cstdint>
#include<string>
#include<type_traits>
#include<vector>
#include<Eigen/Dense>
#include<unsupported/Eigen/CXX11/Tensor>
#include "sym_dynamics.h"

struct IsingChain {
    unsigned int n_qubits = 0;
    bool ring = false;
    std::vector<double> h; // Longitudinal fields, one per site
    std::vector<double> g; // Transverse fields, one per site
    std::vector<double> J; // Bonds J_j = J_{j,j+1}: N - 1 for an open chain, N for a ring (J_N = J_{N,1})

    // Throws std::invalid_argument for inconsistent sizes (a ring needs N >= 3)
    void validate() const;
    bool longitudinal() const; // Every g_j is zero
    double mean_h() const;
    double mean_g() const;
    double mean_J() const;     // Sum of the bonds over the N(N-1)/2 pairs, as in eq. means
    std::string describe() const;

    static IsingChain uniform(unsigned int n_qubits, bool ring, double J, double h, double g = 0);
    // h_j = h0 + (-1)^j dh, the example of the notes
    static IsingChain alternating(unsigned int n_qubits, bool ring, double J, double h0, double dh, double g = 0);
    // h_j uniform in [h_mean - h_spread, h_mean + h_spread]
    static IsingChain disordered(unsigned int n_qubits, bool ring, double J, double h_mean, double h_spread, double g,
                                 std::uint64_t seed);
    // Open chain with a longitudinal field on the first site only
    static IsingChain end_field(unsigned int n_qubits, double J, double h1, double g = 0);
};

// Averages A_n(t) of the placement phases exp(i omega_s t) over each orbit (Heisenberg convention, eq.
// phase), on the orbits of the matrix-unit counts (n_↑, n_+, n_↓, n_-) (at_counts). Requires g = 0
template<std::floating_point Real>
SymFunction<std::complex<Real>> ising_phase_averages(const IsingChain &chain, std::type_identity_t<Real> t);

// Projected state evolution P e^{-iHt} rho e^{iHt} P of a permutation-invariant state, on its real
// Pauli orbit sums (pauli_orbits_product_hermitian). Requires g = 0
template<std::floating_point Real>
SymFunction<Real> pauli_orbits_ising_projected(const SymFunction<Real> &chi, const IsingChain &chain, std::type_identity_t<Real> t);
template<std::floating_point Real> // Cube tensor version (converts)
Eigen::Tensor<Real, 3> pauli_orbits_ising_projected(const Eigen::Tensor<Real, 3> &chi, const IsingChain &chain,
                                                    std::type_identity_t<Real> t);

// The collective Hamiltonian PH of the averaged evolution
CollectiveHamiltonian ising_averaged_hamiltonian(const IsingChain &chain);

// Averaged state evolution with exact phases exp(-i omega_n t), omega_n = 2 R_n (h + J Z_n), R_n = n_- - n_+,
// Z_n = n_↑ - n_↓ (eq. meanfreq for states). Requires a vanishing mean transverse field; otherwise use
// pauli_orbits_rk4_step with ising_averaged_hamiltonian
template<std::floating_point Real>
SymFunction<Real> pauli_orbits_ising_averaged(const SymFunction<Real> &chi, const IsingChain &chain, std::type_identity_t<Real> t);
template<std::floating_point Real> // Cube tensor version (converts)
Eigen::Tensor<Real, 3> pauli_orbits_ising_averaged(const Eigen::Tensor<Real, 3> &chi, const IsingChain &chain,
                                                   std::type_identity_t<Real> t);

#endif
