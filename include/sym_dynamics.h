#ifndef SYM_DYNAMICS_H
#define SYM_DYNAMICS_H

// Time evolution of symmetrized Q functions and of their generating functions

#include<complex>
#include<Eigen/Dense>
#include<unsupported/Eigen/CXX11/Tensor>
#include "sym_Q.h"

// i[H,B] in raw orbit sums (the layout of get_symQ), H = coupling * (sum_j Z_j)^2, hbar = 1.
// Negate for the state equation. Uses two collective one-site actions.
SymQTensor sym_Q_twisting_heisenberg(const SymQTensor& b, double coupling);

// Exact projected state after a single uninterrupted evolution from the
// invariant state encoded by q. U = exp(-i angle P), P = (-i)^popcount(alpha&beta)
// Z^alpha X^beta (Hermitian). Reapplying this map twirls between intervals.
// Uses the same dense workspace as reconstruction.
SymQTensor sym_Q_pauli_evolution(const SymQTensor& q, unsigned alpha,
                                 unsigned beta, double angle);

// ---------------------------------------------------------------------------
// Orbit coordinates
// ---------------------------------------------------------------------------
// Functions on the symmetric space are stored by orbit r (four letter counts, indexed by (m, n, k) as in
// get_symQ). The raw value is an orbit sum; dividing by a power of the orbit size M_r gives the other
// scalings. Normalized coordinates are orthonormal for the Hilbert-Schmidt product (Σ_r |A_r|^2 / M_r),
// so unitary evolution is norm preserving in them. Means are the common value on every labelled string
enum class OrbitScaling {
    RawSum,     // A_r
    Normalized, // A_r / sqrt(M_r)
    Mean,       // A_r / M_r
};

// Converts raw orbit sums to the given scaling and back. Padding is returned as zero
SymQTensor scale_orbits(const SymQTensor &raw, OrbitScaling scaling);
SymQTensor unscale_orbits(const SymQTensor &scaled, OrbitScaling scaling);

// ---------------------------------------------------------------------------
// One-axis twisting, H = coupling * (sum_j Z_j)^2 (hbar = 1)
// ---------------------------------------------------------------------------
// All generators below return the Heisenberg derivative i[H, B]; negate (or use coupling -> -coupling)
// for the state equation d rho / dt = -i[H, rho].
//
// Recommended for time stepping: the generating function in raw Pauli orbit sums,
// pauli_orbits_twisting_heisenberg with its default scaling, converting to sym Q only for output with
// sym_Q_from_pauli_orbits. In compare_twisting (RK4, dt = 0.5/N, |+x>^N to t_cat) it stays at the RK4
// truncation level (3.5e-6 at N = 80), while every tetrahedral-frame generator, in any scaling, loses
// accuracy from N ~ 50 and diverges by N ~ 60: the non-orthogonal tetrahedral frame amplifies round-off.
// Normalized Pauli coordinates are equally accurate but slower. For this Hamiltonian,
// pauli_orbits_twisting_exact avoids time steps altogether.

// Tetrahedral Q frame with any scaling: input and output in that scaling. RawSum is
// sym_Q_twisting_heisenberg. Kept for comparison: not accurate for time stepping beyond N ~ 50
SymQTensor sym_Q_twisting_heisenberg(const SymQTensor &b, double coupling, OrbitScaling scaling);

// Pauli orbit sums (the generating function f_B of the notes, in the Hermitian Pauli basis):
// chi(p, q, r) = sum of Tr(B W) over the Hermitian Pauli words W = (-i)^|γ∧η| Z^γ X^η with Z weight
// p = |γ|, X weight q = |η| and r = |γ+η|. This is the characteristic function layout of graph_state

// Dense reference, O(8^N): for tests only
SymQTensor pauli_orbits_from_operator(const Eigen::MatrixXcd &matrix);
// Product operator site^{⊗N} in O(N^3), as sym_Q_product
SymQTensor pauli_orbits_product(const Eigen::Matrix2cd &site, unsigned int n_qubits);
// Raw sym Q from raw Pauli orbit sums, through characteristic_symQ (stable: weights <= 1 followed
// by an orthogonal transform)
SymQTensor sym_Q_from_pauli_orbits(const SymQTensor &chi);

// i[H, B] from the differential star product of the generating functions (eq. star of the notes,
// which stops at second order since deg f_H = 2). Input and output in the given scaling
SymQTensor pauli_orbits_twisting_heisenberg(const SymQTensor &b, double coupling, OrbitScaling scaling = OrbitScaling::RawSum);

// The same generator from collective one-site actions, V(l - r) V(l + r) with l, r the left and right
// multiplications by Z (eq. shift). Used to cross-check the star product form
SymQTensor pauli_orbits_twisting_heisenberg_collective(const SymQTensor &b, double coupling, OrbitScaling scaling = OrbitScaling::RawSum);

// Exact state evolution rho -> U rho U^dagger, U = exp(-i t H), for raw Pauli orbit sums. H is diagonal
// in matrix units |a><b|, so each matrix-unit orbit only gains the phase exp(-i t coupling (z_L^2 - z_R^2)).
// The change between Pauli and matrix-unit orbits is orthogonal in normalized coordinates (per letter
// pair, a normalized Kravchuk transform), so the result is accurate for any N and t, without time steps
SymQTensor pauli_orbits_twisting_exact(const SymQTensor &chi, double coupling, double t);

#endif
