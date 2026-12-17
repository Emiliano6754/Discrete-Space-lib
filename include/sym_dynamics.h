#ifndef SYM_DYNAMICS_H
#define SYM_DYNAMICS_H

// Time evolution of symmetrized Q functions and of their generating functions

#include<array>
#include<complex>
#include<concepts>
#include<functional>
#include<type_traits>
#include<Eigen/Dense>
#include<unsupported/Eigen/CXX11/Tensor>
#include "orbit_transforms.h"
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


// Orbit coordinates, their scalings (OrbitScaling, scale_orbits) and the letter conventions are in
// orbit_transforms.h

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

// Functions with a SymQTensor signature also take compact SymFunction<std::complex<double>> storage
// (sym_function.h), which is how they are implemented; the tensor versions convert and call those.
// Functions that create orbit sums return SymFunction, which converts implicitly to SymQTensor.

// Dense reference, O(8^N): for tests only
SymFunction<std::complex<double>> pauli_orbits_from_operator(const Eigen::MatrixXcd &matrix);
// Product operator site^{⊗N} in O(N^3), as sym_Q_product
SymFunction<std::complex<double>> pauli_orbits_product(const Eigen::Matrix2cd &site, unsigned int n_qubits);
// Raw sym Q from raw Pauli orbit sums, through characteristic_symQ (stable: weights <= 1 followed
// by an orthogonal transform)
SymQTensor sym_Q_from_pauli_orbits(const SymQTensor &chi);
SymFunction<std::complex<double>> sym_Q_from_pauli_orbits(const SymFunction<std::complex<double>> &chi);

// i[H, B] from the differential star product of the generating functions (eq. star of the notes,
// which stops at second order since deg f_H = 2). Input and output in the given scaling
SymQTensor pauli_orbits_twisting_heisenberg(const SymQTensor &b, double coupling, OrbitScaling scaling = OrbitScaling::RawSum);
SymFunction<std::complex<double>> pauli_orbits_twisting_heisenberg(const SymFunction<std::complex<double>> &b, double coupling,
                                                                   OrbitScaling scaling = OrbitScaling::RawSum);

// The same generator from collective one-site actions, V(l - r) V(l + r) with l, r the left and right
// multiplications by Z (eq. shift). Used to cross-check the star product form
SymQTensor pauli_orbits_twisting_heisenberg_collective(const SymQTensor &b, double coupling, OrbitScaling scaling = OrbitScaling::RawSum);
SymFunction<std::complex<double>> pauli_orbits_twisting_heisenberg_collective(const SymFunction<std::complex<double>> &b, double coupling,
                                                                              OrbitScaling scaling = OrbitScaling::RawSum);

// Exact state evolution rho -> U rho U^dagger, U = exp(-i t H), for raw Pauli orbit sums. H is diagonal
// in matrix units |a><b|, so each matrix-unit orbit only gains the phase exp(-i t coupling (z_L^2 - z_R^2)).
// The change between Pauli and matrix-unit orbits is orthogonal in normalized coordinates (per letter
// pair, a normalized Kravchuk transform), so the result is accurate for any N and t, without time steps
SymQTensor pauli_orbits_twisting_exact(const SymQTensor &chi, double coupling, double t);
SymFunction<std::complex<double>> pauli_orbits_twisting_exact(const SymFunction<std::complex<double>> &chi, double coupling, double t);

// ---------------------------------------------------------------------------
// Evolutions diagonal in matrix units
// ---------------------------------------------------------------------------
// Converts Pauli orbit sums to matrix-unit orbits (letters |0><0|, |0><1|, |1><1|, |1><0|, i.e. the
// ↑, +, ↓, - of the Ising notes; see orbit_transforms.h), multiplies each orbit by factor(counts) and
// converts back. Every Hamiltonian diagonal in the computational basis acts this way on permutation-
// invariant states: twisting with a pure phase per orbit, and the symmetrized longitudinal Ising chain
// with the averages of the placement phases (ising_dynamics.h). The changes of letters are orthogonal
// in normalized coordinates, with the precision of the guide below
template<class Real>
using MatrixUnitFactor = std::function<std::complex<Real>(OrbitCounts const &)>;
SymQTensor pauli_orbits_matrix_unit_diagonal(const SymQTensor &chi, MatrixUnitFactor<double> const &factor);
SymFunction<std::complex<double>> pauli_orbits_matrix_unit_diagonal(const SymFunction<std::complex<double>> &chi,
                                                                    MatrixUnitFactor<double> const &factor);

// ---------------------------------------------------------------------------
// Collective Hamiltonians
// ---------------------------------------------------------------------------
// H = sum_a linear[a] S_a + sum_ab quadratic[a][b] S_a S_b with S_a = sum_j sigma_a^(j) and the axes
// a = 0, 1, 2 for x, y, z (the sums of Pauli matrices, not spin operators). Constant terms do not
// affect the dynamics. One-axis twisting is quadratic[2][2] = coupling
struct CollectiveHamiltonian {
    std::array<double, 3> linear{};
    std::array<std::array<double, 3>, 3> quadratic{};
};

// i[H, B] on Pauli orbit sums, from collective one-site actions (eq. shift). Input and output in the
// given scaling; raw sums are recommended (see above)
SymQTensor pauli_orbits_collective_heisenberg(const SymQTensor &b, CollectiveHamiltonian const &H,
                                              OrbitScaling scaling = OrbitScaling::RawSum);
SymFunction<std::complex<double>> pauli_orbits_collective_heisenberg(const SymFunction<std::complex<double>> &b, CollectiveHamiltonian const &H,
                                                                     OrbitScaling scaling = OrbitScaling::RawSum);

// One RK4 step of the state equation d rho/dt = -i[H, rho] for Pauli orbit sums in the given scaling.
// The generator's eigenvalues are energy differences, so dt must stay well below 2.8 / (spread of H)
SymQTensor pauli_orbits_rk4_step(const SymQTensor &chi, CollectiveHamiltonian const &H, double dt,
                                 OrbitScaling scaling = OrbitScaling::RawSum);
SymFunction<std::complex<double>> pauli_orbits_rk4_step(const SymFunction<std::complex<double>> &chi, CollectiveHamiltonian const &H,
                                                        double dt, OrbitScaling scaling = OrbitScaling::RawSum);

// ---------------------------------------------------------------------------
// Real Pauli orbits of Hermitian operators in a chosen precision
// ---------------------------------------------------------------------------
// The Pauli orbit sums of a Hermitian operator are real, and so is its sym Q, so these versions carry
// real tensors of the floating type Real (instantiated for double and long double); the precision of
// every intermediate step follows. Pass coupling and t computed in Real as well (e.g. 1.0L / N),
// since the phases reach coupling * t * N^2. Convert the result with .cast<double>() for plotting.
//
// Precision guide for the exact twisting pipeline (pauli_orbits_product_hermitian ->
// pauli_orbits_twisting_exact -> sym_Q_from_pauli_orbits), from |+x>^N, measured against a
// __float128 reference. Errors are max |q - q_ref| / max |q_ref|; they do not depend on t (averages
// over t = 0.3, 0.6, 1.0 t_cat), only on N. Starred rows show the negativity -min q / max q instead,
// which tracks the true error closely wherever both were measured, so it is a good run-time check:
//
//     N      double     long double
//     150    3.4e-7     1.1e-8
//     175*   1.2e-5     2.8e-7
//     200    4.7e-4     3.5e-5
//     225*   9.6e-3     4.8e-4
//     250    6.2e-1     5.8e-2   (both broken)
//
// Long double gains 1 to 1.5 orders of magnitude, about 15-20 more qubits:
//     errors invisible in plots (<~1e-4):  double up to N ~ 190, long double up to N ~ 210
//     marginal (<~1e-2):                   double up to N ~ 225, long double up to N ~ 240
// The errors come from round-off leaking from high-weight Pauli components, which sym Q suppresses by
// 3^(-weight/2), into low-weight ones when the letter pairs are mixed. Both stages need the higher
// precision: in a scratch test with an earlier double implementation, long double only in the evolution
// gained one order of magnitude and only in the conversion nothing. __float128 stays accurate well past
// N = 300 but is about 16x slower than long double (not instantiated here).
//
// Time per frame (evolution + conversion, one thread, including building the Kravchuk tables, which are
// then cached for later frames with the same N; the product state is computed once):
//     N      double     long double
//     100    0.06 s     0.26 s
//     150    0.22 s     1.2 s
//     200    0.61 s     3.7 s
//     250    1.5 s      8.8 s
// so long double costs about 5.5-6x. Use double up to N ~ 190 and long double beyond, up to ~240.
//
// The RK4 generators above (pauli_orbits_twisting_heisenberg) are double only.

// Product operator site^{⊗N} with site Hermitian (throws std::invalid_argument otherwise)
template<std::floating_point Real>
SymFunction<Real> pauli_orbits_product_hermitian(const Eigen::Matrix2cd &site, unsigned int n_qubits);

// Exact twisting evolution of real Pauli orbit sums (see the complex version above). The imaginary part
// that round-off produces is discarded
template<std::floating_point Real>
Eigen::Tensor<Real, 3> pauli_orbits_twisting_exact(const Eigen::Tensor<Real, 3> &chi, std::type_identity_t<Real> coupling,
                                                   std::type_identity_t<Real> t);
template<std::floating_point Real>
SymFunction<Real> pauli_orbits_twisting_exact(const SymFunction<Real> &chi, std::type_identity_t<Real> coupling,
                                              std::type_identity_t<Real> t);

// Raw sym Q from real Pauli orbit sums (as the complex version above)
template<std::floating_point Real>
Eigen::Tensor<Real, 3> sym_Q_from_pauli_orbits(const Eigen::Tensor<Real, 3> &chi);
template<std::floating_point Real>
SymFunction<Real> sym_Q_from_pauli_orbits(const SymFunction<Real> &chi);

// Matrix-unit diagonal evolution of real Pauli orbit sums (see the complex version above). The factor
// must map the counts (a, b, c, d) and (a, d, c, b) to complex conjugates, as every Hermitian evolution
// does, for the result to be real; the imaginary part round-off leaves is discarded
template<std::floating_point Real>
Eigen::Tensor<Real, 3> pauli_orbits_matrix_unit_diagonal(const Eigen::Tensor<Real, 3> &chi, MatrixUnitFactor<Real> const &factor);
template<std::floating_point Real>
SymFunction<Real> pauli_orbits_matrix_unit_diagonal(const SymFunction<Real> &chi, MatrixUnitFactor<Real> const &factor);

#endif
