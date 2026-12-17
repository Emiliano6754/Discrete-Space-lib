#include "sym_dynamics.h"
#include "tetrahedral_frame.h"
#include <cmath>
#include <utility>
#include <vector>
#include <kravchuk.h>

using namespace tetra_detail;

SymQTensor sym_Q_twisting_heisenberg(const SymQTensor& b, double coupling) {
    int N = qubits(b);
    const Matrix& L = frame().zleft;
    // For Hermitian projectors, duals and Z, right multiplication is conj(L).
    auto commutator = collective(b,N,L-L.conjugate());
    return collective(commutator,N,L+L.conjugate())*(imaginary*coupling);
}

SymQTensor sym_Q_pauli_evolution(const SymQTensor& q, unsigned alpha,
                                 unsigned beta, double angle) {
    const int N=qubits(q);
    if (std::bit_width(alpha|beta)>unsigned(N))
        throw std::invalid_argument("Pauli mask extends past the last qubit");
    auto state=operator_from_sym_Q(q);
    const Eigen::Index d=state.rows();
    const std::array<Complex,4> phases{1.,imaginary,-1.,-imaginary};
    const Complex phase=phases[std::popcount(alpha&beta)%4];
    Eigen::VectorXcd amplitude(d);
    for (Eigen::Index j=0; j<d; ++j)
        amplitude[j]=(std::popcount(alpha&unsigned(j))%2 ? -phase : phase);
    // P|j> = amplitude[j] |j xor beta>. This keeps both applications
    // of the same fixed word correlated until after the unitary evolution.
    const double c=std::cos(angle), s=std::sin(angle);
    Eigen::MatrixXcd evolved(d,d);
    for (Eigen::Index row=0; row<d; ++row)
        for (Eigen::Index col=0; col<d; ++col) {
            const Complex left=amplitude[row^beta], right=amplitude[col];
            evolved(row,col)=c*c*state(row,col)
                +s*s*left*right*state(row^beta,col^beta)
                -imaginary*(s*c)*(left*state(row^beta,col)-right*state(row,col^beta));
        }
    return sym_Q_from_operator(std::move(evolved));
}

// ---------------------------------------------------------------------------
// Tetrahedral frame (approach B and the original raw-sum generator)
// ---------------------------------------------------------------------------

namespace {

using Slots = OrbitCounts;

// a!/b! for nearby a, b (exact product of the few factors in between)
long double factorial_ratio(int a, int b) {
    long double ratio = 1;
    for (int i = b + 1; i <= a; ++i) ratio *= i;
    for (int i = a + 1; i <= b; ++i) ratio /= i;
    return ratio;
}

} // namespace

SymQTensor sym_Q_twisting_heisenberg(const SymQTensor &b, double coupling, OrbitScaling scaling) {
    const Matrix &L = frame().zleft;
    // For Hermitian projectors, duals and Z, right multiplication is conj(L)
    auto commutator = collective_action(b, L - L.conjugate(), scaling);
    return collective_action(commutator, L + L.conjugate(), scaling) * (imaginary * coupling);
}

// ---------------------------------------------------------------------------
// Pauli orbits (approach A)
// ---------------------------------------------------------------------------
// Every function works on compact SymFunction storage; the tensor signatures convert and call them.

namespace {
using CF = SymFunction<Complex>;
template<class R> SymFunction<R> compact(Eigen::Tensor<R, 3> const &t) { return SymFunction<R>::from_cube(t); }
} // namespace

CF pauli_orbits_from_operator(const Eigen::MatrixXcd &matrix) {
    const auto d = static_cast<std::size_t>(matrix.rows());
    if (matrix.rows() != matrix.cols() || !std::has_single_bit(d))
        throw std::invalid_argument("operator dimension must be a power of two");
    const int N = std::countr_zero(d);
    CF chi(N);
    const std::array<Complex, 4> phases{1., -imaginary, -1., imaginary}; // (-i)^k
    for (std::size_t gamma = 0; gamma < d; ++gamma) {
        for (std::size_t eta = 0; eta < d; ++eta) {
            // W|j> = (-i)^|γ∧η| (-1)^{γ.(j⊕η)} |j⊕η>, so Tr(A W) = sum_j (...) A(j, j⊕η)
            Complex trace = 0;
            for (std::size_t j = 0; j < d; ++j) {
                const std::size_t col = j ^ eta;
                trace += (std::popcount(gamma & col) % 2 ? -1.0 : 1.0) * matrix(j, col);
            }
            chi(std::popcount(gamma), std::popcount(eta), std::popcount(gamma ^ eta)) += phases[std::popcount(gamma & eta) % 4] * trace;
        }
    }
    return chi;
}

CF pauli_orbits_product(const Eigen::Matrix2cd &site, unsigned int n_qubits) {
    Eigen::Matrix2cd X, Y, Z;
    X << 0, 1, 1, 0;
    Y << 0, -imaginary, imaginary, 0;
    Z << 1, 0, 0, -1;
    // Letters (I, X, Z, Y)
    const std::array<Complex, 4> t{site.trace(), (site * X).trace(), (site * Z).trace(), (site * Y).trace()};
    std::array<Complex, 4> log_t{};
    for (int l = 0; l < 4; ++l) log_t[l] = t[l] == Complex{} ? Complex{} : std::log(t[l]);
    const int N = static_cast<int>(n_qubits);
    CF chi(N);
    for (std::size_t i = 0; i < chi.size(); ++i) {
        const auto s = chi.counts(i);
        Complex log_value = static_cast<double>(log_orbit_multiplicity(N, s));
        bool zero = false;
        for (int l = 0; l < 4 && !zero; ++l) {
            if (!s[l]) continue;
            if (t[l] == Complex{}) zero = true;
            else log_value += static_cast<double>(s[l]) * log_t[l];
        }
        chi[i] = zero ? Complex{} : std::exp(log_value);
    }
    return chi;
}

namespace {

// One monomial operator of the twisting generator: coefficient * v^mult * d^deriv, exponents for (x, y, z)
struct MonomialTerm {
    double coefficient;
    std::array<int, 3> mult;
    std::array<int, 3> deriv;
};

// i(f_H * f - f * f_H) for f_H = c (N + N(N-1) v_z^2) from eq. star with K_ij = δ_ij + i ε_ijk v_k - v_i v_j.
// The series stops at h = 2. Writing K_zj = S_j + i A_j, K_jz = S_j - i A_j with S_j = δ_zj - v_z v_j and
// (A_x, A_y, A_z) = (v_y, -v_x, 0), the result is -4c times the sum of these terms acting on f
std::vector<MonomialTerm> twisting_terms(int N) {
    const double n1 = N - 1.0;
    std::vector<MonomialTerm> terms{
        {n1, {0, 1, 1}, {1, 0, 0}},   // (N-1) v_z v_y d_x
        {-n1, {1, 0, 1}, {0, 1, 0}},  // -(N-1) v_z v_x d_y
        {1, {0, 1, 0}, {1, 0, 1}},    // v_y d_z d_x
        {-1, {1, 0, 0}, {0, 1, 1}},   // -v_x d_z d_y
    };
    for (int j = 0; j < 3; ++j) {
        MonomialTerm t5{-1, {0, 1, 1}, {1, 0, 0}}; // -v_z v_j v_y d_j d_x
        ++t5.mult[j];
        ++t5.deriv[j];
        MonomialTerm t6{1, {1, 0, 1}, {0, 1, 0}};  // +v_z v_j v_x d_j d_y
        ++t6.mult[j];
        ++t6.deriv[j];
        terms.push_back(t5);
        terms.push_back(t6);
    }
    return terms;
}

} // namespace

CF pauli_orbits_twisting_heisenberg(const CF &b, double coupling, OrbitScaling scaling) {
    const int N = b.n_qubits();
    const double gamma = scaling == OrbitScaling::RawSum ? 0.0 : scaling == OrbitScaling::Normalized ? 0.5 : 1.0;
    const auto terms = twisting_terms(N);
    SymSpaceLayout const &layout = b.layout();
    CF out(b.layout_ptr(), CF::Values::Zero(b.size()));
    for (std::size_t i = 0; i < b.size(); ++i) {
        const Complex value = b[i];
        if (value == Complex{}) continue;
        const auto s = layout.counts(i);               // (I, X, Z, Y)
        const std::array<int, 3> nu{s[1], s[3], s[2]}; // Exponents of (v_x, v_y, v_z)
        for (auto const &term : terms) {
            std::array<int, 3> target{};
            long double factor = term.coefficient;
            bool valid = true;
            for (int a = 0; a < 3 && valid; ++a) {
                if (nu[a] < term.deriv[a]) valid = false;
                factor *= factorial_ratio(nu[a], nu[a] - term.deriv[a]); // Falling factorial of the derivative
                target[a] = nu[a] - term.deriv[a] + term.mult[a];
            }
            const int degree = target[0] + target[1] + target[2];
            // Degree N+1 parts cancel between terms exactly; the product has degree <= N
            if (!valid || degree > N) continue;
            const Slots s2{N - degree, target[0], target[2], target[1]};
            if (gamma != 0) {
                // (M_r / M_r')^gamma with M = N! / prod(counts!); gamma is 1/2 or 1
                long double ratio = 1;
                for (int l = 0; l < 4; ++l) ratio *= factorial_ratio(s2[l], s[l]);
                factor *= gamma == 1 ? ratio : std::sqrt(ratio);
            }
            out[layout.index(s2)] += static_cast<double>(factor) * value;
        }
    }
    out *= Complex(-4 * coupling);
    return out;
}

CF pauli_orbits_twisting_heisenberg_collective(const CF &b, double coupling, OrbitScaling scaling) {
    const Matrix left = pauli_left_multiplication(2), right = pauli_right_multiplication(2);
    // i c (V(l)^2 - V(r)^2) = i c V(l - r) V(l + r), since left and right multiplications commute
    CF out = collective_action(collective_action(b, left + right, scaling), left - right, scaling);
    out *= imaginary * coupling;
    return out;
}

SymQTensor pauli_orbits_twisting_heisenberg(const SymQTensor &b, double coupling, OrbitScaling scaling) {
    return pauli_orbits_twisting_heisenberg(compact(b), coupling, scaling).to_cube();
}

SymQTensor pauli_orbits_twisting_heisenberg_collective(const SymQTensor &b, double coupling, OrbitScaling scaling) {
    return pauli_orbits_twisting_heisenberg_collective(compact(b), coupling, scaling).to_cube();
}

// ---------------------------------------------------------------------------
// Collective Hamiltonians
// ---------------------------------------------------------------------------

CF pauli_orbits_collective_heisenberg(const CF &b, CollectiveHamiltonian const &H, OrbitScaling scaling) {
    CF out(b.layout_ptr(), CF::Values::Zero(b.size()));
    std::array<Matrix, 3> left, right;
    for (int a = 0; a < 3; ++a) {
        left[a] = pauli_left_multiplication(a);
        right[a] = pauli_right_multiplication(a);
    }
    for (int a = 0; a < 3; ++a) {
        // i c [S_a, B] = i c V(l_a - r_a) B
        if (H.linear[a] != 0) out += collective_action(b, left[a] - right[a], scaling) * (imaginary * H.linear[a]);
    }
    for (int a = 0; a < 3; ++a) {
        for (int c = 0; c < 3; ++c) {
            const double q = H.quadratic[a][c];
            if (q == 0) continue;
            if (a == c) {
                // S_a^2 B - B S_a^2 = V(l_a - r_a) V(l_a + r_a) B, since left and right actions commute
                out += collective_action(collective_action(b, left[a] + right[a], scaling), left[a] - right[a], scaling) * (imaginary * q);
            } else {
                // S_a S_c B - B S_a S_c = V(l_a) V(l_c) B - V(r_c) V(r_a) B
                const CF lhs = collective_action(collective_action(b, left[c], scaling), left[a], scaling);
                const CF rhs = collective_action(collective_action(b, right[a], scaling), right[c], scaling);
                out += (lhs - rhs) * (imaginary * q);
            }
        }
    }
    return out;
}

CF pauli_orbits_rk4_step(const CF &chi, CollectiveHamiltonian const &H, double dt, OrbitScaling scaling) {
    // State equation: the Heisenberg generator of -H
    CollectiveHamiltonian minus = H;
    for (int a = 0; a < 3; ++a) {
        minus.linear[a] = -H.linear[a];
        for (int c = 0; c < 3; ++c) minus.quadratic[a][c] = -H.quadratic[a][c];
    }
    auto rhs = [&](CF const &v) { return pauli_orbits_collective_heisenberg(v, minus, scaling); };
    const Complex h = dt;
    const CF k1 = rhs(chi);
    const CF k2 = rhs(chi + k1 * (h / 2.0));
    const CF k3 = rhs(chi + k2 * (h / 2.0));
    const CF k4 = rhs(chi + k3 * h);
    return chi + (k1 + k2 * Complex(2) + k3 * Complex(2) + k4) * (h / 6.0);
}

SymQTensor pauli_orbits_collective_heisenberg(const SymQTensor &b, CollectiveHamiltonian const &H, OrbitScaling scaling) {
    return pauli_orbits_collective_heisenberg(compact(b), H, scaling).to_cube();
}

SymQTensor pauli_orbits_rk4_step(const SymQTensor &chi, CollectiveHamiltonian const &H, double dt, OrbitScaling scaling) {
    return pauli_orbits_rk4_step(compact(chi), H, dt, scaling).to_cube();
}

// ---------------------------------------------------------------------------
// Evolutions diagonal in matrix units, and the conversion to sym Q
// ---------------------------------------------------------------------------
// Both cores work on normalized orbit coordinates, as separate real functions so that the floating type
// can be chosen. Every change of letters is then an orthogonal normalized Kravchuk transform.

namespace {

// Pauli (I, X, Z, Y) -> matrix units: (00, 11) = (I + Z, I - Z) and (01, 10) = (X - iY, X + iY), both
// sqrt2 (1,1;1,-1)/sqrt2 applied to (I, Z) and (X, -iY). The sqrt2 factors cancel on the way back.
// Slots keep their position while their letters change: (I, X, Z, Y) -> (00, 01, 11, 10)
template<class Real>
void matrix_unit_diagonal_core(SymFunction<Real> &re, SymFunction<Real> &im, MatrixUnitFactor<Real> const &factor) {
    SymSpaceLayout const &layout = re.layout();
    const std::size_t n_points = re.size();
    auto phase_y = [&](int sign) { // Multiply by (sign i)^(count in slot 3)
        for (std::size_t i = 0; i < n_points; ++i) {
            const int turns = layout.counts(i)[3] % 4;
            for (int r = 0; r < turns; ++r) {
                const Real a = re[i], b = im[i];
                re[i] = -sign * b;
                im[i] = sign * a;
            }
        }
    };
    phase_y(-1);
    for (auto *a : {&re, &im}) { apply_letter_pair_hadamard(*a, 0, 2); apply_letter_pair_hadamard(*a, 1, 3); }
    for (std::size_t i = 0; i < n_points; ++i) {
        const std::complex<Real> f = factor(layout.counts(i));
        const Real a = re[i], b = im[i];
        re[i] = a * f.real() - b * f.imag();
        im[i] = a * f.imag() + b * f.real();
    }
    // Back: the normalized pair transforms are involutions
    for (auto *a : {&re, &im}) { apply_letter_pair_hadamard(*a, 1, 3); apply_letter_pair_hadamard(*a, 0, 2); }
    phase_y(1);
}

// Raw Pauli orbit sums -> raw sym Q, as characteristic_symQ: weights 3^(-weight/2), then gmnk_transform
template<class Real>
SymFunction<Real> pauli_to_sym_Q_core(SymFunction<Real> chi) {
    const int N = chi.n_qubits();
    std::vector<Real> weight(N + 1);
    weight[0] = 1;
    const Real inv_sqrt3 = Real(1) / std::sqrt(Real(3));
    for (int w = 1; w <= N; ++w) weight[w] = weight[w - 1] * inv_sqrt3;
    for (std::size_t i = 0; i < chi.size(); ++i) {
        const auto s = chi.counts(i);
        chi[i] *= weight[s[1] + s[2] + s[3]];
    }
    return gmnk_transform(chi, true);
}

// Phase of twisting, exp(-i t c (z_L^2 - z_R^2)) on matrix-unit counts (00, 01, 11, 10)
template<class Real>
MatrixUnitFactor<Real> twisting_factor(Real coupling, Real t) {
    return [coupling, t](OrbitCounts const &s) {
        const Real z_left = Real((s[0] + s[1]) - (s[2] + s[3]));
        const Real z_right = Real((s[0] + s[3]) - (s[1] + s[2]));
        return std::polar(Real(1), -coupling * t * (z_left * z_left - z_right * z_right));
    };
}

} // namespace

CF pauli_orbits_matrix_unit_diagonal(const CF &chi, MatrixUnitFactor<double> const &factor) {
    SymFunction<double> re = scale_orbits(chi.real(), OrbitScaling::Normalized);
    SymFunction<double> im = scale_orbits(chi.imag(), OrbitScaling::Normalized);
    matrix_unit_diagonal_core(re, im, factor);
    re = unscale_orbits(re, OrbitScaling::Normalized);
    im = unscale_orbits(im, OrbitScaling::Normalized);
    CF out(chi.layout_ptr(), CF::Values::Zero(chi.size()));
    out.values().real() = re.values();
    out.values().imag() = im.values();
    return out;
}

CF pauli_orbits_twisting_exact(const CF &chi, double coupling, double t) {
    return pauli_orbits_matrix_unit_diagonal(chi, twisting_factor(coupling, t));
}

CF sym_Q_from_pauli_orbits(const CF &chi) {
    const auto q_re = pauli_to_sym_Q_core(chi.real());
    const auto q_im = pauli_to_sym_Q_core(chi.imag());
    CF q(chi.layout_ptr(), CF::Values::Zero(chi.size()));
    q.values().real() = q_re.values();
    q.values().imag() = q_im.values();
    return q;
}

SymQTensor pauli_orbits_matrix_unit_diagonal(const SymQTensor &chi, MatrixUnitFactor<double> const &factor) {
    return pauli_orbits_matrix_unit_diagonal(compact(chi), factor).to_cube();
}

SymQTensor pauli_orbits_twisting_exact(const SymQTensor &chi, double coupling, double t) {
    return pauli_orbits_twisting_exact(compact(chi), coupling, t).to_cube();
}

SymQTensor sym_Q_from_pauli_orbits(const SymQTensor &chi) {
    return sym_Q_from_pauli_orbits(compact(chi)).to_cube();
}

template<std::floating_point Real>
SymFunction<Real> pauli_orbits_product_hermitian(const Eigen::Matrix2cd &site, unsigned int n_qubits) {
    if ((site - site.adjoint()).norm() > 1e-12 * std::max(1.0, site.norm()))
        throw std::invalid_argument("pauli_orbits_product_hermitian: the site operator is not Hermitian");
    Eigen::Matrix2cd X, Y, Z;
    X << 0, 1, 1, 0;
    Y << 0, -imaginary, imaginary, 0;
    Z << 1, 0, 0, -1;
    // Letters (I, X, Z, Y); real for a Hermitian site, possibly negative, so carry signs separately
    const std::array<double, 4> t{site.trace().real(), (site * X).trace().real(), (site * Z).trace().real(), (site * Y).trace().real()};
    const int N = static_cast<int>(n_qubits);
    SymFunction<Real> chi(N);
    for (std::size_t i = 0; i < chi.size(); ++i) {
        const auto s = chi.counts(i);
        long double log_value = log_orbit_multiplicity(N, s);
        int sign = 1;
        bool zero = false;
        for (int l = 0; l < 4 && !zero; ++l) {
            if (!s[l]) continue;
            if (t[l] == 0) { zero = true; continue; }
            log_value += s[l] * std::log(std::abs(static_cast<long double>(t[l])));
            if (t[l] < 0 && s[l] % 2) sign = -sign;
        }
        chi[i] = zero ? Real(0) : Real(sign * std::exp(log_value));
    }
    return chi;
}

template<std::floating_point Real>
SymFunction<Real> pauli_orbits_matrix_unit_diagonal(const SymFunction<Real> &chi, MatrixUnitFactor<Real> const &factor) {
    SymFunction<Real> re = scale_orbits(chi, OrbitScaling::Normalized);
    SymFunction<Real> im(chi.layout_ptr(), SymFunction<Real>::Values::Zero(chi.size()));
    matrix_unit_diagonal_core(re, im, factor);
    return unscale_orbits(re, OrbitScaling::Normalized);
}

template<std::floating_point Real>
SymFunction<Real> pauli_orbits_twisting_exact(const SymFunction<Real> &chi, std::type_identity_t<Real> coupling, std::type_identity_t<Real> t) {
    return pauli_orbits_matrix_unit_diagonal<Real>(chi, twisting_factor<Real>(coupling, t));
}

template<std::floating_point Real>
SymFunction<Real> sym_Q_from_pauli_orbits(const SymFunction<Real> &chi) {
    return pauli_to_sym_Q_core(chi);
}

template<std::floating_point Real>
Eigen::Tensor<Real, 3> pauli_orbits_matrix_unit_diagonal(const Eigen::Tensor<Real, 3> &chi, MatrixUnitFactor<Real> const &factor) {
    return pauli_orbits_matrix_unit_diagonal<Real>(compact(chi), factor).to_cube();
}

template<std::floating_point Real>
Eigen::Tensor<Real, 3> pauli_orbits_twisting_exact(const Eigen::Tensor<Real, 3> &chi, std::type_identity_t<Real> coupling,
                                                   std::type_identity_t<Real> t) {
    return pauli_orbits_twisting_exact<Real>(compact(chi), coupling, t).to_cube();
}

template<std::floating_point Real>
Eigen::Tensor<Real, 3> sym_Q_from_pauli_orbits(const Eigen::Tensor<Real, 3> &chi) {
    return sym_Q_from_pauli_orbits<Real>(compact(chi)).to_cube();
}

#define SYM_DYNAMICS_INSTANTIATE(R)                                                                                          \
    template SymFunction<R> pauli_orbits_product_hermitian<R>(const Eigen::Matrix2cd &, unsigned int);                     \
    template SymFunction<R> pauli_orbits_matrix_unit_diagonal<R>(const SymFunction<R> &, MatrixUnitFactor<R> const &);    \
    template SymFunction<R> pauli_orbits_twisting_exact<R>(const SymFunction<R> &, R, R);                                  \
    template SymFunction<R> sym_Q_from_pauli_orbits<R>(const SymFunction<R> &);                                            \
    template Eigen::Tensor<R, 3> pauli_orbits_matrix_unit_diagonal<R>(const Eigen::Tensor<R, 3> &, MatrixUnitFactor<R> const &); \
    template Eigen::Tensor<R, 3> pauli_orbits_twisting_exact<R>(const Eigen::Tensor<R, 3> &, R, R);                        \
    template Eigen::Tensor<R, 3> sym_Q_from_pauli_orbits<R>(const Eigen::Tensor<R, 3> &);
SYM_DYNAMICS_INSTANTIATE(double)
SYM_DYNAMICS_INSTANTIATE(long double)
#undef SYM_DYNAMICS_INSTANTIATE
