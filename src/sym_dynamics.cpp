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
// Orbit coordinates
// ---------------------------------------------------------------------------

namespace {

using Slots = std::array<int, 4>;

// Grid index of four letter counts, inverse of tetra_detail::counts: letters 1 and 3 add to n, 2 and 3 to
// m, 1 and 2 to k. For Pauli orbits the letters are (I, X, Z, Y); for tetrahedral samples (00, 01, 10, 11)
std::array<int, 3> grid_index(Slots const &s) {
    return {s[2] + s[3], s[1] + s[3], s[1] + s[2]};
}

long double log_multiplicity(int N, Slots const &s) {
    long double value = std::lgamma(static_cast<long double>(N) + 1);
    for (int c : s) {
        value -= std::lgamma(static_cast<long double>(c) + 1);
    }
    return value;
}

double scaling_exponent(OrbitScaling scaling) {
    switch (scaling) {
        case OrbitScaling::RawSum:     return 0;
        case OrbitScaling::Normalized: return 0.5;
        case OrbitScaling::Mean:       return 1;
    }
    return 0;
}

// a!/b! for nearby a, b (exact product of the few factors in between)
long double factorial_ratio(int a, int b) {
    long double ratio = 1;
    for (int i = b + 1; i <= a; ++i) ratio *= i;
    for (int i = a + 1; i <= b; ++i) ratio /= i;
    return ratio;
}

// Collective one-site action sum_ab E(a,b) x_a d_b (eq. shift) on orbit coordinates scaled by M^-gamma.
// In raw sums a move b -> a has weight r_b; scaling multiplies it by (M_r / M_r')^gamma = ((r_a+1)/r_b)^gamma
SymQTensor collective_scaled(const SymQTensor &in, int N, const Matrix &E, double gamma) {
    SymQTensor out(in.dimensions());
    out.setZero();
    sym_space_loop(N, [&](int m, int n, int k) {
        const auto r = counts(N, m, n, k);
        const Complex value = in(m, n, k);
        if (value == Complex{}) return;
        for (int b = 0; b < 4; ++b) {
            if (!r[b]) continue;
            for (int a = 0; a < 4; ++a) {
                if (E(a, b) == Complex{}) continue;
                // gamma is 0, 1/2 or 1: avoid pow in the inner loop
                double weight = r[b];
                if (a != b) {
                    if (gamma == 0.5) weight = std::sqrt(r[b] * (r[a] + 1.0));
                    else if (gamma == 1) weight = r[a] + 1.0;
                }
                Slots target = r;
                --target[b];
                ++target[a];
                const auto [m2, n2, k2] = grid_index(target);
                out(m2, n2, k2) += E(a, b) * weight * value;
            }
        }
    });
    return out;
}

} // namespace

SymQTensor scale_orbits(const SymQTensor &raw, OrbitScaling scaling) {
    const int N = qubits(raw);
    const double gamma = scaling_exponent(scaling);
    SymQTensor out(raw.dimensions());
    out.setZero();
    sym_space_loop(N, [&](int m, int n, int k) {
        out(m, n, k) = raw(m, n, k) * static_cast<double>(std::exp(-gamma * log_multiplicity(N, counts(N, m, n, k))));
    });
    return out;
}

SymQTensor unscale_orbits(const SymQTensor &scaled, OrbitScaling scaling) {
    const int N = qubits(scaled);
    const double gamma = scaling_exponent(scaling);
    SymQTensor out(scaled.dimensions());
    out.setZero();
    sym_space_loop(N, [&](int m, int n, int k) {
        out(m, n, k) = scaled(m, n, k) * static_cast<double>(std::exp(gamma * log_multiplicity(N, counts(N, m, n, k))));
    });
    return out;
}

// ---------------------------------------------------------------------------
// Tetrahedral frame (approach B and the original raw-sum generator)
// ---------------------------------------------------------------------------

SymQTensor sym_Q_twisting_heisenberg(const SymQTensor &b, double coupling, OrbitScaling scaling) {
    const int N = qubits(b);
    const double gamma = scaling_exponent(scaling);
    const Matrix &L = frame().zleft;
    // For Hermitian projectors, duals and Z, right multiplication is conj(L)
    auto commutator = collective_scaled(b, N, L - L.conjugate(), gamma);
    return collective_scaled(commutator, N, L + L.conjugate(), gamma) * (imaginary * coupling);
}

// ---------------------------------------------------------------------------
// Pauli orbits (approach A)
// ---------------------------------------------------------------------------

SymQTensor pauli_orbits_from_operator(const Eigen::MatrixXcd &matrix) {
    const auto d = static_cast<std::size_t>(matrix.rows());
    if (matrix.rows() != matrix.cols() || !std::has_single_bit(d))
        throw std::invalid_argument("operator dimension must be a power of two");
    const int N = std::countr_zero(d);
    SymQTensor chi(N + 1, N + 1, N + 1);
    chi.setZero();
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

SymQTensor pauli_orbits_product(const Eigen::Matrix2cd &site, unsigned int n_qubits) {
    Eigen::Matrix2cd X, Y, Z;
    X << 0, 1, 1, 0;
    Y << 0, -imaginary, imaginary, 0;
    Z << 1, 0, 0, -1;
    // Letters (I, X, Z, Y) as in counts()
    const std::array<Complex, 4> t{site.trace(), (site * X).trace(), (site * Z).trace(), (site * Y).trace()};
    std::array<Complex, 4> log_t{};
    for (int l = 0; l < 4; ++l) log_t[l] = t[l] == Complex{} ? Complex{} : std::log(t[l]);
    const int N = static_cast<int>(n_qubits);
    SymQTensor chi(N + 1, N + 1, N + 1);
    chi.setZero();
    sym_space_loop(N, [&](int p, int q, int r) {
        const auto s = counts(N, p, q, r);
        Complex log_value = static_cast<double>(log_multiplicity(N, s));
        for (int l = 0; l < 4; ++l) {
            if (!s[l]) continue;
            if (t[l] == Complex{}) return;
            log_value += static_cast<double>(s[l]) * log_t[l];
        }
        chi(p, q, r) = std::exp(log_value);
    });
    return chi;
}

SymQTensor sym_Q_from_pauli_orbits(const SymQTensor &chi) {
    const int N = qubits(chi);
    Eigen::Tensor<double, 3> re = chi.real(), im = chi.imag();
    const Eigen::Tensor<double, 3> q_re = characteristic_symQ(N, 0, re);
    const Eigen::Tensor<double, 3> q_im = characteristic_symQ(N, 0, im);
    SymQTensor q(chi.dimensions());
    q.setZero();
    sym_space_loop(N, [&](int m, int n, int k) { q(m, n, k) = Complex(q_re(m, n, k), q_im(m, n, k)); });
    return q;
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

SymQTensor pauli_orbits_twisting_heisenberg(const SymQTensor &b, double coupling, OrbitScaling scaling) {
    const int N = qubits(b);
    const double gamma = scaling_exponent(scaling);
    const auto terms = twisting_terms(N);
    SymQTensor out(b.dimensions());
    out.setZero();
    sym_space_loop(N, [&](int p, int q, int r) {
        const Complex value = b(p, q, r);
        if (value == Complex{}) return;
        const auto s = counts(N, p, q, r);            // (I, X, Z, Y)
        const std::array<int, 3> nu{s[1], s[3], s[2]}; // Exponents of (v_x, v_y, v_z)
        for (auto const &term : terms) {
            std::array<int, 3> target{};
            long double factor = term.coefficient;
            bool valid = true;
            for (int i = 0; i < 3 && valid; ++i) {
                if (nu[i] < term.deriv[i]) valid = false;
                factor *= factorial_ratio(nu[i], nu[i] - term.deriv[i]); // Falling factorial of the derivative
                target[i] = nu[i] - term.deriv[i] + term.mult[i];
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
            const auto [p2, q2, r2] = grid_index(s2);
            out(p2, q2, r2) += static_cast<double>(factor) * value;
        }
    });
    return out * Complex(-4 * coupling);
}

namespace {

// Left and right multiplication by Z on the Pauli letters (I, X, Z, Y), entries (destination, source)
std::pair<Matrix, Matrix> pauli_z_multiplications() {
    Matrix left = Matrix::Zero(), right = Matrix::Zero();
    left(2, 0) = 1;  left(0, 2) = 1;            // ZI = Z, ZZ = I
    left(3, 1) = imaginary; left(1, 3) = -imaginary; // ZX = iY, ZY = -iX
    right(2, 0) = 1; right(0, 2) = 1;           // IZ = Z, ZZ = I
    right(3, 1) = -imaginary; right(1, 3) = imaginary; // XZ = -iY, YZ = iX
    return {left, right};
}

} // namespace

SymQTensor pauli_orbits_twisting_heisenberg_collective(const SymQTensor &b, double coupling, OrbitScaling scaling) {
    const int N = qubits(b);
    const double gamma = scaling_exponent(scaling);
    const auto [left, right] = pauli_z_multiplications();
    // i c (V(l)^2 - V(r)^2) = i c V(l - r) V(l + r), since left and right multiplications commute
    auto anticommutator = collective_scaled(b, N, left + right, gamma);
    return collective_scaled(anticommutator, N, left - right, gamma) * (imaginary * coupling);
}

SymQTensor pauli_orbits_twisting_exact(const SymQTensor &chi, double coupling, double t) {
    const int N = qubits(chi);
    std::vector<Eigen::MatrixXd> kravchuk(N + 1);
    for (int k = 0; k <= N; ++k) kravchuk[k] = normalized_kravchuk_table(k);

    // Work in normalized coordinates, where the per-pair changes are orthogonal. Slots keep their
    // position in counts() while their letters change: (I, X, Z, Y) -> (00, 01, 11, 10)
    SymQTensor work = scale_orbits(chi, OrbitScaling::Normalized);
    auto at = [&](Slots const &s) -> Complex& {
        const auto [m, n, k] = grid_index(s);
        return work(m, n, k);
    };
    auto for_each_slots = [&](auto &&f) {
        sym_space_loop(N, [&](int m, int n, int k) { f(counts(N, m, n, k)); });
    };
    auto phase_y = [&](Complex unit) { // Multiply by unit^(count in slot 3)
        for_each_slots([&](Slots const &s) { at(s) *= std::pow(unit, s[3]); });
    };
    // Normalized symmetric power of (1,1;1,-1)/sqrt2 on the letter pair (first, second): the vector over
    // j = count of second is mapped to x = count of the second output letter
    Eigen::VectorXcd line, mapped;
    auto pair_transform = [&](int first, int second) {
        const int spect_a = first == 0 ? 1 : 0, spect_b = first == 0 ? 3 : 2;
        for (int a = 0; a <= N; ++a) {
            for (int b = 0; a + b <= N; ++b) {
                const int total = N - a - b;
                Slots s{};
                s[spect_a] = a;
                s[spect_b] = b;
                line.resize(total + 1);
                for (int j = 0; j <= total; ++j) {
                    s[first] = total - j;
                    s[second] = j;
                    line[j] = at(s);
                }
                mapped = kravchuk[total].cast<Complex>() * line;
                for (int x = 0; x <= total; ++x) {
                    s[first] = total - x;
                    s[second] = x;
                    at(s) = mapped[x];
                }
            }
        }
    };

    // Pauli -> matrix units: (00, 11) = (I + Z, I - Z) and (01, 10) = (X - iY, X + iY), both
    // sqrt2 (1,1;1,-1)/sqrt2 applied to (I, Z) and (X, -iY). The sqrt2 factors cancel on the way back
    phase_y(-imaginary);
    pair_transform(0, 2);
    pair_transform(1, 3);
    // Slots are now (00, 01, 11, 10): z_L counts row bits, z_R column bits
    for_each_slots([&](Slots const &s) {
        const double z_left = (s[0] + s[1]) - (s[2] + s[3]);
        const double z_right = (s[0] + s[3]) - (s[1] + s[2]);
        at(s) *= std::polar(1.0, -coupling * t * (z_left * z_left - z_right * z_right));
    });
    // Back: the normalized pair transforms are involutions
    pair_transform(1, 3);
    pair_transform(0, 2);
    phase_y(imaginary);
    return unscale_orbits(work, OrbitScaling::Normalized);
}
