#include "ising_dynamics.h"

#include<cmath>
#include<format>
#include<random>
#include<stdexcept>

#include<sym_space.h>

// ---------------------------------------------------------------------------
// Chains
// ---------------------------------------------------------------------------

void IsingChain::validate() const {
    const std::size_t N = n_qubits;
    if (N == 0) throw std::invalid_argument("IsingChain: no qubits");
    if (ring && N < 3) throw std::invalid_argument("IsingChain: a ring needs at least 3 qubits");
    if (h.size() != N || g.size() != N)
        throw std::invalid_argument("IsingChain: h and g need one value per site");
    if (J.size() != (ring ? N : N - 1))
        throw std::invalid_argument("IsingChain: J needs N - 1 bonds for an open chain and N for a ring");
}

bool IsingChain::longitudinal() const {
    for (double v : g) if (v != 0) return false;
    return true;
}

static double mean_of(std::vector<double> const &v, double count) {
    double total = 0;
    for (double x : v) total += x;
    return count > 0 ? total / count : 0;
}

double IsingChain::mean_h() const { return mean_of(h, n_qubits); }
double IsingChain::mean_g() const { return mean_of(g, n_qubits); }
double IsingChain::mean_J() const { return mean_of(J, 0.5 * n_qubits * (n_qubits - 1.0)); }

std::string IsingChain::describe() const {
    auto range = [](std::vector<double> const &v) {
        if (v.empty()) return std::string("-");
        double lo = v[0], hi = v[0];
        for (double x : v) { lo = std::min(lo, x); hi = std::max(hi, x); }
        return lo == hi ? std::format("{:g}", lo) : std::format("[{:g}, {:g}]", lo, hi);
    };
    return std::format("{} {}, J = {}, h = {}, g = {}", ring ? "ring" : "open chain", n_qubits, range(J), range(h), range(g));
}

IsingChain IsingChain::uniform(unsigned int N, bool ring, double J, double h, double g) {
    IsingChain c{N, ring, std::vector<double>(N, h), std::vector<double>(N, g), std::vector<double>(ring ? N : N - 1, J)};
    c.validate();
    return c;
}

IsingChain IsingChain::alternating(unsigned int N, bool ring, double J, double h0, double dh, double g) {
    IsingChain c = uniform(N, ring, J, h0, g);
    for (unsigned int j = 0; j < N; ++j) c.h[j] = h0 + ((j + 1) % 2 ? -dh : dh); // Sites numbered from 1
    return c;
}

IsingChain IsingChain::disordered(unsigned int N, bool ring, double J, double h_mean, double h_spread, double g, std::uint64_t seed) {
    IsingChain c = uniform(N, ring, J, h_mean, g);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uniform_field(h_mean - h_spread, h_mean + h_spread);
    for (auto &x : c.h) x = uniform_field(rng);
    return c;
}

IsingChain IsingChain::end_field(unsigned int N, double J, double h1, double g) {
    IsingChain c = uniform(N, false, J, 0, g);
    c.h[0] = h1;
    return c;
}

// ---------------------------------------------------------------------------
// Phase averages by the transfer recurrence
// ---------------------------------------------------------------------------

namespace {

// Matrix-unit letters in slot order (↑, +, ↓, -): r and zeta of the table in the notes
constexpr int letter_r[4] = {0, -1, 0, 1};
constexpr int letter_zeta[4] = {1, 0, -1, 0};

// Index of the counts (n1, n2, n3) with n1 + n2 + n3 <= L, the count n0 being L minus their sum
struct Simplex {
    int L;
    std::vector<std::size_t> offset; // Entries before each n1
    explicit Simplex(int L) : L(L), offset(L + 2, 0) {
        for (int a = 0; a <= L; ++a) offset[a + 1] = offset[a] + std::size_t(L - a + 1) * (L - a + 2) / 2;
    }
    std::size_t size() const { return offset[L + 1]; }
    std::size_t operator()(int n1, int n2, int n3) const {
        const int rest = L - n1;
        return offset[n1] + std::size_t(n2) * (rest + 1) - std::size_t(n2) * (n2 - 1) / 2 + n3;
    }
};

// Normalized transfer recurrence: G_j(n, b) = F_j(n, b) / M_n over placements of j sites, so every entry
// is an average of unit phases. Appending site j + 1 with letter b multiplies by its field phase, the
// bond phase K_j(a, b) and n_b / (j + 1). first < 0 sums over every first letter; first = c fixes it
template<class Real>
std::vector<std::complex<Real>> transfer(IsingChain const &chain, Real t, int first) {
    using C = std::complex<Real>;
    const int N = static_cast<int>(chain.n_qubits);
    auto field = [&](int site, int b) { return std::polar(Real(1), Real(2) * t * Real(chain.h[site]) * Real(letter_r[b])); };
    auto bond = [&](int bond_index, int a, int b) {
        return std::polar(Real(1), Real(2) * t * Real(chain.J[bond_index]) * Real(letter_r[a] * letter_zeta[b] + letter_zeta[a] * letter_r[b]));
    };

    std::vector<C> current(4 * Simplex(1).size(), C(0));
    const Simplex s1(1);
    for (int b = 0; b < 4; ++b) {
        if (first >= 0 && b != first) continue;
        int n[4] = {0, 0, 0, 0};
        n[b] = 1;
        current[4 * s1(n[1], n[2], n[3]) + b] = field(0, b);
    }
    for (int j = 1; j < N; ++j) { // Append site j + 1 (0-based index j), bond j - 1 between sites j and j + 1
        const Simplex previous(j), next(j + 1);
        std::vector<C> updated(4 * next.size(), C(0));
        C K[4][4];
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) K[a][b] = bond(j - 1, a, b);
        C d[4];
        for (int b = 0; b < 4; ++b) d[b] = field(j, b);
        #pragma omp parallel for schedule(dynamic)
        for (int n1 = 0; n1 <= j + 1; ++n1) {
            for (int n2 = 0; n1 + n2 <= j + 1; ++n2) {
                for (int n3 = 0; n1 + n2 + n3 <= j + 1; ++n3) {
                    const int n[4] = {j + 1 - n1 - n2 - n3, n1, n2, n3};
                    const std::size_t out = 4 * next(n1, n2, n3);
                    for (int b = 0; b < 4; ++b) {
                        if (!n[b]) continue;
                        int p[4] = {n[0], n[1], n[2], n[3]};
                        --p[b];
                        const C *in = &current[4 * previous(p[1], p[2], p[3])];
                        C sum = in[0] * K[0][b] + in[1] * K[1][b] + in[2] * K[2][b] + in[3] * K[3][b];
                        updated[out + b] = d[b] * sum * (Real(n[b]) / Real(j + 1));
                    }
                }
            }
        }
        current.swap(updated);
    }
    return current;
}

} // namespace

template<std::floating_point Real>
SymFunction<std::complex<Real>> ising_phase_averages(const IsingChain &chain, std::type_identity_t<Real> t) {
    chain.validate();
    if (!chain.longitudinal())
        throw std::invalid_argument("ising_phase_averages: the projected evolution requires vanishing transverse fields");
    using C = std::complex<Real>;
    const int N = static_cast<int>(chain.n_qubits);
    const Simplex last(N);
    SymFunction<C> A(N);
    auto store = [&](std::vector<C> const &G, auto weight) {
        for (std::size_t i = 0; i < A.size(); ++i) {
            const OrbitCounts c = A.counts(i);
            const C *entry = &G[4 * last(c[1], c[2], c[3])];
            C total = 0;
            for (int b = 0; b < 4; ++b) total += entry[b] * weight(b);
            A[i] += total;
        }
    };
    if (!chain.ring) {
        store(transfer<Real>(chain, t, -1), [](int) { return C(1); });
    } else {
        // Fix the first letter c and close the ring with the bond K_N(b, c)
        for (int c = 0; c < 4; ++c) {
            store(transfer<Real>(chain, t, c), [&](int b) {
                return std::polar(Real(1), Real(2) * t * Real(chain.J[N - 1]) * Real(letter_r[b] * letter_zeta[c] + letter_zeta[b] * letter_r[c]));
            });
        }
    }
    return A;
}

template<std::floating_point Real>
SymFunction<Real> pauli_orbits_ising_projected(const SymFunction<Real> &chi, const IsingChain &chain, std::type_identity_t<Real> t) {
    if (chi.n_qubits() != static_cast<int>(chain.n_qubits))
        throw std::invalid_argument("pauli_orbits_ising_projected: the state and the chain have different sizes");
    // States evolve with exp(-i omega_s t): the Heisenberg averages at -t
    const auto A = ising_phase_averages<Real>(chain, -t);
    return pauli_orbits_matrix_unit_diagonal<Real>(chi, [&](OrbitCounts const &c) { return A.at_counts(c); });
}

CollectiveHamiltonian ising_averaged_hamiltonian(const IsingChain &chain) {
    chain.validate();
    // -g S_x - h S_z - J sum_{j<k} Z_j Z_k, with sum_{j<k} Z_j Z_k = (S_z^2 - N) / 2 (constant dropped)
    CollectiveHamiltonian H;
    H.linear = {-chain.mean_g(), 0, -chain.mean_h()};
    H.quadratic[2][2] = -chain.mean_J() / 2;
    return H;
}

template<std::floating_point Real>
SymFunction<Real> pauli_orbits_ising_averaged(const SymFunction<Real> &chi, const IsingChain &chain, std::type_identity_t<Real> t) {
    chain.validate();
    if (chi.n_qubits() != static_cast<int>(chain.n_qubits))
        throw std::invalid_argument("pauli_orbits_ising_averaged: the state and the chain have different sizes");
    if (chain.mean_g() != 0)
        throw std::invalid_argument("pauli_orbits_ising_averaged: exact only without mean transverse field; use pauli_orbits_rk4_step");
    const Real h = chain.mean_h(), J = chain.mean_J();
    return pauli_orbits_matrix_unit_diagonal<Real>(chi, [h, J, t](OrbitCounts const &c) {
        const Real R = Real(c[3] - c[1]), Z = Real(c[0] - c[2]);
        return std::polar(Real(1), -Real(2) * R * (h + J * Z) * t);
    });
}

template<std::floating_point Real>
Eigen::Tensor<Real, 3> pauli_orbits_ising_projected(const Eigen::Tensor<Real, 3> &chi, const IsingChain &chain, std::type_identity_t<Real> t) {
    return pauli_orbits_ising_projected<Real>(SymFunction<Real>::from_cube(chi), chain, t).to_cube();
}

template<std::floating_point Real>
Eigen::Tensor<Real, 3> pauli_orbits_ising_averaged(const Eigen::Tensor<Real, 3> &chi, const IsingChain &chain, std::type_identity_t<Real> t) {
    return pauli_orbits_ising_averaged<Real>(SymFunction<Real>::from_cube(chi), chain, t).to_cube();
}

#define ISING_INSTANTIATE(R)                                                                                           \
    template SymFunction<std::complex<R>> ising_phase_averages<R>(const IsingChain &, R);                             \
    template SymFunction<R> pauli_orbits_ising_projected<R>(const SymFunction<R> &, const IsingChain &, R);           \
    template SymFunction<R> pauli_orbits_ising_averaged<R>(const SymFunction<R> &, const IsingChain &, R);            \
    template Eigen::Tensor<R, 3> pauli_orbits_ising_projected<R>(const Eigen::Tensor<R, 3> &, const IsingChain &, R); \
    template Eigen::Tensor<R, 3> pauli_orbits_ising_averaged<R>(const Eigen::Tensor<R, 3> &, const IsingChain &, R);
ISING_INSTANTIATE(double)
ISING_INSTANTIATE(long double)
#undef ISING_INSTANTIATE
