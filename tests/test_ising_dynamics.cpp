// Checks orbit_transforms.h and ising_dynamics.h against dense references and the closed forms of the
// Ising notes: letter-pair transforms, collective generators, the transfer recurrence for the phase
// averages, and the projected and averaged evolutions of permutation-invariant states (N <= 8).
// Build and run with CMake from DiscreteSpace/: cmake -S . -B build && cmake --build build && (cd build && ctest -R test_ising_dynamics --output-on-failure)
#include<bit>
#include<cmath>
#include<complex>
#include<cstdlib>
#include<format>
#include<iostream>
#include<map>
#include<numbers>
#include<random>
#include<string>

#include<Eigen/Dense>
#include<unsupported/Eigen/KroneckerProduct>
#include<ising_dynamics.h>
#include<kravchuk.h>
#include<orbit_transforms.h>
#include<sym_dynamics.h>
#include<sym_Q.h>
#include<sym_space.h>

using Complex = std::complex<double>;
static int failures = 0;
static void check(bool ok, std::string const &message) {
    if (!ok) { std::cout << "  FAIL " << message << std::endl; failures++; }
}

template<class T>
static double rel_error(T const &value, T const &reference) {
    int N;
    if constexpr (requires { reference.n_qubits(); }) N = reference.n_qubits();
    else N = static_cast<int>(reference.dimension(0)) - 1;
    long double error = 0, scale = 0;
    sym_space_loop(N, [&](int m, int n, int k) {
        error = std::max<long double>(error, std::abs(value(m, n, k) - reference(m, n, k)));
        scale = std::max<long double>(scale, std::abs(reference(m, n, k)));
    });
    return static_cast<double>(scale > 0 ? error / scale : error);
}
template<class R>
static SymQTensor to_complex(SymFunction<R> const &x) {
    SymQTensor c = x.template cast<Complex>().to_cube();
    return c;
}
template<class R>
static SymQTensor to_complex(Eigen::Tensor<R, 3> const &x) {
    SymQTensor c(x.dimensions());
    for (Eigen::Index i = 0; i < x.size(); i++) c.data()[i] = Complex(static_cast<double>(x.data()[i]), 0);
    return c;
}

// Dense helpers. Bit j of a basis index is site j; z = +1 for bit 0
static Eigen::Matrix2cd pauli(int a) {
    Eigen::Matrix2cd s;
    if (a == 0) s << 0, 1, 1, 0;
    else if (a == 1) s << 0, Complex(0, -1), Complex(0, 1), 0;
    else s << 1, 0, 0, -1;
    return s;
}
static Eigen::MatrixXcd site_operator(int N, int site, Eigen::Matrix2cd const &op) {
    Eigen::MatrixXcd out = Eigen::MatrixXcd::Identity(1, 1);
    for (int j = N - 1; j >= 0; j--) out = Eigen::kroneckerProduct(out, j == site ? op : Eigen::Matrix2cd::Identity()).eval();
    return out;
}
static Eigen::MatrixXcd dense_ising(IsingChain const &c) {
    const int N = c.n_qubits, d = 1 << N;
    Eigen::MatrixXcd H = Eigen::MatrixXcd::Zero(d, d);
    for (int j = 0; j < N; j++) {
        H -= c.h[j] * site_operator(N, j, pauli(2)) + c.g[j] * site_operator(N, j, pauli(0));
    }
    for (std::size_t b = 0; b < c.J.size(); b++) {
        const int j = b, k = (b + 1) % N;
        H -= c.J[b] * site_operator(N, j, pauli(2)) * site_operator(N, k, pauli(2));
    }
    return H;
}
static Eigen::MatrixXcd dense_collective(int N, CollectiveHamiltonian const &Hc) {
    const int d = 1 << N;
    std::array<Eigen::MatrixXcd, 3> S;
    for (int a = 0; a < 3; a++) {
        S[a] = Eigen::MatrixXcd::Zero(d, d);
        for (int j = 0; j < N; j++) S[a] += site_operator(N, j, pauli(a));
    }
    Eigen::MatrixXcd H = Eigen::MatrixXcd::Zero(d, d);
    for (int a = 0; a < 3; a++) {
        H += Hc.linear[a] * S[a];
        for (int b = 0; b < 3; b++) H += Hc.quadratic[a][b] * S[a] * S[b];
    }
    return H;
}
static Eigen::MatrixXcd evolve_state(Eigen::MatrixXcd const &H, Eigen::MatrixXcd const &rho, double t) {
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> eig(H);
    const Eigen::VectorXcd phases = (Complex(0, -1) * t * eig.eigenvalues().cast<Complex>()).array().exp();
    const Eigen::MatrixXcd U = eig.eigenvectors() * phases.asDiagonal() * eig.eigenvectors().adjoint();
    return U * rho * U.adjoint();
}
static Eigen::Matrix2cd random_site_state(std::mt19937 &rng) {
    std::normal_distribution<double> gauss;
    Eigen::Vector3d a(gauss(rng), gauss(rng), gauss(rng));
    a *= 0.9 / a.norm();
    Eigen::Matrix2cd s = Eigen::Matrix2cd::Identity();
    for (int i = 0; i < 3; i++) s += a[i] * pauli(i);
    return s / 2.0;
}
static Eigen::MatrixXcd power(Eigen::Matrix2cd const &site, int N) {
    Eigen::MatrixXcd out = Eigen::MatrixXcd::Identity(1, 1);
    for (int j = 0; j < N; j++) out = Eigen::kroneckerProduct(out, site).eval();
    return out;
}
static IsingChain random_chain(int N, bool ring, std::mt19937 &rng, bool transverse) {
    std::uniform_real_distribution<double> u(-1, 1);
    IsingChain c = IsingChain::uniform(N, ring, 0, 0, 0);
    for (auto &x : c.h) x = u(rng);
    for (auto &x : c.J) x = u(rng);
    if (transverse) for (auto &x : c.g) x = u(rng);
    return c;
}

int main() {
    std::mt19937 rng(5);
    std::cout << "orbit_transforms" << std::endl;
    {
        Eigen::Matrix2d had;
        had << 1, 1, 1, -1;
        had /= std::sqrt(2.0);
        const auto D = letter_pair_symmetric_powers<double>(had, 240);
        Eigen::Matrix<long double, 2, 2> had_l;
        had_l << 1, 1, 1, -1;
        had_l /= std::sqrt(2.0L);
        const auto D_l = letter_pair_symmetric_powers<long double>(had_l, 240);
        double worst = 0, worst_l = 0;
        for (int K : {1, 2, 7, 60, 150, 240}) {
            const Eigen::MatrixXd U = normalized_kravchuk_table(K);
            worst = std::max(worst, (D[K] - U).cwiseAbs().maxCoeff());
            worst_l = std::max(worst_l, static_cast<double>((D_l[K] - U.cast<long double>()).cwiseAbs().maxCoeff()));
        }
        std::cout << std::format("  symmetric powers of the Hadamard vs Kravchuk tables up to K = 240: {:.1e} (double), {:.1e} (long double vs double table)", worst, worst_l) << std::endl;
        check(worst < 1e-12 && worst_l < 1e-12, "Fock recursion reproduces the Kravchuk tables");
    }
    {
        // A collective z rotation, rho -> e^{-i w t S_z} rho e^{i w t S_z}, rotates the Pauli letters (X, Y)
        double worst = 0;
        for (int N = 1; N <= 6; N++) {
            const double phi = 0.83 * N; // 2 w t
            Eigen::MatrixXcd rho = power(random_site_state(rng), N) * 0.6 + power(random_site_state(rng), N) * 0.4;
            Eigen::MatrixXcd H = Eigen::MatrixXcd::Zero(1 << N, 1 << N);
            for (int j = 0; j < N; j++) H += site_operator(N, j, pauli(2));
            const SymQTensor ref = pauli_orbits_from_operator(evolve_state(H, rho, phi / 2));
            Eigen::Tensor<double, 3> chi = pauli_orbits_from_operator(rho).real();
            chi = scale_orbits(chi, OrbitScaling::Normalized);
            Eigen::Matrix2d rot;
            rot << std::cos(phi), -std::sin(phi), std::sin(phi), std::cos(phi);
            apply_letter_pair_transform(chi, 1, 3, rot);
            const double e = rel_error(to_complex(unscale_orbits(chi, OrbitScaling::Normalized)), ref);
            worst = std::max(worst, e);
        }
        std::cout << std::format("  collective z rotation as one letter-pair transform vs dense: {:.1e}", worst) << std::endl;
        check(worst < 1e-12, "letter-pair rotation");
    }
    {
        // Complex unitary: norm preserved and U then U^dagger is the identity
        const int N = 120;
        Eigen::Matrix2cd U;
        const double a = 0.7, b = 1.9, c = -0.4;
        U << std::polar(std::cos(a), b), std::polar(std::sin(a), c), -std::polar(std::sin(a), -c), std::polar(std::cos(a), -b);
        Eigen::Tensor<Complex, 3> x(N + 1, N + 1, N + 1);
        x.setZero();
        std::normal_distribution<double> gauss;
        long double norm0 = 0;
        sym_space_loop(N, [&](int m, int n, int k) { x(m, n, k) = Complex(gauss(rng), gauss(rng)); norm0 += std::norm(x(m, n, k)); });
        const auto x0 = x;
        apply_letter_pair_transform(x, 0, 3, U);
        long double norm1 = 0;
        sym_space_loop(N, [&](int m, int n, int k) { norm1 += std::norm(x(m, n, k)); });
        Eigen::Matrix2cd Ud = U.adjoint();
        apply_letter_pair_transform(x, 0, 3, Ud);
        const double drift = static_cast<double>(std::abs(norm1 / norm0 - 1));
        const double back = rel_error(x, x0);
        std::cout << std::format("  complex unitary at N = {}: norm drift {:.1e}, round trip {:.1e}", N, drift, back) << std::endl;
        check(drift < 1e-12 && back < 1e-12, "complex letter-pair transform");
    }
    {
        double worst = 0;
        std::uniform_real_distribution<double> u(-1, 1);
        for (int N = 2; N <= 5; N++) {
            CollectiveHamiltonian Hc;
            for (int a = 0; a < 3; a++) {
                Hc.linear[a] = u(rng);
                for (int b = 0; b < 3; b++) Hc.quadratic[a][b] = u(rng);
            }
            Eigen::MatrixXcd A = Eigen::MatrixXcd::Random(1 << N, 1 << N);
            A = (A + A.adjoint()).eval();
            const Eigen::MatrixXcd H = dense_collective(N, Hc);
            const SymQTensor ref = pauli_orbits_from_operator(Complex(0, 1) * (H * A - A * H));
            const SymQTensor chi = pauli_orbits_from_operator(A);
            for (auto s : {OrbitScaling::RawSum, OrbitScaling::Normalized}) {
                const double e = rel_error(unscale_orbits(pauli_orbits_collective_heisenberg(scale_orbits(chi, s), Hc, s), s), ref);
                worst = std::max(worst, e);
            }
        }
        std::cout << std::format("  collective Hamiltonian generator vs dense i[H, B]: {:.1e}", worst) << std::endl;
        check(worst < 1e-12, "collective generator");
    }
    {
        // RK4 with the generic generator at N = 60, where tetrahedral time stepping broke down
        const int N = 60;
        Eigen::Matrix2cd plus;
        plus << 0.5, 0.5, 0.5, 0.5;
        SymQTensor chi = pauli_orbits_product(plus, N);
        const SymQTensor chi0 = chi;
        CollectiveHamiltonian Hc;
        Hc.quadratic[2][2] = 1.0 / N;
        const double t = 0.25 * std::numbers::pi * N / 8;
        const int steps = static_cast<int>(std::ceil(t / (0.5 / N)));
        for (int s = 0; s < steps; s++) chi = pauli_orbits_rk4_step(chi, Hc, t / steps);
        const double e = rel_error(sym_Q_from_pauli_orbits(chi), sym_Q_from_pauli_orbits(pauli_orbits_twisting_exact(chi0, 1.0 / N, t)));
        std::cout << std::format("  RK4 (raw Pauli orbits) vs exact twisting at N = 60, t = t_cat/4: {:.1e}", e) << std::endl;
        check(e < 1e-4, "RK4 with collective generator is stable at N = 60");
    }

    std::cout << "Phase averages" << std::endl;
    {
        double worst = 0;
        for (bool ring : {false, true}) {
            for (int N = ring ? 3 : 1; N <= 7; N++) {
                const IsingChain c = random_chain(N, ring, rng, false);
                const double t = 0.37 + 0.2 * N;
                const auto A = ising_phase_averages<double>(c, t);
                // Brute force over the 4^N placements of the letters (↑, +, ↓, -)
                const int r[4] = {0, -1, 0, 1}, z[4] = {1, 0, -1, 0};
                std::map<std::array<int, 4>, std::pair<Complex, double>> bins;
                std::vector<int> s(N, 0);
                for (long idx = 0; idx < (1L << (2 * N)); idx++) {
                    for (int j = 0; j < N; j++) s[j] = (idx >> (2 * j)) & 3;
                    double omega = 0;
                    std::array<int, 4> n{};
                    for (int j = 0; j < N; j++) { omega += 2 * c.h[j] * r[s[j]]; n[s[j]]++; }
                    for (std::size_t b = 0; b < c.J.size(); b++) {
                        const int j = b, k = (b + 1) % N;
                        omega += 2 * c.J[b] * (r[s[j]] * z[s[k]] + z[s[j]] * r[s[k]]);
                    }
                    auto &bin = bins[n];
                    bin.first += std::polar(1.0, omega * t);
                    bin.second += 1;
                }
                for (auto const &[n, bin] : bins) {
                    const auto [m, nn, k] = orbit_grid_index(n);
                    worst = std::max(worst, std::abs(A(m, nn, k) - bin.first / bin.second));
                }
            }
        }
        std::cout << std::format("  transfer recurrence vs enumeration of all placements (open and ring, N <= 7): {:.1e}", worst) << std::endl;
        check(worst < 1e-13, "transfer recurrence");
    }
    {
        const IsingChain c = random_chain(30, true, rng, false);
        const auto A = ising_phase_averages<double>(c, 0.0);
        double worst = 0;
        sym_space_loop(30, [&](int m, int n, int k) { worst = std::max(worst, std::abs(A(m, n, k) - 1.0)); });
        check(worst < 1e-13, std::format("A_n(0) = 1 ({:.1e})", worst));
        // One transverse letter: A = (1/N) sum_j exp(-2it (h_j + sum_{k in dj} J_jk))
        for (bool ring : {false, true}) {
            const int N = 50;
            const IsingChain ch = random_chain(N, ring, rng, false);
            const double t = 1.3;
            const auto Ad = ising_phase_averages<double>(ch, t);
            Complex expected = 0;
            for (int j = 0; j < N; j++) {
                double local = ch.h[j];
                if (j > 0 || ring) local += ch.J[(j - 1 + N) % N];
                if (j < N - 1 || ring) local += ch.J[j];
                expected += std::polar(1.0, -2 * t * local) / double(N);
            }
            const auto [m, n, k] = orbit_grid_index({N - 1, 1, 0, 0});
            const double e = std::abs(Ad(m, n, k) - expected);
            check(e < 1e-13, std::format("one transverse letter closed form ({}) {:.1e}", ring ? "ring" : "open", e));
        }
        // Alternating fields on an even ring: A = exp(-2it(h0 + 2J)) cos(2 dh t)
        const IsingChain alt = IsingChain::alternating(40, true, 0.7, 0.3, 0.45);
        const double t = 2.1;
        const auto Aa = ising_phase_averages<double>(alt, t);
        const auto [m, n, k] = orbit_grid_index({39, 1, 0, 0});
        const double e = std::abs(Aa(m, n, k) - std::polar(1.0, -2 * t * (0.3 + 2 * 0.7)) * std::cos(2 * 0.45 * t));
        check(e < 1e-13, std::format("alternating ring closed form {:.1e}", e));
        std::cout << "  A_n(0) = 1 and the closed forms of the notes (one transverse letter, alternating ring) checked" << std::endl;
    }

    std::cout << "Evolutions of invariant states" << std::endl;
    {
        double worst_p = 0, worst_pl = 0, worst_a = 0, worst_rk = 0;
        for (bool ring : {false, true}) {
            for (int N = ring ? 3 : 2; N <= 8; N++) {
                const Eigen::Matrix2cd s1 = random_site_state(rng), s2 = random_site_state(rng);
                const Eigen::MatrixXcd rho = power(s1, N) * 0.7 + power(s2, N) * 0.3;
                const Eigen::Tensor<double, 3> chi_d = 0.7 * pauli_orbits_product_hermitian<double>(s1, N) + 0.3 * pauli_orbits_product_hermitian<double>(s2, N);
                const Eigen::Tensor<long double, 3> chi_l = chi_d.cast<long double>();
                const double t = 0.6 + 0.15 * N;

                const IsingChain c = random_chain(N, ring, rng, false);
                const Eigen::MatrixXcd evolved = evolve_state(dense_ising(c), rho, t);
                const SymQTensor ref = pauli_orbits_from_operator(evolved);
                worst_p = std::max(worst_p, rel_error(to_complex(pauli_orbits_ising_projected(chi_d, c, t)), ref));
                worst_pl = std::max(worst_pl, rel_error(to_complex(pauli_orbits_ising_projected(chi_l, c, (long double)t)), ref));
                worst_p = std::max(worst_p, rel_error(to_complex(sym_Q_from_pauli_orbits(pauli_orbits_ising_projected(chi_d, c, t))), sym_Q_from_operator(evolved).to_cube()));

                if (N <= 6) {
                    const auto Hav = dense_collective(N, ising_averaged_hamiltonian(c));
                    const SymQTensor ref_av = pauli_orbits_from_operator(evolve_state(Hav, rho, t));
                    worst_a = std::max(worst_a, rel_error(to_complex(pauli_orbits_ising_averaged(chi_d, c, t)), ref_av));
                    // With transverse fields: RK4 on the averaged generator
                    const IsingChain ct = random_chain(N, ring, rng, true);
                    const auto Ht = ising_averaged_hamiltonian(ct);
                    const SymQTensor ref_t = pauli_orbits_from_operator(evolve_state(dense_collective(N, Ht), rho, t));
                    SymQTensor chi = to_complex(chi_d);
                    const int steps = 400;
                    for (int s = 0; s < steps; s++) chi = pauli_orbits_rk4_step(chi, Ht, t / steps);
                    worst_rk = std::max(worst_rk, rel_error(chi, ref_t));
                }
            }
        }
        std::cout << std::format("  projected (g = 0) vs dense U rho U^dagger, N <= 8: {:.1e} (double), {:.1e} (long double)", worst_p, worst_pl) << std::endl;
        std::cout << std::format("  averaged exact phases vs dense evolution under PH, N <= 6: {:.1e}", worst_a) << std::endl;
        std::cout << std::format("  averaged RK4 with transverse fields vs dense evolution under PH, N <= 6: {:.1e}", worst_rk) << std::endl;
        check(worst_p < 1e-12 && worst_pl < 1e-12, "projected evolution");
        check(worst_a < 1e-12, "averaged evolution (exact phases)");
        check(worst_rk < 1e-8, "averaged evolution (RK4)");
    }
    {
        // The two symmetrized evolutions differ for a nonuniform chain, and at N = 150 the projected one
        // stays a probability distribution
        const int N = 150;
        const IsingChain c = IsingChain::disordered(N, true, 1.0, 0.5, 0.4, 0, 3);
        Eigen::Matrix2cd plus;
        plus << 0.5, 0.5, 0.5, 0.5;
        const auto chi = pauli_orbits_product_hermitian<double>(plus, N);
        const auto qp = sym_Q_from_pauli_orbits(pauli_orbits_ising_projected(chi, c, 0.8));
        const auto qa = sym_Q_from_pauli_orbits(pauli_orbits_ising_averaged(chi, c, 0.8));
        long double trace = 0, lo = 0, hi = 0;
        sym_space_loop(N, [&](int m, int n, int k) { trace += qp(m, n, k); lo = std::min<long double>(lo, qp(m, n, k)); hi = std::max<long double>(hi, qp(m, n, k)); });
        const double trace_error = static_cast<double>(std::abs(trace / std::pow(2.0L, N) - 1)), negativity = static_cast<double>(-lo / hi);
        const double difference = rel_error(qp, qa);
        std::cout << std::format("  N = 150 disordered ring: trace error {:.1e}, negativity {:.1e}, projected vs averaged differ by {:.2f}", trace_error, negativity, difference) << std::endl;
        check(trace_error < 1e-10 && negativity < 1e-5 && difference > 1e-2, "large-N projected evolution");
    }

    if (failures > 0) {
        std::cout << failures << " checks FAILED" << std::endl;
        return EXIT_FAILURE;
    }
    std::cout << "All checks passed" << std::endl;
    return EXIT_SUCCESS;
}
