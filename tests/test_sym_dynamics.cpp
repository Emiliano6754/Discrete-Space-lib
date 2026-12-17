// Checks sym_dynamics.h against dense references: Pauli orbit sums and their conversion to sym Q, the
// product formula, every twisting generator (tetrahedral frame and Pauli orbits, in all scalings, star
// product and collective forms) against i[H, rho], and the exact twisting evolution against U rho U^dagger.
// Build and run with CMake from DiscreteSpace/: cmake -S . -B build && cmake --build build && (cd build && ctest -R test_sym_dynamics --output-on-failure)
#include<bit>
#include<cmath>
#include<complex>
#include<cstdlib>
#include<format>
#include<iostream>
#include<random>
#include<string>

#include<Eigen/Dense>
#include<unsupported/Eigen/KroneckerProduct>
#include<sym_dynamics.h>
#include<sym_Q.h>
#include<sym_space.h>

using Complex = std::complex<double>;
static int failures = 0;

static void check(bool ok, std::string const &message) {
    if (!ok) {
        std::cout << "  FAIL " << message << std::endl;
        failures++;
    }
}

// Max difference over the symmetric space relative to the max of the reference
static double relative_error(SymQTensor const &value, SymQTensor const &reference) {
    const int N = static_cast<int>(reference.dimension(0)) - 1;
    double error = 0, scale = 0;
    sym_space_loop(N, [&](int m, int n, int k) {
        error = std::max(error, std::abs(value(m, n, k) - reference(m, n, k)));
        scale = std::max(scale, std::abs(reference(m, n, k)));
    });
    return scale > 0 ? error / scale : error;
}

static Eigen::MatrixXcd random_hermitian(int N, std::mt19937 &rng) {
    std::normal_distribution<double> gauss;
    const int d = 1 << N;
    Eigen::MatrixXcd A(d, d);
    for (int i = 0; i < d; i++)
        for (int j = 0; j < d; j++) A(i, j) = {gauss(rng), gauss(rng)};
    return (A + A.adjoint()) / 2.0;
}

// H = c (sum_j Z_j)^2 as a diagonal
static Eigen::VectorXd twisting_diagonal(int N, double c) {
    Eigen::VectorXd h(1 << N);
    for (int j = 0; j < (1 << N); j++) {
        const int z = N - 2 * std::popcount(static_cast<unsigned>(j));
        h[j] = c * z * z;
    }
    return h;
}

int main() {
    std::mt19937 rng(11);
    const std::array<OrbitScaling, 3> scalings{OrbitScaling::RawSum, OrbitScaling::Normalized, OrbitScaling::Mean};
    const std::array<const char*, 3> scaling_names{"raw", "normalized", "mean"};

    std::cout << "Conversions" << std::endl;
    double worst = 0;
    for (int N = 1; N <= 6; N++) {
        const auto rho = random_hermitian(N, rng);
        const auto chi = pauli_orbits_from_operator(rho);
        const double e = relative_error(sym_Q_from_pauli_orbits(chi), sym_Q_from_operator(rho));
        worst = std::max(worst, e);
        check(e < 1e-12, std::format("N={} sym_Q_from_pauli_orbits vs sym_Q_from_operator: {:.2e}", N, e));
        for (auto s : scalings) {
            const double round = relative_error(unscale_orbits(scale_orbits(chi, s), s), chi);
            check(round < 1e-13, std::format("N={} scaling round trip {:.2e}", N, round));
        }
    }
    std::cout << std::format("  Pauli orbits -> sym Q matches the dense sym Q (worst {:.2e})", worst) << std::endl;

    worst = 0;
    for (int N = 1; N <= 6; N++) {
        Eigen::Matrix2cd site;
        std::normal_distribution<double> gauss;
        for (int i = 0; i < 4; i++) site(i / 2, i % 2) = {gauss(rng), gauss(rng)};
        Eigen::MatrixXcd power = Eigen::MatrixXcd::Identity(1, 1);
        for (int s = 0; s < N; s++) power = Eigen::kroneckerProduct(power, site).eval();
        const double e = relative_error(pauli_orbits_product(site, N), pauli_orbits_from_operator(power));
        worst = std::max(worst, e);
        check(e < 1e-12, std::format("N={} pauli_orbits_product {:.2e}", N, e));
    }
    std::cout << std::format("  pauli_orbits_product matches the dense Kronecker power (worst {:.2e})", worst) << std::endl;

    std::cout << "Twisting generators against i[H, rho]" << std::endl;
    // From N = 2: for one qubit H = c Z^2 = c I, so i[H, rho] vanishes and a relative error is meaningless
    for (int N = 2; N <= 5; N++) {
        const double c = 0.37;
        const auto rho = random_hermitian(N, rng);
        const Eigen::VectorXd h = twisting_diagonal(N, c);
        const Eigen::MatrixXcd heisenberg = Complex(0, 1) * (h.asDiagonal() * rho - rho * h.asDiagonal());
        const auto q = sym_Q_from_operator(rho), q_ref = sym_Q_from_operator(heisenberg);
        const auto chi = pauli_orbits_from_operator(rho), chi_ref = pauli_orbits_from_operator(heisenberg);
        for (int s = 0; s < 3; s++) {
            const double e_q = relative_error(unscale_orbits(sym_Q_twisting_heisenberg(scale_orbits(q, scalings[s]), c, scalings[s]), scalings[s]), q_ref);
            const double e_star = relative_error(unscale_orbits(pauli_orbits_twisting_heisenberg(scale_orbits(chi, scalings[s]), c, scalings[s]), scalings[s]), chi_ref);
            const double e_coll = relative_error(unscale_orbits(pauli_orbits_twisting_heisenberg_collective(scale_orbits(chi, scalings[s]), c, scalings[s]), scalings[s]), chi_ref);
            check(e_q < 1e-12, std::format("N={} tetrahedral {} {:.2e}", N, scaling_names[s], e_q));
            check(e_star < 1e-12, std::format("N={} Pauli star product {} {:.2e}", N, scaling_names[s], e_star));
            check(e_coll < 1e-12, std::format("N={} Pauli collective {} {:.2e}", N, scaling_names[s], e_coll));
        }
        const double e_orig = relative_error(sym_Q_twisting_heisenberg(q, c), q_ref);
        check(e_orig < 1e-12, std::format("N={} original raw generator {:.2e}", N, e_orig));
    }
    std::cout << "  all scalings, both frames and both Pauli forms checked for 2 <= N <= 5" << std::endl;

    std::cout << "Exact twisting against U rho U^dagger" << std::endl;
    worst = 0;
    for (int N = 1; N <= 8; N++) {
        const double c = 1.0 / N, t = 0.9 + 0.3 * N;
        const auto rho = random_hermitian(N, rng);
        const Eigen::VectorXd h = twisting_diagonal(N, c);
        Eigen::VectorXcd u(1 << N);
        for (int j = 0; j < (1 << N); j++) u[j] = std::polar(1.0, -t * h[j]);
        const Eigen::MatrixXcd evolved = u.asDiagonal() * rho * u.conjugate().asDiagonal();
        const auto exact = pauli_orbits_twisting_exact(pauli_orbits_from_operator(rho), c, t);
        const double e = relative_error(exact, pauli_orbits_from_operator(evolved));
        const double e_q = relative_error(sym_Q_from_pauli_orbits(exact), sym_Q_from_operator(evolved));
        worst = std::max({worst, e, e_q});
        check(e < 1e-12 && e_q < 1e-12, std::format("N={} exact twisting {:.2e} (sym Q {:.2e})", N, e, e_q));
    }
    std::cout << std::format("  matches the dense evolution for N <= 8 (worst {:.2e})", worst) << std::endl;

    // Large N: the exact map is unitary in normalized coordinates
    for (int N : {60, 150}) {
        Eigen::Matrix2cd plus;
        plus << 0.5, 0.5, 0.5, 0.5;
        const auto chi = pauli_orbits_product(plus, N);
        const auto evolved = pauli_orbits_twisting_exact(chi, 1.0 / N, M_PI * N / 8 * 0.37);
        auto norm2 = [&](SymQTensor const &x) {
            const auto n = scale_orbits(x, OrbitScaling::Normalized);
            long double total = 0;
            sym_space_loop(N, [&](int p, int q, int r) { total += std::norm(n(p, q, r)); });
            return static_cast<double>(total);
        };
        const double drift = std::abs(norm2(evolved) / norm2(chi) - 1);
        std::cout << std::format("  N={} exact evolution norm drift {:.2e}", N, drift) << std::endl;
        check(drift < 1e-11, std::format("N={} norm drift {:.2e}", N, drift));
    }

    if (failures > 0) {
        std::cout << failures << " checks FAILED" << std::endl;
        return EXIT_FAILURE;
    }
    std::cout << "All checks passed" << std::endl;
    return EXIT_SUCCESS;
}
