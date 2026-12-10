// Checks the Q function -> symmetrized Q -> G -> Hellinger distance chain, g_mnk and the maximization over H^gamma Z^mu X^nu against their definitions.
// From DiscreteSpace/, after running build.sh (-march=native must match the library, since it sets the memory alignment Eigen uses):
//   g++ -I ../lib/eigen -Iinclude -O2 -march=native -fopenmp -std=c++23 tests/test_distances.cpp build/libdiscrete_space.a -o build/test_distances.o && ./build/test_distances.o
#include<algorithm>
#include<bit>
#include<cmath>
#include<complex>
#include<cstdio>
#include<string>
#include<tuple>
#include<Eigen/Dense>
#include<Qfunc.h>
#include<discrete_math.h>
#include<displaced_Qfunc.h>
#include<states.h>
#include<sym_space.h>

using cd = std::complex<double>;
static int failures = 0;

static void check(const std::string &name, const double &value, const double &expected, const double &tol) {
    const bool ok = std::abs(value - expected) <= tol; // Built without -ffast-math so that a NaN fails here
    if (!ok) {
        failures++;
        std::printf("FAIL %s: got %.10g, expected %.10g\n", name.c_str(), value, expected);
    }
}

// |<alpha,beta|psi>|^2 (eq. 7), applying i^{ab} Z^a X^b to (|0> + xi|1>) qubit by qubit
static double Q_from_definition(const unsigned int &N, const Eigen::VectorXcd &psi, const unsigned int &alpha, const unsigned int &beta) {
    const cd xi = 0.5 * (std::sqrt(3.0) - 1) * cd(1, 1);
    Eigen::Matrix2cd X, Z;
    X << 0, 1, 1, 0;
    Z << 1, 0, 0, -1;
    cd overlap = 0;
    for (unsigned int kappa = 0; kappa < psi.size(); kappa++) {
        cd amplitude = 1;
        for (unsigned int j = 0; j < N; j++) {
            Eigen::Vector2cd v(1, xi);
            v /= std::sqrt(1 + std::norm(xi));
            if ((beta >> j) & 1) v = (X * v).eval();
            if ((alpha >> j) & 1) v = (Z * v).eval();
            if ((alpha & beta) >> j & 1) v *= cd(0, 1);
            amplitude *= v((kappa >> j) & 1);
        }
        overlap += std::conj(amplitude) * psi(kappa);
    }
    return std::norm(overlap);
}

// K_a(x) from its definition
static double kravchuk(const int &N, const int &a, const int &x) {
    double res = 0;
    for (int j = std::max(0, a - (N - x)); j <= std::min(a, x); j++)
        res += sign(j) * binom(x, j) * binom(N - x, a - j);
    return res;
}

// Compares the moment formula with the projection of symQ onto K_a(m)K_b(n)K_c(k), keeping a + b + c <= 2 and the mirrored terms (N-a, N-b, N-c)
static void check_kravchuk_expansion(const std::string &label, const unsigned int &N, const Eigen::Tensor<double, 3> &symQ) {
    const unsigned int size = 1 << N;
    Eigen::Tensor<double, 3> Gfunc(N + 1, N + 1, N + 1), expansion(N + 1, N + 1, N + 1), projection(N + 1, N + 1, N + 1);
    get_Kravchuk_expansion_Gfunc(N, size, symQ, Gfunc, expansion);
    projection.setZero();
    auto add_term = [&](const int &a, const int &b, const int &c) {
        double coeff = 0;
        sym_space_loop(N, [&](int const &m, int const &n, int const &k) {
            coeff += symQ(m, n, k) * kravchuk(N, a, m) * kravchuk(N, b, n) * kravchuk(N, c, k);
        });
        coeff /= std::pow(2.0, 3.0 * N) * binom(N, a) * binom(N, b) * binom(N, c);
        sym_space_loop(N, [&](int const &m, int const &n, int const &k) {
            projection(m, n, k) += coeff * binom(N, m) * binom(N, n) * binom(N, k) * kravchuk(N, a, m) * kravchuk(N, b, n) * kravchuk(N, c, k);
        });
    };
    for (int a = 0; a <= 2; a++)
        for (int b = 0; a + b <= 2; b++)
            for (int c = 0; a + b + c <= 2; c++) {
                add_term(a, b, c);
                add_term(N - a, N - b, N - c);
            }
    const Eigen::Tensor<double, 0> max_diff = (expansion - projection).abs().maximum();
    check(label + " N=" + std::to_string(N) + " Kravchuk expansion", max_diff(0), 0, 1e-5);
}

static void check_state(const std::string &label, const unsigned int &N, const Eigen::VectorXcd &psi) {
    const unsigned int size = 1 << N;
    const std::string name = label + " N=" + std::to_string(N) + " ";
    const Eigen::MatrixXd Q = pure_Qfunc_from_operational(N, size, psi);
    check(name + "norm", psi.norm(), 1, 1e-6);
    check(name + "sum Q / 2^N", Q.sum() / size, 1, 1e-6);
    if (N <= 4) {
        double max_diff = 0;
        for (unsigned int alpha = 0; alpha < size; alpha++)
            for (unsigned int beta = 0; beta < size; beta++)
                max_diff = std::max(max_diff, std::abs(Q(alpha, beta) - Q_from_definition(N, psi, alpha, beta)));
        check(name + "Q vs eq. 7", max_diff, 0, 1e-12);
    }

    const Eigen::Tensor<double, 3> symQ = get_symQ(N, size, Q);
    double Sx, Sy, Sz;
    const Eigen::Matrix3d T = get_correlation_matrix(N, size, symQ, Sx, Sy, Sz);
    // T = 2N Cov(x) with x = (m, k, n)/N
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    Eigen::Matrix3d second = Eigen::Matrix3d::Zero();
    sym_space_loop(N, [&](int const &m, int const &n, int const &k) {
        const Eigen::Vector3d x = Eigen::Vector3d(m, k, n) / N;
        mean += symQ(m, n, k) / size * x;
        second += symQ(m, n, k) / size * x * x.transpose();
    });
    check(name + "T vs 2N Cov", (T - 2.0 * N * (second - mean * mean.transpose())).cwiseAbs().maxCoeff(), 0, 1e-5);
    const double min_eigenvalue = Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(T).eigenvalues()(0);
    check(name + "T positive", min_eigenvalue > 1e-6, 1, 0);

    check_kravchuk_expansion(label, N, symQ);

    const double H2_G = hellinger_distance2(symQ, get_Gfunc(N, size, symQ));
    const double H2_R = hellinger_distance2(symQ, get_Rmnk(N));
    check(name + "0 <= H2_G <= 1", H2_G >= 0 && H2_G <= 1, 1, 0);
    check(name + "0 <= H2_R <= 1", H2_R >= 0 && H2_R <= 1, 1, 0);
    std::printf("%-9s N=%2u  H2_G = %.6f  H2_R = %.6f\n", label.c_str(), N, H2_G, H2_R);
}

// <psi| P_a P_b |psi> for the same Pauli P on qubits a, b, acting on the amplitudes
static double pair_correlation(const Eigen::VectorXcd &psi, const char &P, const int &a, const int &b) {
    const unsigned int mask = (1u << a) | (1u << b);
    cd res = 0;
    for (unsigned int kappa = 0; kappa < psi.size(); kappa++) {
        const double s = sign(std::popcount(kappa & mask));
        if (P == 'Z') res += s * std::norm(psi(kappa));
        else res += (P == 'X' ? 1.0 : -s) * std::conj(psi(kappa ^ mask)) * psi(kappa);
    }
    return res.real();
}

// g_mnk(p,q,r) against a direct sum of (-1)^(alpha.eta + beta.gamma), for one gamma, eta of every weight
static void check_gmnk(const unsigned int &N) {
    const unsigned int size = 1 << N;
    Eigen::Tensor<bool, 3> checked(N + 1, N + 1, N + 1);
    checked.setConstant(false);
    for (unsigned int gamma = 0; gamma < size; gamma++)
        for (unsigned int eta = 0; eta < size; eta++) {
            const unsigned int p = std::popcount(gamma), q = std::popcount(eta), r = std::popcount(gamma ^ eta);
            if (checked(p, q, r)) continue;
            checked(p, q, r) = true;
            Eigen::Tensor<double, 3> direct(N + 1, N + 1, N + 1);
            direct.setZero();
            for (unsigned int alpha = 0; alpha < size; alpha++)
                for (unsigned int beta = 0; beta < size; beta++)
                    direct(std::popcount(alpha), std::popcount(beta), std::popcount(alpha ^ beta)) += sign(std::popcount(alpha & eta), std::popcount(beta & gamma));
            const Eigen::Tensor<double, 0> max_diff = (direct - get_gmnk(N, p, q, r)).abs().maximum();
            check("gmnk N=" + std::to_string(N), max_diff(0), 0, 1e-8);
        }
}

// Symmetrized Q function of an SU(2) coherent state from eq. 15 of reference.pdf
static void check_su2_characteristic(const unsigned int &N) {
    const unsigned int size = 1 << N;
    const double theta = 1.1, phi = 0.7;
    const double nx = std::sin(theta) * std::cos(phi), ny = std::sin(theta) * std::sin(phi), nz = std::cos(theta);
    Eigen::Tensor<double, 3> characteristic = get_Rmnk(N);
    sym_space_loop(N, [&](int const &r, int const &q, int const &p) {
        characteristic(p, q, r) *= std::pow(nx, (-p + q + r) / 2) * std::pow(ny, (p + q - r) / 2) * std::pow(nz, (p - q + r) / 2);
    });
    const Eigen::Tensor<double, 0> max_diff = (characteristic_symQ(N, size, characteristic) - get_symQ(N, size, su2_coherent_state(N, size, theta, phi))).abs().maximum();
    check("eq. 15 N=" + std::to_string(N), max_diff(0), 0, 1e-5);
}

// H^gamma Z^mu X^nu |psi>, applying one gate at a time
static Eigen::VectorXcd apply_gates(const Eigen::VectorXcd &psi, const unsigned int &N, const unsigned int &mu, const unsigned int &nu, const unsigned int &gamma) {
    Eigen::VectorXcd res(psi.size());
    for (unsigned int kappa = 0; kappa < psi.size(); kappa++)
        res(kappa) = sign(std::popcount(kappa & mu)) * psi(kappa ^ nu);
    for (unsigned int j = 0; j < N; j++)
        if ((gamma >> j) & 1) {
            const Eigen::VectorXcd old = res;
            for (unsigned int kappa = 0; kappa < psi.size(); kappa++)
                res(kappa) = (old(kappa & ~(1u << j)) + sign(kappa >> j) * old(kappa | (1u << j))) / std::sqrt(2.0);
        }
    return res;
}

static void check_lClifford(const std::string &label, const unsigned int &N, const Eigen::VectorXcd &psi) {
    const unsigned int size = 1 << N;
    const Eigen::Tensor<double, 3> R = get_Rmnk(N);
    auto distances = [&](const unsigned int &mu, const unsigned int &nu, const unsigned int &gamma) {
        const Eigen::Tensor<double, 3> symQ = get_symQ(N, size, apply_gates(psi, N, mu, nu, gamma));
        return std::pair<double, double>(hellinger_distance2(symQ, get_Gfunc(N, size, symQ)), hellinger_distance2(symQ, R));
    };
    double expected_G = 0, expected_R = 0;
    for (unsigned int mu = 0; mu < size; mu++)
        for (unsigned int nu = 0; nu < size; nu++)
            for (unsigned int gamma = 0; gamma < size; gamma++) {
                const auto [G, R] = distances(mu, nu, gamma);
                expected_G = std::max(expected_G, G);
                expected_R = std::max(expected_R, R);
            }
    double max_G, max_R;
    std::tuple<unsigned int, unsigned int, unsigned int> gates_G, gates_R;
    max_lClifford_distances(N, size, psi, max_G, max_R, gates_G, gates_R);
    const std::string name = label + " N=" + std::to_string(N) + " H^gamma Z^mu X^nu ";
    check(name + "max G", max_G, expected_G, 1e-9);
    check(name + "max R", max_R, expected_R, 1e-9);
    // The returned gates must reproduce the maxima
    check(name + "gates G", std::apply(distances, gates_G).first, max_G, 1e-9);
    check(name + "gates R", std::apply(distances, gates_R).second, max_R, 1e-9);
}

int main() {
    for (unsigned int N : {2u, 3u, 4u, 5u}) {
        check_gmnk(N);
        check_su2_characteristic(N);
    }
    for (unsigned int N : {2u, 3u, 4u}) {
        const unsigned int size = 1 << N;
        Eigen::VectorXcd generic(size); // No symmetries, so that the order of the gates matters
        for (unsigned int kappa = 0; kappa < size; kappa++)
            generic(kappa) = cd(std::cos(1.3 * kappa * kappa + 0.4), std::sin(2.1 * kappa + 0.9) * std::cos(0.5 * kappa));
        generic.normalize();
        check_lClifford("generic", N, generic);
        check_lClifford("GHZ", N, GHZ_state(N).cast<cd>());
        check_lClifford("W", N, W_state(N, size).cast<cd>());
    }

    // Several N in the same process, so that stale caches are caught as well
    for (unsigned int N : {4u, 6u, 8u}) {
        const unsigned int size = 1 << N;
        check_state("coherent", N, su2_coherent_state(N, size, 1.1, 0.7)); // Generic direction, sensitive to any axis swap
        check_state("GHZ", N, GHZ_state(N).cast<cd>());
        check_state("cluster", N, cluster_state(N, size).cast<cd>());
        check_state("singlet", N, singlet_state(N).cast<cd>());
        check_state("W", N, W_state(N, size).cast<cd>());
        check_state("Dicke_sup", N, Dicke_superposition(N, size).cast<cd>());

        // The real overload must agree with the complex one
        check("real vs complex overload", (pure_Qfunc_from_operational(N, size, W_state(N, size)) - pure_Qfunc_from_operational(N, size, Eigen::VectorXcd(W_state(N, size).cast<cd>()))).cwiseAbs().maxCoeff(), 0, 1e-12);

        // Coherent states along x and z only differ by a relabelling of the axes
        const Eigen::Tensor<double, 3> Qx = get_symQ(N, size, su2_coherent_state(N, size, EIGEN_PI / 2, 0));
        const Eigen::Tensor<double, 3> Qz = get_symQ(N, size, su2_coherent_state(N, size, 0, 0));
        check("coherent x vs z", hellinger_distance2(Qx, get_Gfunc(N, size, Qx)), hellinger_distance2(Qz, get_Gfunc(N, size, Qz)), 1e-6);

        // True singlets: XX = YY = ZZ = -1 on each pair
        const Eigen::VectorXcd singlet = singlet_state(N).cast<cd>();
        for (unsigned int j = 0; j < N; j += 2)
            for (char P : {'X', 'Y', 'Z'})
                check(std::string("singlet ") + P + P, pair_correlation(singlet, P, j, j + 1), -1, 1e-12);

        // Ring cluster: stabilized by Z_{j-1} X_j Z_{j+1} for every j
        const Eigen::VectorXd cluster = cluster_state(N, size);
        for (unsigned int j = 0; j < N; j++) {
            const unsigned int z_mask = (1u << ((j + 1) % N)) | (1u << ((j + N - 1) % N));
            double stabilizer = 0;
            for (unsigned int kappa = 0; kappa < size; kappa++)
                stabilizer += cluster(kappa ^ (1u << j)) * sign(std::popcount(kappa & z_mask)) * cluster(kappa);
            check("ring cluster stabilizer", stabilizer, 1, 1e-12);
        }
    }
    // GHZ: T = diag(1/2, 1/2, (N+2)/6)
    double Sx, Sy, Sz;
    const Eigen::Matrix3d T = get_correlation_matrix(6, 64, get_symQ(6, 64, GHZ_state(6)), Sx, Sy, Sz);
    check("GHZ T", (T - Eigen::Vector3d(0.5, 0.5, 8.0 / 6).asDiagonal().toDenseMatrix()).cwiseAbs().maxCoeff(), 0, 1e-12);

    std::printf(failures ? "%d checks FAILED\n" : "All checks passed\n", failures);
    return failures != 0;
}
