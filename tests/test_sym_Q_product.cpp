// Checks sym_Q_product (sym_Q.h) against the dense sym_Q_from_operator of the Kronecker power,
// for random non-Hermitian site operators, and its trace and finiteness for hundreds of qubits.
// Build and run with CMake from DiscreteSpace/: cmake -S . -B build && cmake --build build && (cd build && ctest -R test_sym_Q_product --output-on-failure)
#include<cmath>
#include<complex>
#include<cstdlib>
#include<iostream>
#include<random>

#include<Eigen/Dense>
#include<star_product.h>
#include<sym_space.h>
#include<sym_Q.h>

int main() {
    std::mt19937 rng(7);
    std::normal_distribution<double> gauss;
    int failures = 0;

    for (int trial = 0; trial < 3; trial++) {
        Eigen::Matrix2cd site;
        for (int i = 0; i < 4; i++) {
            site(i / 2, i % 2) = {gauss(rng), gauss(rng)};
        }
        Eigen::MatrixXcd power = Eigen::MatrixXcd::Identity(1, 1);
        for (unsigned N = 1; N <= 6; N++) {
            Eigen::MatrixXcd next(power.rows() * 2, power.cols() * 2);
            for (Eigen::Index r = 0; r < power.rows(); r++) {
                for (Eigen::Index c = 0; c < power.cols(); c++) {
                    next.block<2, 2>(2 * r, 2 * c) = power(r, c) * site;
                }
            }
            power = next;
            const SymQTensor reference = sym_Q_from_operator(power);
            const SymQTensor product = sym_Q_product(site, N);
            double error = 0, scale = 0;
            for (Eigen::Index p = 0; p < reference.size(); p++) {
                error = std::max(error, std::abs(product.data()[p] - reference.data()[p]));
                scale = std::max(scale, std::abs(reference.data()[p]));
            }
            const double relative = error / scale;
            if (!(relative < 1e-12)) {
                std::cout << "FAIL trial " << trial << " N=" << N << " relative error " << relative << std::endl;
                failures++;
            }
        }
    }
    std::cout << "Dense comparison done for N <= 6" << std::endl;

    // |+x><+x| for many qubits: the raw orbit sums add up to 2^N (trace 1), all finite and non-negative
    Eigen::Matrix2cd plus_x;
    plus_x << 0.5, 0.5, 0.5, 0.5;
    for (unsigned N : {50u, 200u}) {
        const SymQTensor q = sym_Q_product(plus_x, N);
        long double total = 0;
        bool finite = true, non_negative = true;
        sym_space_loop(N, [&](int m, int n, int k) {
            const std::complex<double> v = q(m, n, k);
            finite = finite && std::isfinite(v.real()) && std::isfinite(v.imag());
            non_negative = non_negative && v.real() >= 0 && std::abs(v.imag()) <= 1e-12 * std::abs(v.real()) + 1e-300;
            total += v.real();
        });
        const double trace = static_cast<double>(total / std::pow(2.0L, N));
        std::cout << "N=" << N << " trace " << trace << std::endl;
        if (!finite || !non_negative || !(std::abs(trace - 1) < 1e-9)) {
            std::cout << "FAIL N=" << N << " finite=" << finite << " non_negative=" << non_negative << std::endl;
            failures++;
        }
    }

    if (failures > 0) {
        std::cout << failures << " checks FAILED" << std::endl;
        return EXIT_FAILURE;
    }
    std::cout << "All checks passed" << std::endl;
    return EXIT_SUCCESS;
}
