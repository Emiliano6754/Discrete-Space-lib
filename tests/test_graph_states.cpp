// Checks the graph state formulas (stabilizer signs, characteristic, Q and symmetrized Q functions) against the explicit state, for every labelled graph with 2 to 5 vertices.
// Build and run with CMake from DiscreteSpace/: cmake -S . -B build && cmake --build build && (cd build && ctest -R test_graph_states --output-on-failure)
#include<bit>
#include<cmath>
#include<complex>
#include<cstdio>
#include<iostream>
#include<string>
#include<Eigen/Dense>
#include<Qfunc.h>
#include<discrete_math.h>
#include<sym_space.h>
#include "graph.h"
#include "graph_state.h"
#include "sym_Q.h"

static int failures = 0;

static void check(const std::string &name, const double &error, const double &tol) {
    if (!(error <= tol)) { // Also fails for NaN
        failures++;
        if (failures <= 20) std::printf("FAIL %s: error %.3g\n", name.c_str(), error);
    }
}

// <psi| P |psi>, where P is the tensor product of X, Y, Z given by i^(gamma.eta) Z^gamma X^eta up to the sign that makes it hermitian (Y = -i Z X)
static double pauli_average(const Eigen::VectorXcd &psi, const unsigned int &gamma, const unsigned int &eta) {
    std::complex<double> res = 0;
    for (unsigned int kappa = 0; kappa < psi.size(); kappa++)
        res += std::conj(psi(kappa)) * sign(std::popcount(kappa & gamma)) * psi(kappa ^ eta);
    for (int j = 0; j < std::popcount(gamma & eta); j++)
        res *= std::complex<double>(0, -1);
    return res.real();
}

static void check_graph(const unsigned int &N, const simple_graph &graph, const std::string &name) {
    const unsigned int size = 1 << N;
    // Product of CZ gates on |+...+>
    Eigen::VectorXcd psi = Eigen::VectorXcd::Constant(size, 1.0 / std::sqrt(size));
    for (unsigned int a = 0; a < N; a++)
        for (unsigned int b = 0; b < a; b++)
            if (graph.get_adj()(a, b))
                for (unsigned int kappa = 0; kappa < size; kappa++)
                    if (((kappa >> a) & 1) && ((kappa >> b) & 1)) psi(kappa) = -psi(kappa);

    graph_state state(graph);
    check(name + " state", (state.get_operational_state() - psi).cwiseAbs().maxCoeff(), 1e-12);
    for (unsigned int eta = 0; eta < size; eta++)
        check(name + " stabilizer sign", std::abs(pauli_average(psi, graph * eta, eta) - graph.stabilizer_sign(eta)), 1e-12);

    Eigen::Tensor<double, 3> characteristic(N + 1, N + 1, N + 1);
    characteristic.setZero();
    for (unsigned int gamma = 0; gamma < size; gamma++)
        for (unsigned int eta = 0; eta < size; eta++)
            characteristic(std::popcount(gamma), std::popcount(eta), std::popcount(gamma ^ eta)) += pauli_average(psi, gamma, eta);
    const Eigen::Tensor<double, 0> diff_C = (characteristic - state.get_characteristic().cast<double>()).abs().maximum();
    const Eigen::Tensor<double, 0> diff_C2 = (characteristic - graph.characteristic().cast<double>()).abs().maximum();
    check(name + " characteristic", diff_C(0), 1e-9);
    check(name + " graph characteristic", diff_C2(0), 1e-9);

    // pure_Qfunc_from_operational is checked against its definition in DiscreteSpace/tests
    check(name + " Q", (state.get_Qfunc() - pure_Qfunc_from_operational(N, size, psi)).cwiseAbs().maxCoeff(), 1e-12);
    const double diff_Q = (state.get_symQ().values() - get_symQ(N, size, psi).values()).abs().maxCoeff();
    check(name + " symQ", diff_Q, 1e-8);
    const auto expanded = state.get_kravchuk_symQ().as_binom_tensor();
    const Eigen::Tensor<double, 3> symQ_cube = state.get_symQ(); // Kravchuk expansions live on the cube
    const Eigen::Tensor<double, 0> diff_exp = (expanded - symQ_cube).abs().maximum();
    check(name + " Kravchuk symQ", diff_exp(0), 1e-8);
}

int main() {
    std::cout.setstate(std::ios_base::failbit); // Silence the timing messages of the library
    int count = 0;
    for (unsigned int N = 2; N <= 5; N++) {
        for (unsigned int edges = 0; edges < (1u << (N * (N - 1) / 2)); edges++) {
            simple_graph graph(N, false);
            unsigned int bit = 0;
            for (unsigned int a = 0; a < N; a++)
                for (unsigned int b = 0; b < a; b++, bit++)
                    if ((edges >> bit) & 1) graph.add_edge(a, b);
            check_graph(N, graph, "N=" + std::to_string(N) + " graph " + std::to_string(edges));
            count++;
        }
        // Both ways of building the complete graph, without loops
        simple_graph complete(N, false);
        complete.add_all_edges();
        const simple_graph connected(N, true);
        for (unsigned int j = 0; j < N; j++) {
            const unsigned int row = ((1u << N) - 1) ^ (1u << j);
            check("add_all_edges", complete.get_adj()[j] != row, 0);
            check("connected constructor", connected.get_adj()[j] != row, 0);
        }
    }
    if (failures) std::printf("%d checks FAILED\n", failures);
    else std::printf("All checks passed for %d graphs\n", count);
    return failures != 0;
}
