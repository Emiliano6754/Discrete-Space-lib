// Checks the operators in Pauli.h against their definitions, and their averages against the P functions in sym_space.h.
// From DiscreteSpace/, after running build.sh (-march=native must match the library):
//   g++ -I ../lib/eigen -Iinclude -O2 -march=native -fopenmp -std=c++23 tests/test_pauli.cpp build/libdiscrete_space.a -o build/test_pauli.o && ./build/test_pauli.o
#include<cmath>
#include<complex>
#include<cstdio>
#include<string>
#include<vector>
#include<Eigen/Dense>
#include<Eigen/Geometry>
#include<unsupported/Eigen/KroneckerProduct>
#include<unsupported/Eigen/MatrixFunctions>
#include<Pauli.h>
#include<Qfunc.h>
#include<states.h>
#include<sym_space.h>

using cd = std::complex<double>;
using Eigen::MatrixXcd;
static const cd I(0, 1);
static int failures = 0;

static void check(const std::string &name, const double &error, const double &tol = 1e-10) {
    if (!(error <= tol)) { // Also fails for NaN
        failures++;
        std::printf("FAIL %s: error %.3g\n", name.c_str(), error);
    }
}
static void check(const std::string &name, const MatrixXcd &A, const MatrixXcd &B) {
    check(name, (A - B).cwiseAbs().maxCoeff());
}

// Tensor product of ops, where ops[0] acts on the rightmost bit
static MatrixXcd tensor(const std::vector<MatrixXcd> &ops) {
    MatrixXcd res = MatrixXcd::Identity(1, 1);
    for (const MatrixXcd &op : ops) res = Eigen::kroneckerProduct(op, res).eval();
    return res;
}

int main() {
    const MatrixXcd id = MatrixXcd::Identity(2, 2);
    check("XY = iZ", sigma_x * sigma_y, I * sigma_z);
    check("YZ = iX", sigma_y * sigma_z, I * sigma_x);
    check("ZX = iY", sigma_z * sigma_x, I * sigma_y);

    check("D(0,0) = I", displacement_operator(1, 0, 0), id);
    check("D(1,0) = Z", displacement_operator(1, 1, 0), sigma_z);
    check("D(0,1) = X", displacement_operator(1, 0, 1), sigma_x);
    check("D(1,1) = Y", displacement_operator(1, 1, 1), sigma_y);

    for (unsigned int N : {1u, 2u, 3u, 4u}) {
        const unsigned int size = 1 << N;
        const std::string n = " N=" + std::to_string(N);
        const MatrixXcd Sx = Sx_operator(N), Sy = Sy_operator(N), Sz = Sz_operator(N);

        MatrixXcd sum_x = MatrixXcd::Zero(size, size), sum_y = sum_x, sum_z = sum_x;
        for (unsigned int j = 0; j < N; j++) {
            std::vector<MatrixXcd> ops(N, id);
            ops[j] = sigma_x; sum_x += tensor(ops);
            ops[j] = sigma_y; sum_y += tensor(ops);
            ops[j] = sigma_z; sum_z += tensor(ops);
        }
        check("Sx" + n, Sx, sum_x);
        check("Sy" + n, Sy, sum_y);
        check("Sz" + n, Sz, sum_z);
        check("[Sx,Sy] = 2i Sz" + n, Sx * Sy - Sy * Sx, 2.0 * I * Sz);
        check("Sx2" + n, Sx2_operator(N), sum_x * sum_x);
        check("Sy2" + n, Sy2_operator(N), sum_y * sum_y);
        check("Sz2" + n, Sz2_operator(N), sum_z * sum_z);
        check("{Sy,Sz}/2" + n, aSySz_operator(N), (sum_y * sum_z + sum_z * sum_y) / 2.0);
        check("{Sz,Sx}/2" + n, aSzSx_operator(N), (sum_z * sum_x + sum_x * sum_z) / 2.0);
        check("{Sx,Sy}/2" + n, aSxSy_operator(N), (sum_x * sum_y + sum_y * sum_x) / 2.0);

        const MatrixXcd S2 = S2_operator(N);
        check("S2" + n, S2, sum_x * sum_x + sum_y * sum_y + sum_z * sum_z);

        // Rotations, around a generic axis
        const Eigen::Vector3d v = Eigen::Vector3d(1, -2, 3).normalized();
        const MatrixXcd generator = -I * 0.5 * 0.37 * (v(0) * sum_x + v(1) * sum_y + v(2) * sum_z);
        const MatrixXcd U = global_rotation(N, 0.37, v);
        check("rotation" + n, U, generator.exp());
        check("rotations preserve S2" + n, U * S2, S2 * U);
        // The Bloch vector must rotate by theta around v (Rodrigues' formula)
        const Eigen::VectorXcd coherent = su2_coherent_state(N, size, 1.1, 0.7), rotated = U * coherent;
        auto bloch = [&](const Eigen::VectorXcd &state) {
            return Eigen::Vector3d(expected_value(Sx, state).real(), expected_value(Sy, state).real(), expected_value(Sz, state).real());
        };
        check("rotation of the Bloch vector" + n, (bloch(rotated) - Eigen::AngleAxisd(0.37, v) * bloch(coherent)).cwiseAbs().maxCoeff());

        // Displacements, for all alpha and beta
        for (unsigned int alpha = 0; alpha < size; alpha++)
            for (unsigned int beta = 0; beta < size; beta++) {
                std::vector<MatrixXcd> paulis(N, id);
                for (unsigned int j = 0; j < N; j++) {
                    const bool a = (alpha >> j) & 1, b = (beta >> j) & 1;
                    if (a && b) paulis[j] = sigma_y;
                    else if (a) paulis[j] = sigma_z;
                    else if (b) paulis[j] = sigma_x;
                }
                check("displacement" + n, displacement_operator(N, alpha, beta), tensor(paulis));
            }
    }

    // Displaced symmetrized Q functions against the ones of the displaced states, for a state without symmetries
    {
        const unsigned int N = 3, size = 8;
        Eigen::VectorXcd generic(size);
        for (unsigned int kappa = 0; kappa < size; kappa++)
            generic(kappa) = cd(std::cos(1.3 * kappa * kappa + 0.4), std::sin(2.1 * kappa + 0.9));
        generic.normalize();
        const Eigen::MatrixXd Qfunc = pure_Qfunc_from_operational(N, size, generic);
        for (unsigned int mu = 0; mu < size; mu++)
            for (unsigned int nu = 0; nu < size; nu++) {
                const Eigen::Tensor<double, 3> expected = get_symQ(N, size, Eigen::VectorXcd(displacement_operator(N, mu, nu) * generic));
                const Eigen::Tensor<double, 0> max_diff = (get_displaced_symQ(N, size, Qfunc, mu, nu) - expected).abs().maximum();
                check("displaced symQ", max_diff(0));
            }
    }

    // Averages of every operator against the ones obtained from the symmetrized Q function
    for (unsigned int N : {4u, 6u}) {
        const unsigned int size = 1 << N;
        const std::vector<std::pair<std::string, Eigen::VectorXcd>> states = {
            {"coherent", su2_coherent_state(N, size, 1.1, 0.7)}, {"GHZ", GHZ_state(N).cast<cd>()}, {"cluster", cluster_state(N, size).cast<cd>()},
            {"singlet", singlet_state(N).cast<cd>()}, {"W", W_state(N, size).cast<cd>()}, {"Dicke superposition", Dicke_superposition(N, size).cast<cd>()}
        };
        for (const auto &[label, state] : states) {
            double Sx, Sy, Sz, Sx2, Sy2, Sz2, SySz, SzSx, SxSy;
            const Eigen::VectorXcd displaced = displacement_operator(N, 5, 3) * state; // Breaks the permutation symmetry
            cartesian_ang_operator_averages(N, size, get_symQ(N, size, displaced), Sx, Sy, Sz, Sx2, Sy2, Sz2, SySz, SzSx, SxSy);
            auto compare = [&](const std::string &op_name, const MatrixXcd &op, const double &expected) {
                check(label + " " + op_name + " N=" + std::to_string(N), std::abs(expected_value(op, displaced) - expected), 1e-5);
            };
            compare("Sx", Sx_operator(N), Sx);
            compare("Sy", Sy_operator(N), Sy);
            compare("Sz", Sz_operator(N), Sz);
            compare("Sx2", Sx2_operator(N), Sx2);
            compare("Sy2", Sy2_operator(N), Sy2);
            compare("Sz2", Sz2_operator(N), Sz2);
            compare("S2", S2_operator(N), Sx2 + Sy2 + Sz2);
            compare("{Sy,Sz}/2", aSySz_operator(N), SySz);
            compare("{Sz,Sx}/2", aSzSx_operator(N), SzSx);
            compare("{Sx,Sy}/2", aSxSy_operator(N), SxSy);
        }
        // Permutation symmetric states have the maximum S2, and singlets have S2 = 0
        check("S2 of GHZ", std::abs(expected_value(S2_operator(N), GHZ_state(N).cast<cd>()) - static_cast<double>(N * (N + 2))));
        check("S2 of singlets", std::abs(expected_value(S2_operator(N), singlet_state(N).cast<cd>())));
    }
    if (failures) std::printf("%d checks FAILED\n", failures);
    else std::printf("All checks passed\n");
    return failures != 0;
}
