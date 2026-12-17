#include "Pauli.h"
#include<bit>
#include<cmath>
#include<unsupported/Eigen/KroneckerProduct>
#include "discrete_math.h"

static constexpr std::complex<double> I_UNIT(0.0, 1.0);

// Single qubit Pauli gates
const Eigen::Matrix2cd sigma_x {{0.0, 1.0}, {1.0, 0.0}};
const Eigen::Matrix2cd sigma_y {{0.0, -I_UNIT}, {I_UNIT, 0.0}};
const Eigen::Matrix2cd sigma_z {{1.0, 0.0}, {0.0, -1.0}};

// Returns the displacement operator i^(alpha•beta) X^beta Z^alpha = (-i)^(alpha•beta) Z^alpha X^beta, where the j-th bits (a, b) of alpha and beta are the powers of the gates acting on the j-th qubit. It is the tensor product of the Pauli gates given by (0,0) -> I, (1,0) -> Z, (0,1) -> X and (1,1) -> Y.
// The exponent alpha•beta is the number of Y gates, as an integer and not modulo 2. Notice that i^(alpha•beta) Z^alpha X^beta gives -Y for each (1,1) instead, as ZX = iY
Eigen::MatrixXcd displacement_operator(const unsigned int &n_qubits, const unsigned int &alpha, const unsigned int &beta) {
    const unsigned int qubitstate_size = 1 << n_qubits;
    Eigen::MatrixXcd D = Eigen::MatrixXcd::Zero(qubitstate_size, qubitstate_size);
    static const std::complex<double> i_powers[4] = {1.0, I_UNIT, -1.0, -I_UNIT};
    const std::complex<double> phase = i_powers[std::popcount(alpha & beta) % 4];
    // X^beta Z^alpha |kappa> = (-1)^tr(alpha kappa) |kappa + beta>
    for (unsigned int kappa = 0; kappa < qubitstate_size; kappa++) {
        D(kappa ^ beta, kappa) = phase * sign(trace(alpha, kappa));
    }
    return D;
}

// Returns the global rotation e^(-i theta n•S / 2), which rotates Bloch vectors by an angle theta around n. Assumes n is normalized
Eigen::MatrixXcd global_rotation(const unsigned int &n_qubits, const double &theta, const Eigen::Vector3d &n) {
    // The rotation is the tensor product of e^(-i theta n•sigma / 2) = cos(theta/2) - i sin(theta/2) n•sigma over all qubits
    const Eigen::Matrix2cd single_rotation = std::cos(theta / 2) * Eigen::Matrix2cd::Identity() - I_UNIT * std::sin(theta / 2) * (n(0) * sigma_x + n(1) * sigma_y + n(2) * sigma_z);
    Eigen::MatrixXcd rotation = Eigen::MatrixXcd::Identity(1, 1);
    for (unsigned int j = 0; j < n_qubits; j++) {
        rotation = Eigen::kroneckerProduct(single_rotation, rotation).eval();
    }
    return rotation;
}

// Returns the sum over all qubits of the single qubit operator op
static Eigen::MatrixXcd collective_operator(const unsigned int &n_qubits, const Eigen::Matrix2cd &op) {
    const unsigned int qubitstate_size = 1 << n_qubits;
    Eigen::MatrixXcd S = Eigen::MatrixXcd::Zero(qubitstate_size, qubitstate_size);
    for (unsigned int kappa = 0; kappa < qubitstate_size; kappa++) {
        for (unsigned int j = 0; j < n_qubits; j++) {
            const unsigned int bit = get_bit(kappa, j);
            S(kappa, kappa) += op(bit, bit);
            S(kappa ^ (1 << j), kappa) += op(1 - bit, bit);
        }
    }
    return S;
}

// Returns {A, B}/2
static Eigen::MatrixXcd symmetrized_product(const Eigen::MatrixXcd &A, const Eigen::MatrixXcd &B) {
    return 0.5 * (A * B + B * A);
}

// Returns Sx
Eigen::MatrixXcd Sx_operator(const unsigned int &n_qubits) {
    return collective_operator(n_qubits, sigma_x);
}

// Returns Sy
Eigen::MatrixXcd Sy_operator(const unsigned int &n_qubits) {
    return collective_operator(n_qubits, sigma_y);
}

// Returns Sz
Eigen::MatrixXcd Sz_operator(const unsigned int &n_qubits) {
    return collective_operator(n_qubits, sigma_z);
}

// Returns Sx^2
Eigen::MatrixXcd Sx2_operator(const unsigned int &n_qubits) {
    const Eigen::MatrixXcd Sx = Sx_operator(n_qubits);
    return Sx * Sx;
}

// Returns Sy^2
Eigen::MatrixXcd Sy2_operator(const unsigned int &n_qubits) {
    const Eigen::MatrixXcd Sy = Sy_operator(n_qubits);
    return Sy * Sy;
}

// Returns Sz^2
Eigen::MatrixXcd Sz2_operator(const unsigned int &n_qubits) {
    const Eigen::MatrixXcd Sz = Sz_operator(n_qubits);
    return Sz * Sz;
}

// Returns the total angular momentum S^2 = Sx^2 + Sy^2 + Sz^2
Eigen::MatrixXcd S2_operator(const unsigned int &n_qubits) {
    return Sx2_operator(n_qubits) + Sy2_operator(n_qubits) + Sz2_operator(n_qubits);
}

// Returns {Sy, Sz}/2
Eigen::MatrixXcd aSySz_operator(const unsigned int &n_qubits) {
    return symmetrized_product(Sy_operator(n_qubits), Sz_operator(n_qubits));
}

// Returns {Sz, Sx}/2
Eigen::MatrixXcd aSzSx_operator(const unsigned int &n_qubits) {
    return symmetrized_product(Sz_operator(n_qubits), Sx_operator(n_qubits));
}

// Returns {Sx, Sy}/2
Eigen::MatrixXcd aSxSy_operator(const unsigned int &n_qubits) {
    return symmetrized_product(Sx_operator(n_qubits), Sy_operator(n_qubits));
}

// Returns the expected value <state|op|state>, assuming state is normalized. It is real up to numerical error if op is hermitian
std::complex<double> expected_value(const Eigen::MatrixXcd &op, const Eigen::VectorXcd &state) {
    return state.dot(op * state); // dot conjugates its left side
}
