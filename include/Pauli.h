#ifndef PAULI_H
#define PAULI_H

#include<complex>
#include<Eigen/Dense>

// All operators are written in the operational basis |kappa>, where the j-th bit of kappa (from right to left) is the state of the j-th qubit, as in the rest of the library.
// The collective operators follow the convention S_j = sum_i sigma_j^(i), without a factor of 1/2. Then [Sx, Sy] = 2i Sz and the maximum value of S^2 is N(N + 2)

// Single qubit Pauli gates
extern const Eigen::Matrix2cd sigma_x;
extern const Eigen::Matrix2cd sigma_y;
extern const Eigen::Matrix2cd sigma_z;

// Returns the displacement operator i^(alpha•beta) X^beta Z^alpha = (-i)^(alpha•beta) Z^alpha X^beta, where the j-th bits (a, b) of alpha and beta are the powers of the gates acting on the j-th qubit. It is the tensor product of the Pauli gates given by (0,0) -> I, (1,0) -> Z, (0,1) -> X and (1,1) -> Y.
// The exponent alpha•beta is the number of Y gates, as an integer and not modulo 2. Notice that i^(alpha•beta) Z^alpha X^beta gives -Y for each (1,1) instead, as ZX = iY
Eigen::MatrixXcd displacement_operator(const unsigned int &n_qubits, const unsigned int &alpha, const unsigned int &beta);

// Returns the global rotation e^(-i theta n•S / 2), which rotates Bloch vectors by an angle theta around n. Assumes n is normalized
Eigen::MatrixXcd global_rotation(const unsigned int &n_qubits, const double &theta, const Eigen::Vector3d &n);

// Returns the collective angular momentum operators
Eigen::MatrixXcd Sx_operator(const unsigned int &n_qubits);
Eigen::MatrixXcd Sy_operator(const unsigned int &n_qubits);
Eigen::MatrixXcd Sz_operator(const unsigned int &n_qubits);

// Returns the squares of the collective angular momentum operators
Eigen::MatrixXcd Sx2_operator(const unsigned int &n_qubits);
Eigen::MatrixXcd Sy2_operator(const unsigned int &n_qubits);
Eigen::MatrixXcd Sz2_operator(const unsigned int &n_qubits);

// Returns the total angular momentum S^2 = Sx^2 + Sy^2 + Sz^2
Eigen::MatrixXcd S2_operator(const unsigned int &n_qubits);

// Returns the symmetrized products {Si, Sj}/2 = (Si Sj + Sj Si)/2, as in get_aSySz_Pfunc and similar in sym_space.h
Eigen::MatrixXcd aSySz_operator(const unsigned int &n_qubits);
Eigen::MatrixXcd aSzSx_operator(const unsigned int &n_qubits);
Eigen::MatrixXcd aSxSy_operator(const unsigned int &n_qubits);

// Returns the expected value <state|op|state>, assuming state is normalized. It is real up to numerical error if op is hermitian
std::complex<double> expected_value(const Eigen::MatrixXcd &op, const Eigen::VectorXcd &state);

#endif
