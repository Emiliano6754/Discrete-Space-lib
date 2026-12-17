#ifndef SYM_Q_H
#define SYM_Q_H

// Symmetrized Q functions of operators and states on the symmetric space (m, n, k): construction from
// states, Q functions, characteristic functions and product operators, and conversion between dense
// operators and raw orbit sums. The general symmetric space tools are in sym_space.h

#include<complex>
#include<string>
#include<Eigen/Dense>
#include<unsupported/Eigen/CXX11/Tensor>
#include "sym_space.h"

// Raw orbit sums of the tetrahedral Q function in the (m, n, k) layout of get_symQ, for complex operators
using SymQTensor = Eigen::Tensor<std::complex<double>, 3>;

// Returns the symmetrized Q function for a given state (specified by its Q function)
Eigen::Tensor<double, 3> get_symQ(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::MatrixXd &Qfunc);

// Returns the symmetrized Q function for a given state (specified by its operational basis expansion). Assumes the state has no complex phases
Eigen::Tensor<double, 3> get_symQ(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::VectorXd &state);

// Returns the symmetrized Q function for a given state (specified by its operational basis expansion)
Eigen::Tensor<double, 3> get_symQ(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::VectorXcd &state);

// Returns the symmetrized Q function of Z^mu X^nu |state> from the Q function of |state>, without recomputing the latter
Eigen::Tensor<double, 3> get_displaced_symQ(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::MatrixXd &Qfunc, const unsigned int &mu, const unsigned int &nu);

// Returns the symmetrized Q function of Z^mu X^nu |state> from the Q function of |state>, without recomputing the latter. Stores it in symQ to avoid allocations, which must already have the right dimensions
void get_displaced_symQ(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::MatrixXd &Qfunc, const unsigned int &mu, const unsigned int &nu, Eigen::Tensor<double, 3> &symQ);

// Returns the symmetric Q function of a state given by its characteristic function, as an Eigen::Tensor. characteristic(p, q, r) is the sum of the expected values of all Pauli strings with Z weight p, X weight q and r = h(gamma + eta), including their signs
template<typename T>
Eigen::Tensor<double, 3> characteristic_symQ(unsigned int const &n_qubits,
        unsigned int const & /* qubitstate_size */, const Eigen::Tensor<T, 3> &characteristic) {
    const Eigen::Index d=Eigen::Index(n_qubits)+1;
    for (int axis=0; axis<3; ++axis)
        if (characteristic.dimension(axis)!=d)
            throw std::invalid_argument("characteristic must have shape (N+1)^3");
    Eigen::Tensor<double,3> weighted(d,d,d);
    weighted.setZero();
    sym_space_loop(n_qubits,[&](int p,int q,int r) {
        weighted(p,q,r)=characteristic(p,q,r)*std::pow(1/std::sqrt(3.),(p+q+r)/2);
    });
    return gmnk_transform(weighted,true);
}

// Returns the raw symmetrized Q function (orbit sums, as in get_symQ) of the product operator site^{⊗N},
// in O(N^3) time and memory without any dense 2^N workspace, so it works for hundreds of qubits.
// Each site contributes one of its four tetrahedral samples Tr(site Π_p), so every entry is a
// multinomial count times a product of powers of them, evaluated with logarithms to avoid overflow.
// site may be any 2x2 operator, not only a state
Eigen::Tensor<std::complex<double>, 3> sym_Q_product(const Eigen::Matrix2cd &site, unsigned int n_qubits);

// Convert an arbitrary 2^N-square operator to raw orbit sums. Inverting the
// grid reconstructs its site-permutation average. Both use a dense workspace
// of O(4^N) and O(N 4^N) time; entries may be complex.
SymQTensor sym_Q_from_operator(Eigen::MatrixXcd matrix);
Eigen::MatrixXcd operator_from_sym_Q(const SymQTensor& q);

// Saves the symQfunc in data/symQfuncs/filename using a csv format
inline void save_symQfunc(const Eigen::Tensor<double,3> &symQfunc, const std::string &filename) {
    save_sym_func(symQfunc, "symQfuncs/" + filename);
}

#endif
