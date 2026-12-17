#ifndef SYM_Q_H
#define SYM_Q_H

// Symmetrized Q functions of operators and states on the symmetric space (m, n, k): construction from
// states, Q functions, characteristic functions and product operators, and conversion between dense
// operators and raw orbit sums. The general symmetric space tools are in sym_space.h.
//
// Results are compact SymFunction storage (sym_function.h), which converts implicitly to the (N+1)^3
// cube tensors used before (initialize a tensor from it, or call .to_cube(); plain assignment to an
// existing Eigen tensor does not compile). Saved files keep the cube format.

#include<complex>
#include<string>
#include<Eigen/Dense>
#include<unsupported/Eigen/CXX11/Tensor>
#include "sym_function.h"
#include "sym_space.h"

// Raw orbit sums of the tetrahedral Q function in the (m, n, k) layout of get_symQ, for complex operators
using SymQTensor = Eigen::Tensor<std::complex<double>, 3>;

// Returns the symmetrized Q function for a given state (specified by its Q function)
SymFunction<double> get_symQ(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::MatrixXd &Qfunc);

// Returns the symmetrized Q function for a given state (specified by its operational basis expansion). Assumes the state has no complex phases
SymFunction<double> get_symQ(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::VectorXd &state);

// Returns the symmetrized Q function for a given state (specified by its operational basis expansion)
SymFunction<double> get_symQ(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::VectorXcd &state);

// Returns the symmetrized Q function of Z^mu X^nu |state> from the Q function of |state>, without recomputing the latter
SymFunction<double> get_displaced_symQ(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::MatrixXd &Qfunc, const unsigned int &mu, const unsigned int &nu);

// The same, stored in symQ to avoid allocations; symQ must already have the right size (compact, or the
// (N+1)^3 cube for loops that still work on cube tensors)
void get_displaced_symQ(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::MatrixXd &Qfunc, const unsigned int &mu, const unsigned int &nu, SymFunction<double> &symQ);
void get_displaced_symQ(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::MatrixXd &Qfunc, const unsigned int &mu, const unsigned int &nu, Eigen::Tensor<double, 3> &symQ);

// Returns the symmetric Q function of a state given by its characteristic function. characteristic(p, q, r) is the sum of the expected values of all Pauli strings with Z weight p, X weight q and r = h(gamma + eta), including their signs
template<typename T>
SymFunction<double> characteristic_symQ(unsigned int const &n_qubits,
        unsigned int const & /* qubitstate_size */, const Eigen::Tensor<T, 3> &characteristic) {
    const Eigen::Index d=Eigen::Index(n_qubits)+1;
    for (int axis=0; axis<3; ++axis)
        if (characteristic.dimension(axis)!=d)
            throw std::invalid_argument("characteristic must have shape (N+1)^3");
    SymFunction<double> weighted(static_cast<int>(n_qubits));
    weighted.for_each([&](std::size_t i,int p,int q,int r) {
        weighted[i]=characteristic(p,q,r)*std::pow(1/std::sqrt(3.),(p+q+r)/2);
    });
    return gmnk_transform(weighted,true);
}

// Returns the raw symmetrized Q function (orbit sums, as in get_symQ) of the product operator site^{⊗N},
// in O(N^3) time and memory without any dense 2^N workspace, so it works for hundreds of qubits.
// Each site contributes one of its four tetrahedral samples Tr(site Π_p), so every entry is a
// multinomial count times a product of powers of them, evaluated with logarithms to avoid overflow.
// site may be any 2x2 operator, not only a state
SymFunction<std::complex<double>> sym_Q_product(const Eigen::Matrix2cd &site, unsigned int n_qubits);

// Convert an arbitrary 2^N-square operator to raw orbit sums. Inverting the
// grid reconstructs its site-permutation average. Both use a dense workspace
// of O(4^N) and O(N 4^N) time; entries may be complex.
SymFunction<std::complex<double>> sym_Q_from_operator(Eigen::MatrixXcd matrix);
Eigen::MatrixXcd operator_from_sym_Q(const SymFunction<std::complex<double>>& q);
Eigen::MatrixXcd operator_from_sym_Q(const SymQTensor& q);

// Saves the symQfunc in data/symQfuncs/filename using a csv format (always the (N+1)^3 cube layout)
inline void save_symQfunc(const Eigen::Tensor<double,3> &symQfunc, const std::string &filename) {
    save_sym_func(symQfunc, "symQfuncs/" + filename);
}
inline void save_symQfunc(const SymFunction<double> &symQfunc, const std::string &filename) {
    save_symQfunc(symQfunc.to_cube(), filename);
}

#endif
