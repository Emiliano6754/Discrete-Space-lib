#include "sym_Q.h"
#include "tetrahedral_frame.h"
#include<array>
#include<bit>
#include<cmath>
#include<complex>
#include<Qfunc.h>

using namespace tetra_detail;

// Returns the symmetrized Q function for a given state (specified by its Q function)
Eigen::Tensor<double, 3> get_symQ(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::MatrixXd &Qfunc) {
    Eigen::Tensor<double, 3> symQ(n_qubits + 1, n_qubits + 1, n_qubits + 1);
    symQ.setZero();

    unsigned int halpha = 0;
    for(unsigned int alpha = 0; alpha < qubitstate_size; alpha++) {
        halpha = std::popcount(alpha);
        for (unsigned int beta = 0; beta < qubitstate_size; beta++) {
            symQ(halpha, std::popcount(beta), std::popcount(alpha^beta)) += Qfunc(alpha, beta);
        }
    }
    return symQ;
}

// Returns the symmetrized Q function for a given state (specified by its operational basis expansion). Assumes the state has no complex phases
Eigen::Tensor<double, 3> get_symQ(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::VectorXd &state) {
    const Eigen::MatrixXd Qfunc = pure_Qfunc_from_operational(n_qubits, qubitstate_size, state);
    return get_symQ(n_qubits, qubitstate_size, Qfunc);
}

// Returns the symmetrized Q function for a given state (specified by its operational basis expansion)
Eigen::Tensor<double, 3> get_symQ(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::VectorXcd &state) {
    const Eigen::MatrixXd Qfunc = pure_Qfunc_from_operational(n_qubits, qubitstate_size, state);
    return get_symQ(n_qubits, qubitstate_size, Qfunc);
}

// Returns the symmetrized Q function of Z^mu X^nu |state> from the Q function of |state>, without recomputing the latter
Eigen::Tensor<double, 3> get_displaced_symQ(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::MatrixXd &Qfunc, const unsigned int &mu, const unsigned int &nu) {
    Eigen::Tensor<double, 3> symQ(n_qubits + 1, n_qubits + 1, n_qubits + 1);
    get_displaced_symQ(n_qubits, qubitstate_size, Qfunc, mu, nu, symQ);
    return symQ;
}

// Returns the symmetrized Q function of Z^mu X^nu |state> from the Q function of |state>, without recomputing the latter. Stores it in symQ to avoid allocations, which must already have the right dimensions
void get_displaced_symQ(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::MatrixXd &Qfunc, const unsigned int &mu, const unsigned int &nu, Eigen::Tensor<double, 3> &symQ) {
    symQ.setZero();
    // The Q function of the displaced state is Q(alpha + mu, beta + nu). Qfunc is stored by columns, so alpha goes in the inner loop
    for (unsigned int beta = 0; beta < qubitstate_size; beta++) {
        const unsigned int hbeta = std::popcount(beta);
        for (unsigned int alpha = 0; alpha < qubitstate_size; alpha++) {
            symQ(std::popcount(alpha), hbeta, std::popcount(alpha ^ beta)) += Qfunc(alpha ^ mu, beta ^ nu);
        }
    }
}

// Returns the raw symmetrized Q function of the product operator site^{⊗N}
Eigen::Tensor<std::complex<double>, 3> sym_Q_product(const Eigen::Matrix2cd &site, unsigned int n_qubits) {
    // Tetrahedral samples Tr(site Π_ab), Π_ab = (I + n·σ)/2 with n = ((-1)^a, (-1)^(a+b), (-1)^b)/√3.
    // The pair (a, b) adds a to m, b to n and a xor b to k
    const std::complex<double> i(0, 1);
    std::array<std::complex<double>, 4> f{}; // Order (a,b) = 00, 10, 01, 11
    const std::array<std::array<int, 2>, 4> letters{{{0, 0}, {1, 0}, {0, 1}, {1, 1}}};
    for (int l = 0; l < 4; ++l) {
        const double x = letters[l][0] ? -1 : 1, z = letters[l][1] ? -1 : 1, y = x * z;
        Eigen::Matrix2cd projector;
        projector << 1.0 + z / std::sqrt(3.0), (x - i * y) / std::sqrt(3.0),
                     (x + i * y) / std::sqrt(3.0), 1.0 - z / std::sqrt(3.0);
        f[l] = (site * projector / 2.0).trace();
    }
    std::array<std::complex<double>, 4> log_f{};
    for (int l = 0; l < 4; ++l) {
        log_f[l] = f[l] == std::complex<double>(0) ? std::complex<double>(0) : std::log(f[l]);
    }

    Eigen::Tensor<std::complex<double>, 3> q(n_qubits + 1, n_qubits + 1, n_qubits + 1);
    q.setZero();
    const double lgamma_N = std::lgamma(n_qubits + 1.0);
    sym_space_loop(n_qubits, [&](int m, int n, int k) {
        // Number of sites of each kind (a,b): 11, 10, 01, 00
        const int c11 = (m + n - k) / 2, c10 = m - c11, c01 = n - c11;
        const int c00 = static_cast<int>(n_qubits) - c10 - c01 - c11;
        const std::array<int, 4> c{c00, c10, c01, c11};
        std::complex<double> log_value = lgamma_N;
        for (int l = 0; l < 4; ++l) {
            if (c[l] == 0) continue;
            if (f[l] == std::complex<double>(0)) return; // Entry is exactly zero
            log_value += static_cast<double>(c[l]) * log_f[l] - std::lgamma(c[l] + 1.0);
        }
        q(m, n, k) = std::exp(log_value);
    });
    return q;
}

SymQTensor sym_Q_from_operator(Eigen::MatrixXcd matrix) {
    const auto d=static_cast<std::size_t>(matrix.rows());
    if (matrix.rows()!=matrix.cols() || !std::has_single_bit(d))
        throw std::invalid_argument("operator dimension must be a power of two");
    const int N=std::countr_zero(d);
    transform_sites(matrix,frame().analysis);
    SymQTensor q(N+1,N+1,N+1);
    q.setZero();
    for (std::size_t a=0; a<d; ++a)
        for (std::size_t b=0; b<d; ++b)
            q(std::popcount(a),std::popcount(b),std::popcount(a^b))+=matrix(a,b);
    return q;
}

Eigen::MatrixXcd operator_from_sym_Q(const SymQTensor& q) {
    const int N=qubits(q);
    if (2*N >= int(std::numeric_limits<Eigen::Index>::digits) ||
        N >= int(std::numeric_limits<std::size_t>::digits)/2-2)
        throw std::length_error("dense operator exceeds addressable memory");
    const auto d=std::size_t{1}<<N;
    const auto multiplicity=get_Rmnk(N);
    Eigen::MatrixXcd matrix(d,d);
    for (std::size_t a=0; a<d; ++a)
        for (std::size_t b=0; b<d; ++b) {
            int m=std::popcount(a), n=std::popcount(b), k=std::popcount(a^b);
            matrix(a,b)=q(m,n,k)/multiplicity(m,n,k);
        }
    transform_sites(matrix,frame().synthesis);
    return matrix;
}
