#ifndef SYM_SPACE_H
#define SYM_SPACE_H

#include<fstream>
#include<iostream>
#include<filesystem>
#include<Eigen/Dense>
#include<unsupported/Eigen/CXX11/Tensor>
#include<kravchuk.h>

// Executes func(int m, int n, int k) over the whole valid triples (m, n, k) of the symmetric space
template <typename Func>
void sym_space_loop(const unsigned int &n_qubits, Func func) {
    int k_max;
    for (int m = 0; m < n_qubits + 1; m++) {
        for (int n = 0; n < n_qubits + 1; n++) {
            k_max = std::min(m + n, 2*static_cast<int>(n_qubits) - m - n) + 1;
            for (int k = std::abs(m - n); k < k_max; k += 2) {
                func(m, n, k);
            }
        }
    }
}

// Returns a mask with 1s on valid triples (m, n, k) inside the symmetric space and 0s everywhere else
Eigen::Tensor<double, 3> sym_space_mask(const unsigned int &n_qubits);

// Returns a tensor filled with the values R_{m,n,k}
Eigen::Tensor<double, 3> get_Rmnk(const unsigned int &n_qubits);

// Returns the number of combinations of 3 field variables, with fixed weights h. This is exact, but overflows quickly
unsigned int C3(const unsigned int &n_qubits, const int &h1, const int &h2, const int &h3, const int &h4, const int &h5, const int &h6, const int &h7);

// Returns sum_h7 R_{h1h2h3}^{-1} C3(h). Checked for all possibilities with n_qubits = 3 and they are correctly generated. Could compare with a direct delta sum for bigger n_qubits
double reduced_C3(const unsigned int &n_qubits, const int &h1, const int &h2, const int &h3, const int &h4, const int &h5, const int &h6);

// Returns renormalized g_mnk(p,q,r) as a kravchuk_exp on m, n, k, with p, q, r as parameters. To get g_mnk, evaluate gmnk with binom_eval or output as tensor with as_binom_tensor. If p, q, r are not valid weights, returns a zero expansion. Here g_mnk(p,q,r) sums (-1)^(alpha.eta + beta.gamma) over all alpha, beta with weights (m,n,k), for fixed gamma, eta with p = h(gamma) (Z weight), q = h(eta) (X weight) and r = h(gamma + eta)
kravchuk_exp get_kravchuk_gmnk(unsigned int const &n_qubits, unsigned int const &p, unsigned int const &q, unsigned int const &r);

// Returns g_mnk(p,q,r) evaluated over all symmetric space, with p, q, r as parameters. If p, q, r are not valid weights, returns a zero tensor
Eigen::Tensor<double, 3> get_gmnk(unsigned int const &n_qubits, unsigned int const &p, unsigned int const &q, unsigned int const &r);

// Returns g_mnk(p,q,r) for (p,q,r) in all symmetric space, stored in the order p, q, r. For values outside of the symmetric space, returns zero polynomials
std::vector<kravchuk_exp> get_all_gmnk(unsigned int const &n_qubits);

// Returns a const reference to the cached output of get_all_gmnk. Recomputes the cache whenever n_qubits differs from the last input
std::vector<kravchuk_exp> const& cached_all_gmnk(unsigned int const &n_qubits);

// Returns the symmetric Q function of a state given by its characteristic function, as an Eigen::Tensor. characteristic(p, q, r) is the sum of the expected values of all Pauli strings with Z weight p, X weight q and r = h(gamma + eta), including their signs
template<typename T>
Eigen::Tensor<double, 3> characteristic_symQ(unsigned int const &n_qubits, unsigned int const &qubitstate_size, Eigen::Tensor<T, 3> &characteristic) {
    constexpr double SQRT3 = 1.73205080756887;
    std::vector<kravchuk_exp> const& gmnk = cached_all_gmnk(n_qubits);
    std::unique_ptr<double[]> sqrt3_buffer = std::make_unique<double[]>(n_qubits + 1);
    double sqrt3_power = 1;
    for (int j = 0; j <= n_qubits; j++) {
        sqrt3_buffer[j] = sqrt3_power;
        sqrt3_power /= SQRT3;
    }
    double norm = 1.0 / (1 << n_qubits);
    kravchuk_exp exp_symQ(n_qubits);
    // p is the last index so that it runs faster, for cache efficiency
    sym_space_loop(n_qubits, [&](int const &r, int const &q, int const &p) {
        exp_symQ.sum_mult(gmnk[p + (q + r * (n_qubits + 1)) * (n_qubits + 1)], norm * sqrt3_buffer[(p+q+r)/2] * characteristic(p, q, r));
    });
    return exp_symQ.as_binom_tensor();
}

// Returns the P function of S•v evaluated in (m, n, k), assuming v is normalized
inline double Sv_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::Vector3d &v, const unsigned int &m, const unsigned int &n, const unsigned int &k) {
    return std::sqrt(3.0) * (n_qubits - 2.0 * (m * v(0) + n * v(1) + k * v(2) ) ) / qubitstate_size;
}

// Returns the P function of S•v, evaluated in (m, n, k),  where v is defined by the unit vector v = (sin(theta)cos(phi), sin(theta)sin(phi), cos(theta))
inline double Sv_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const double &theta, const double &phi, const unsigned int &m, const unsigned int &n, const unsigned int &k) {
    return std::sqrt(3.0) * (n_qubits - 2.0 * (m * std::sin(theta) * std::cos(phi) + n * std::sin(theta) * std::sin(phi) + k * std::cos(theta) ) ) / qubitstate_size;
}

// Returns a tensor with the P function of S•v, assuming v is normalized
Eigen::Tensor<double, 3> get_Sv_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::Vector3d &v);

// Returns the P function of S•v, evaluated in (m, n, k),  where v is defined by the unit vector v = (sin(theta)cos(phi), sin(theta)sin(phi), cos(theta))
inline double Sv_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const double &theta, const double &phi, const unsigned int &m, const unsigned int &n, const unsigned int &k);

// Returns a tensor with the P function of S•v, assuming v is normalized,  where v is defined by the unit vector v = (sin(theta)cos(phi), sin(theta)sin(phi), cos(theta))
Eigen::Tensor<double, 3> get_Sv_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const double &theta, const double &phi);

// Returns the P function of Sx/Sy/Sz. They are all equal, with the only difference being which variable is spanned by the single dimension. Notice that on broadcasting only valid triples (m, n, k) should be distinct from zero. If this is used to calculate averages, it is enough if the state sym Q is zero in those places
Eigen::Tensor<double, 1> get_cartesian_S_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size);

// Returns the P function of Sx^2/S_y^2/S_z^2. They are all equal, with the only difference being which variable is spanned by the single dimension. Notice that on broadcasting only valid triples (m, n, k) should be distinct from zero. If this is used to calculate averages, it is enough if the state sym Q is zero in those places
Eigen::Tensor<double, 1> get_cartesian_S2_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size);

// Returns the full symmetric P function of Sx
Eigen::Tensor<double, 3> get_Sx_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size);

// Returns the full symmetric P function of Sy
Eigen::Tensor<double, 3> get_Sy_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size);

// Returns the full symmetric P function of Sz
Eigen::Tensor<double, 3> get_Sz_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size);

// Returns the full symmetric P function of {Sy,Sz}
Eigen::Tensor<double, 3> get_aSySz_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size);

// Returns the full symmetric P function of {Sz,Sx}
Eigen::Tensor<double, 3> get_aSzSx_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size);

// Returns the full symmetric P function of {Sx,Sy}
Eigen::Tensor<double, 3> get_aSxSy_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size);

// Calculates the average of a symmetric operator. Accepts the operator_symP as a template to allow for tensor expressions to be passed
template <typename TensorExpr>
void sym_operator_average(const TensorExpr &operator_symP, const Eigen::Tensor<double, 3> &state_symQ, double &average);

// Calculates the expected value of S•v, where v is given as an Eigen::Vector3d and is assummed to be normalized
void ang_operator_average(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::Vector3d &v, const Eigen::Tensor<double, 3> &state_symQ, double &average);

// Calculates the expected value of S•n, where n is given by its angles
void ang_operator_average(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const double &theta, const double &phi, const Eigen::Tensor<double, 3> &state_symQ, double &average);

// Calculates the averages of all quadratic operators, where the cross products are replaced by the anticommutator. Can be optimized by reducing the size of Sx/Sy/Sz to their respective variables
void cartesian_ang_operator_averages(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::Tensor<double, 3> &state_symQ, double &Sx, double &Sy, double &Sz, double &Sx2, double &Sy2, double &Sz2, double &SySz, double &SzSx, double &SxSy);

// Returns the correlation matrix for a particular symmetric Q function. In order to calculate values of the Gaussian envelope, the average values of Sx, Sy, Sz are returned in their inputs as well
Eigen::Matrix3d get_correlation_matrix(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::Tensor<double, 3> &symQ, double &Sx, double &Sy, double &Sz);

// Returns both the correlation matrix for a particular symmetric Q function and all first and second symmetric moments. Could potentally rework this overload into a single functin that does this with a pointer. Not necessary for now
Eigen::Matrix3d get_correlation_matrix(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::Tensor<double, 3> &symQ, double &Sx, double &Sy, double &Sz, double &Sx2, double &Sy2, double &Sz2, double &SySz, double &SzSx, double &SxSy);

// Returns the Gaussian envelope of the state SymQ
Eigen::Tensor<double, 3> get_Gfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::Tensor<double, 3> &symQ);

// Returns the Gaussian envelope of the state SymQ in Gfunc
void get_Gfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::Tensor<double, 3> &symQ, Eigen::Tensor<double, 3> &Gfunc);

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

// Returns the squared Hellinger distance between two non-negative symmetric functions, each normalized so that its sum over (m, n, k) is 1
double hellinger_distance2(const Eigen::Tensor<double, 3> &f, const Eigen::Tensor<double, 3> &g);

// Saves a symmetric function in data/file_path_name using a csv format
template<typename T>
void save_sym_func(const Eigen::Tensor<T,3> &sym_func, const std::string &file_path_name) {
    const std::filesystem::path cwd = std::filesystem::current_path();
    std::ofstream output_file(cwd.string()+"/data/"+file_path_name,std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);
    if (output_file.is_open()) {
        Eigen::TensorIOFormat csv_format = Eigen::TensorIOFormat(/*separator=*/{",\n", ""}, /*prefix=*/{"", ""}, /*suffix=*/{"", ""}, /*precision=*/Eigen::FullPrecision, /*flags=*/0, /*tenPrefix=*/"", /*tenSuffix=*/"");
        output_file << sym_func.format(csv_format);
        output_file.close();
    } else {
        std::cout << "Could not save symmetric function in /data/" << file_path_name << std::endl;
    }
}

// Saves the symQfunc in data/symQfuncs/filename using a csv format
inline void save_symQfunc(const Eigen::Tensor<double,3> &symQfunc, const std::string &filename) {
    save_sym_func(symQfunc, "symQfuncs/" + filename);
}

void get_Kravchuk_expansion_Gfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::Tensor<double, 3> &symQ, Eigen::Tensor<double, 3> &Gfunc, Eigen::Tensor<double, 3> &Kravchuk_exp);

#endif