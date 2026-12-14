#include "sym_space.h"
#include<cmath>
#include<complex>
#include<bit>
#include<vector>
#include<Qfunc.h>
#include<discrete_math.h>

static constexpr std::complex<double> xi = std::complex<double>(0.5 * (SQRT3 - 1), 0.5 * (SQRT3 - 1));
static constexpr std::complex<double> xi_conj = std::complex<double>(0.5 * (SQRT3 - 1), -0.5 * (SQRT3 - 1));
static constexpr double xi_sum_inv = SQRT3; // (1 + abs(xi)^2)/(xi + xi_conj)
static constexpr std::complex<double> xi_min_inv = std::complex<double>(0.0, SQRT3); // (1 + abs(xi)^2)/(xi_conj - xi)
static constexpr double xi_norm_inv = SQRT3; // (1 + abs(xi)^2)/(1 - abs(xi)^2)

template <typename... Ints>
static Eigen::array<unsigned int, sizeof...(Ints)> ind_arr(Ints... index) {
    return {static_cast<unsigned int>(index)...};
}

// Returns a mask with 1s on valid triples (m, n, k) inside the symmetric space and 0s everywhere else
Eigen::Tensor<double, 3> sym_space_mask(const unsigned int &n_qubits) {
    Eigen::Tensor<double, 3> mask(n_qubits + 1, n_qubits + 1, n_qubits + 1);
    mask.setZero();
    sym_space_loop(n_qubits, [&](int &m, int &n, int &k) {
        mask(m, n, k) = 1;
    });
    return mask;
}

// Returns the value of R_{m,n,k}
inline double Rmnk(const unsigned int &n_qubits, const unsigned int &m, const unsigned int &n, const unsigned int &k) {
    return binom(n_qubits, m) * binom(m, (m+n-k)/2) * binom(n_qubits - m, (-m + n + k)/2);
}

// Returns a tensor filled with the values R_{m,n,k}
Eigen::Tensor<double, 3> get_Rmnk(const unsigned int &n_qubits) {
    Eigen::Tensor<double, 3> R(n_qubits + 1, n_qubits + 1, n_qubits + 1);
    R.setZero();
    sym_space_loop(n_qubits, [&](int const &m, int const &n, int const &k) {
        R(m, n, k) = Rmnk(n_qubits, m, n, k);
    });
    return R;
}

// Returns the number of combinations of 3 field variables, with fixed weights h. This is exact, but overflows quickly
unsigned int C3(const unsigned int &n_qubits, const int &h1, const int &h2, const int &h3, const int &h4, const int &h5, const int &h6, const int &h7) {
    const int w1 = (-h1 - h2 - h3 + h4 + h5 + h6 + h7) / 4;
    const int w2 = (h1 - h2 + h3 + h4 - h5 + h6 - h7) / 4;
    const int w3 = (-h1 + h2 + h3 + h4 + h5 - h6 - h7) / 4;
    const int w4 = (h1 + h2 - h3 + h4 - h5 - h6 + h7) / 4;
    const int N1 = n_qubits - (h1 + h2 + h3) / 2;
    const int N2 = (h1 - h2 + h3) / 2;
    const int N3 = (-h1 + h2 + h3) / 2;
    const int N4 = (h1 + h2 - h3) / 2;
    if (w1 < 0 || w2 < 0 || w3 < 0 || w4 < 0 || N1 - w1 < 0 || N2 - w2 < 0 || N3 - w3 < 0 || N4 - w4 < 0) {
        return 0;
    }
    return binom(n_qubits, h1) * binom(h1, N4) * binom(n_qubits - h1, N3) * binom(N1, w1) * binom(N2, w2) * binom(N3, w3) * binom(N4, w4);
}

// Checks that the weights h1, h2, h3 can be obtained from a relation akin to h3 = h1 + h2. Returns true if they can't
static bool check_pairwise_weights(const unsigned int &n_qubits, const int &h1, const int &h2, const int &h3) {
    return (h3 < std::abs(h1 - h2) || h3 > std::min(h1 + h2, static_cast<int>(2 * n_qubits) - h1 - h2));
}

// Returns sum_h7 R_{h1h2h3}^{-1} C3(h). Checked for all possibilities with n_qubits = 3 and they are correctly generated. Could compare with a direct delta sum for bigger n_qubits
double reduced_C3(const unsigned int &n_qubits, const int &h1, const int &h2, const int &h3, const int &h4, const int &h5, const int &h6) {
    if (check_pairwise_weights(n_qubits, h1, h2, h3) || check_pairwise_weights(n_qubits, h1, h4, h5) || check_pairwise_weights(n_qubits, h2, h4, h6)) {
        return 0;
    }
    double res = 0;
    double temp = 0;
    int c1, c2, c3, c4, w1, w2, w3, w4, N1, N2, N3, N4;
    c1 = (h1 + h2 + h3);
    c2 = (h1 - h2 + h3);
    c3 = (-h1 + h2 + h3);
    c4 = (h1 + h2 - h3);
    if (c1 % 2 || c2 % 2 || c3 % 2 || c4 % 2) {
        return 0;
    }
    N1 = n_qubits - c1 / 2;
    N2 = c2 / 2;
    N3 = c3 / 2;
    N4 = c4 / 2;
    for (int h7 = 0; h7 <= n_qubits; h7++) {
        if (check_pairwise_weights(n_qubits, h1, h6, h7) || check_pairwise_weights(n_qubits, h2, h5, h7) || check_pairwise_weights(n_qubits, h3, h4, h7)) {
            continue;
        }
        w1 = (-h1 - h2 - h3 + h4 + h5 + h6 + h7);
        w2 = (h1 - h2 + h3 + h4 - h5 + h6 - h7);
        w3 = (-h1 + h2 + h3 + h4 + h5 - h6 - h7);
        w4 = (h1 + h2 - h3 + h4 - h5 - h6 + h7);
        if (w1 < 0 || w1 % 4 || w2 < 0 || w2 % 4 || w3 < 0 || w3 % 4 || w4 < 0 || w4 % 4) {
            continue;
        }
        temp = binom(N1, w1/4) * binom(N2, w2/4) * binom(N3, w3/4) * binom(N4, w4/4);
        res += temp;
    }
    return res;
}

// Returns renormalized g_mnk(p,q,r) as a kravchuk_exp on m, n, k, with p, q, r as parameters. To get g_mnk, evaluate gmnk with binom_eval or output as tensor with as_binom_tensor. If p, q, r are not valid weights, returns a zero expansion. Here g_mnk(p,q,r) sums (-1)^(alpha.eta + beta.gamma) over all alpha, beta with weights (m,n,k), for fixed gamma, eta with p = h(gamma) (Z weight), q = h(eta) (X weight) and r = h(gamma + eta)
kravchuk_exp get_kravchuk_gmnk(unsigned int const &n_qubits, unsigned int const &p, unsigned int const &q, unsigned int const &r) {
    kravchuk_exp gmnk(n_qubits);
    // Check if the parameters are valid weights
    if (p>n_qubits || q>n_qubits || r>n_qubits || (p+q+r)%2 || p+q<r || p+r<q || q+r<p || p+q+r>2*n_qubits) {
        return gmnk;
    }
    std::vector<double> Nchoose = get_binoms(n_qubits);
    double norm = std::ldexp(1.,-int(n_qubits));
    const auto counts=gmnk_detail::mode_counts<double>(n_qubits,p,q,r);
    for (int k=0; k<=n_qubits; ++k)
        for (int j=0; j<=n_qubits; ++j)
            for (int i=0; i<=n_qubits; ++i)
                gmnk(i,j,k)=norm*counts(i,j,k)/(Nchoose[i]*Nchoose[j]*Nchoose[k]);
    return gmnk;
}

// Returns g_mnk(p,q,r) evaluated over all symmetric space, with p, q, r as parameters. If p, q, r are not valid weights, returns a zero tensor
Eigen::Tensor<double, 3> get_gmnk(unsigned int const &n_qubits, unsigned int const &p, unsigned int const &q, unsigned int const &r) {
    if (n_qubits<=31)
        return get_gmnk_exact(n_qubits,p,q,r).cast<double>();
#ifdef __SIZEOF_INT128__
    if (n_qubits<=63)
        return get_gmnk_exact<__int128>(n_qubits,p,q,r).cast<double>();
#endif
    // Keep the floating-point interface available beyond the int64 range.
    Eigen::Index d=Eigen::Index(n_qubits)+1;
    Eigen::Tensor<double,3> source(d,d,d);
    source.setZero();
    if (p<=n_qubits && q<=n_qubits && r<=n_qubits) source(p,q,r)=1;
    return gmnk_transform(source);
}

// Returns g_mnk(p,q,r) for (p,q,r) in all symmetric space, stored in the order p, q, r
std::vector<kravchuk_exp> get_all_gmnk(unsigned int const &n_qubits) {
    std::cout << "Calculating all gmnk" << std::endl;
    std::vector<kravchuk_exp> gmnk;
    gmnk.reserve((n_qubits + 1) * (n_qubits + 1) * (n_qubits + 1));
    for (int r = 0; r <= n_qubits; r++) {
        for (int q = 0; q <= n_qubits; q++) {
            for (int p = 0; p <= n_qubits; p++) {
                gmnk.emplace_back(get_kravchuk_gmnk(n_qubits, p, q, r));
            }
        }
    }
    std::cout << "Finished calculating all gmnk" << std::endl;
    return gmnk;
}

// Returns a const reference to the cached output of get_all_gmnk. Recomputes the cache whenever n_qubits differs from the last input
std::vector<kravchuk_exp> const& cached_all_gmnk(unsigned int const &n_qubits) {
    static unsigned int current_n_qubits = 0;
    static std::vector<kravchuk_exp> cache;
    if (n_qubits != current_n_qubits) {
        cache = get_all_gmnk(n_qubits);
        current_n_qubits = n_qubits;
    }
    return cache;
}

// Returns a tensor with the P function of S•v, assuming v is normalized
Eigen::Tensor<double, 3> get_Sv_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::Vector3d &v) {
    Eigen::Tensor<double, 3> P(n_qubits + 1, n_qubits + 1, n_qubits + 1);
    P.setZero();
    sym_space_loop(n_qubits, [&](int &m, int &n, int &k) {
        P(m, n, k) = Sv_Pfunc(n_qubits, qubitstate_size, v, m, n, k);
    });
    return P;
}

// Returns a tensor with the P function of S•v, assuming v is normalized,  where v is defined by the unit vector v = (sin(theta)cos(phi), sin(theta)sin(phi), cos(theta))
Eigen::Tensor<double, 3> get_Sv_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const double &theta, const double &phi) {
    return get_Sv_Pfunc(n_qubits, qubitstate_size, {std::sin(theta) * std::cos(phi), std::sin(theta) * std::sin(phi), std::cos(theta)});
}

// Returns the P function of Sx/Sy/Sz. They are all equal, with the only difference being which variable is spanned by the single dimension. Notice that on broadcasting only valid triples (m, n, k) should be distinct from zero. If this is used to calculate averages, it is enough if the state sym Q is zero in those places
Eigen::Tensor<double, 1> get_cartesian_S_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size) {
    Eigen::Tensor<double, 1> P(n_qubits + 1);
    for (int m = 0; m < P.dimension(0); m++) {
        P(m) = SQRT3 * (static_cast<double>(n_qubits) - 2 * m) / qubitstate_size;
    }
    return P;
}

// Returns the P function of Sx^2/S_y^2/S_z^2. They are all equal, with the only difference being which variable is spanned by the single dimension. Notice that on broadcasting only valid triples (m, n, k) should be distinct from zero. If this is used to calculate averages, it is enough if the state sym Q is zero in those places
Eigen::Tensor<double, 1> get_cartesian_S2_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size) {
    Eigen::Tensor<double, 1> P(n_qubits + 1);
    for (int m = 0; m < P.dimension(0); m++) {
        P(m) = ( n_qubits + xi_sum_inv*xi_sum_inv * ((static_cast<double>(n_qubits) - 2.0 * m)*(static_cast<double>(n_qubits) - 2.0 * m) - n_qubits) ) / qubitstate_size;
    }
    return P;
}

// Returns the full symmetric P function of Sx
Eigen::Tensor<double, 3> get_Sx_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size) {
    Eigen::Tensor<double, 3> P(n_qubits + 1, n_qubits + 1, n_qubits + 1);
    P.setZero();
    sym_space_loop(n_qubits, [&](int &m, int &n, int &k) {
        P(m, n, k) = SQRT3 * (static_cast<double>(n_qubits) - 2.0 * m) / qubitstate_size;
    });
    return P;
}

// Returns the full symmetric P function of Sy
Eigen::Tensor<double, 3> get_Sy_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size) {
    Eigen::Tensor<double, 3> P(n_qubits + 1, n_qubits + 1, n_qubits + 1);
    P.setZero();
    sym_space_loop(n_qubits, [&](int &m, int &n, int &k) {
        P(m, n, k) = SQRT3 * (static_cast<double>(n_qubits) - 2.0 * k) / qubitstate_size;
    });
    return P;
}

// Returns the full symmetric P function of Sz
Eigen::Tensor<double, 3> get_Sz_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size) {
    Eigen::Tensor<double, 3> P(n_qubits + 1, n_qubits + 1, n_qubits + 1);
    P.setZero();
    sym_space_loop(n_qubits, [&](int &m, int &n, int &k) {
        P(m, n, k) = SQRT3 * (static_cast<double>(n_qubits) - 2.0 * n) / qubitstate_size;
    });
    return P;
}

// Returns the full symmetric P function of Sx^2
Eigen::Tensor<double, 3> get_Sx2_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size) {
    Eigen::Tensor<double, 3> P(n_qubits + 1, n_qubits + 1, n_qubits + 1);
    P.setZero();
    sym_space_loop(n_qubits, [&](int &m, int &n, int &k) {
        P(m, n, k) = (n_qubits + 3 * ((static_cast<double>(n_qubits) - 2.0 * m)*(static_cast<double>(n_qubits) - 2.0 * m) - n_qubits)) / qubitstate_size;
    });
    return P;
}

// Returns the full symmetric P function of Sy^2
Eigen::Tensor<double, 3> get_Sy2_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size) {
    Eigen::Tensor<double, 3> P(n_qubits + 1, n_qubits + 1, n_qubits + 1);
    P.setZero();
    sym_space_loop(n_qubits, [&](int &m, int &n, int &k) {
        P(m, n, k) = (n_qubits + 3 * ((static_cast<double>(n_qubits) - 2.0 * k)*(static_cast<double>(n_qubits) - 2.0 * k) - n_qubits)) / qubitstate_size;
    });
    return P;
}

// Returns the full symmetric P function of Sz^2
Eigen::Tensor<double, 3> get_Sz2_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size) {
    Eigen::Tensor<double, 3> P(n_qubits + 1, n_qubits + 1, n_qubits + 1);
    P.setZero();
    sym_space_loop(n_qubits, [&](int &m, int &n, int &k) {
        P(m, n, k) = (n_qubits + 3 * ((static_cast<double>(n_qubits) - 2.0 * n)*(static_cast<double>(n_qubits) - 2.0 * n) - n_qubits)) / qubitstate_size;
    });
    return P;
}

// Returns the full symmetric P function of {Sy,Sz}/2
Eigen::Tensor<double, 3> get_aSySz_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size) {
    Eigen::Tensor<double, 3> P(n_qubits + 1, n_qubits + 1, n_qubits + 1);
    P.setZero();
    sym_space_loop(n_qubits, [&](int &m, int &n, int &k) {
        P(m, n, k) = 3.0 * ((static_cast<double>(n_qubits) - 2.0 * k) * (static_cast<double>(n_qubits) - 2.0 * n) - (static_cast<double>(n_qubits) - 2.0 * m)) / qubitstate_size;
    });
    return P;
}

// Returns the full symmetric P function of {Sz,Sx}/2
Eigen::Tensor<double, 3> get_aSzSx_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size) {
    Eigen::Tensor<double, 3> P(n_qubits + 1, n_qubits + 1, n_qubits + 1);
    P.setZero();
    sym_space_loop(n_qubits, [&](int &m, int &n, int &k) {
        P(m, n, k) = 3.0 * ((static_cast<double>(n_qubits) - 2.0 * m) * (static_cast<double>(n_qubits) - 2.0 * n) - (static_cast<double>(n_qubits) - 2.0 * k)) / qubitstate_size;
    });
    return P;
}

// Returns the full symmetric P function of {Sx,Sy}/2
Eigen::Tensor<double, 3> get_aSxSy_Pfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size) {
    Eigen::Tensor<double, 3> P(n_qubits + 1, n_qubits + 1, n_qubits + 1);
    P.setZero();
    sym_space_loop(n_qubits, [&](int &m, int &n, int &k) {
        P(m, n, k) = 3.0 * ((static_cast<double>(n_qubits) - 2.0 * m) * (static_cast<double>(n_qubits) - 2.0 * k) - (static_cast<double>(n_qubits) - 2.0 * n)) / qubitstate_size;
    });
    return P;
}

// Calculates the average of a symmetric operator. Accepts the operator_symP as a template to allow for tensor expressions to be passed
template <typename TensorExpr>
void sym_operator_average(const TensorExpr &operator_symP, const Eigen::Tensor<double, 3> &state_symQ, double &average) {
    Eigen::Tensor<double, 0> average_result;
    // Eigen::Array<Eigen::IndexPair<int>, 3, 1> contraction_indices = {Eigen::IndexPair<int>(0,0), Eigen::IndexPair<int>(1,1), Eigen::IndexPair<int>(2,2)};
    // average_result = state_symQ.contract(operator_symP, contraction_indices);
    average_result = (state_symQ * operator_symP).sum();
    average = average_result(0);
}

// Calculates the expected value of S•v, where v is given as an Eigen::Vector3d and is assummed to be normalized
void ang_operator_average(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::Vector3d &v, const Eigen::Tensor<double, 3> &state_symQ, double &average) {
    average = 0;
    sym_space_loop(n_qubits, [&](int &m, int &n, int &k) {
        average += Sv_Pfunc(n_qubits, qubitstate_size, v, m, n, k) * state_symQ(m, n, k);
    });
}

// Calculates the expected value of S•n, where n is given by its angles
void ang_operator_average(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const double &theta, const double &phi, const Eigen::Tensor<double, 3> &state_symQ, double &average) {
    ang_operator_average(n_qubits, qubitstate_size, {std::sin(theta) * std::cos(phi), std::sin(theta) * std::sin(phi), std::cos(theta)}, state_symQ, average);
}

// Calculates the averages of all quadratic operators, where the cross products are replaced by the anticommutator. Can be optimized by reducing the size of Sx/Sy/Sz to their respective variables
void cartesian_ang_operator_averages(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::Tensor<double, 3> &state_symQ, double &Sx, double &Sy, double &Sz, double &Sx2, double &Sy2, double &Sz2, double &SySz, double &SzSx, double &SxSy) {
    // Cached per thread (this is called inside parallel regions) and recomputed whenever n_qubits changes
    static thread_local unsigned int cached_n_qubits = 0;
    static thread_local Eigen::Tensor<double, 3> Sx_Pfunc, Sy_Pfunc, Sz_Pfunc, Sx2_Pfunc, Sy2_Pfunc, Sz2_Pfunc, SySz_Pfunc, SzSx_Pfunc, SxSy_Pfunc;
    if (n_qubits != cached_n_qubits) {
        Sx_Pfunc = get_Sx_Pfunc(n_qubits, qubitstate_size);
        Sy_Pfunc = get_Sy_Pfunc(n_qubits, qubitstate_size);
        Sz_Pfunc = get_Sz_Pfunc(n_qubits, qubitstate_size);
        Sx2_Pfunc = get_Sx2_Pfunc(n_qubits, qubitstate_size);
        Sy2_Pfunc = get_Sy2_Pfunc(n_qubits, qubitstate_size);
        Sz2_Pfunc = get_Sz2_Pfunc(n_qubits, qubitstate_size);
        SySz_Pfunc = get_aSySz_Pfunc(n_qubits, qubitstate_size);
        SzSx_Pfunc = get_aSzSx_Pfunc(n_qubits, qubitstate_size);
        SxSy_Pfunc = get_aSxSy_Pfunc(n_qubits, qubitstate_size);
        cached_n_qubits = n_qubits;
    }
    sym_operator_average(Sx_Pfunc, state_symQ, Sx);
    sym_operator_average(Sy_Pfunc, state_symQ, Sy);
    sym_operator_average(Sz_Pfunc, state_symQ, Sz);
    sym_operator_average(Sx2_Pfunc, state_symQ, Sx2);
    sym_operator_average(Sy2_Pfunc, state_symQ, Sy2);
    sym_operator_average(Sz2_Pfunc, state_symQ, Sz2);
    sym_operator_average(SySz_Pfunc, state_symQ, SySz);
    sym_operator_average(SzSx_Pfunc, state_symQ, SzSx);
    sym_operator_average(SxSy_Pfunc, state_symQ, SxSy);
}

// Returns the correlation matrix for a particular symmetric Q function. In order to calculate values of the Gaussian envelope, the average values of Sx, Sy, Sz are returned in their inputs as well
Eigen::Matrix3d get_correlation_matrix(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::Tensor<double, 3> &symQ, double &Sx, double &Sy, double &Sz) {
    double Sx2, Sy2, Sz2, SySz, SzSx, SxSy;
    cartesian_ang_operator_averages(n_qubits, qubitstate_size, symQ, Sx, Sy, Sz, Sx2, Sy2, Sz2, SySz, SzSx, SxSy);

    Eigen::Matrix3d Gamma {
        {Sx2 - Sx*Sx, SxSy - Sx*Sy, SzSx - Sz*Sx},
        {SxSy - Sx*Sy, Sy2 - Sy*Sy, SySz - Sy*Sz},
        {SzSx - Sz*Sx, SySz - Sy*Sz, Sz2 - Sz*Sz}
    };

    Eigen::Matrix3d Lambda {
        {2.0 * n_qubits, SQRT3 * Sz, SQRT3 * Sy},
        {SQRT3 * Sz, 2.0 * n_qubits, SQRT3 * Sx},
        {SQRT3 * Sy, SQRT3 * Sx, 2.0 * n_qubits}
    };
    return (Gamma + Lambda) / (6.0 * n_qubits);
}

// Returns the Gaussian envelope of the state SymQ. Needs checking, the determinant of correlation_matrix may sometimes be negative, which leads to the sqrt to be undefined.
Eigen::Tensor<double, 3> get_Gfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::Tensor<double, 3> &symQ) {
    Eigen::Tensor<double, 3> Gfunc(n_qubits + 1, n_qubits + 1, n_qubits + 1);
    Gfunc.setZero();
    double Sx, Sy, Sz;
    Eigen::Matrix3d correlation_matrix = get_correlation_matrix(n_qubits, qubitstate_size, symQ, Sx, Sy, Sz);
    Eigen::Matrix3d precision_matrix = correlation_matrix.inverse();
    Eigen::Vector3d x_bar = {0.5 - Sx/(2 * SQRT3 * n_qubits), 0.5 - Sy/(2 * SQRT3 * n_qubits), 0.5 - Sz/(2 * SQRT3 * n_qubits)};
    Eigen::Vector3d x;
    double coeff = (1 << (n_qubits + 1)) / ( EIGEN_PI * n_qubits * std::sqrt( EIGEN_PI * n_qubits * correlation_matrix.determinant() ) );
    sym_space_loop(n_qubits, [&](int &m, int &n, int &k) {
        x = {static_cast<double>(m)/n_qubits, static_cast<double>(k)/n_qubits, static_cast<double>(n)/n_qubits};
        Gfunc(m, n, k) = coeff * std::exp(- static_cast<double>(n_qubits) * (x - x_bar).transpose() * precision_matrix * (x - x_bar) );
    });
    return Gfunc;
}

// Returns both the correlation matrix for a particular symmetric Q function and all first and second symmetric moments. Could potentally rework this overload into a single functin that does this with a pointer. Not necessary for now
Eigen::Matrix3d get_correlation_matrix(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::Tensor<double, 3> &symQ, double &Sx, double &Sy, double &Sz, double &Sx2, double &Sy2, double &Sz2, double &SySz, double &SzSx, double &SxSy) {
    cartesian_ang_operator_averages(n_qubits, qubitstate_size, symQ, Sx, Sy, Sz, Sx2, Sy2, Sz2, SySz, SzSx, SxSy);

    Eigen::Matrix3d Gamma {
        {Sx2 - Sx*Sx, SxSy - Sx*Sy, SzSx - Sz*Sx},
        {SxSy - Sx*Sy, Sy2 - Sy*Sy, SySz - Sy*Sz},
        {SzSx - Sz*Sx, SySz - Sy*Sz, Sz2 - Sz*Sz}
    };

    Eigen::Matrix3d Lambda {
        {2.0 * n_qubits, SQRT3 * Sz, SQRT3 * Sy},
        {SQRT3 * Sz, 2.0 * n_qubits, SQRT3 * Sx},
        {SQRT3 * Sy, SQRT3 * Sx, 2.0 * n_qubits}
    };
    return (Gamma + Lambda) / (6.0 * n_qubits);
}

// Returns the Gaussian envelope of the state SymQ in Gfunc
void get_Gfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::Tensor<double, 3> &symQ, Eigen::Tensor<double, 3> &Gfunc) {
    Gfunc.setZero();
    double Sx, Sy, Sz;
    Eigen::Matrix3d correlation_matrix = get_correlation_matrix(n_qubits, qubitstate_size, symQ, Sx, Sy, Sz);
    Eigen::Matrix3d precision_matrix = correlation_matrix.inverse();
    Eigen::Vector3d x_bar = {0.5 - Sx/(2 * SQRT3 * n_qubits), 0.5 - Sy/(2 * SQRT3 * n_qubits), 0.5 - Sz/(2 * SQRT3 * n_qubits)};
    Eigen::Vector3d x;
    double coeff = (1 << (n_qubits + 1)) / ( EIGEN_PI * n_qubits * std::sqrt( EIGEN_PI * n_qubits * correlation_matrix.determinant() ) );
    sym_space_loop(n_qubits, [&](int &m, int &n, int &k) {
        x = {static_cast<double>(m)/n_qubits, static_cast<double>(k)/n_qubits, static_cast<double>(n)/n_qubits};
        Gfunc(m, n, k) = coeff * std::exp(- static_cast<double>(n_qubits) * (x - x_bar).transpose() * precision_matrix * (x - x_bar) );
    });
}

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

// Returns the squared Hellinger distance between two non-negative symmetric functions, each normalized so that its sum over (m, n, k) is 1.
// Uses H^2 = 1 - sum sqrt(p q) = (1/2) sum (sqrt(p) - sqrt(q))^2, which can't become negative from rounding
double hellinger_distance2(const Eigen::Tensor<double, 3> &f, const Eigen::Tensor<double, 3> &g) {
    const Eigen::Tensor<double, 0> f_sum = f.sum();
    const Eigen::Tensor<double, 0> g_sum = g.sum();
    const Eigen::Tensor<double, 0> result = ((f / f_sum(0)).sqrt() - (g / g_sum(0)).sqrt()).square().sum();
    return 0.5 * result(0);
}

// Returns the Kravchuck expansion and the Gaussian envelope of the state SymQ. Needs checking, the determinant of correlation_matrix may sometimes be negative, which leads to the sqrt to be undefined.
void get_Kravchuk_expansion_Gfunc(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::Tensor<double, 3> &symQ, Eigen::Tensor<double, 3> &Gfunc, Eigen::Tensor<double, 3> &Kravchuk_exp) {
    Gfunc.setZero();
    double Sx, Sy, Sz, Sx2, Sy2, Sz2, SySz, SzSx, SxSy;
    Eigen::Matrix3d correlation_matrix = get_correlation_matrix(n_qubits, qubitstate_size, symQ, Sx, Sy, Sz, Sx2, Sy2, Sz2, SySz, SzSx, SxSy);
    Eigen::Matrix3d precision_matrix = correlation_matrix.inverse();
    Eigen::Vector3d x_bar = {0.5 - Sx/(2 * SQRT3 * n_qubits), 0.5 - Sy/(2 * SQRT3 * n_qubits), 0.5 - Sz/(2 * SQRT3 * n_qubits)};
    Eigen::Vector3d x;
    double coeff = (1 << (n_qubits + 1)) / ( EIGEN_PI * n_qubits * std::sqrt( EIGEN_PI * n_qubits * correlation_matrix.determinant() ) );
    sym_space_loop(n_qubits, [&](int &m, int &n, int &k) {
        x = {static_cast<double>(m)/n_qubits, static_cast<double>(k)/n_qubits, static_cast<double>(n)/n_qubits};
        Gfunc(m, n, k) = coeff * std::exp(- static_cast<double>(n_qubits) * (x - x_bar).transpose() * precision_matrix * (x - x_bar) );
    });
    Eigen::Tensor<double, 3> Nm, Nn, Nk, K1m, K1n, K1k, m, n, k;
    std::vector<double> vec_binomials = get_binoms(n_qubits);
    Eigen::TensorMap<Eigen::Tensor<double, 1>> binomial(vec_binomials.data(), n_qubits + 1);
    Eigen::VectorXd seq = Eigen::VectorXd::EqualSpaced(n_qubits+1, 0, 1);
    Eigen::TensorMap<Eigen::Tensor<double, 1>> seq_tensor(seq.data(), n_qubits + 1);
    Eigen::array<Eigen::Index, 3> new_shape = {n_qubits+1, 1, 1};
    Eigen::array<Eigen::Index, 3> bcast = {1, n_qubits+1, n_qubits+1};
    Nm = binomial.reshape(new_shape).broadcast(bcast);
    m = seq_tensor.reshape(new_shape).broadcast(bcast);
    new_shape = {1, n_qubits+1, 1};
    bcast = {n_qubits+1, 1, n_qubits+1};
    Nn = ( 1.0 / static_cast<double>(1 << n_qubits) ) * binomial.reshape(new_shape).broadcast(bcast); // N choose n and N choose k include the 2^{-N} in front of them to reduce possible overflow
    n = seq_tensor.reshape(new_shape).broadcast(bcast);
    new_shape = {1, 1, n_qubits+1};
    bcast = {n_qubits+1, n_qubits+1, 1};
    Nk = ( 1.0 / static_cast<double>(1 << n_qubits) ) * binomial.reshape(new_shape).broadcast(bcast);
    k = seq_tensor.reshape(new_shape).broadcast(bcast);
    K1m = - (2.0/n_qubits) * m + static_cast<double>(1);
    K1n = - (2.0/n_qubits) * n + static_cast<double>(1);
    K1k = - (2.0/n_qubits) * k + static_cast<double>(1);
    // Degree 2 Kravchuk polynomials
    const Eigen::Tensor<double, 3> K2m = 2.0*m*m - 2.0*n_qubits*m + static_cast<double>(n_qubits*(n_qubits-1)/2);
    const Eigen::Tensor<double, 3> K2n = 2.0*n*n - 2.0*n_qubits*n + static_cast<double>(n_qubits*(n_qubits-1)/2);
    const Eigen::Tensor<double, 3> K2k = 2.0*k*k - 2.0*n_qubits*k + static_cast<double>(n_qubits*(n_qubits-1)/2);
    const Eigen::Tensor<double, 3> linear = (1.0/SQRT3) * (Sx*K1m + Sz*K1n + Sy*K1k);
    const Eigen::Tensor<double, 3> quadratic = (1.0 / (3.0 * n_qubits * (n_qubits - 1))) * ( (Sx2 - n_qubits)*K2m + (Sz2 - n_qubits)*K2n + (Sy2 - n_qubits)*K2k );
    // SySz, SzSx and SxSy are averages of half the anticommutator, hence 1/3 and SQRT3 instead of the 1/6 and 2*SQRT3 that go with the full one
    const Eigen::Tensor<double, 3> cross = (1.0/3.0) * ( (SySz + SQRT3*Sx)*K1n*K1k + (SxSy + SQRT3*Sz)*K1m*K1k + (SzSx + SQRT3*Sy)*K1m*K1n );
    // symQ is zero for odd m + n + k and K_{N-a}(m) = (-1)^m K_a(m), so the terms (a, b, c) and (N-a, N-b, N-c) have the same coefficient and are equal inside the symmetric space. The factor of 2 accounts for the latter
    Kravchuk_exp = 2.0 * Nm * Nn * Nk * (linear + quadratic + cross + 1.0);
    Kravchuk_exp *= sym_space_mask(n_qubits);
}
Eigen::Tensor<double,3> gmnk_transform(const Eigen::Tensor<double,3>& input, bool normalize) {
    const auto d=input.dimension(0);
    if (d<1 || input.dimension(1)!=d || input.dimension(2)!=d)
        throw std::invalid_argument("gmnk_transform requires a nonempty cubic tensor");
    const int N=d-1;
    Eigen::Tensor<double,3> work(d,d,d);
    work.setZero();
    // Occupations in order 00,01,10,11; omit the identity count in work.
    const auto multiplicity=get_Rmnk(N);
    sym_space_loop(N,[&](int m,int n,int k) {
        int both=(m+n-k)/2;
        work(n-both,m-both,both)=input(m,n,k)/std::sqrt(multiplicity(m,n,k));
    });

    // The two ordinary Walsh bits act on pairs (00,01),(10,11)
    // and (00,10),(01,11). For each pair the two spectator counts
    // determine the size of the normalized binary symmetric power.
    Eigen::VectorXd line(d), transformed(d);
    auto apply_pair=[&](int first,int second,int a,int b) {
        std::array<int,4> counts{};
        for (int total=0; total<=N; ++total) {
            const auto U=normalized_kravchuk_table(total);
            for (int fixed=0; fixed<=N-total; ++fixed) {
                counts[a]=fixed;
                counts[b]=N-total-fixed;
                auto entry=[&](int j) -> double& {
                    counts[first]=total-j;
                    counts[second]=j;
                    return work(counts[1],counts[2],counts[3]);
                };
                for (int j=0; j<=total; ++j) line[j]=entry(j);
                transformed.head(total+1).noalias()=U*line.head(total+1);
                for (int j=0; j<=total; ++j) entry(j)=transformed[j];
            }
        }
    };
    apply_pair(0,1,2,3);
    apply_pair(2,3,0,1);
    apply_pair(0,2,1,3);
    apply_pair(1,3,0,2);

    // Swapping 01 and 10 changes the ordinary dot product to the
    // symplectic pairing. Undo the orbit normalization at the output.
    Eigen::Tensor<double,3> out(d,d,d);
    out.setZero();
    sym_space_loop(N,[&](int m,int n,int k) {
        int both=(m+n-k)/2;
        double value=work(m-both,n-both,both)*std::sqrt(multiplicity(m,n,k));
        out(m,n,k)=normalize ? value : std::ldexp(value,N);
    });
    return out;
}
