#include "kravchuk.h"
#include<iostream>
#include<limits>
#include<sym_space.h>
#include<discrete_math.h>

Eigen::MatrixXd normalized_kravchuk_table(unsigned N) {
    Eigen::MatrixXd U(N+1,N+1);
    long double seed=std::exp2(-0.5L*N);
    for (unsigned x=0; x<=N/2; ++x) {
        long double previous=0, current=seed;
        for (unsigned j=0; j<=N/2; ++j) {
            if (2*x==N && j%2) current=0;
            if (2*j==N && x%2) current=0;
            U(x,j)=current;
            U(N-x,j)=(j%2 ? -current : current);
            U(x,N-j)=(x%2 ? -current : current);
            U(N-x,N-j)=((N-x+j)%2 ? -current : current);
            if (j==N/2) break;
            long double next=((N-2*x)*current-std::sqrt(1.L*j*(N-j+1))*previous)
                             /std::sqrt(1.L*(j+1)*(N-j));
            previous=current;
            current=next;
        }
        seed*=std::sqrt(1.L*(N-x)/(x+1));
    }
    return U;
}

namespace {
Eigen::VectorXd binomial_roots(int N) {
    Eigen::VectorXd roots(N+1);
    roots[0]=roots[N]=1;
    for (int j=1; j<=N/2; ++j)
        roots[j]=roots[N-j]=roots[j-1]*std::sqrt(double(N-j+1)/j);
    return roots;
}

// Evaluate one row without forming monomial coefficients. For integer
// grid points the upper half follows by degree reflection.
Eigen::VectorXd ordinary_row(int N,int x) {
    Eigen::VectorXd row(N+1);
    row[0]=1;
    int limit=(x>=0 && x<=N) ? N/2 : N;
    for (int j=0; j<limit; ++j) {
        double prior=j ? (N-j+1)*row[j-1] : 0;
        row[j+1]=((N-2.*x)*row[j]-prior)/(j+1);
    }
    for (int j=limit+1; j<=N; ++j)
        row[j]=(x%2 ? -1 : 1)*row[N-j];
    return row;
}
}

Eigen::Tensor<double,3> reconstruct_kravchuk(const Eigen::Tensor<double,3>& coefficients,
                                             bool binomial_weight) {
    Eigen::Tensor<double,3> result(coefficients.dimensions());
    if (!coefficients.size()) return result;
    Eigen::VectorXd current=Eigen::Map<const Eigen::VectorXd>(coefficients.data(),coefficients.size());
    Eigen::VectorXd next(current.size());
    Eigen::MatrixXd U;
    Eigen::VectorXd roots;
    // Each pass transforms the contiguous axis and moves it to the end.
    for (int axis=0; axis<3; ++axis) {
        const Eigen::Index d=coefficients.dimension(axis);
        if (U.rows()!=d) {
            U=normalized_kravchuk_table(d-1);
            roots=binomial_roots(d-1);
        }
        Eigen::Map<Eigen::MatrixXd> lines(current.data(),d,current.size()/d);
        Eigen::Map<Eigen::MatrixXd> out(next.data(),lines.cols(),d);
        lines.array().colwise()*=roots.array();
        out.noalias()=lines.transpose()*U.transpose();
        Eigen::VectorXd scale=binomial_weight ? roots : roots.cwiseInverse().eval();
        scale*=std::exp2(0.5*(d-1));
        out.array().rowwise()*=scale.transpose().array();
        current.swap(next);
    }
    std::copy_n(current.data(),current.size(),result.data());
    return result;
}

// Builds a polynomial based on its coefficients
polynomial::polynomial(unsigned int const &rank, std::vector<double> const &in_coeffs): n_rank(rank), coeffs(rank+1) {
    for (int j = 0; j <= rank; j++) {
        coeffs[j] = in_coeffs[j];
    }
}

// Copy constructor
polynomial::polynomial(polynomial const &other) = default;

polynomial::polynomial(polynomial const &first, polynomial const &second, int const &N): n_rank(second.rank() + 1), coeffs(second.rank() + 2) {
    coeffs[0] = (N * second[0] - (N - static_cast<int>(n_rank) + 2) * first[0]) / static_cast<double>(n_rank);
    for (int j = 1; j <= first.rank(); j++) {
        coeffs[j] = (N * second[j] - 2 * second[j-1] - (N - static_cast<int>(n_rank) + 2) * first[j]) / static_cast<double>(n_rank);
    }
    coeffs[second.rank()] = (N * second[second.rank()] - 2 * second[second.rank() - 1]) / static_cast<double>(n_rank);
    coeffs[n_rank] = - 2 * second[second.rank()] / static_cast<double>(n_rank);
}

// Prints the polynomial to console in readable form
void polynomial::print() const {
    for (int j = 0; j <= n_rank; j++) {
        std::cout << coeffs[j] << "x^" << j << " + ";
    }
    std::cout << "\n";
}

// Returns n-th coefficient of this
double polynomial::operator[](unsigned int const &n) const {
    return coeffs[n];
}

// The rank of this
unsigned int polynomial::rank() const {
    return n_rank;
}

// Returns this evaluated at x, evaluated using Horner's method
double polynomial::operator()(int const &x) const {
    double result = coeffs[n_rank];
    for (int j = n_rank - 1; j >= 0; j--) {
        result *= x;
        result += coeffs[j];
    }
    return result;
}

//  Builds the next Kravchuk polynomial from their recurrence relations
polynomial get_next_Kravchuk(polynomial const &first, polynomial const &second, unsigned int const &N) {
    const int next_rank = second.rank() + 1;
    std::vector<double> coeffs(next_rank + 1);
    coeffs[0] = (N * second[0] - (N - next_rank + 2) * first[0]) / static_cast<double>(next_rank);
    for (int j = 1; j <= first.rank(); j++) {
        coeffs[j] = (N * second[j] - 2 * second[j-1] - (N - next_rank + 2) * first[j]) / static_cast<double>(next_rank);
    }
    coeffs[second.rank()] = (N * second[second.rank()] - 2 * second[second.rank() - 1]) / static_cast<double>(next_rank);
    coeffs[next_rank] = - 2 * second[second.rank()] / static_cast<double>(next_rank);
    return polynomial(next_rank, coeffs);
}

//  Builds the next Kravchuk polynomial from their recurrence relations. Coefficients only
std::vector<double> get_next_Kravchuk(std::vector<double> const &first, std::vector<double> const &second, unsigned int const &next_rank, unsigned int const &N) {
    if (next_rank<2 || first.size()<next_rank-1 || second.size()<next_rank)
        throw std::invalid_argument("Kravchuk recurrence requires both preceding coefficient vectors");
    std::vector<double> coeffs(next_rank+1);
    coeffs[0] = (N * second[0] - (N - next_rank + 2) * first[0]) / static_cast<double>(next_rank);
    for (int j = 1; j <= next_rank-2; j++) {
        coeffs[j] = (N * second[j] - 2 * second[j-1] - (N - next_rank + 2) * first[j]) / static_cast<double>(next_rank);
    }
    coeffs[next_rank-1] = (N * second[next_rank-1] - 2 * second[next_rank-2]) / static_cast<double>(next_rank);
    coeffs[next_rank] = - 2 * second[next_rank-1] / static_cast<double>(next_rank);
    return coeffs;
}

// Returns all Kravchuk polynomials from rank 0 to rank max_rank, with N fixed. Stores a cache of the last Kravchuk polynomials computed, so that no recomputation is needed when max_rank and N are repeated. If N changes, it recomputes the values, while if only max_rank changes, the vector is enlarged and computed as needed
std::vector<polynomial> const& get_Kravchuk_pols(unsigned int const &max_rank, unsigned int const &N) {
    static thread_local unsigned current_N=0;
    static thread_local std::vector<polynomial> pols;
    if (pols.empty() || N!=current_N) {
        pols.clear();
        current_N=N;
        pols.emplace_back(0,std::vector<double>{1});
    }
    pols.reserve(max_rank+1);
    if (max_rank>=1 && pols.size()==1)
        pols.emplace_back(1,std::vector<double>{double(N),-2});
    while (pols.size()<=max_rank) {
        auto j=pols.size();
        pols.emplace_back(pols[j-2],pols[j-1],N);
    }
    return pols;
}

// Build a polynomial of fixed rank, with all coefficients set to zero
polynomial3::polynomial3(unsigned int const &rank1, unsigned int const &rank2, unsigned int const &rank3) : n_rank1(rank1), n_rank2(rank2), n_rank3(rank3), coeffs(std::make_unique<double[]>((rank1+1)*(rank2+1)*(rank3+1))) {
    for (int l = 0; l <= rank3; l++) {
        for (int k = 0; k <= rank2; k++) {
            for (int j = 0; j <= rank1; j++) {
                (*this)(j, k, l) = 0;
            }
        }
    }
}

// Builds a polynomial from its coefficients. Invalidates in_coeffs to avoid copying when possible
polynomial3::polynomial3(unsigned int const &rank1, unsigned int const &rank2, unsigned int const &rank3, std::unique_ptr<double[]> &in_coeffs) : n_rank1(rank1), n_rank2(rank2), n_rank3(rank3), coeffs(std::make_unique<double[]>((rank1+1)*(rank2+1)*(rank3+1))) {
    coeffs = std::move(in_coeffs);
}

// Copy constructor
polynomial3::polynomial3(polynomial3 const &other): n_rank1(other.n_rank1), n_rank2(other.n_rank2), n_rank3(other.n_rank3), coeffs(std::make_unique<double[]>((other.n_rank1 + 1) * (other.n_rank2 + 1) * (other.n_rank3 + 1))) {
    std::copy(other.coeffs.get(), other.coeffs.get() + (other.n_rank1 + 1) * (other.n_rank2 + 1) * (other.n_rank3 + 1), coeffs.get());
}

// Move constructor
polynomial3::polynomial3(polynomial3 &&other) : n_rank1(other.n_rank1), n_rank2(other.n_rank2), n_rank3(other.n_rank3) {
    coeffs = std::move(other.coeffs);
}

// Constructs a polynomial over three variables from three polynomials, each over one variable
polynomial3::polynomial3(polynomial const &p1, polynomial const &p2, polynomial const &p3) : n_rank1(p1.rank()), n_rank2(p2.rank()), n_rank3(p3.rank()), coeffs(std::make_unique<double[]>((p1.rank()+1)*(p2.rank()+1)*(p3.rank()+1))) {
    for (int l = 0; l <= n_rank3; l++) {
        for (int k = 0; k <= n_rank2; k++) {
            for (int j = 0; j <= n_rank1; j++) {
                (*this)(j, k, l) = p1[j] * p2[k] * p3[l];
            }
        }
    }
}

// Prints this for debugging
void const polynomial3::print() const {
    std::cout << std::defaultfloat << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (int l = 0; l <= n_rank3; l++) {
        for (int k = 0; k <= n_rank2; k++) {
            for (int j = 0; j <= n_rank1; j++) {
                std::cout << " + " << (*this)(j, k, l) << " m^" << j << " n^" << k << " k^" << l;
            }
        }
    }
    std::cout << "\n";
}

// Returns this evaluated at (m,n,k)
double polynomial3::eval(int const &m, int const &n, int const &k) const {
    double res = 0, pol1 = 0, pol2 = 0;
    for (int l = n_rank3; l >= 0; l--) {
        pol2 = 0;
        for (int k = n_rank2; k >= 0; k--) {
            pol1 = 0;
            for (int j = n_rank1; j >= 0; j--) {
                pol1 = pol1 * m + (*this)(j, k, l);
            }
            pol2 = pol2 * n + pol1;
        }
        res = res * k + pol2;
    }
    return res;
}

// Calculates this polynomial multiplied by Binom(N, m) * Binom(N, n) * Binom(N, k). This uses double definitions of Binom(N, m), so that it is not exact. Saves a buffer of binomials for optimization, so that multiple executions of binom_eval with different N are incorrect
double polynomial3::binom_eval(unsigned int const &N, int const &m, int const &n, int const &k) const {
    std::vector<double> const& binoms = cached_binoms(N);
    return binoms[m] * binoms[n] * binoms[k] * eval(m, n, k);
}

// Multiplies all coefficients of this by scalar
polynomial3& polynomial3::mult(double const &scalar) & {
    for (int l = 0; l <= n_rank3; l++) {
        for (int k = 0; k <= n_rank2; k++) {
            for (int j = 0; j <= n_rank1; j++) {
                (*this)(j,k,l) *= scalar;
            }
        }
    }
    return *this;
}

// Multiplies all coefficients of this by scalar
polynomial3&& polynomial3::mult(double const &scalar) && {
    for (int l = 0; l <= n_rank3; l++) {
        for (int k = 0; k <= n_rank2; k++) {
            for (int j = 0; j <= n_rank1; j++) {
                (*this)(j,k,l) *= scalar;
            }
        }
    }
    return std::move(*this);
}

// Sums all coefficients of other, multiplied by scalar, to this
polynomial3& polynomial3::sum_mult(polynomial3 const &other, double const &scalar) & {
    if (other.n_rank1 <= n_rank1 && other.n_rank2 <= n_rank2 && other.n_rank3 <= n_rank3) {
        for (int l = 0; l <= other.n_rank3; l++) {
            for (int k = 0; k <= other.n_rank2; k++) {
                for (int j = 0; j <= other.n_rank1; j++) {
                    (*this)(j, k, l) += scalar * other(j, k, l);
                }
            }
        }
    } else {
        const int max_rank1 = std::max(n_rank1, other.n_rank1);
        const int max_rank2 = std::max(n_rank2, other.n_rank2);
        const int max_rank3 = std::max(n_rank3, other.n_rank3);
        std::unique_ptr<double[]> new_coeffs = std::make_unique<double[]>((max_rank1 + 1) * (max_rank2 + 1) * (max_rank3 + 1));
        unsigned int pos = 0;
        for (int l = 0; l <= max_rank3; l++) {
            for (int k = 0; k <= max_rank2; k++) {
                for (int j = 0; j <= max_rank1; j++) {
                    pos = j + (k + l * (max_rank2 + 1)) * (max_rank1 + 1);
                    new_coeffs[pos] = 0;
                    if (j <= n_rank1 && k <= n_rank2 && l <= n_rank3) {
                        new_coeffs[pos] += (*this)(j, k, l);
                    }
                    if (j <= other.n_rank1 && k <= other.n_rank2 && l <= other.n_rank3) {
                        new_coeffs[pos] += scalar * other(j, k, l);
                    }
                }
            }
        }
        coeffs = std::move(new_coeffs);
        n_rank1 = max_rank1;
        n_rank2 = max_rank2;
        n_rank3 = max_rank3;
    }
    return (*this);
}

// Sums all coefficients of other, multiplied by scalar, to this
polynomial3&& polynomial3::sum_mult(polynomial3 const& other, double const &scalar) && {
    if (other.n_rank1 <= n_rank1 && other.n_rank2 <= n_rank2 && other.n_rank3 <= n_rank3) {
        for (int l = 0; l <= other.n_rank3; l++) {
            for (int k = 0; k <= other.n_rank2; k++) {
                for (int j = 0; j <= other.n_rank1; j++) {
                    (*this)(j, k, l) += scalar * other(j, k, l);
                }
            }
        }
    } else {
        const int max_rank1 = std::max(n_rank1, other.n_rank1);
        const int max_rank2 = std::max(n_rank2, other.n_rank2);
        const int max_rank3 = std::max(n_rank3, other.n_rank3);
        std::unique_ptr<double[]> new_coeffs = std::make_unique<double[]>((max_rank1 + 1) * (max_rank2 + 1) * (max_rank3 + 1));
        unsigned int pos = 0;
        for (int l = 0; l <= max_rank3; l++) {
            for (int k = 0; k <= max_rank2; k++) {
                for (int j = 0; j <= max_rank1; j++) {
                    pos = j + (k + l * (max_rank2 + 1)) * (max_rank1 + 1);
                    new_coeffs[pos] = 0;
                    if (j <= n_rank1 && k <= n_rank2 && l <= n_rank3) {
                        new_coeffs[pos] += (*this)(j, k, l);
                    }
                    if (j <= other.n_rank1 && k <= other.n_rank2 && l <= other.n_rank3) {
                        new_coeffs[pos] += scalar * other(j, k, l);
                    }
                }
            }
        }
        coeffs = std::move(new_coeffs);
        n_rank1 = max_rank1;
        n_rank2 = max_rank2;
        n_rank3 = max_rank3;
    }
    return std::move(*this);
}

// Sets all coefficients of this to zero
polynomial3& polynomial3::set_zero() & {
    for (int l = 0; l <= n_rank3; l++) {
        for (int k = 0; k <= n_rank2; k++) {
            for (int j = 0; j <= n_rank1; j++) {
                (*this)(j,k,l) = 0;
            }
        }
    }
    return *this;
}

// Sets all coefficients of this to zero
polynomial3&& polynomial3::set_zero() && {
    for (int l = 0; l <= n_rank3; l++) {
        for (int k = 0; k <= n_rank2; k++) {
            for (int j = 0; j <= n_rank1; j++) {
                (*this)(j,k,l) = 0;
            }
        }
    }
    return std::move(*this);
}

// Returns this polynomial as a tensor, evaluated over all symmetric space
Eigen::Tensor<double, 3> polynomial3::as_tensor(unsigned int const &n_qubits) const {
    Eigen::Tensor<double, 3> tensor(n_rank1 + 1, n_rank2 + 1, n_rank3 + 1);
    tensor.setZero();
    sym_space_loop(n_qubits, [&] (int const &m, int const &n, int const &k) {
        tensor(m, n, k) = eval(m, n, k);
    });
    return tensor;
}

// Returns this polynomial as a tensor, evaluated over all symmetric space with leading binomials Binom(N, m) * Binom(N, n) * Binom(N, k)
Eigen::Tensor<double, 3> polynomial3::as_binom_tensor(unsigned int const &n_qubits) const {
    Eigen::Tensor<double, 3> tensor(n_rank1 + 1, n_rank2 + 1, n_rank3 + 1);
    tensor.setZero();
    std::cout << "Converting pol to tensor" << std::endl;
    sym_space_loop(n_qubits, [&] (int const &m, int const &n, int const &k) {
        tensor(m, n, k) = binom_eval(n_qubits, m, n, k);
    });
    std::cout << "Finished converting pol to tensor" << std::endl;
    return tensor;
}

// Assignment operator, moves other.coeffs to this
polynomial3& polynomial3::operator=(polynomial3 &&other) {
    n_rank1 = other.n_rank1;
    n_rank2 = other.n_rank2;
    n_rank3 = other.n_rank3;
    coeffs = std::move(other.coeffs);
    return *this;
}

// Returns a reference to the (m,n,k)-th power coefficient of this
double& polynomial3::operator()(int const &m, int const &n, int const &k) {
    return coeffs[m + (n + k * (n_rank2 + 1)) * (n_rank1 + 1)];
}

// Returns a const reference to the (m,n,k)-th power coefficient of this
double const& polynomial3::operator()(int const &m, int const &n, int const &k) const {
    return coeffs[m + (n + k * (n_rank2 + 1)) * (n_rank1 + 1)];
}

// Adds other to this as polynomials. If this is smaller in any rank to other, a complete copy must be performed in order to address the new compression 
void polynomial3::operator+=(polynomial3 const &other) {
    if (other.n_rank1 <= n_rank1 && other.n_rank2 <= n_rank2 && other.n_rank3 <= n_rank3) {
        for (int l = 0; l <= other.n_rank3; l++) {
            for (int k = 0; k <= other.n_rank2; k++) {
                for (int j = 0; j <= other.n_rank1; j++) {
                    (*this)(j, k, l) += other(j, k, l);
                }
            }
        }
    } else {
        const int max_rank1 = std::max(n_rank1, other.n_rank1);
        const int max_rank2 = std::max(n_rank2, other.n_rank2);
        const int max_rank3 = std::max(n_rank3, other.n_rank3);
        std::unique_ptr<double[]> new_coeffs = std::make_unique<double[]>((max_rank1 + 1) * (max_rank2 + 1) * (max_rank3 + 1));
        unsigned int pos = 0;
        for (int l = 0; l <= max_rank3; l++) {
            for (int k = 0; k <= max_rank2; k++) {
                for (int j = 0; j <= max_rank1; j++) {
                    pos = j + (k + l * (max_rank2 + 1)) * (max_rank1 + 1);
                    new_coeffs[pos] = 0;
                    if (j <= n_rank1 && k <= n_rank2 && l <= n_rank3) {
                        new_coeffs[pos] += (*this)(j, k, l);
                    }
                    if (j <= other.n_rank1 && k <= other.n_rank2 && l <= other.n_rank3) {
                        new_coeffs[pos] += other(j, k, l);
                    }
                }
            }
        }
        coeffs = std::move(new_coeffs);
        n_rank1 = max_rank1;
        n_rank2 = max_rank2;
        n_rank3 = max_rank3;
    }
}

// Returns a new polynomial, with coefficients equal to the sum of coefficients of both this and other
polynomial3 polynomial3::operator+(polynomial3 const &other) {
    const int max_rank1 = std::max(n_rank1, other.n_rank1);
    const int max_rank2 = std::max(n_rank2, other.n_rank2);
    const int max_rank3 = std::max(n_rank3, other.n_rank3);
    std::unique_ptr<double[]> new_coeffs = std::make_unique<double[]>((max_rank1 + 1) * (max_rank2 + 1) * (max_rank3 + 1));
    unsigned int pos = 0;
    for (int l = 0; l <= max_rank3; l++) {
        for (int k = 0; k <= max_rank2; k++) {
            for (int j = 0; j <= max_rank1; j++) {
                pos = j + (k + l * (max_rank2 + 1)) * (max_rank1 + 1);
                new_coeffs[pos] = 0;
                if (j <= n_rank1 && k <= n_rank2 && l <= n_rank3) {
                    new_coeffs[pos] += (*this)(j, k, l);
                }
                if (j <= other.n_rank1 && k <= other.n_rank2 && l <= other.n_rank3) {
                    new_coeffs[pos] += other(j, k, l);
                }
            }
        }
    }
    return polynomial3(max_rank1, max_rank2, max_rank3, new_coeffs);
}

// Build a kravchuk expansion for a symmetric function of n_qubits, with all coefficients set to zero
kravchuk_exp::kravchuk_exp(unsigned int const &n_qubits) : n_qubits(n_qubits) {
    coeffs = Eigen::Tensor<double, 3>(n_qubits + 1, n_qubits + 1, n_qubits + 1).setZero();
}

// Builds a kravchuk expansion for a symmetric function of n_qubits. Copies in_coeffs as coefficients
kravchuk_exp::kravchuk_exp(unsigned int const &n_qubits, Eigen::Tensor<double, 3> &in_coeffs) : n_qubits(n_qubits), coeffs(in_coeffs) {}

// Builds a kravchuk expansion for a symmetric function of n_qubits, from an rvalue tensor as coefficients
kravchuk_exp::kravchuk_exp(unsigned int const &n_qubits, Eigen::Tensor<double, 3> &&in_coeffs) : n_qubits(n_qubits) {
    coeffs = std::move(in_coeffs);
}

// Prints this for debugging
void const kravchuk_exp::print() const {
    std::cout << coeffs << std::endl;
}

// Returns this evaluated at (m,n,k)
double kravchuk_exp::eval(int const &m, int const &n, int const &k) const {
    auto x=ordinary_row(n_qubits,m);
    auto y=ordinary_row(n_qubits,n);
    auto z=ordinary_row(n_qubits,k);
    double result=0;
    for (int r=0; r<=n_qubits; ++r)
        for (int q=0; q<=n_qubits; ++q)
            for (int p=0; p<=n_qubits; ++p)
                result+=coeffs(p,q,r)*x[p]*y[q]*z[r];
    return result;
}

// Returns this evaluated at (m,n,k), taking the Kravchuk polynomials as an input to avoid costly logic
double kravchuk_exp::eval(int const &m, int const &n, int const &k, std::vector<polynomial> const &kravchuks) const {
    double res = 0;
    for (int p = 0; p <= n_qubits; p++) {
        for (int q = 0; q <= n_qubits; q++) {
            for (int r = 0; r <= n_qubits; r++) {
                res += coeffs(p, q, r) * kravchuks[p](m) * kravchuks[q](n) * kravchuks[r](k);
            }
        }
    }
    return res;
}

// Calculates this evaluated at (m,n,k), multiplied by Binom(N, m) * Binom(N, n) * Binom(N, k)
double kravchuk_exp::binom_eval(int const &m, int const &n, int const &k) const {
    return binom(n_qubits,m)*binom(n_qubits,n)*binom(n_qubits,k)*eval(m,n,k);
}

// Multiplies all coefficients of this by scalar
kravchuk_exp& kravchuk_exp::mult(double const &scalar) & {
    coeffs = scalar * coeffs;
    return *this;
}
// Multiplies all coefficients of this by scalar
kravchuk_exp&& kravchuk_exp::mult(double const &scalar) && {
    coeffs = scalar * coeffs;
    return std::move(*this);
}

// Sums all coefficients of other, multiplied by scalar, to this. Only does so if n_qubits for this and other is the same, otherwise it does nothing
kravchuk_exp& kravchuk_exp::sum_mult(kravchuk_exp const& other, double const &scalar) & {
    if (n_qubits == other.n_qubits) {
        coeffs = coeffs + scalar * other.coeffs;
    }
    return *this;
}

// Sums all coefficients of other, multiplied by scalar, to this
kravchuk_exp&& kravchuk_exp::sum_mult(kravchuk_exp const& other, double const &scalar) && {
    if (n_qubits == other.n_qubits) {
        coeffs = coeffs + scalar * other.coeffs;
    }
    return std::move(*this);
}

// Sets all coefficients of this to zero
kravchuk_exp& kravchuk_exp::set_zero() & {
    coeffs.setZero();
    return *this;
}

// Sets all coefficients of this to zero
kravchuk_exp&& kravchuk_exp::set_zero() && {
    coeffs.setZero();
    return std::move(*this);
}

// Copies in_coeffs to this.coeffs
kravchuk_exp& kravchuk_exp::set_coeffs(Eigen::Tensor<double, 3> &in_coeffs) & {
    coeffs = in_coeffs;
    return *this;
}

// Moves in_coeffs to this.coeffs
kravchuk_exp& kravchuk_exp::set_coeffs(Eigen::Tensor<double, 3> &&in_coeffs) & {
    coeffs = std::move(in_coeffs);
    return *this;
}


// Copies in_coeffs to this.coeffs
kravchuk_exp&& kravchuk_exp::set_coeffs(Eigen::Tensor<double, 3> &in_coeffs) && {
    coeffs = in_coeffs;
    return std::move(*this);
}

// Moves in_coeffs to this.coeffs
kravchuk_exp&& kravchuk_exp::set_coeffs(Eigen::Tensor<double, 3> &&in_coeffs) && {
    coeffs = std::move(in_coeffs);
    return std::move(*this);
}

// Returns a const reference to the coefficients of the expansion
Eigen::Tensor<double, 3> const& kravchuk_exp::get_coeffs() const {
    return coeffs;
}

// Returns this expansion as a tensor, evaluated over all symmetric space
Eigen::Tensor<double, 3> kravchuk_exp::as_tensor() const {
    Eigen::Tensor<double,3> values=reconstruct_kravchuk(coeffs,false);
    values*=sym_space_mask(n_qubits);
    return values;
}

// Returns this expansion as a tensor, evaluated over all symmetric space with leading binomials Binom(N, m) * Binom(N, n) * Binom(N, k)
Eigen::Tensor<double, 3> kravchuk_exp::as_binom_tensor() const {
    Eigen::Tensor<double,3> values=reconstruct_kravchuk(coeffs,true);
    values*=sym_space_mask(n_qubits);
    return values;
}

// Move assignment operator
kravchuk_exp& kravchuk_exp::operator=(kravchuk_exp &&other) {
    n_qubits = std::move(other.n_qubits);
    coeffs = std::move(other.coeffs);
    return *this;
}

// Returns a reference to the (m,n,k)-th coefficient of this
double& kravchuk_exp::operator()(int const &m, int const &n, int const &k) {
    return coeffs(m, n, k);
}
// Returns a const reference to the (m,n,k)-th coefficient of this
double const& kravchuk_exp::operator()(int const &m, int const &n, int const &k) const {
    return coeffs(m, n, k);
}

// Adds other to this as expansions. Only does so if n_qubits for this and other is the same, otherwise it does nothing
void kravchuk_exp::operator+=(kravchuk_exp const &other) {
    if (n_qubits == other.n_qubits) {
        coeffs = coeffs + other.coeffs;
    }
}

// Returns a new kravchuk_exp, with coefficients equal to the sum of coefficients of both this and other. Only does so if n_qubits for this and other is the same, otherwise it returns an empy kravchuk_exp with n_qubits = this.n_qubits
kravchuk_exp kravchuk_exp::operator+(kravchuk_exp const &other) {
    kravchuk_exp res(n_qubits);
    if (n_qubits == other.n_qubits) {
        res.coeffs = coeffs + other.coeffs;
    }
    return res;
}