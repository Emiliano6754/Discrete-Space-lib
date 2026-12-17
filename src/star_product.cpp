#include "star_product.h"
#include "sym_space.h"
#include <array>
#include <algorithm>
#include <bit>
#include <limits>
#include <map>
#include <stdexcept>

namespace {
using Complex = std::complex<double>;
using Counts = std::array<int,4>;
using Matrix = Eigen::Matrix4cd;
const Complex imaginary(0, 1);

int qubits(const SymQTensor& q) {
    if (q.dimension(0) < 1 || q.dimension(0) != q.dimension(1) ||
        q.dimension(0) != q.dimension(2) || q.dimension(0) > std::numeric_limits<int>::max()/2)
        throw std::invalid_argument("symQ requires a nonempty cubic (N+1)^3 tensor");
    return static_cast<int>(q.dimension(0)) - 1;
}

// Letter order 00,01,10,11 for (alpha,beta).
Counts counts(int N, int m, int n, int k) {
    int both = (m+n-k)/2;
    return {N-m-n+both, n-both, m-both, both};
}

struct Frame {
    std::array<Matrix,4> left;
    Matrix analysis, synthesis;
    Matrix zleft = Matrix::Zero();

    Frame() {
        std::array<Eigen::Matrix2cd,4> projector, dual;
        for (int p=0; p<4; ++p) {
            double x = (p & 2) ? -1 : 1;
            double z = (p & 1) ? -1 : 1;
            double y = x*z;
            Eigen::Matrix2cd bloch;
            bloch << z, x-imaginary*y, x+imaginary*y, -z;
            projector[p] = (Eigen::Matrix2cd::Identity()+bloch/std::sqrt(3.0))/2;
            dual[p] = (3*projector[p]-Eigen::Matrix2cd::Identity())/2;
        }
        for (int p=0; p<4; ++p)
            for (int k=0; k<4; ++k) {
                int row=k/2, col=k%2;
                analysis(p,k)=projector[p](col,row);
                synthesis(k,p)=dual[p](row,col);
            }
        for (int j=0; j<4; ++j) {
            for (int a=0; a<4; ++a)
                for (int b=0; b<4; ++b)
                    left[j](a,b) = (projector[a]*dual[j]*dual[b]).trace();
            zleft += ((j & 1) ? -1 : 1)/std::sqrt(3.0)*left[j];
        }
    }
};

const Frame& frame() {
    static const Frame value;
    return value;
}

// On orbit-sum polynomials, the collective local matrix E acts by
// sum_ab E(a,b) x_a partial_b. A move needs one occupied input letter.
SymQTensor collective(const SymQTensor& in, int N, const Matrix& E) {
    SymQTensor out(in.dimensions());
    out.setZero();
    sym_space_loop(N, [&](int m,int n,int k) {
        const auto r = counts(N,m,n,k);
        for (int b=0; b<4; ++b) {
            if (!r[b]) continue;
            Complex value = double(r[b])*in(m,n,k);
            for (int a=0; a<4; ++a) {
                int dm = (a>>1)-(b>>1), dn = (a&1)-(b&1);
                int dk = (std::popcount(unsigned(a))%2) - (std::popcount(unsigned(b))%2);
                out(m+dm,n+dn,k+dk) += E(a,b)*value;
            }
        }
    });
    return out;
}

// Change each local pair (row bit, column bit) between matrix units and
// tetrahedral samples. Values for the four letters are gathered before writes.
void transform_sites(Eigen::MatrixXcd& table, const Matrix& local) {
    for (Eigen::Index bit=1; bit<table.rows(); bit*=2)
        for (Eigen::Index row=0; row<table.rows(); ++row) {
            if (row & bit) continue;
            for (Eigen::Index col=0; col<table.cols(); ++col) {
                if (col & bit) continue;
                Eigen::Vector4cd block;
                block << table(row,col), table(row,col+bit),
                         table(row+bit,col), table(row+bit,col+bit);
                const Eigen::Vector4cd output=local*block;
                table(row,col)=output[0];
                table(row,col+bit)=output[1];
                table(row+bit,col)=output[2];
                table(row+bit,col+bit)=output[3];
            }
        }
}
}

SymQTensor sym_Q_star_product(const SymQTensor& a, const SymQTensor& b) {
    int N = qubits(a);
    if (qubits(b) != N) throw std::invalid_argument("symQ sizes differ");
    SymQTensor result(a.dimensions());
    result.setZero();
    if (N == 0) {
        result(0,0,0) = a(0,0,0)*b(0,0,0);
        return result;
    }
    // Layer h holds the action of h dual letters averaged over distinct
    // sites. Multiplying by a collective letter adds a fresh site or hits
    // one of the h occupied sites. Subtract the latter using the local table.
    using Layer = std::map<Counts,SymQTensor>;
    Layer previous;
    SymQTensor base(b.dimensions());
    base.setZero();
    sym_space_loop(N,[&](int m,int n,int k){ base(m,n,k)=b(m,n,k); });
    previous.emplace(Counts{},std::move(base));
    const auto& left = frame().left;
    for (int h=1; h<=N; ++h) {
        Layer next;
        sym_space_loop(h,[&](int m,int n,int k) {
            Counts r = counts(h,m,n,k);
            if (h == N && a(m,n,k) == Complex{}) return;
            int j = int(std::find_if(r.begin(),r.end(),[](int v){return v>0;})-r.begin());
            --r[j];
            auto term = collective(previous.at(r),N,left[j]);
            for (int bletter=0; bletter<4; ++bletter) {
                if (!r[bletter]) continue;
                Counts overlap = r;
                --overlap[bletter];
                for (int dest=0; dest<4; ++dest) {
                    ++overlap[dest];
                    term -= previous.at(overlap)*(double(r[bletter])*left[j](dest,bletter));
                    --overlap[dest];
                }
            }
            term = term * Complex(1.0/(N-h+1));
            if (h == N) result += term*a(m,n,k);
            else {
                ++r[j];
                next.emplace(r,std::move(term));
            }
        });
        previous = std::move(next);
    }
    return result;
}

SymQTensor sym_Q_twisting_heisenberg(const SymQTensor& b, double coupling) {
    int N = qubits(b);
    const Matrix& L = frame().zleft;
    // For Hermitian projectors, duals and Z, right multiplication is conj(L).
    auto commutator = collective(b,N,L-L.conjugate());
    return collective(commutator,N,L+L.conjugate())*(imaginary*coupling);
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

SymQTensor sym_Q_pauli_evolution(const SymQTensor& q, unsigned alpha,
                                 unsigned beta, double angle) {
    const int N=qubits(q);
    if (std::bit_width(alpha|beta)>unsigned(N))
        throw std::invalid_argument("Pauli mask extends past the last qubit");
    auto state=operator_from_sym_Q(q);
    const Eigen::Index d=state.rows();
    const std::array<Complex,4> phases{1.,imaginary,-1.,-imaginary};
    const Complex phase=phases[std::popcount(alpha&beta)%4];
    Eigen::VectorXcd amplitude(d);
    for (Eigen::Index j=0; j<d; ++j)
        amplitude[j]=(std::popcount(alpha&unsigned(j))%2 ? -phase : phase);
    // P|j> = amplitude[j] |j xor beta>. This keeps both applications
    // of the same fixed word correlated until after the unitary evolution.
    const double c=std::cos(angle), s=std::sin(angle);
    Eigen::MatrixXcd evolved(d,d);
    for (Eigen::Index row=0; row<d; ++row)
        for (Eigen::Index col=0; col<d; ++col) {
            const Complex left=amplitude[row^beta], right=amplitude[col];
            evolved(row,col)=c*c*state(row,col)
                +s*s*left*right*state(row^beta,col^beta)
                -imaginary*(s*c)*(left*state(row^beta,col)-right*state(row,col^beta));
        }
    return sym_Q_from_operator(std::move(evolved));
}
