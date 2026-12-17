#ifndef TETRAHEDRAL_FRAME_H
#define TETRAHEDRAL_FRAME_H

// Private helpers shared by sym_Q.cpp, star_product.cpp and sym_dynamics.cpp: the tetrahedral
// projector frame, orbit counts of a grid index, collective one-site actions on raw orbit sums and
// the site-by-site change between matrix units and tetrahedral samples. Not part of the public API

#include <array>
#include <bit>
#include <complex>
#include <limits>
#include <stdexcept>
#include <Eigen/Dense>
#include "sym_Q.h"
#include "sym_space.h"

namespace tetra_detail {
using Complex = std::complex<double>;
using Counts = std::array<int,4>;
using Matrix = Eigen::Matrix4cd;
inline const Complex imaginary(0, 1);

inline int qubits(const SymQTensor& q) {
    if (q.dimension(0) < 1 || q.dimension(0) != q.dimension(1) ||
        q.dimension(0) != q.dimension(2) || q.dimension(0) > std::numeric_limits<int>::max()/2)
        throw std::invalid_argument("symQ requires a nonempty cubic (N+1)^3 tensor");
    return static_cast<int>(q.dimension(0)) - 1;
}

// Letter order 00,01,10,11 for (alpha,beta).
inline Counts counts(int N, int m, int n, int k) {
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

inline const Frame& frame() {
    static const Frame value;
    return value;
}

// On orbit-sum polynomials, the collective local matrix E acts by
// sum_ab E(a,b) x_a partial_b. A move needs one occupied input letter.
inline SymQTensor collective(const SymQTensor& in, int N, const Matrix& E) {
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
inline void transform_sites(Eigen::MatrixXcd& table, const Matrix& local) {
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

} // namespace tetra_detail

#endif
