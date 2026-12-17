#pragma once

#include <array>
#include <concepts>
#include "sym_function.h"
#include <utility>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unsupported/Eigen/CXX11/Tensor>

// A column indexed by (m,n,k) for fixed argument weights (p,q,r).
// The bound 4^N covers every intermediate. Use get_gmnk_exact<Integer>
// with a wider signed integer (e.g. boost::multiprecision::cpp_int) above N=31.
template<class Integer = std::int64_t>
Eigen::Tensor<Integer,3> get_gmnk_exact(unsigned N, unsigned p, unsigned q, unsigned r) {
    using Limits = std::numeric_limits<Integer>;
    static_assert(Limits::is_integer && Limits::is_signed);
    if (Limits::is_bounded && N > unsigned(Limits::digits)/2)
        throw std::overflow_error("get_gmnk_exact requires a wider signed integer");
    Eigen::Index d = Eigen::Index(N)+1;
    Eigen::Tensor<Integer,3> out(d,d,d);
    out.setZero();
    if (p>N || q>N || r>N || (p+q+r)%2 || p+q<r || p+r<q || q+r<p || p+q+r>2*N)
        return out;

    unsigned both = (p+q-r)/2;
    const std::array<unsigned,4> counts{N-(p+q+r)/2,q-both,p-both,both};
    Eigen::Tensor<Integer,3> g(d,d,d);
    g.setZero();
    g(0,0,0)=1;
    int degree=0;
    for (int letter=0; letter<4; ++letter) {
        int x = (letter&2) ? -1 : 1;
        int z = (letter&1) ? -1 : 1;
        // Multiply by 1+x*s+z*t+x*z*u. Descending order keeps new
        // contributions out of the current step's input.
        for (unsigned step=0; step<counts[letter]; ++step,++degree)
            for (int k=degree; k>=0; --k)
                for (int j=degree-k; j>=0; --j)
                    for (int i=degree-k-j; i>=0; --i) {
                        const auto& value=g(i,j,k);
                        g(i+1,j,k)+=x*value;
                        g(i,j+1,k)+=z*value;
                        g(i,j,k+1)+=x*z*value;
                    }
    }
    for (int k=0; k<=degree; ++k)
        for (int j=0; j<=degree-k; ++j)
            for (int i=0; i<=degree-k-j; ++i)
                out(j+k,i+k,i+j)=g(i,j,k);
    return out;
}

// Apply sum_a g_b(a) input(a) to raw orbit sums. normalize=true includes
// 2^-N, giving an involution. Padding is ignored and returned as zero.
// Implemented with the cached normalized Kravchuk transforms of orbit_transforms.h
// (apply_letter_pair_hadamard) on normalized orbit coordinates.
Eigen::Tensor<double,3> gmnk_transform(const Eigen::Tensor<double,3>& input,
                                       bool normalize=false);
// The same transform in a chosen floating type (double and long double)
template<std::floating_point Real>
Eigen::Tensor<Real,3> gmnk_transform(const Eigen::Tensor<Real,3>& input,
                                     bool normalize=false);
// On compact storage (sym_function.h), which is how it is implemented
template<std::floating_point Real>
SymFunction<Real> gmnk_transform(const SymFunction<Real>& input, bool normalize=false);

namespace gmnk_detail {
// Count the two choices t=0,1 per site. The three mode increments
// are (b xor t, a xor t, t). Store the next degree separately.
template<class Integer>
Eigen::Tensor<Integer,3> mode_counts(unsigned N,unsigned p,unsigned q,unsigned r) {
    const Eigen::Index d=Eigen::Index(N)+1;
    Eigen::Tensor<Integer,3> counts(d,d,d), next(d,d,d);
    counts.setZero();
    if (p>N || q>N || r>N || (p+q+r)%2 || p+q<r || p+r<q || q+r<p || p+q+r>2*N)
        return counts;
    const unsigned both=(p+q-r)/2;
    const std::array<unsigned,4> sizes{N-(p+q+r)/2,q-both,p-both,both};
    counts(0,0,0)=1;
    int degree=0;
    for (int letter=0; letter<4; ++letter) {
        int a=letter>>1, b=letter&1;
        for (unsigned step=0; step<sizes[letter]; ++step,++degree) {
            next.setZero();
            for (int k=0; k<=degree; ++k)
                for (int j=0; j<=degree; ++j)
                    for (int i=0; i<=degree; ++i) {
                        const auto& value=counts(i,j,k);
                        if (value==0) continue;
                        next(i+b,j+a,k)+=value;
                        next(i+1-b,j+1-a,k+1)+=value;
                    }
            std::swap(counts,next);
        }
    }
    return counts;
}
}

// Independent exact reconstruction by binomial duality. Each of the
// three transposed ordinary Kravchuk passes adds at most N bits to
// the initial count mass 2^N. Supply a wide signed integer for large N.
template<class Integer = std::int64_t>
Eigen::Tensor<Integer,3> get_gmnk_kravchuk_exact(unsigned N,unsigned p,unsigned q,unsigned r) {
    using Limits=std::numeric_limits<Integer>;
    static_assert(Limits::is_integer && Limits::is_signed);
    if (Limits::is_bounded && N>unsigned(Limits::digits)/4)
        throw std::overflow_error("exact Kravchuk passes need 4N+1 signed bits");
    auto values=gmnk_detail::mode_counts<Integer>(N,p,q,r);
    const Eigen::Index d=values.dimension(0);
    Eigen::Tensor<Integer,2> K(d,d);
    for (int x=0; x<d; ++x) {
        K(x,0)=1;
        if (N) K(x,1)=int(N)-2*x;
        for (int j=1; j<int(N); ++j)
            K(x,j+1)=((int(N)-2*x)*K(x,j)-(int(N)-j+1)*K(x,j-1))/(j+1);
    }
    Eigen::Tensor<Integer,3> next(d,d,d);
    for (int axis=0; axis<3; ++axis) {
        for (int j=0; j<d; ++j)
            for (Eigen::Index line=0; line<d*d; ++line) {
                Integer sum=0;
                for (int x=0; x<d; ++x)
                    sum+=K(x,j)*values.data()[line*d+x];
                next.data()[j*d*d+line]=sum;
            }
        std::swap(values,next);
    }
    const Integer scale=Integer(1)<<N;
    for (Eigen::Index i=0; i<values.size(); ++i)
        values.data()[i]/=scale;
    return values;
}
