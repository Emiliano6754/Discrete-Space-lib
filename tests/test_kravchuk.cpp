#include "sym_space.h"
#include "discrete_math.h"
#include <bit>
#include <cassert>
#include <iostream>
#include "sym_Q.h"

using Grid=Eigen::Tensor<double,3>;

void check_columns(int N) {
    int d=N+1;
    sym_space_loop(N,[&](int p,int q,int r) {
        // Choose representative masks with intersection (p+q-r)/2.
        unsigned a=(1u<<p)-1, b=((1u<<q)-1)<<(p-(p+q-r)/2);
        Grid ref(d,d,d), source(d,d,d);
        ref.setZero();
        source.setZero();
        source(p,q,r)=1;
        for (unsigned u=0; u<(1u<<N); ++u)
            for (unsigned v=0; v<(1u<<N); ++v)
                ref(std::popcount(u),std::popcount(v),std::popcount(u^v))+=
                    std::popcount((a&v)^(b&u))%2 ? -1 : 1;
        auto exact=get_gmnk_exact(N,p,q,r);
        auto integer=get_gmnk_kravchuk_exact(N,p,q,r);
        auto transformed=gmnk_transform(source);
        auto expanded=get_kravchuk_gmnk(N,p,q,r).as_binom_tensor();
        for (int i=0; i<ref.size(); ++i) {
            assert(exact.data()[i]==ref.data()[i]);
            assert(integer.data()[i]==ref.data()[i]);
            assert(std::abs(transformed.data()[i]-ref.data()[i])<1e-11);
            assert(std::abs(expanded.data()[i]-ref.data()[i])<1e-11);
        }
    });
}

double relative_error(const Grid& actual,const Grid& ref) {
    double diff=0,norm=0;
    for (int i=0; i<ref.size(); ++i) {
        double e=actual.data()[i]-ref.data()[i];
        diff+=e*e;
        norm+=ref.data()[i]*ref.data()[i];
    }
    return std::sqrt(diff/norm);
}

void check_product_state() {
    constexpr int N=24,d=N+1;
    Grid characteristic(d,d,d);
    characteristic.setZero();
    kravchuk_exp expansion(N), mode(N);
    mode(N,N,N)=1;
    auto values=mode.as_tensor();
    const double t=1/std::sqrt(3.), a=(1+t)/2;
    for (int j=0; j<=N; ++j) {
        characteristic(0,j,j)=std::round(binom(N,j));
        expansion.sum_mult(get_kravchuk_gmnk(N,0,j,j),
                           std::ldexp(characteristic(0,j,j)*std::pow(t,j),-N));
    }
    auto ref=get_Rmnk(N);
    sym_space_loop(N,[&](int m,int n,int k) {
        assert(std::abs(values(m,n,k)-1)<1e-12);
        ref(m,n,k)*=std::pow(a,N-m)*std::pow(1-a,m);
    });
    Eigen::Tensor<double,3> raw=characteristic_symQ(N,1u<<N,characteristic);
    auto reconstructed=expansion.as_binom_tensor();
    assert(std::abs(expansion.binom_eval(12,12,12)/ref(12,12,12)-1)<1e-11);
    for (const auto* result : {&raw,&reconstructed}) {
        double error=relative_error(*result,ref);
        double corner=std::abs((*result)(N,N,0)/ref(N,N,0)-1);
        std::cout<<"N=24 relative L2 "<<error<<" corner relative error "<<corner<<std::endl;
        assert(error<1e-12);
        assert(corner<0.02);
    }
#ifdef __SIZEOF_INT128__
    auto exact=get_gmnk_exact(N,2,3,3);
    auto integer=get_gmnk_kravchuk_exact<__int128>(N,2,3,3);
    for (int i=0; i<exact.size(); ++i) assert(exact.data()[i]==integer.data()[i]);
#endif
}

int main() {
    assert(get_Kravchuk_pols(0,0).at(0)(0)==1);
    assert(get_Kravchuk_pols(0,4).at(0)(3)==1);
    get_Kravchuk_pols(1,4);
    const auto& pols=get_Kravchuk_pols(4,4);
    assert(pols[1](3)==-2 && std::abs(pols[4](3)+1)<1e-12);
    auto second=get_next_Kravchuk({1.},{4.,-2.},2,4);
    assert(second.size()==3 && second[2]==2);
    for (int N=0; N<=5; ++N) check_columns(N);
    Grid input(9,9,9);
    input.setRandom();
    Grid valid=input*sym_space_mask(8);
    assert(relative_error(gmnk_transform(gmnk_transform(input,true),true),valid)<1e-12);
    Grid rectangular(2,3,4);
    rectangular.setZero();
    rectangular(1,1,3)=1;
    auto result=reconstruct_kravchuk(rectangular);
    for (int i=0; i<2; ++i)
        for (int j=0; j<3; ++j)
            for (int k=0; k<4; ++k)
                assert(std::abs(result(i,j,k)-(1-2*i)*(2-2*j)*(k%2 ? -1 : 1))<1e-12);
    bool overflow=false;
    try { get_gmnk_exact(32,0,0,0); }
    catch (const std::overflow_error&) { overflow=true; }
    assert(overflow);
    check_product_state();
}
