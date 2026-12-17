// From DiscreteSpace, after build.sh:
// g++ -O2 -march=native -fopenmp -std=c++23 -I../lib/eigen -Iinclude tests/test_pauli_projection.cpp build/libdiscrete_space.a -o /tmp/test_projection && /tmp/test_projection
#include "star_product.h"
#include "Pauli.h"
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <vector>

using Matrix=Eigen::MatrixXcd;
using Complex=std::complex<double>;
const Complex I(0,1);

void require(double error,double tolerance,const char* label) {
    if (!(error<=tolerance)) throw std::runtime_error(label);
}

// Explicit average over physical permutations; independent of the Q frame.
Matrix twirl(const Matrix& a,int n) {
    std::vector<unsigned> order(n), perm(a.rows());
    std::iota(order.begin(),order.end(),0);
    Matrix result=Matrix::Zero(a.rows(),a.cols());
    int count=0;
    do {
        for (unsigned j=0;j<perm.size();++j) {
            perm[j]=0;
            for (int k=0;k<n;++k) perm[j]|=((j>>k)&1)<<order[k];
        }
        for (unsigned j=0;j<perm.size();++j)
            for (unsigned k=0;k<perm.size();++k)
                result(perm[j],perm[k])+=a(j,k);
        ++count;
    } while(std::next_permutation(order.begin(),order.end()));
    return result/count;
}

double distance(const Matrix& a,const Matrix& b) {
    return (a-b).selfadjointView<Eigen::Lower>().eigenvalues().cwiseAbs().sum()/2.;
}

int main() {
    const std::array<double,3> times{.1,std::numbers::pi/4,std::numbers::pi/2};
    const std::array<Complex,4> phase{1.,I,-1.,-I};
    double product_error=0, evolution_error=0, poisson_product=0, poisson_rhs=0;
    int words=0;
    for (int n=1;n<=4;++n) {
        unsigned d=1u<<n;
        Matrix identity=Matrix::Identity(d,d);
        Matrix x_all=displacement_operator(n,0,d-1);
        auto q_x=sym_Q_from_operator(x_all);
        Matrix generic(d,d);
        for (unsigned j=0;j<d;++j)
            for (unsigned k=0;k<d;++k) {
                int m=std::popcount(j), l=std::popcount(k), v=std::popcount(j^k);
                generic(j,k)=Complex(std::sin(1+m+2*l*v),std::cos(1+l+3*m*v))/double(d);
            }
        auto q_generic=sym_Q_from_operator(generic);
        Matrix vacuum=Matrix::Zero(d,d);
        vacuum(0,0)=1;
        Matrix ghz=vacuum/2;
        ghz(0,d-1)=ghz(d-1,0)=ghz(d-1,d-1)=.5;
        const std::array<Matrix,2> states{vacuum,ghz};
        const std::array<SymQTensor,2> q_states{sym_Q_from_operator(vacuum),sym_Q_from_operator(ghz)};
        std::array<std::array<double,3>,2> worst{};
        Matrix pair_x=identity;
        if (n>=2) {
            Matrix sx=Sx_operator(n);
            pair_x=(sx*sx-double(n)*identity)/double(n*(n-1));
        }
        // Converse experiment: a symmetric Hamiltonian and an asymmetric
        // measured word. The symmetric initial state remains invariant.
        Matrix sx=Sx_operator(n);
        Eigen::SelfAdjointEigenSolver<Matrix> rotation(sx*sx/double(n));
        Matrix propagator=rotation.eigenvectors()*
            (-I*.39*rotation.eigenvalues().array()).exp().matrix().asDiagonal()*rotation.eigenvectors().adjoint();
        Matrix symmetric_evolved=propagator*vacuum*propagator.adjoint();
        const double v=1/std::sqrt(3.);
        const Complex xi=(std::sqrt(3.)-1.)*(1.+I)/2.;
        Eigen::VectorXcd fid(d);
        for (unsigned j=0;j<d;++j)
            fid[j]=std::pow(xi,std::popcount(j))/std::pow(1.+std::norm(xi),n/2.);
        for (unsigned a=0;a<d;++a) for (unsigned b=0;b<d;++b) {
            ++words;
            const int ny=std::popcount(a&b);
            const Matrix p=displacement_operator(n,a,b);
            const Matrix raw=phase[ny%4]*p;
            const Matrix pbar=twirl(p,n);
            require(std::abs((symmetric_evolved*(p-pbar)).trace()),1e-12,"symmetric evolution measurement");
            auto q_raw=sym_Q_from_operator(raw);
            Matrix reconstructed=operator_from_sym_Q(sym_Q_star_product(q_raw,q_x));
            Matrix reverse=operator_from_sym_Q(sym_Q_star_product(q_x,q_raw));
            Matrix exact=raw*x_all;
            double err=(reconstructed-twirl(exact,n)).norm()/exact.norm();
            require(err,1e-11,"left product reconstruction");
            product_error=std::max(product_error,err);
            const Matrix generic_product=raw*generic;
            Matrix generic_projection=operator_from_sym_Q(sym_Q_star_product(q_raw,q_generic));
            err=(generic_projection-twirl(generic_product,n)).norm()/generic_product.norm();
            require(err,1e-11,"generic symmetric factor");
            product_error=std::max(product_error,err);
            require((reverse-twirl(x_all*raw,n)).norm()/exact.norm(),1e-11,"right product");
            // Hilbert-Schmidt orthogonality for different Pauli words.
            int counts[]={n-std::popcount(a|b),std::popcount(b&~a),ny,std::popcount(a&~b)};
            double orbit=std::tgamma(n+1);
            for (int k:counts) orbit/=std::tgamma(k+1);
            require(std::abs((exact-reconstructed).squaredNorm()/exact.squaredNorm()-(1-1/orbit)),
                    1e-11,"orbit loss");
            if (n>=2) {
                // g=x^2, h=x^nx y^ny z^nz at the fiducial. K_{jx} =
                // delta_{jx} - b_j b_x + i epsilon_{jxl} b_l.
                const std::array<Complex,3> kx{1-v*v,-v*v-I*v,-v*v+I*v};
                int w=std::popcount(a|b);
                double h=std::pow(v,w);
                Complex first=h*v*v, second=0;
                for (int j=0;j<3;++j) {
                    int nj=counts[j+1];
                    first+=2.*h*nj*kx[j]/double(n);
                    for (int k=0;k<3;++k)
                        second+=h/(v*v)*double(nj*(counts[k+1]-(j==k)))*
                                kx[j]*kx[k]/double(n*(n-1));
                }
                Complex direct=fid.dot(p*pair_x*fid);
                require(std::abs(first+second-direct),1e-12,"two-site differential product");
                poisson_product=std::max(poisson_product,std::abs(first-direct));
                poisson_rhs=std::max(poisson_rhs,2*std::abs((first-direct).imag()));
            }
            Eigen::SelfAdjointEigenSolver<Matrix> spectrum(pbar);
            for (int ti=0;ti<3;++ti) {
                double t=times[ti];
                Matrix u=std::cos(t)*identity-I*std::sin(t)*p;
                Matrix ubar=spectrum.eigenvectors()*(-I*t*spectrum.eigenvalues().array()).exp().matrix().asDiagonal()
                            *spectrum.eigenvectors().adjoint();
                for (int k=0;k<2;++k) {
                    Matrix target=twirl(u*states[k]*u.adjoint(),n);
                    auto q=sym_Q_pauli_evolution(q_states[k],a,b,t);
                    Matrix recovered=operator_from_sym_Q(q);
                    double err_e=distance(recovered,target);
                    require(err_e,1e-11,"fixed word evolution");
                    evolution_error=std::max(evolution_error,err_e);
                    double gap=distance(ubar*states[k]*ubar.adjoint(),target);
                    worst[k][ti]=std::max(worst[k][ti],gap);
                    if (n==4 && a==0 && b==3 && ti==2 && k==0)
                        std::cout<<"XXII vacuum pi/2 averaged-H trace error "<<gap<<"\n";
                }
            }
        }
        const Matrix mixed=(identity+.31*x_all)/double(d);
        const Matrix p=displacement_operator(n,1,1);
        Matrix u=std::cos(.4)*identity-I*std::sin(.4)*p;
        require(distance(twirl(u*mixed*u.adjoint(),n),
                operator_from_sym_Q(sym_Q_pauli_evolution(sym_Q_from_operator(mixed),1,1,.4))),
                1e-12,"invariant mixed input");
        for (int k=0;k<2;++k) {
            std::cout<<"N="<<n<<(k?" GHZ":" vacuum")<<" max averaged-H trace error:";
            for (auto v:worst[k]) std::cout<<" "<<v;
            std::cout<<"\n";
        }
    }
    // Zero-site, invalid operator shape and out-of-range mask.
    Matrix scalar=Matrix::Constant(1,1,{.3,-.7});
    require((operator_from_sym_Q(sym_Q_pauli_evolution(sym_Q_from_operator(scalar),0,0,.42))-scalar).norm(),1e-14,"scalar");
    try { sym_Q_from_operator(Matrix::Zero(3,3)); return 1; } catch (const std::invalid_argument&) {}
    try { sym_Q_pauli_evolution(sym_Q_from_operator(scalar),1,0,.1); return 1; } catch (const std::invalid_argument&) {}
    std::cout<<"words "<<words<<" projected product relative HS "<<product_error
             <<" exact evolution trace error "<<evolution_error<<"\n"
             <<"first-order max absolute product and RHS errors "<<poisson_product<<" "<<poisson_rhs<<"\n";
}
