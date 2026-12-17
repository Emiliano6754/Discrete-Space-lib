// Build and run with CMake from DiscreteSpace/: cmake -S . -B build && cmake --build build && (cd build && ctest -R test_star_product --output-on-failure)
#include "star_product.h"
#include <Eigen/Dense>
#include <algorithm>
#include <bit>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include "sym_dynamics.h"

using Matrix = Eigen::MatrixXcd;
using Complex = std::complex<double>;
const Complex i(0,1);

// Independent microscopic reference. Build displaced coherent kets in the
// computational basis, take <ket|A|ket>, and bin by the three Hamming weights.
SymQTensor direct_q(int N, const Matrix& A) {
    const int d = 1<<N;
    const Complex xi = (std::sqrt(3.)-1.)*(1.+i)/2.;
    SymQTensor q(N+1,N+1,N+1);
    q.setZero();
    for (unsigned a=0; a<unsigned(d); ++a)
        for (unsigned b=0; b<unsigned(d); ++b) {
            Eigen::VectorXcd ket(d);
            for (unsigned j=0; j<unsigned(d); ++j)
                ket[j] = (std::popcount(a&j)%2 ? -1. : 1.)*
                    std::pow(xi,std::popcount(j^b))/std::pow(1.+std::norm(xi),N/2.);
            q(std::popcount(a),std::popcount(b),std::popcount(a^b)) += ket.dot(A*ket);
        }
    return q;
}

double error(const SymQTensor& a,const SymQTensor& b) {
    double delta=0, scale=0;
    for (Eigen::Index p=0; p<a.size(); ++p) {
        if (!std::isfinite(std::abs(a.data()[p]-b.data()[p])))
            throw std::runtime_error("nonfinite product");
        delta=std::max(delta,std::abs(a.data()[p]-b.data()[p]));
        scale=std::max(scale,std::abs(b.data()[p]));
    }
    return delta/std::max(1.,scale);
}
void check(double value,double tol) {
    if (!(value<=tol)) throw std::runtime_error("check failed: "+std::to_string(value));
}

// A generic non-Hermitian invariant matrix, including lower-spin sectors.
Matrix invariant(int N, double seed) {
    int d=1<<N;
    Matrix A(d,d);
    for (unsigned row=0; row<unsigned(d); ++row)
        for (unsigned col=0; col<unsigned(d); ++col) {
            auto h=std::popcount(row), k=std::popcount(col), l=std::popcount(row^col);
            A(row,col)={std::sin(seed+h+2*k*l),std::cos(seed*(2+h*l+k))};
        }
    return A/d;
}

int main() {
    std::cout << std::scientific << std::setprecision(3);
    for (int N=0; N<=5; ++N) {
        auto A=invariant(N,.71), B=invariant(N,1.8);
        auto qa=direct_q(N,A), qb=direct_q(N,B);
        check(error(sym_Q_from_operator(A),qa),1e-12);
        check((operator_from_sym_Q(qa)-A).norm(),1e-11);
        if (N) qb(0,0,1)=23.; // padding
        double general=error(sym_Q_star_product(qa,qb),direct_q(N,A*B));
        check(general,1e-10);
        if (N==0) continue;

        int d=1<<N;
        Matrix H=Matrix::Zero(d,d), X=Matrix::Zero(d,d);
        for (int j=0; j<d; ++j) {
            int z=N-2*std::popcount(unsigned(j));
            H(j,j)=double(z*z)/N;
            for (int k=0; k<N; ++k) X(j,j^(1<<k))=1./N;
        }
        const double t=.5;
        Eigen::VectorXcd phase=(i*t*H.diagonal()).array().exp();
        Matrix Xt=phase.asDiagonal()*X*phase.conjugate().asDiagonal();
        auto qH=direct_q(N,H), qt=direct_q(N,Xt);
        SymQTensor derivative=(sym_Q_star_product(qH,qt)-sym_Q_star_product(qt,qH))*i;
        auto reference=direct_q(N,i*(H*Xt-Xt*H));
        double full=error(derivative,reference);
        check(full,1e-10);
        check(error(sym_Q_twisting_heisenberg(qt,1./N),reference),1e-11);

        // A quadratic observable exposes the order-two correction already at
        // t=0. Evaluate its derivative in the tetrahedral fiducial (grid origin).
        if (N>=2) {
            Matrix pair_x=(double(N)*X*X-Matrix::Identity(d,d))/double(N-1);
            auto g=direct_q(N,pair_x);
            SymQTensor rhs=(sym_Q_star_product(qH,g)-sym_Q_star_product(g,qH))*i;
            double xyz=1./std::sqrt(27.);
            double poisson=-8.*(N-1)*xyz/N;
            double corrected=poisson+8.*xyz/N;
            auto expected=direct_q(N,i*(H*pair_x-pair_x*H));
            check(error(rhs,expected),1e-10);
            check(std::abs(expected(0,0,0)-corrected),1e-13);
        }

        // Integrate the state equation and compare the entire raw Q grid.
        Matrix rho=Matrix::Constant(d,d,1./d); // |+x><+x| tensor power
        auto q=direct_q(N,rho);
        Complex dt=t/80;
        auto state_rhs=[N](const SymQTensor& v) {
            return sym_Q_twisting_heisenberg(v,-1./N);
        };
        for (int step=0; step<80; ++step) {
            auto k1=state_rhs(q);
            auto k2=state_rhs(q+k1*(dt/2.));
            auto k3=state_rhs(q+k2*(dt/2.));
            auto k4=state_rhs(q+k3*dt);
            q+=(k1+k2*Complex(2)+k3*Complex(2)+k4)*(dt/6.);
        }
        Matrix evolved=phase.conjugate().asDiagonal()*rho*phase.asDiagonal();
        double integrated=error(q,direct_q(N,evolved));
        check(integrated,1e-8);
        Complex trace=0.;
        for (Eigen::Index p=0;p<q.size();++p) trace+=q.data()[p]/double(d);
        check(std::abs(trace-1.),1e-12);
        const double transverse=(rho*Xt).trace().real();
        check(std::abs(transverse-std::pow(std::cos(4*t/N),N-1)),1e-13);
        std::cout<<"N="<<N<<" general="<<general<<" rhs="<<full
                 <<" evolved_grid="<<integrated<<" Poisson_x_error="<<1-transverse<<"\n";
    }
    Eigen::Tensor<double,3> scalar(1,1,1);
    scalar(0,0,0)=2.;
    check(std::abs(sym_Q_star_product(scalar,scalar)(0,0,0)-4.),0.);
    try {
        sym_Q_star_product(SymQTensor(1,1,1),SymQTensor(2,2,2));
        return 1;
    } catch (const std::invalid_argument&) {}
}
