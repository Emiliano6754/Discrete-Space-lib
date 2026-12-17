#include "sym_dynamics.h"
#include "tetrahedral_frame.h"

using namespace tetra_detail;

SymQTensor sym_Q_twisting_heisenberg(const SymQTensor& b, double coupling) {
    int N = qubits(b);
    const Matrix& L = frame().zleft;
    // For Hermitian projectors, duals and Z, right multiplication is conj(L).
    auto commutator = collective(b,N,L-L.conjugate());
    return collective(commutator,N,L+L.conjugate())*(imaginary*coupling);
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
