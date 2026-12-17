#ifndef SYM_DYNAMICS_H
#define SYM_DYNAMICS_H

// Time evolution of symmetrized Q functions and of their generating functions

#include<complex>
#include<Eigen/Dense>
#include<unsupported/Eigen/CXX11/Tensor>
#include "sym_Q.h"

// i[H,B] in raw orbit sums (the layout of get_symQ), H = coupling * (sum_j Z_j)^2, hbar = 1.
// Negate for the state equation. Uses two collective one-site actions.
SymQTensor sym_Q_twisting_heisenberg(const SymQTensor& b, double coupling);

// Exact projected state after a single uninterrupted evolution from the
// invariant state encoded by q. U = exp(-i angle P), P = (-i)^popcount(alpha&beta)
// Z^alpha X^beta (Hermitian). Reapplying this map twirls between intervals.
// Uses the same dense workspace as reconstruction.
SymQTensor sym_Q_pauli_evolution(const SymQTensor& q, unsigned alpha,
                                 unsigned beta, double angle);

#endif
