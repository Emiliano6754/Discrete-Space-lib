#include "orbit_transforms.h"

#include<cmath>
#include<stdexcept>
#include<type_traits>
#include<utility>

#include<sym_space.h>

// ---------------------------------------------------------------------------
// Orbit indexing
// ---------------------------------------------------------------------------

OrbitCounts orbit_counts(int n_qubits, int m, int n, int k) {
    const int both = (m + n - k) / 2;
    return {n_qubits - m - n + both, n - both, m - both, both};
}

std::array<int, 3> orbit_grid_index(OrbitCounts const &c) {
    return {c[2] + c[3], c[1] + c[3], c[1] + c[2]};
}

namespace {

// log(n!) for n = 0..max, extended on demand (lgamma in long double is slow enough to dominate
// per-point conversions otherwise)
long double log_factorial(int n) {
    thread_local std::vector<long double> table{0.0L};
    while (static_cast<int>(table.size()) <= n) {
        table.push_back(std::lgamma(static_cast<long double>(table.size()) + 1));
    }
    return table[n];
}

double scaling_exponent(OrbitScaling scaling) {
    switch (scaling) {
        case OrbitScaling::RawSum:     return 0;
        case OrbitScaling::Normalized: return 0.5;
        case OrbitScaling::Mean:       return 1;
    }
    return 0;
}

template<class T> struct RealOf { using type = T; };
template<class T> struct RealOf<std::complex<T>> { using type = T; };

} // namespace

long double log_orbit_multiplicity(int n_qubits, OrbitCounts const &counts) {
    long double value = log_factorial(n_qubits);
    for (int c : counts) {
        value -= log_factorial(c);
    }
    return value;
}

namespace {
// sqrt(n!) and 1/sqrt(n!), extended on demand. Finite in long double far beyond any usable N
std::pair<long double, long double> sqrt_factorial(int n) {
    thread_local std::vector<long double> root{1.0L}, inverse{1.0L};
    while (static_cast<int>(root.size()) <= n) {
        const long double value = std::exp(0.5L * log_factorial(static_cast<int>(root.size())));
        root.push_back(value);
        inverse.push_back(1.0L / value);
    }
    return {root[n], inverse[n]};
}
} // namespace

long double orbit_sqrt_multiplicity(int n_qubits, OrbitCounts const &counts) {
    long double value = sqrt_factorial(n_qubits).first;
    for (int c : counts) value *= sqrt_factorial(c).second;
    return value;
}

int orbit_tensor_qubits(std::array<Eigen::Index, 3> const &dims) {
    if (dims[0] < 1 || dims[0] != dims[1] || dims[0] != dims[2])
        throw std::invalid_argument("orbit tensors must have shape (N+1)^3");
    return static_cast<int>(dims[0]) - 1;
}

// ---------------------------------------------------------------------------
// Scalings
// ---------------------------------------------------------------------------

namespace {

// Multiplies by M^exponent (exponent -1, -1/2, 0, 1/2 or 1), with the factor formed in long double from
// the layout's sqrt(M) and rounded once to the working precision
template<class T>
SymFunction<T> rescale(SymFunction<T> f, double exponent) {
    using Real = typename RealOf<T>::type;
    if (exponent == 0) return f;
    auto const &root = f.layout().sqrt_multiplicities();
    const std::size_t n_points = f.size();
    for (std::size_t i = 0; i < n_points; ++i) {
        long double factor = root[i];
        if (exponent == -0.5) factor = 1.0L / factor;
        else if (exponent == 1) factor = factor * factor;
        else if (exponent == -1) factor = 1.0L / (factor * factor);
        f[i] *= Real(factor);
    }
    return f;
}

} // namespace

template<class T>
SymFunction<T> scale_orbits(const SymFunction<T> &raw, OrbitScaling scaling) {
    return rescale(raw, -scaling_exponent(scaling));
}

template<class T>
SymFunction<T> unscale_orbits(const SymFunction<T> &scaled, OrbitScaling scaling) {
    return rescale(scaled, scaling_exponent(scaling));
}

OrbitTensor scale_orbits(const OrbitTensor &raw, OrbitScaling scaling) {
    return scale_orbits(SymFunction<std::complex<double>>::from_cube(raw), scaling).to_cube();
}

OrbitTensor unscale_orbits(const OrbitTensor &scaled, OrbitScaling scaling) {
    return unscale_orbits(SymFunction<std::complex<double>>::from_cube(scaled), scaling).to_cube();
}

template<std::floating_point Real>
Eigen::Tensor<Real, 3> scale_orbits(const Eigen::Tensor<Real, 3> &raw, OrbitScaling scaling) {
    return scale_orbits(SymFunction<Real>::from_cube(raw), scaling).to_cube();
}

template<std::floating_point Real>
Eigen::Tensor<Real, 3> unscale_orbits(const Eigen::Tensor<Real, 3> &scaled, OrbitScaling scaling) {
    return unscale_orbits(SymFunction<Real>::from_cube(scaled), scaling).to_cube();
}

// ---------------------------------------------------------------------------
// Collective actions
// ---------------------------------------------------------------------------

SymFunction<std::complex<double>> collective_action(const SymFunction<std::complex<double>> &in, const Eigen::Matrix4cd &E,
                                                    OrbitScaling scaling) {
    const double gamma = scaling_exponent(scaling);
    SymSpaceLayout const &layout = in.layout();
    SymFunction<std::complex<double>> out(in.layout_ptr(), SymFunction<std::complex<double>>::Values::Zero(in.size()));
    const std::size_t n_points = in.size();
    for (std::size_t i = 0; i < n_points; ++i) {
        const std::complex<double> value = in[i];
        if (value == std::complex<double>{}) continue;
        const OrbitCounts r = layout.counts(i);
        for (int b = 0; b < 4; ++b) {
            if (!r[b]) continue;
            for (int a = 0; a < 4; ++a) {
                if (E(a, b) == std::complex<double>{}) continue;
                // A move b -> a has weight r_b on raw sums; scaling multiplies it by
                // (M_r / M_r')^gamma = ((r_a + 1) / r_b)^gamma, with gamma 0, 1/2 or 1
                double weight = r[b];
                if (a != b) {
                    if (gamma == 0.5) weight = std::sqrt(r[b] * (r[a] + 1.0));
                    else if (gamma == 1) weight = r[a] + 1.0;
                }
                OrbitCounts target = r;
                --target[b];
                ++target[a];
                out[layout.index(target)] += E(a, b) * weight * value;
            }
        }
    }
    return out;
}

OrbitTensor collective_action(const OrbitTensor &in, const Eigen::Matrix4cd &E, OrbitScaling scaling) {
    return collective_action(SymFunction<std::complex<double>>::from_cube(in), E, scaling).to_cube();
}

Eigen::Matrix4cd pauli_left_multiplication(int axis) {
    const std::complex<double> i(0, 1);
    Eigen::Matrix4cd L = Eigen::Matrix4cd::Zero(); // Letters (I, X, Z, Y) = 0, 1, 2, 3
    switch (axis) {
        case 0: L(1, 0) = 1; L(0, 1) = 1; L(3, 2) = -i; L(2, 3) = i; break;  // XI = X, XX = I, XZ = -iY, XY = iZ
        case 1: L(3, 0) = 1; L(2, 1) = -i; L(1, 2) = i; L(0, 3) = 1; break;  // YI = Y, YX = -iZ, YZ = iX, YY = I
        case 2: L(2, 0) = 1; L(3, 1) = i; L(0, 2) = 1; L(1, 3) = -i; break;  // ZI = Z, ZX = iY, ZZ = I, ZY = -iX
        default: throw std::invalid_argument("Pauli axis must be 0, 1 or 2");
    }
    return L;
}

Eigen::Matrix4cd pauli_right_multiplication(int axis) {
    const std::complex<double> i(0, 1);
    Eigen::Matrix4cd R = Eigen::Matrix4cd::Zero();
    switch (axis) {
        case 0: R(1, 0) = 1; R(0, 1) = 1; R(3, 2) = i; R(2, 3) = -i; break;  // IX = X, XX = I, ZX = iY, YX = -iZ
        case 1: R(3, 0) = 1; R(2, 1) = i; R(1, 2) = -i; R(0, 3) = 1; break;  // IY = Y, XY = iZ, ZY = -iX, YY = I
        case 2: R(2, 0) = 1; R(3, 1) = -i; R(0, 2) = 1; R(1, 3) = i; break;  // IZ = Z, XZ = -iY, ZZ = I, YZ = iX
        default: throw std::invalid_argument("Pauli axis must be 0, 1 or 2");
    }
    return R;
}

// ---------------------------------------------------------------------------
// Letter-pair transforms
// ---------------------------------------------------------------------------

namespace {

// normalized_kravchuk_table for every size up to N in Real (the recursion runs in long double, as in
// kravchuk.cpp), row-major. Cached for the last N, since animations transform once per frame
template<class Real>
std::vector<std::vector<Real>> const& kravchuk_tables(int N) {
    thread_local int cached = -1;
    thread_local std::vector<std::vector<Real>> tables;
    if (cached == N) return tables;
    tables.assign(N + 1, {});
    for (int K = 0; K <= N; ++K) {
        std::vector<Real> U(std::size_t(K + 1) * (K + 1));
        auto u = [&](int x, int j) -> Real& { return U[std::size_t(x) * (K + 1) + j]; };
        long double seed = std::exp2(-0.5L * K);
        for (int x = 0; x <= K / 2; ++x) {
            long double previous = 0, current = seed;
            for (int j = 0; j <= K / 2; ++j) {
                if (2 * x == K && j % 2) current = 0;
                if (2 * j == K && x % 2) current = 0;
                u(x, j) = Real(current);
                u(K - x, j) = Real(j % 2 ? -current : current);
                u(x, K - j) = Real(x % 2 ? -current : current);
                u(K - x, K - j) = Real((K - x + j) % 2 ? -current : current);
                if (j == K / 2) break;
                const long double next = ((K - 2 * x) * current - std::sqrt(1.L * j * (K - j + 1)) * previous)
                                         / std::sqrt(1.L * (j + 1) * (K - j));
                previous = current;
                current = next;
            }
            seed *= std::sqrt(1.L * (K - x) / (x + 1));
        }
        tables[K] = std::move(U);
    }
    cached = N;
    return tables;
}

// Applies the row-major tables (indexed by the count of second) to the letter pair (first, second)
template<class S, class T, class Index>
void pair_kernel(S *a, int N, Index const &index, std::vector<std::vector<T>> const &U, int first, int second) {
    if (first == second || first < 0 || first > 3 || second < 0 || second > 3)
        throw std::invalid_argument("letter pair must be two different letters 0..3");
    int spectators[2], n_spect = 0;
    for (int l = 0; l < 4; ++l) if (l != first && l != second) spectators[n_spect++] = l;
    std::vector<S> line(N + 1), out(N + 1);
    for (int x = 0; x <= N; ++x) {
        for (int y = 0; x + y <= N; ++y) {
            const int total = N - x - y;
            OrbitCounts s{};
            s[spectators[0]] = x;
            s[spectators[1]] = y;
            for (int j = 0; j <= total; ++j) { s[first] = total - j; s[second] = j; line[j] = a[index(s)]; }
            T const *u = U[total].data();
            for (int i = 0; i <= total; ++i) {
                S acc = 0;
                for (int j = 0; j <= total; ++j) acc += u[std::size_t(i) * (total + 1) + j] * line[j];
                out[i] = acc;
            }
            for (int i = 0; i <= total; ++i) { s[first] = total - i; s[second] = i; a[index(s)] = out[i]; }
        }
    }
}

// Symmetric powers, row-major, by the Risbo-type recursion Sym^K(M) = restriction of Sym^{K-1}(M) (x) M:
// the normalized orbit state |K-x, x> splits as sqrt((K-x)/K) |K-1-x, x>|first> + sqrt(x/K) |K-x, x-1>|second>,
// so every entry is a combination of four entries of the previous size with weights at most one. (Adding
// letters with creation operators instead, dividing by sqrt(K - j), amplifies round-off exponentially)
template<class Scalar>
std::vector<std::vector<Scalar>> symmetric_power_tables(const Eigen::Matrix<Scalar, 2, 2> &M, int max_total) {
    using Real = typename RealOf<Scalar>::type;
    std::vector<std::vector<Scalar>> D(max_total + 1);
    D[0] = {Scalar(1)};
    for (int K = 1; K <= max_total; ++K) {
        std::vector<Scalar> next(std::size_t(K + 1) * (K + 1), Scalar(0));
        auto prev = [&](int x, int j) -> Scalar { // D^{K-1}(x, j), zero outside
            return (x < 0 || x > K - 1 || j < 0 || j > K - 1) ? Scalar(0) : D[K - 1][std::size_t(x) * K + j];
        };
        for (int x = 0; x <= K; ++x) {
            const Real out_first = std::sqrt(Real(K - x)), out_second = std::sqrt(Real(x));
            for (int j = 0; j <= K; ++j) {
                const Real in_first = std::sqrt(Real(K - j)), in_second = std::sqrt(Real(j));
                const Scalar value = out_first * in_first * M(0, 0) * prev(x, j)
                                   + out_first * in_second * M(0, 1) * prev(x, j - 1)
                                   + out_second * in_first * M(1, 0) * prev(x - 1, j)
                                   + out_second * in_second * M(1, 1) * prev(x - 1, j - 1);
                next[std::size_t(x) * (K + 1) + j] = value / Real(K);
            }
        }
        D[K] = std::move(next);
    }
    return D;
}

} // namespace

template<class Scalar>
std::vector<Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>>
letter_pair_symmetric_powers(const Eigen::Matrix<Scalar, 2, 2> &M, int max_total) {
    const auto tables = symmetric_power_tables(M, max_total);
    std::vector<Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>> out(max_total + 1);
    for (int K = 0; K <= max_total; ++K) {
        out[K].resize(K + 1, K + 1);
        for (int x = 0; x <= K; ++x)
            for (int j = 0; j <= K; ++j) out[K](x, j) = tables[K][std::size_t(x) * (K + 1) + j];
    }
    return out;
}

template<class Scalar>
void apply_letter_pair_transform(SymFunction<Scalar> &orbits, int first, int second, const Eigen::Matrix<Scalar, 2, 2> &M) {
    SymSpaceLayout const &layout = orbits.layout();
    pair_kernel(orbits.data(), layout.n_qubits(), [&](OrbitCounts const &c) { return layout.index(c); },
                symmetric_power_tables(M, layout.n_qubits()), first, second);
}

template<class Scalar>
void apply_letter_pair_hadamard(SymFunction<Scalar> &orbits, int first, int second) {
    using Real = typename RealOf<Scalar>::type;
    SymSpaceLayout const &layout = orbits.layout();
    pair_kernel(orbits.data(), layout.n_qubits(), [&](OrbitCounts const &c) { return layout.index(c); },
                kravchuk_tables<Real>(layout.n_qubits()), first, second);
}

template<class Scalar>
void apply_letter_pair_transform(Eigen::Tensor<Scalar, 3> &orbits, int first, int second, const Eigen::Matrix<Scalar, 2, 2> &M) {
    auto compact = SymFunction<Scalar>::from_cube(orbits);
    apply_letter_pair_transform(compact, first, second, M);
    orbits = compact.to_cube();
}

template<class Scalar>
void apply_letter_pair_hadamard(Eigen::Tensor<Scalar, 3> &orbits, int first, int second) {
    auto compact = SymFunction<Scalar>::from_cube(orbits);
    apply_letter_pair_hadamard(compact, first, second);
    orbits = compact.to_cube();
}

// Instantiations
template Eigen::Tensor<double, 3> scale_orbits<double>(const Eigen::Tensor<double, 3> &, OrbitScaling);
template Eigen::Tensor<long double, 3> scale_orbits<long double>(const Eigen::Tensor<long double, 3> &, OrbitScaling);
template Eigen::Tensor<double, 3> unscale_orbits<double>(const Eigen::Tensor<double, 3> &, OrbitScaling);
template Eigen::Tensor<long double, 3> unscale_orbits<long double>(const Eigen::Tensor<long double, 3> &, OrbitScaling);

#define ORBIT_PAIR_INSTANTIATE(S)                                                                                   \
    template std::vector<Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>>                                           \
        letter_pair_symmetric_powers<S>(const Eigen::Matrix<S, 2, 2> &, int);                                        \
    template void apply_letter_pair_transform<S>(Eigen::Tensor<S, 3> &, int, int, const Eigen::Matrix<S, 2, 2> &);  \
    template void apply_letter_pair_hadamard<S>(Eigen::Tensor<S, 3> &, int, int);                                    \
    template void apply_letter_pair_transform<S>(SymFunction<S> &, int, int, const Eigen::Matrix<S, 2, 2> &);       \
    template void apply_letter_pair_hadamard<S>(SymFunction<S> &, int, int);                                        \
    template SymFunction<S> scale_orbits<S>(const SymFunction<S> &, OrbitScaling);                                  \
    template SymFunction<S> unscale_orbits<S>(const SymFunction<S> &, OrbitScaling);
ORBIT_PAIR_INSTANTIATE(double)
ORBIT_PAIR_INSTANTIATE(long double)
ORBIT_PAIR_INSTANTIATE(std::complex<double>)
ORBIT_PAIR_INSTANTIATE(std::complex<long double>)
#undef ORBIT_PAIR_INSTANTIATE
