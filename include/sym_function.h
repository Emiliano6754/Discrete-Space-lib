#ifndef SYM_FUNCTION_H
#define SYM_FUNCTION_H

// Compact storage of functions on the symmetric space: the binom(N+3, 3) valid triples (m, n, k), in the
// order of sym_space_loop (m, then n, then k = |m-n|, |m-n|+2, ...), instead of the full (N+1)^3 cube,
// whose ~5/6 padding every elementwise pass would otherwise process.
//
// Each point can be addressed in three parametrizations:
//     weights  (m, n, k), the Hamming weights of get_symQ (the cube coordinates)
//     counts   (r_0, r_1, r_2, r_3), the letter counts of the orbit (orbit_transforms.h), with
//              (m, n, k) = (r_2 + r_3, r_1 + r_3, r_1 + r_2)
//     index    the position in the compact array
// and converted to and from the (N+1)^3 Eigen tensor layout (padding zero) for algorithms that are
// naturally separable in m, n, k (Kravchuk expansions, broadcasts) and for files and plots.
//
// The values are an Eigen::Array, so arithmetic stays vectorized. The index tables are shared between
// all functions with the same N (SymSpaceLayout), so copies only copy values.

#include<array>
#include<complex>
#include<cstdint>
#include<memory>
#include<mutex>
#include<stdexcept>
#include<type_traits>
#include<vector>
#include<Eigen/Dense>
#include<unsupported/Eigen/CXX11/Tensor>

// Letter counts of an orbit (see orbit_transforms.h for the letters of each basis)
using OrbitCounts = std::array<int, 4>;

class SymSpaceLayout {
public:
    // Shared layout for n_qubits, built on first use and kept while any function or pointer uses it.
    // References returned by its methods (sqrt_multiplicities, offset_table) are valid only while the
    // layout lives: keep the shared pointer, not a temporary
    static std::shared_ptr<const SymSpaceLayout> of(int n_qubits);

    int n_qubits() const { return N; }
    std::size_t size() const { return entries; }

    // Index of the valid triple (m, n, k) or of the orbit with these counts (no validity check)
    std::size_t index(int m, int n, int k) const {
        return offsets[std::size_t(m) * (N + 1) + n] + std::size_t(k - (m > n ? m - n : n - m)) / 2;
    }
    std::size_t index(OrbitCounts const &c) const { return index(c[2] + c[3], c[1] + c[3], c[1] + c[2]); }
    bool contains(int m, int n, int k) const;

    std::array<int, 3> weights(std::size_t i) const {
        auto const &w = point_weights[i];
        return {w[0], w[1], w[2]};
    }
    OrbitCounts counts(std::size_t i) const {
        auto const &w = point_weights[i];
        const int both = (w[0] + w[1] - w[2]) / 2;
        return {N - w[0] - w[1] + both, w[1] - both, w[0] - both, both};
    }

    // sqrt of the orbit size M = N! / prod(counts!) of every point, in long double (computed on first use)
    std::vector<long double> const &sqrt_multiplicities() const;

    // Start of every (m, n) column, (N+1)^2 entries: index(m, n, k) = offsets[m (N+1) + n] + (k - |m-n|) / 2
    std::size_t const *offset_table() const { return offsets.data(); }

    explicit SymSpaceLayout(int n_qubits); // Use of() to share layouts

private:
    int N;
    std::size_t entries = 0;
    std::vector<std::size_t> offsets;
    std::vector<std::array<std::uint16_t, 3>> point_weights;
    mutable std::once_flag multiplicities_once;
    mutable std::vector<long double> multiplicities;
};

template<class T>
class SymFunction {
public:
    using Scalar = T;
    using RealScalar = typename Eigen::NumTraits<T>::Real;
    using Values = Eigen::Array<T, Eigen::Dynamic, 1>;

    SymFunction() = default;
    // Zero function on the symmetric space of n_qubits
    explicit SymFunction(int n_qubits) : shared(SymSpaceLayout::of(n_qubits)), vals(Values::Zero(shared->size())) {}
    SymFunction(std::shared_ptr<const SymSpaceLayout> layout, Values values) : shared(std::move(layout)), vals(std::move(values)) {
        if (!shared || vals.size() != static_cast<Eigen::Index>(shared->size()))
            throw std::invalid_argument("SymFunction: values do not match the layout");
    }

    // From and to the (N+1)^3 tensor layout (padding is ignored on input and zero on output)
    static SymFunction from_cube(const Eigen::Tensor<T, 3> &cube) {
        const auto &d = cube.dimensions();
        if (d[0] < 1 || d[0] != d[1] || d[0] != d[2]) throw std::invalid_argument("SymFunction::from_cube: shape must be (N+1)^3");
        SymFunction f(static_cast<int>(d[0]) - 1);
        f.for_each([&](std::size_t i, int m, int n, int k) { f.vals[i] = cube(m, n, k); });
        return f;
    }
    Eigen::Tensor<T, 3> to_cube() const {
        const int d = n_qubits() + 1;
        Eigen::Tensor<T, 3> cube(d, d, d);
        cube.setZero();
        for_each([&](std::size_t i, int m, int n, int k) { cube(m, n, k) = vals[i]; });
        return cube;
    }
    // Migration aid: lets code that expects cube tensors keep working (costs a conversion)
    operator Eigen::Tensor<T, 3>() const { return to_cube(); }

    int n_qubits() const { return shared ? shared->n_qubits() : -1; }
    std::size_t size() const { return static_cast<std::size_t>(vals.size()); }
    SymSpaceLayout const &layout() const { return *shared; }
    std::shared_ptr<const SymSpaceLayout> const &layout_ptr() const { return shared; }

    // Access by weights (m, n, k), by letter counts, or by index
    T &operator()(int m, int n, int k) { return vals[shared->index(m, n, k)]; }
    T const &operator()(int m, int n, int k) const { return vals[shared->index(m, n, k)]; }
    T &at_counts(OrbitCounts const &c) { return vals[shared->index(c)]; }
    T const &at_counts(OrbitCounts const &c) const { return vals[shared->index(c)]; }
    T &operator[](std::size_t i) { return vals[i]; }
    T const &operator[](std::size_t i) const { return vals[i]; }
    std::array<int, 3> weights(std::size_t i) const { return shared->weights(i); }
    OrbitCounts counts(std::size_t i) const { return shared->counts(i); }

    Values &values() { return vals; }
    Values const &values() const { return vals; }
    T *data() { return vals.data(); }
    T const *data() const { return vals.data(); }

    // f(index, m, n, k) for every point, in storage order
    template<class F>
    void for_each(F &&f) const {
        const std::size_t n_points = size();
        for (std::size_t i = 0; i < n_points; ++i) {
            const auto w = shared->weights(i);
            f(i, w[0], w[1], w[2]);
        }
    }

    template<class U>
    SymFunction<U> cast() const { return SymFunction<U>(shared, vals.template cast<U>()); }
    SymFunction<RealScalar> real() const { return SymFunction<RealScalar>(shared, vals.real()); }
    SymFunction<RealScalar> imag() const { return SymFunction<RealScalar>(shared, vals.imag()); }
    T sum() const { return vals.sum(); }
    void set_zero() { vals.setZero(); }

    SymFunction &operator+=(SymFunction const &o) { check(o); vals += o.vals; return *this; }
    SymFunction &operator-=(SymFunction const &o) { check(o); vals -= o.vals; return *this; }
    template<class S> SymFunction &operator*=(S s) { vals *= s; return *this; }
    template<class S> SymFunction &operator/=(S s) { vals /= s; return *this; }
    friend SymFunction operator+(SymFunction a, SymFunction const &b) { return a += b; }
    friend SymFunction operator-(SymFunction a, SymFunction const &b) { return a -= b; }
    friend SymFunction operator-(SymFunction a) { a.vals = -a.vals; return a; }
    template<class S, class = std::enable_if_t<std::is_arithmetic_v<S> || std::is_same_v<S, T>>>
    friend SymFunction operator*(SymFunction a, S s) { return a *= s; }
    template<class S, class = std::enable_if_t<std::is_arithmetic_v<S> || std::is_same_v<S, T>>>
    friend SymFunction operator*(S s, SymFunction a) { return a *= s; }
    template<class S, class = std::enable_if_t<std::is_arithmetic_v<S> || std::is_same_v<S, T>>>
    friend SymFunction operator/(SymFunction a, S s) { return a /= s; }

private:
    void check(SymFunction const &o) const {
        if (shared != o.shared && n_qubits() != o.n_qubits())
            throw std::invalid_argument("SymFunction: functions on different numbers of qubits");
    }
    std::shared_ptr<const SymSpaceLayout> shared;
    Values vals;
};

#endif
