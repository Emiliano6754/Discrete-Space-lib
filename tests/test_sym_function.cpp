// Checks SymFunction and SymSpaceLayout (sym_function.h): sizes, storage order, the three
// parametrizations (index, weights, counts), orbit sizes, cube conversions and arithmetic.
// Build and run with CMake from DiscreteSpace/: cmake -S . -B build && cmake --build build && (cd build && ctest -R test_sym_function --output-on-failure)
#include<cmath>
#include<complex>
#include<cstdlib>
#include<format>
#include<iostream>
#include<string>

#include<sym_function.h>
#include<sym_space.h>

// Letter counts of the orbit at (m, n, k) and log of its size, computed directly
static OrbitCounts orbit_counts(int N, int m, int n, int k) {
    const int both = (m + n - k) / 2;
    return {N - m - n + both, n - both, m - both, both};
}
static long double log_orbit_multiplicity(int N, OrbitCounts const &c) {
    long double value = std::lgamma(static_cast<long double>(N) + 1);
    for (int x : c) value -= std::lgamma(static_cast<long double>(x) + 1);
    return value;
}

static int failures = 0;
static void check(bool ok, std::string const &message) {
    if (!ok) { std::cout << "  FAIL " << message << std::endl; failures++; }
}

int main() {
    std::cout << "Layouts" << std::endl;
    for (int N = 0; N <= 40; N++) {
        const auto layout = SymSpaceLayout::of(N);
        const std::size_t expected = std::size_t(N + 1) * (N + 2) * (N + 3) / 6;
        check(layout->size() == expected, std::format("N={} size {} vs binom(N+3,3) = {}", N, layout->size(), expected));
        std::size_t i = 0;
        bool order = true, counts_ok = true;
        sym_space_loop(N, [&](int m, int n, int k) {
            order = order && layout->index(m, n, k) == i && layout->weights(i) == std::array<int, 3>{m, n, k};
            const OrbitCounts c = orbit_counts(N, m, n, k);
            counts_ok = counts_ok && layout->counts(i) == c && layout->index(c) == i;
            i++;
        });
        check(order, std::format("N={} storage follows sym_space_loop", N));
        check(counts_ok, std::format("N={} counts agree with orbit_counts", N));
        const auto mask = sym_space_mask(N);
        bool contains_ok = true;
        for (int m = -1; m <= N + 1; m++)
            for (int n = -1; n <= N + 1; n++)
                for (int k = -1; k <= N + 1; k++) {
                    const bool inside = m >= 0 && n >= 0 && k >= 0 && m <= N && n <= N && k <= N && mask(m, n, k) != 0;
                    contains_ok = contains_ok && layout->contains(m, n, k) == inside;
                }
        check(contains_ok, std::format("N={} contains matches sym_space_mask", N));
    }
    {
        const int N = 200;
        const auto layout = SymSpaceLayout::of(N);
        const auto &root = layout->sqrt_multiplicities();
        long double worst = 0;
        for (std::size_t i = 0; i < layout->size(); i++) {
            const long double reference = std::exp(0.5L * log_orbit_multiplicity(N, layout->counts(i)));
            worst = std::max(worst, std::abs(root[i] / reference - 1));
        }
        check(worst < 1e-15, std::format("sqrt multiplicities vs exp(log M / 2): {:.1e}", static_cast<double>(worst)));
        const auto R = get_Rmnk(30);
        const auto layout30 = SymSpaceLayout::of(30); // Keeps the layout (and its tables) alive
        const auto &root30 = layout30->sqrt_multiplicities();
        double worst30 = 0;
        sym_space_loop(30, [&](int m, int n, int k) {
            const long double r = root30[layout30->index(m, n, k)];
            worst30 = std::max(worst30, static_cast<double>(std::abs(r * r / R(m, n, k) - 1)));
        });
        check(worst30 < 1e-12, std::format("multiplicities vs get_Rmnk at N = 30: {:.1e}", worst30));
        std::cout << std::format("  sizes, order, parametrizations and orbit sizes checked (sqrt M error {:.1e})", static_cast<double>(worst)) << std::endl;
    }
    {
        auto a = SymSpaceLayout::of(17);
        auto b = SymSpaceLayout::of(17);
        check(a == b, "layouts with the same N are shared");
        const SymSpaceLayout *address = a.get();
        a.reset();
        b.reset();
        auto c = SymSpaceLayout::of(18);
        check(c.get() != nullptr && SymSpaceLayout::of(17).get() != nullptr, "layouts are rebuilt after release");
        (void)address;
    }

    std::cout << "Functions" << std::endl;
    {
        const int N = 23;
        Eigen::Tensor<double, 3> cube(N + 1, N + 1, N + 1);
        cube.setRandom();
        const auto f = SymFunction<double>::from_cube(cube);
        const Eigen::Tensor<double, 3> back = f.to_cube();
        const auto mask = sym_space_mask(N);
        double diff = 0, padding = 0, cube_sum = 0;
        for (int m = 0; m <= N; m++)
            for (int n = 0; n <= N; n++)
                for (int k = 0; k <= N; k++) {
                    if (mask(m, n, k) != 0) { diff = std::max(diff, std::abs(back(m, n, k) - cube(m, n, k))); cube_sum += cube(m, n, k); }
                    else padding = std::max(padding, std::abs(back(m, n, k)));
                }
        check(diff == 0 && padding == 0, "cube round trip keeps valid points and zeroes padding");
        check(std::abs(f.sum() - cube_sum) < 1e-10, "sum over valid points");
        check(f(5, 7, 4) == cube(5, 7, 4) && f.at_counts(orbit_counts(N, 5, 7, 4)) == cube(5, 7, 4), "access by weights and counts");

        const auto g = 2.0 * f - f * 0.5 + f / 4.0;
        check((g.values() - 1.75 * f.values()).abs().maxCoeff() < 1e-14, "arithmetic");
        SymFunction<std::complex<double>> z = f.cast<std::complex<double>>() * std::complex<double>(0, 1);
        z += f.cast<std::complex<double>>();
        check((z.real().values() - f.values()).abs().maxCoeff() == 0 && (z.imag().values() - f.values()).abs().maxCoeff() == 0,
              "complex cast, real and imag");
        z *= 0.5;
        check(std::abs(z(5, 7, 4) - 0.5 * std::complex<double>(cube(5, 7, 4), cube(5, 7, 4))) < 1e-15, "complex times real scalar");
        const Eigen::Tensor<double, 3> implicit = f; // migration aid
        check(implicit(5, 7, 4) == cube(5, 7, 4) && implicit(0, 0, 1) == 0, "implicit conversion to the cube tensor");
        const auto l = f.cast<long double>();
        check(l.n_qubits() == N && static_cast<double>(l(5, 7, 4)) == cube(5, 7, 4), "long double cast");
        bool threw = false;
        try { auto bad = f + SymFunction<double>(N + 1); (void)bad; } catch (std::invalid_argument const &) { threw = true; }
        check(threw, "functions on different sizes cannot be combined");
        std::cout << "  cube conversions, access, arithmetic and casts checked" << std::endl;
    }

    if (failures > 0) {
        std::cout << failures << " checks FAILED" << std::endl;
        return EXIT_FAILURE;
    }
    std::cout << "All checks passed" << std::endl;
    return EXIT_SUCCESS;
}
