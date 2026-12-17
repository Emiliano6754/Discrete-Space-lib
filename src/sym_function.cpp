#include "sym_function.h"

#include<cmath>
#include<map>

SymSpaceLayout::SymSpaceLayout(int n_qubits) : N(n_qubits), offsets(std::size_t(n_qubits + 1) * (n_qubits + 1)) {
    if (n_qubits < 0 || n_qubits > 65535) throw std::invalid_argument("SymSpaceLayout: n_qubits must be between 0 and 65535");
    for (int m = 0; m <= N; ++m) {
        for (int n = 0; n <= N; ++n) {
            offsets[std::size_t(m) * (N + 1) + n] = entries;
            const int lo = m > n ? m - n : n - m, hi = std::min(m + n, 2 * N - m - n);
            for (int k = lo; k <= hi; k += 2) {
                point_weights.push_back({static_cast<std::uint16_t>(m), static_cast<std::uint16_t>(n), static_cast<std::uint16_t>(k)});
            }
            entries += (hi - lo) / 2 + 1;
        }
    }
}

std::shared_ptr<const SymSpaceLayout> SymSpaceLayout::of(int n_qubits) {
    static std::mutex mutex;
    static std::map<int, std::weak_ptr<const SymSpaceLayout>> cache;
    std::lock_guard<std::mutex> lock(mutex);
    auto &slot = cache[n_qubits];
    if (auto layout = slot.lock()) return layout;
    auto layout = std::make_shared<const SymSpaceLayout>(n_qubits);
    slot = layout;
    return layout;
}

bool SymSpaceLayout::contains(int m, int n, int k) const {
    if (m < 0 || n < 0 || k < 0 || m > N || n > N || k > N) return false;
    const int lo = m > n ? m - n : n - m, hi = std::min(m + n, 2 * N - m - n);
    return k >= lo && k <= hi && (k - lo) % 2 == 0;
}

std::vector<long double> const &SymSpaceLayout::sqrt_multiplicities() const {
    std::call_once(multiplicities_once, [this] {
        // sqrt(n!) from lgamma, then sqrt(M) = sqrt(N!) / prod sqrt(r!)
        std::vector<long double> root(N + 1), inverse(N + 1);
        for (int n = 0; n <= N; ++n) {
            root[n] = std::exp(0.5L * std::lgamma(static_cast<long double>(n) + 1));
            inverse[n] = 1.0L / root[n];
        }
        multiplicities.resize(entries);
        for (std::size_t i = 0; i < entries; ++i) {
            const OrbitCounts c = counts(i);
            multiplicities[i] = root[N] * inverse[c[0]] * inverse[c[1]] * inverse[c[2]] * inverse[c[3]];
        }
    });
    return multiplicities;
}
