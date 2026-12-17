// Compares ways of evolving the symmetrized Q function under one-axis twisting, H = (sum_j Z_j)^2 / N,
// starting from |+x>^N, against the exact evolution (pauli_orbits_twisting_exact):
//   Q raw         tetrahedral raw orbit sums (the original sym_Q_twisting_heisenberg)
//   Q mean        tetrahedral orbit means (approach B)
//   Q normalized  tetrahedral, orbit sums / sqrt(orbit size) (diagnostic: scaling without changing frame)
//   Pauli raw     generating function (Pauli orbits) from the star product, raw sums (diagnostic)
//   Pauli norm.   generating function from the star product, normalized (approach A)
// All RK4 methods use the same steps, dt = dt_factor / N. Writes one CSV row per method and checkpoint
// and prints a summary per N.
//
// Usage: compare_twisting <output.csv> [t_final/t_cat = 1] [dt_factor = 0.5] [snapshot directory] N...
//   A snapshot directory ("-" for none) receives a PNG of every method at t_final for each N
#include<algorithm>
#include<array>
#include<chrono>
#include<cmath>
#include<complex>
#include<filesystem>
#include<format>
#include<fstream>
#include<functional>
#include<iostream>
#include<numbers>
#include<string>
#include<vector>

#include<Eigen/Dense>
#include<sym_dynamics.h>
#include<sym_plot.h>
#include<sym_Q.h>
#include<sym_space.h>

using Complex = std::complex<double>;
using namespace symplot;

struct Method {
    std::string name;
    // Initial coordinates, right-hand side of the state equation, and conversion to raw sym Q
    std::function<SymQTensor()> initial;
    std::function<SymQTensor(SymQTensor const &)> rhs;
    std::function<SymQTensor(SymQTensor const &)> to_sym_Q;
    // Pauli orbit sums, when the method has them (for <X>)
    std::function<SymQTensor(SymQTensor const &)> to_pauli;
};

static double max_abs_diff_rel(SymQTensor const &value, SymQTensor const &reference, int N) {
    double error = 0, scale = 0;
    sym_space_loop(N, [&](int m, int n, int k) {
        error = std::max(error, std::abs(value(m, n, k) - reference(m, n, k)));
        scale = std::max(scale, std::abs(reference(m, n, k)));
    });
    return error / scale;
}

static double negativity(SymQTensor const &q, int N) {
    double lo = 0, hi = 0;
    sym_space_loop(N, [&](int m, int n, int k) {
        lo = std::min(lo, q(m, n, k).real());
        hi = std::max(hi, q(m, n, k).real());
    });
    return hi > 0 ? -lo / hi : 0;
}

int main(int argc, char **argv) {
    if (argc < 6) {
        std::cerr << "Usage: compare_twisting <output.csv> <t_final/t_cat> <dt_factor> <snapshot dir or -> N..." << std::endl;
        return 1;
    }
    const std::string csv_path = argv[1];
    const double fraction = std::stod(argv[2]);
    const double dt_factor = std::stod(argv[3]);
    const std::string snapshot_dir = argv[4];
    std::vector<int> sizes;
    for (int a = 5; a < argc; a++) sizes.push_back(std::stoi(argv[a]));

    std::ofstream csv(csv_path);
    csv << "N,method,t_over_tcat,rel_error,negativity,trace_error,x_mean,x_exact,seconds_per_step\n";
    const int checkpoints = 16;

    for (int N : sizes) {
        const double coupling = 1.0 / N;
        const double t_final = fraction * std::numbers::pi * N / 8;
        const int steps_per_checkpoint = std::max(1, static_cast<int>(std::ceil(t_final / checkpoints / (dt_factor / N))));
        const Complex dt = t_final / (checkpoints * steps_per_checkpoint);
        const double to_probability = std::pow(2.0, -static_cast<double>(N));

        Eigen::Matrix2cd plus_x;
        plus_x << 0.5, 0.5, 0.5, 0.5;
        const SymQTensor chi0 = pauli_orbits_product(plus_x, N);

        // State equation: d rho/dt = -i[H, rho], i.e. the Heisenberg generator with coupling -c
        auto q_method = [&](std::string name, OrbitScaling s) {
            return Method{name,
                [=]() { return scale_orbits(sym_Q_product(plus_x, N), s); },
                [=](SymQTensor const &v) { return sym_Q_twisting_heisenberg(v, -coupling, s); },
                [=](SymQTensor const &v) { return unscale_orbits(v, s); },
                nullptr};
        };
        auto pauli_method = [&](std::string name, OrbitScaling s) {
            return Method{name,
                [=]() { return scale_orbits(chi0, s); },
                [=](SymQTensor const &v) { return pauli_orbits_twisting_heisenberg(v, -coupling, s); },
                [=](SymQTensor const &v) { return sym_Q_from_pauli_orbits(unscale_orbits(v, s)); },
                [=](SymQTensor const &v) { return unscale_orbits(v, s); }};
        };
        std::vector<Method> methods{
            q_method("Q raw", OrbitScaling::RawSum),
            q_method("Q mean", OrbitScaling::Mean),
            q_method("Q normalized", OrbitScaling::Normalized),
            pauli_method("Pauli raw", OrbitScaling::RawSum),
            pauli_method("Pauli normalized", OrbitScaling::Normalized),
        };

        // Exact reference at every checkpoint, and its <X> against the analytic cos(4t/N)^(N-1)
        std::vector<SymQTensor> exact_q(checkpoints + 1);
        double exact_x_error = 0;
        for (int c = 0; c <= checkpoints; c++) {
            const double t = c * steps_per_checkpoint * dt.real();
            const SymQTensor chi = pauli_orbits_twisting_exact(chi0, coupling, t);
            exact_q[c] = sym_Q_from_pauli_orbits(chi);
            const double x_mean = chi(0, 1, 1).real() / N / std::pow(2.0, 0); // sum_s Tr(rho X_s) / N
            exact_x_error = std::max(exact_x_error, std::abs(x_mean - std::pow(std::cos(4 * t / N), N - 1)));
        }
        std::cout << std::format("N = {}: t_final = {:.4g} ({} t_cat), {} RK4 steps (dt = {:.3g}); exact <X> vs analytic: {:.1e}",
                                 N, t_final, fraction, checkpoints * steps_per_checkpoint, dt.real(), exact_x_error) << std::endl;

        for (auto &method : methods) {
            SymQTensor v = method.initial();
            double worst_error = 0, worst_negativity = 0, worst_trace = 0;
            double step_seconds = 0;
            int steps = 0;
            for (int c = 0; c <= checkpoints; c++) {
                if (c > 0) {
                    const auto start = std::chrono::steady_clock::now();
                    for (int s = 0; s < steps_per_checkpoint; s++) {
                        auto k1 = method.rhs(v);
                        auto k2 = method.rhs(v + k1 * (dt / 2.0));
                        auto k3 = method.rhs(v + k2 * (dt / 2.0));
                        auto k4 = method.rhs(v + k3 * dt);
                        v += (k1 + k2 * Complex(2) + k3 * Complex(2) + k4) * (dt / 6.0);
                    }
                    step_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                    steps += steps_per_checkpoint;
                }
                const double t = c * steps_per_checkpoint * dt.real();
                const SymQTensor q = method.to_sym_Q(v);
                const double error = max_abs_diff_rel(q, exact_q[c], N);
                const double neg = negativity(q, N);
                Complex trace = 0;
                sym_space_loop(N, [&](int m, int n, int k) { trace += q(m, n, k); });
                const double trace_error = std::abs(trace * to_probability - 1.0);
                double x_mean = std::nan("");
                if (method.to_pauli) {
                    x_mean = method.to_pauli(v)(0, 1, 1).real() / N;
                }
                worst_error = std::max(worst_error, error);
                worst_negativity = std::max(worst_negativity, neg);
                worst_trace = std::max(worst_trace, trace_error);
                csv << std::format("{},{},{:.6f},{:.6e},{:.6e},{:.6e},{:.12f},{:.12f},{:.6e}\n", N, method.name, t / (std::numbers::pi * N / 8),
                                   error, neg, trace_error, x_mean, std::pow(std::cos(4 * t / N), N - 1), steps ? step_seconds / steps : 0.0);
                csv.flush();
            }
            std::cout << std::format("  {:<17} max rel error {:9.2e}  max negativity {:9.2e}  max trace error {:9.2e}  {:8.3f} ms/step",
                                     method.name, worst_error, worst_negativity, worst_trace, 1e3 * step_seconds / std::max(1, steps)) << std::endl;

            if (snapshot_dir != "-") {
                std::filesystem::create_directories(snapshot_dir);
                SymSpacePlot plot(N, {.glyphs = {.size_by = SizeBy::Cbrt, .threshold = 0.08, .color_by = ColorBy::Value,
                                                 .colormap = Colormap::coolwarm()},
                                      .colorbar = {.visible = true, .label_format = "%-#6.2g"},
                                      .output = {.size = {900, 720}}});
                SymSpacePlot::Config cfg = plot.config();
                const SymQTensor q = method.to_sym_Q(v);
                SymQTensor shown = q * Complex(to_probability);
                double vmax = 0;
                sym_space_loop(N, [&](int m, int n, int k) { vmax = std::max(vmax, std::abs(shown(m, n, k).real())); });
                cfg.glyphs.range = Range{-vmax, vmax};
                plot.set_glyph_style(cfg.glyphs);
                plot.set_data(shown);
                plot.add_text({.text = std::format("{}, N = {}, t = {:.2f} t_cat", method.name, N, fraction),
                               .position = {0.5, 0.95}, .style = {.size = 22}, .horizontal = TextAnnotation::Align::Center});
                std::string file = method.name;
                std::replace(file.begin(), file.end(), ' ', '_');
                plot.save_png((std::filesystem::path(snapshot_dir) / std::format("q{}_{}.png", N, file)).string());
            }
        }
    }
    std::cout << "Wrote " << csv_path << std::endl;
    return 0;
}
