// Animation of one-axis twisting in the symmetric space, computed and rendered on the fly.
// The state |+x>^N evolves under H = (sum_j Z_j)^2 / N until t_cat = pi N / 8, where it becomes a cat
// state along x. Each frame is streamed to ffmpeg, so no symmetric function is ever written to disk.
// Methods (sym_dynamics.h, compared in compare_twisting):
//   exact  every frame directly from pauli_orbits_twisting_exact, no time steps
//   pauli  RK4 on the generating function (raw Pauli orbit sums), from the star product; the
//          recommended time stepping, accurate for any N (see compare_twisting)
//   qmean  RK4 on tetrahedral orbit means (inaccurate from N ~ 50)
//   qraw   RK4 on tetrahedral raw orbit sums, the original sym_Q_twisting_heisenberg (inaccurate from N ~ 50)
//
// Accuracy: Q is a probability distribution, so it must stay non-negative. The program tracks the most
// negative value of Q relative to its maximum and warns when it exceeds 1e-3. With qraw, round-off
// breaks the evolution from N ~ 60.
//
// The camera is fixed. The evolution happens in the plane n = N/2 (the ring, and the cat lobes at t_cat:
// at m ~ 0.21N and 0.79N for even N, at k ~ 0.21N and 0.79N for odd N). The default view, 30 degrees
// from looking along the n axis and slightly above, shows that plane obliquely enough to keep depth
// while the lobes stay apart and clear of the tetrahedron edges. The last frame is also saved as <output without extension>_final.png.
//
// The exact method runs in double or long double (precision argument: auto, double or long). auto
// picks double up to N = 190 and long double beyond; see the precision guide in sym_dynamics.h
// (errors stay invisible up to N ~ 190 in double and ~210 in long double; marginal up to ~240).
//
// Usage: twisting_animation [N = 40] [output = twisting_qN.mp4] [frames = 240] [t_final / t_cat = 1]
//                           [method = exact] [elevation = 15] [azimuth = -60] [precision = auto]
#include<algorithm>
#include<chrono>
#include<cmath>
#include<complex>
#include<filesystem>
#include<format>
#include<functional>
#include<iostream>
#include<numbers>
#include<string>

#include<Eigen/Dense>
#include<sym_animation.h>
#include<sym_plot.h>
#include<sym_space.h>
#include<sym_Q.h>
#include<sym_dynamics.h>

using namespace symplot;

int main(int argc, char **argv) {
    const unsigned int N = argc > 1 ? std::stoul(argv[1]) : 40;
    const std::string output = argc > 2 ? argv[2] : std::format("twisting_q{}.mp4", N);
    const int frames = std::max(2, argc > 3 ? std::stoi(argv[3]) : 240);
    const double fraction = argc > 4 ? std::stod(argv[4]) : 1.0;
    const std::string method = argc > 5 ? argv[5] : "exact";
    const double elevation = argc > 6 ? std::stod(argv[6]) : 15;
    const double azimuth = argc > 7 ? std::stod(argv[7]) : -60;
    const std::string precision = argc > 8 ? argv[8] : "auto";
    if (precision != "auto" && precision != "double" && precision != "long") {
        std::cerr << "Unknown precision " << precision << " (use auto, double or long)" << std::endl;
        return 1;
    }
    const bool long_double = precision == "long" || (precision == "auto" && N > 190);
    if (method != "exact" && method != "pauli" && method != "qmean" && method != "qraw") {
        std::cerr << "Unknown method " << method << " (use exact, pauli, qmean or qraw)" << std::endl;
        return 1;
    }
    const bool stepping = method != "exact";

    const double t_cat = std::numbers::pi * N / 8;
    const double t_final = fraction * t_cat;
    // The generator's eigenvalues reach N, so RK4 needs dt well below 2.8 / N; 0.5 / N keeps it accurate
    const double dt_max = 0.5 / N;
    const double frame_dt = t_final / (frames - 1);
    const int steps_per_frame = stepping ? std::max(1, static_cast<int>(std::ceil(frame_dt / dt_max))) : 0;
    const std::complex<double> dt = frame_dt / steps_per_frame;
    std::cout << std::format("N = {}, t_final = {:.4g} ({:.3g} t_cat), {} frames, method {}", N, t_final, fraction, frames, method);
    if (stepping) {
        std::cout << std::format(", {} RK4 steps per frame (dt = {:.3g})", steps_per_frame, dt.real());
    } else {
        std::cout << (long_double ? " in long double" : " in double");
    }
    std::cout << std::endl;
    if (!stepping && N > (long_double ? 240u : 225u)) {
        std::cout << "Warning: beyond the precision range of the exact method (see sym_dynamics.h); watch the negativity reported below" << std::endl;
    }
    if ((method == "qraw" || method == "qmean") && N > 45) {
        std::cout << "Warning: tetrahedral-frame evolutions lose accuracy from N ~ 50; watch the negativity reported below" << std::endl;
    }

    Eigen::Matrix2cd plus_x;
    plus_x << 0.5, 0.5, 0.5, 0.5;
    using CF = SymFunction<std::complex<double>>;
    const CF chi0 = pauli_orbits_product(plus_x, N);
    // Real Pauli orbits for the exact method, in the chosen precision (compact storage)
    SymFunction<double> chi0_double;
    SymFunction<long double> chi0_long;
    if (!stepping) {
        if (long_double) chi0_long = pauli_orbits_product_hermitian<long double>(plus_x, N);
        else chi0_double = pauli_orbits_product_hermitian<double>(plus_x, N);
    }
    // Raw orbit sums add up to 2^N; divide for display so the colorbar shows the measurement probabilities
    const double to_probability = std::pow(2.0, -static_cast<double>(N));
    // State equation d rho/dt = -i[H, rho]: the Heisenberg generators with coupling -1/N
    const double coupling = 1.0 / N;
    CF v;
    std::function<CF(CF const &)> state_rhs, to_sym_Q;
    if (method == "qraw") {
        // The tetrahedral generators (kept for comparison) work on cube tensors: convert at the call
        v = CF::from_cube(sym_Q_product(plus_x, N));
        state_rhs = [=](CF const &x) { return CF::from_cube(sym_Q_twisting_heisenberg(x.to_cube(), -coupling)); };
        to_sym_Q = [](CF const &x) { return x; };
    } else if (method == "qmean") {
        v = scale_orbits(CF::from_cube(sym_Q_product(plus_x, N)), OrbitScaling::Mean);
        state_rhs = [=](CF const &x) { return CF::from_cube(sym_Q_twisting_heisenberg(x.to_cube(), -coupling, OrbitScaling::Mean)); };
        to_sym_Q = [](CF const &x) { return unscale_orbits(x, OrbitScaling::Mean); };
    } else if (method == "pauli") {
        v = chi0;
        state_rhs = [=](CF const &x) { return pauli_orbits_twisting_heisenberg(x, -coupling); };
        to_sym_Q = [](CF const &x) { return sym_Q_from_pauli_orbits(x); };
    }

    SymSpacePlot plot(N, {
        .glyphs = {.component = Component::Real, .size_by = SizeBy::Cbrt, .threshold = 0.08, .nonnegative = true,
                   .color_by = ColorBy::Value, .colormap = Colormap::viridis()},
        .camera = {.elevation = elevation, .azimuth = azimuth},
        .colorbar = {.visible = true, .title = "Q", .label_format = "%-#6.2g"},
        .output = {.size = {1280, 960}},
    });
    plot.add_text({.text = std::format("One-axis twisting   H = (Σ Z_j)² / N,   N = {}", N),
                   .position = {0.5, 0.96}, .style = {.size = 26}, .horizontal = TextAnnotation::Align::Center});
    const int time_label = plot.add_text({.text = "", .position = {0.5, 0.915}, .style = {.size = 22},
                                          .horizontal = TextAnnotation::Align::Center});

    Animator video(plot, output, {.fps = 30});
    CF shown;

    auto clock_start = std::chrono::steady_clock::now();
    double evolve_seconds = 0, render_seconds = 0;
    double max_trace_error = 0, worst_negativity = 0;
    int first_bad_frame = -1;
    for (int f = 0; f < frames; f++) {
        const double t = f * frame_dt;
        auto t0 = std::chrono::steady_clock::now();
        CF q;
        if (stepping) {
            for (int s = 0; f > 0 && s < steps_per_frame; s++) {
                auto k1 = state_rhs(v);
                auto k2 = state_rhs(v + k1 * (dt / 2.0));
                auto k3 = state_rhs(v + k2 * (dt / 2.0));
                auto k4 = state_rhs(v + k3 * dt);
                v += (k1 + k2 * std::complex<double>(2) + k3 * std::complex<double>(2) + k4) * (dt / 6.0);
            }
            q = to_sym_Q(v);
        } else if (long_double) {
            const long double t_long = f * (std::numbers::pi_v<long double> * N / 8 * fraction / (frames - 1));
            q = sym_Q_from_pauli_orbits(pauli_orbits_twisting_exact(chi0_long, 1.0L / N, t_long)).cast<double>().cast<std::complex<double>>();
        } else {
            q = sym_Q_from_pauli_orbits(pauli_orbits_twisting_exact(chi0_double, coupling, t)).cast<std::complex<double>>();
        }
        evolve_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        t0 = std::chrono::steady_clock::now();
        shown = q * std::complex<double>(to_probability);
        std::complex<double> trace = 0;
        sym_space_loop(N, [&](int m, int n, int k) { trace += shown(m, n, k); });
        max_trace_error = std::max(max_trace_error, std::abs(trace - 1.0));
        // Negativity: most negative value relative to the maximum (exactly >= 0 for a state)
        double q_min = 0, q_max = 0;
        sym_space_loop(N, [&](int m, int n, int k) {
            q_min = std::min(q_min, shown(m, n, k).real());
            q_max = std::max(q_max, shown(m, n, k).real());
        });
        const double negativity = q_max > 0 ? -q_min / q_max : 0;
        worst_negativity = std::max(worst_negativity, negativity);
        if (negativity > 1e-3 && first_bad_frame < 0) {
            first_bad_frame = f;
            std::cout << std::format("Warning: from frame {} (t/t_cat = {:.3f}) Q reaches {:.2g} of its maximum in negative values: "
                                     "round-off has made the evolution inaccurate", f + 1, f * frame_dt / t_cat, -negativity) << std::endl;
        }

        plot.set_data(shown);
        plot.set_text(time_label, std::format("t = {:.3f}   t / t_cat = {:.3f}", t, t / t_cat));
        // Hold the first and last frames for a moment
        video.add_frame(f == 0 ? 30 : f == frames - 1 ? 45 : 1);
        render_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (f % std::max(1, frames / 10) == 0 || f == frames - 1) {
            std::cout << std::format("  frame {:4}/{}  t/t_cat = {:.3f}  visible = {}", f + 1, frames, t / t_cat, plot.n_visible()) << std::endl;
        }
    }
    video.finish();
    const std::string final_png = (std::filesystem::path(output).replace_extension("").string()) + "_final.png";
    plot.save_png(final_png);
    const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - clock_start).count();
    std::cout << std::format("Saved {} ({} frames) in {:.1f} s: evolution {:.1f} s, plotting and encoding {:.1f} s",
                             video.path(), video.n_frames(), total, evolve_seconds, render_seconds) << std::endl;
    std::cout << std::format("Maximum trace error over the evolution: {:.2e}", max_trace_error) << std::endl;
    std::cout << std::format("Worst negativity (min Q / max Q): {:.2e}{}", -worst_negativity,
                             first_bad_frame >= 0 ? "  <- INACCURATE, see the warning above" : "") << std::endl;
    return first_bad_frame >= 0 ? 2 : 0;
}
