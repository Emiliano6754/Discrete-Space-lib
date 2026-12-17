// Animation of the symmetrized dynamics of an Ising chain (ising_dynamics.h), computed and rendered on
// the fly:  H = - sum_j (g_j X_j + h_j Z_j) - sum_bonds J_j Z_j Z_{j+1}, from a product state.
//
// Methods:
//   projected  P e^{-iHt} rho e^{iHt} P, the exact evolution followed by the permutation average, for
//              longitudinal fields (g = 0). Every frame is computed directly from the initial state
//   averaged   evolution under the symmetrized generator, i.e. the collective Hamiltonian with the mean
//              fields and couplings: exact phases if the mean transverse field vanishes, RK4 otherwise
//
// Arguments are key=value pairs, all optional:
//   N=60  boundary=open|ring  profile=uniform|alternating|disorder|end
//   J=1  h=0.5  dh=0.3 (alternating amplitude)  spread=0.3 (disorder half-width)  seed=1  g=0
//   method=projected|averaged  theta=90 phi=0 (initial Bloch angles in degrees; |+x> by default)
//   t=<final time> (default: a few periods of the fastest local frequency)  frames=240  fps=30
//   precision=auto|double|long  elevation=15  azimuth=-60  output=ising_<profile>_q<N>.mp4
#include<algorithm>
#include<chrono>
#include<cmath>
#include<complex>
#include<format>
#include<iostream>
#include<map>
#include<numbers>
#include<stdexcept>
#include<string>

#include<Eigen/Dense>
#include<ising_dynamics.h>
#include<sym_animation.h>
#include<sym_dynamics.h>
#include<sym_plot.h>
#include<sym_space.h>

using namespace symplot;
using Complex = std::complex<double>;

int main(int argc, char **argv) {
    std::map<std::string, std::string> args{
        {"N", "60"}, {"boundary", "open"}, {"profile", "uniform"}, {"J", "1"}, {"h", "0.5"}, {"dh", "0.3"},
        {"spread", "0.3"}, {"seed", "1"}, {"g", "0"}, {"method", "projected"}, {"theta", "90"}, {"phi", "0"},
        {"t", ""}, {"frames", "240"}, {"fps", "30"}, {"precision", "auto"}, {"elevation", "15"}, {"azimuth", "-60"},
        {"output", ""}};
    for (int a = 1; a < argc; a++) {
        const std::string arg = argv[a];
        const auto eq = arg.find('=');
        if (eq == std::string::npos || !args.contains(arg.substr(0, eq))) {
            std::cerr << "Unknown argument " << arg << " (see the header of ising_animation.cpp)" << std::endl;
            return 1;
        }
        args[arg.substr(0, eq)] = arg.substr(eq + 1);
    }
    auto num = [&](std::string const &key) { return std::stod(args[key]); };

    const unsigned int N = std::stoul(args["N"]);
    const bool ring = args["boundary"] == "ring";
    const std::string profile = args["profile"], method = args["method"];
    IsingChain chain;
    try {
        if (profile == "uniform") chain = IsingChain::uniform(N, ring, num("J"), num("h"), num("g"));
        else if (profile == "alternating") chain = IsingChain::alternating(N, ring, num("J"), num("h"), num("dh"), num("g"));
        else if (profile == "disorder") chain = IsingChain::disordered(N, ring, num("J"), num("h"), num("spread"), num("g"), std::stoull(args["seed"]));
        else if (profile == "end") {
            if (ring) throw std::invalid_argument("the end-field profile is an open chain");
            chain = IsingChain::end_field(N, num("J"), num("h"), num("g"));
        } else throw std::invalid_argument("unknown profile " + profile);
    } catch (std::exception const &e) {
        std::cerr << "Invalid chain: " << e.what() << std::endl;
        return 1;
    }
    if (method != "projected" && method != "averaged") {
        std::cerr << "Unknown method " << method << " (use projected or averaged)" << std::endl;
        return 1;
    }
    if (method == "projected" && !chain.longitudinal()) {
        std::cerr << "The projected evolution needs g = 0: with transverse fields it does not reduce. Use method=averaged" << std::endl;
        return 1;
    }
    const bool exact_phases = method == "projected" || chain.mean_g() == 0;
    const bool long_double = args["precision"] == "long" || (args["precision"] == "auto" && N > 190);

    // Default duration: a few periods of the fastest local frequency 2(|h| + 2|J| + |g|)
    double h_max = 0, g_max = 0, J_max = 0;
    for (double x : chain.h) h_max = std::max(h_max, std::abs(x));
    for (double x : chain.g) g_max = std::max(g_max, std::abs(x));
    for (double x : chain.J) J_max = std::max(J_max, std::abs(x));
    const double omega_max = 2 * (h_max + 2 * J_max + g_max);
    const double t_final = args["t"].empty() ? (omega_max > 0 ? 4 * std::numbers::pi / omega_max : 1.0) : num("t");
    const int frames = std::max(2, std::stoi(args["frames"]));
    const double frame_dt = t_final / (frames - 1);
    const std::string output = args["output"].empty() ? std::format("ising_{}_q{}.mp4", profile, N) : args["output"];

    // RK4 step for the averaged evolution with transverse field: the spread of PH bounds the generator
    const CollectiveHamiltonian H_av = ising_averaged_hamiltonian(chain);
    int steps_per_frame = 0;
    if (!exact_phases) {
        const double spread = 2.0 * N * (std::abs(H_av.linear[0]) + std::abs(H_av.linear[2])) + std::abs(H_av.quadratic[2][2]) * N * N;
        steps_per_frame = std::max(1, static_cast<int>(std::ceil(frame_dt / (0.5 / std::max(spread, 1e-12)))));
    }
    std::cout << chain.describe() << std::endl;
    std::cout << std::format("method {}{}, t_final = {:.4g}, {} frames", method,
                             exact_phases ? (long_double ? " (exact phases, long double)" : " (exact phases, double)")
                                          : std::format(" (RK4, {} steps per frame)", steps_per_frame),
                             t_final, frames) << std::endl;
    if (exact_phases && N > (long_double ? 240u : 225u)) {
        std::cout << "Warning: beyond the precision range of the matrix-unit transforms (see sym_dynamics.h); watch the negativity" << std::endl;
    }

    // Initial product state (I + n.sigma) / 2
    const double theta = num("theta") * std::numbers::pi / 180, phi = num("phi") * std::numbers::pi / 180;
    Eigen::Matrix2cd site;
    site << 1 + std::cos(theta), std::sin(theta) * std::polar(1.0, -phi), std::sin(theta) * std::polar(1.0, phi), 1 - std::cos(theta);
    site /= 2.0;
    const auto chi_double = pauli_orbits_product_hermitian<double>(site, N);
    const auto chi_long = long_double ? pauli_orbits_product_hermitian<long double>(site, N) : SymFunction<long double>();
    SymFunction<Complex> chi_rk4 = chi_double.cast<Complex>();
    const double to_probability = std::pow(2.0, -static_cast<double>(N));

    SymSpacePlot plot(N, {
        .glyphs = {.component = Component::Real, .size_by = SizeBy::Cbrt, .threshold = 0.08, .nonnegative = true,
                   .color_by = ColorBy::Value, .colormap = Colormap::viridis()},
        .camera = {.elevation = num("elevation"), .azimuth = num("azimuth")},
        .colorbar = {.visible = true, .title = "Q", .label_format = "%-#6.2g"},
        .output = {.size = {1280, 960}},
    });
    plot.add_text({.text = std::format("Ising {} ({}),  {}", ring ? "ring" : "chain", method, chain.describe()),
                   .position = {0.5, 0.96}, .style = {.size = 22}, .horizontal = TextAnnotation::Align::Center});
    const int time_label = plot.add_text({.text = "", .position = {0.5, 0.915}, .style = {.size = 20},
                                          .horizontal = TextAnnotation::Align::Center});
    Animator video(plot, output, {.fps = num("fps")});

    double evolve_seconds = 0, render_seconds = 0, worst_negativity = 0, worst_trace = 0;
    int first_bad = -1;
    const auto start = std::chrono::steady_clock::now();
    for (int f = 0; f < frames; f++) {
        const double t = f * frame_dt;
        auto t0 = std::chrono::steady_clock::now();
        SymFunction<Complex> q;
        if (!exact_phases) {
            for (int s = 0; f > 0 && s < steps_per_frame; s++) chi_rk4 = pauli_orbits_rk4_step(chi_rk4, H_av, frame_dt / steps_per_frame);
            q = sym_Q_from_pauli_orbits(chi_rk4);
        } else if (long_double) {
            const long double t_long = f * (static_cast<long double>(t_final) / (frames - 1));
            const SymFunction<long double> evolved = method == "projected" ? pauli_orbits_ising_projected(chi_long, chain, t_long)
                                                                           : pauli_orbits_ising_averaged(chi_long, chain, t_long);
            q = sym_Q_from_pauli_orbits(evolved).cast<double>().cast<Complex>();
        } else {
            const SymFunction<double> evolved = method == "projected" ? pauli_orbits_ising_projected(chi_double, chain, t)
                                                                      : pauli_orbits_ising_averaged(chi_double, chain, t);
            q = sym_Q_from_pauli_orbits(evolved).cast<Complex>();
        }
        evolve_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        t0 = std::chrono::steady_clock::now();
        const SymFunction<Complex> shown = q * Complex(to_probability);
        Complex trace = 0;
        double lo = 0, hi = 0;
        trace = shown.sum();
        lo = std::min(0.0, shown.values().real().minCoeff());
        hi = std::max(0.0, shown.values().real().maxCoeff());
        worst_trace = std::max(worst_trace, std::abs(trace - 1.0));
        const double negativity = hi > 0 ? -lo / hi : 0;
        worst_negativity = std::max(worst_negativity, negativity);
        if (negativity > 1e-3 && first_bad < 0) {
            first_bad = f;
            std::cout << std::format("Warning: from frame {} Q reaches {:.2g} of its maximum in negative values: the evolution is inaccurate",
                                     f + 1, -negativity) << std::endl;
        }
        plot.set_data(shown);
        plot.set_text(time_label, std::format("t = {:.3f}", t));
        video.add_frame(f == 0 ? 30 : f == frames - 1 ? 45 : 1);
        render_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (f % std::max(1, frames / 10) == 0 || f == frames - 1) {
            std::cout << std::format("  frame {:4}/{}  t = {:.3f}  visible = {}", f + 1, frames, t, plot.n_visible()) << std::endl;
        }
    }
    video.finish();
    const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << std::format("Saved {} ({} frames) in {:.1f} s: evolution {:.1f} s, plotting and encoding {:.1f} s",
                             video.path(), video.n_frames(), total, evolve_seconds, render_seconds) << std::endl;
    std::cout << std::format("Maximum trace error {:.2e}, worst negativity {:.2e}{}", worst_trace, -worst_negativity,
                             first_bad >= 0 ? "  <- INACCURATE" : "") << std::endl;
    return first_bad >= 0 ? 2 : 0;
}
