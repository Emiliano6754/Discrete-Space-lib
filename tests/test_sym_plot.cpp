// Checks SymSpacePlot (sym_plot.h): reproduces the symmetrized Q function figure of the cyclic graph
// state with 23 qubits from symQfuncplots.ipynb straight from graph_state::get_symQ(), checks the
// number of visible points and the normalization against an independent count, that values outside
// the symmetric space are ignored, and renders complex (phase) and signed variants.
// Usage: test_sym_plot [output directory = .] [benchmark n_qubits...]
// Each extra argument times set_data and rendering for a synthetic field with that many qubits
#include<chrono>
#include<cmath>
#include<complex>
#include<cstdlib>
#include<format>
#include<filesystem>
#include<iostream>
#include<numbers>
#include<stdexcept>
#include<string>

#include<graph.h>
#include<graph_state.h>
#include<sym_plot.h>
#include<sym_space.h>

#include<vtkImageData.h>
#include<vtkNew.h>
#include<vtkPNGReader.h>

using namespace symplot;

static int failures = 0;

static void check(bool condition, std::string const &message) {
    std::cout << (condition ? "  ok   " : "  FAIL ") << message << std::endl;
    failures += !condition;
}

// Fraction of pixels of a saved PNG that differ from the white background
static double drawn_fraction(std::string const &path) {
    vtkNew<vtkPNGReader> reader;
    reader->SetFileName(path.c_str());
    reader->Update();
    vtkImageData *image = reader->GetOutput();
    const int *dims = image->GetDimensions();
    const int channels = image->GetNumberOfScalarComponents();
    auto *pixels = static_cast<unsigned char*>(image->GetScalarPointer());
    const long long n_pixels = static_cast<long long>(dims[0]) * dims[1];
    if (n_pixels == 0 || pixels == nullptr) {
        return 0;
    }
    long long drawn = 0;
    for (long long p = 0; p < n_pixels; p++) {
        const unsigned char *px = pixels + channels * p;
        drawn += !(px[0] == 255 && px[1] == 255 && px[2] == 255);
    }
    return static_cast<double>(drawn) / n_pixels;
}

int main(int argc, char **argv) {
    const std::filesystem::path out_dir = argc > 1 ? argv[1] : ".";
    std::filesystem::create_directories(out_dir);
    const unsigned int n_qubits = 23;

    // Cyclic graph state, as "cc" in generate_selected_graph
    auto t0 = std::chrono::steady_clock::now();
    simple_graph graph(n_qubits);
    graph.add_cyclic_edges();
    graph_state state(graph);
    Eigen::Tensor<double, 3> const &symQ = state.get_symQ();
    std::cout << "symQ of cc_q23 computed in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s" << std::endl;

    // Independent reference: maximum over the symmetric space and number of points above 15% of it
    double max_q = 0;
    sym_space_loop(n_qubits, [&](int m, int n, int k) { max_q = std::max(max_q, std::abs(symQ(m, n, k))); });
    std::size_t expected_visible = 0, n_valid = 0;
    sym_space_loop(n_qubits, [&](int m, int n, int k) {
        expected_visible += std::abs(symQ(m, n, k)) > 0.15 * max_q;
        n_valid++;
    });

    // Same look as the notebook: linear radius Q / max Q up to 1, threshold 0.15, blue, alpha 0.7
    SymSpacePlot plot(n_qubits, {
        .glyphs = {.size_by = SizeBy::Linear, .max_radius = 1.0, .threshold = 0.15,
                   .color = Color{0, 0, 1}, .opacity = 0.7},
        .axes = {.ticks = {{{0, 4, 8, 12, 16, 20}, {0, 4, 8, 12, 16, 20}, {0, 4, 8, 12, 16, 20}}}},
        .camera = {.elevation = 25, .azimuth = 125},
        .output = {.size = {800, 800}},
    });
    plot.add_text({.text = "(b)", .position = {0.14, 0.84}});

    t0 = std::chrono::steady_clock::now();
    plot.set_data(symQ);
    const std::string cc_path = (out_dir / "sym_plot_cc_q23.png").string();
    plot.save_png(cc_path);
    std::cout << "Plot built and saved in "
              << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() << " ms" << std::endl;

    std::cout << "Real field" << std::endl;
    check(plot.n_points() == n_valid, "one glyph per valid triple (" + std::to_string(n_valid) + ")");
    check(plot.n_visible() == expected_visible, "visible points match the independent count (" + std::to_string(plot.n_visible()) + " vs " + std::to_string(expected_visible) + ")");
    check(std::abs(plot.vmax() - max_q) <= 1e-12 * max_q, "normalization is the maximum over the symmetric space");
    check(drawn_fraction(cc_path) > 0.05, "image " + cc_path + " is not blank");

    // Values outside the symmetric space must never be read. (0, 0, 1) breaks the parity condition
    Eigen::Tensor<double, 3> polluted = symQ;
    polluted(0, 0, 1) = 1e9;
    polluted(n_qubits, n_qubits, n_qubits) = 1e9; // k > 2N - m - n
    plot.set_data(polluted);
    check(plot.vmax() == max_q && plot.n_visible() == expected_visible, "values outside the symmetric space are ignored");

    // Compact storage gives the same plot data as the cube
    plot.set_data(SymFunction<double>::from_cube(symQ));
    check(plot.vmax() == max_q && plot.n_visible() == expected_visible, "a compact SymFunction gives the same visible points");

    Eigen::Tensor<double, 3> zeros(n_qubits + 1, n_qubits + 1, n_qubits + 1);
    zeros.setZero();
    plot.set_data(zeros);
    check(plot.n_visible() == 0, "a zero field shows no points");

    bool threw = false;
    try {
        Eigen::Tensor<double, 3> wrong(n_qubits, n_qubits, n_qubits);
        plot.set_data(wrong);
    } catch (std::invalid_argument const &) {
        threw = true;
    }
    check(threw, "a field with another number of qubits is rejected");

    // Complex field: radius by |z|, colour by phase, with a colorbar and a UTF-8 title
    std::cout << "Complex field" << std::endl;
    Eigen::Tensor<std::complex<double>, 3> phased(n_qubits + 1, n_qubits + 1, n_qubits + 1);
    for (unsigned int m = 0; m <= n_qubits; m++) {
        for (unsigned int n = 0; n <= n_qubits; n++) {
            for (unsigned int k = 0; k <= n_qubits; k++) {
                const double phase = std::numbers::pi * (static_cast<double>(m) - n) / 3;
                phased(m, n, k) = symQ(m, n, k) * std::polar(1.0, phase);
            }
        }
    }
    const std::string unicode_font = find_font("DejaVu Serif");
    std::cout << "  font for UTF-8 text: " << (unicode_font.empty() ? "(fc-match not available, built-in Times)" : unicode_font) << std::endl;
    TextStyle unicode_text{.font_file = unicode_font, .size = 20};
    plot.set_glyph_style({.component = Component::Abs, .size_by = SizeBy::Cbrt, .threshold = 0.15,
                          .color_by = ColorBy::Phase, .colormap = Colormap::twilight()});
    plot.set_colorbar_style({.visible = true, .title = "φ", .title_text = unicode_text});
    const int title = plot.add_text({.text = "", .position = {0.5, 0.95}, .style = unicode_text,
                                     .horizontal = TextAnnotation::Align::Center});
    plot.set_text(title, "Q e^(iφ),  φ = π(m − n)/3");
    plot.set_data(phased);
    const std::string phase_path = (out_dir / "sym_plot_cc_q23_phase.png").string();
    plot.save_png(phase_path);
    check(plot.n_visible() == expected_visible, "|z| gives the same visible points as the real field");
    check(drawn_fraction(phase_path) > 0.05, "image " + phase_path + " is not blank");

    // Signed field with a fixed symmetric range, as for an animation
    std::cout << "Signed field" << std::endl;
    plot.set_glyph_style({.component = Component::Real, .size_by = SizeBy::Cbrt, .threshold = 0.15,
                          .range = Range{-max_q, max_q}, .color_by = ColorBy::Value, .colormap = Colormap::coolwarm()});
    plot.set_colorbar_style({.visible = true, .title = "Re", .title_text = unicode_text, .label_format = "%-#6.2e"});
    plot.set_text(title, "Re(Q e^(iφ))");
    plot.set_camera({.elevation = 20, .azimuth = 60});
    const std::string signed_path = (out_dir / "sym_plot_cc_q23_signed.png").string();
    plot.save_png(signed_path);
    std::size_t expected_signed = 0;
    sym_space_loop(n_qubits, [&](int m, int n, int k) { expected_signed += std::abs(phased(m, n, k).real()) > 0.15 * max_q; });
    check(plot.n_visible() == expected_signed, "fixed range thresholds |Re z| against the range (" + std::to_string(plot.n_visible()) + " vs " + std::to_string(expected_signed) + ")");
    check(drawn_fraction(signed_path) > 0.05, "image " + signed_path + " is not blank");

    // Optional benchmarks: a Gaussian bump on the symmetric space, rendered with the default style
    for (int a = 2; a < argc; a++) {
        const unsigned int n_bench = std::stoul(argv[a]);
        Eigen::Tensor<double, 3> field(n_bench + 1, n_bench + 1, n_bench + 1);
        field.setZero();
        const double c = 0.5 * n_bench, w = 0.2 * n_bench;
        sym_space_loop(n_bench, [&](int m, int n, int k) {
            field(m, n, k) = std::exp(-((m - c) * (m - c) + (n - c) * (n - c) + (k - c) * (k - c)) / (2 * w * w));
        });
        auto start = std::chrono::steady_clock::now();
        auto ms = [&]() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(); };
        SymSpacePlot bench(n_bench, {.glyphs = {.size_by = SizeBy::Cbrt}});
        const double t_build = ms();
        start = std::chrono::steady_clock::now();
        bench.set_data(field);
        const double t_data = ms();
        start = std::chrono::steady_clock::now();
        bench.render();
        const double t_first = ms();
        start = std::chrono::steady_clock::now();
        const int frames = 5;
        for (int f = 0; f < frames; f++) {
            bench.set_data(field);
            bench.render();
        }
        const double t_frame = ms() / frames;
        bench.save_png((out_dir / ("sym_plot_bench_q" + std::to_string(n_bench) + ".png")).string());
        std::cout << std::format("Benchmark N={}: {} points, {} visible | build {:.0f} ms, set_data {:.0f} ms, first render {:.0f} ms, per frame {:.0f} ms",
                                 n_bench, bench.n_points(), bench.n_visible(), t_build, t_data, t_first, t_frame) << std::endl;
    }

    if (failures > 0) {
        std::cout << failures << " checks FAILED" << std::endl;
        return EXIT_FAILURE;
    }
    std::cout << "All checks passed" << std::endl;
    return EXIT_SUCCESS;
}
