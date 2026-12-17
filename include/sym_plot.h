#ifndef SYM_PLOT_H
#define SYM_PLOT_H

// 3D plots of functions on the symmetric space (m, n, k), rendered with VTK. Every valid triple of
// the space gets a sphere whose radius and colour encode the value there (see GlyphStyle). The points
// are built once per number of qubits, and set_data only updates per-point arrays, so the same plot
// can be redrawn quickly for animations. VTK only appears in the implementation, so this header can
// be included anywhere. Link against discrete_space_viz.
//
//     SymSpacePlot plot(n_qubits, {.glyphs = {.threshold = 0.1}, .camera = {.azimuth = 140}});
//     plot.set_data(state.get_symQ());
//     plot.add_text({.text = "(b)"});
//     plot.save_png("cc_q23.png");

#include<array>
#include<complex>
#include<cstddef>
#include<memory>
#include<string>
#include<unsupported/Eigen/CXX11/Tensor>
#include "sym_function.h"
#include "sym_plot_styles.h"

namespace symplot {

// Non-owning view of a function on the symmetric space, stored as an (N+1)^3 array of doubles or
// std::complex<double> with arbitrary element strides, so it can wrap Eigen tensors (column-major),
// numpy arrays (row-major) or any other buffer without copying. Values outside the symmetric space
// are never read for the plot
struct SymFieldView {
    enum class Type { Real, Complex };
    void const *data = nullptr;
    unsigned int n_qubits = 0;
    Type type = Type::Real;
    std::array<std::ptrdiff_t, 3> strides{}; // In elements, for the indices (m, n, k)
    // Compact storage (SymFunction) instead of strides: start of every (m, n) column, (N+1)^2 entries
    std::size_t const *compact_offsets = nullptr;

    // Wraps an Eigen tensor with dimensions (N+1, N+1, N+1). Throws std::invalid_argument otherwise
    static SymFieldView from(Eigen::Tensor<double, 3> const &tensor);
    static SymFieldView from(Eigen::Tensor<std::complex<double>, 3> const &tensor);
    // Wraps a compact function on the symmetric space (valid while the function lives)
    static SymFieldView from(SymFunction<double> const &function);
    static SymFieldView from(SymFunction<std::complex<double>> const &function);

    std::complex<double> at(int m, int n, int k) const {
        const std::ptrdiff_t offset = compact_offsets
            ? static_cast<std::ptrdiff_t>(compact_offsets[std::size_t(m) * (n_qubits + 1) + n] + std::size_t(k - (m > n ? m - n : n - m)) / 2)
            : m * strides[0] + n * strides[1] + k * strides[2];
        if (type == Type::Real) {
            return static_cast<double const*>(data)[offset];
        }
        return static_cast<std::complex<double> const*>(data)[offset];
    }
};

// Full configuration of a SymSpacePlot. Each part can also be replaced later with its setter
struct PlotConfig {
    GlyphStyle glyphs{};
    AxesStyle axes{};
    OutlineStyle outline{};
    CameraSpec camera{};
    ColorbarStyle colorbar{};
    OutputSpec output{};
};

class SymSpacePlot {
public:
    using Config = PlotConfig;

    explicit SymSpacePlot(unsigned int n_qubits, Config config = {});
    ~SymSpacePlot();
    SymSpacePlot(SymSpacePlot &&) noexcept;
    SymSpacePlot& operator=(SymSpacePlot &&) noexcept;
    SymSpacePlot(SymSpacePlot const &) = delete;
    SymSpacePlot& operator=(SymSpacePlot const &) = delete;

    // Updates the values shown. The field must have the same number of qubits as the plot
    void set_data(SymFieldView field);
    void set_data(Eigen::Tensor<double, 3> const &tensor) { set_data(SymFieldView::from(tensor)); }
    void set_data(Eigen::Tensor<std::complex<double>, 3> const &tensor) { set_data(SymFieldView::from(tensor)); }
    void set_data(SymFunction<double> const &function) { set_data(SymFieldView::from(function)); }
    void set_data(SymFunction<std::complex<double>> const &function) { set_data(SymFieldView::from(function)); }

    // Each setter replaces that part of the configuration and updates the scene. Glyph styles that
    // change the mapping are applied to the last field set
    void set_glyph_style(GlyphStyle style);
    void set_axes_style(AxesStyle style);
    void set_outline_style(OutlineStyle style);
    void set_camera(CameraSpec camera);
    void set_colorbar_style(ColorbarStyle style);
    void set_output(OutputSpec output);
    Config const& config() const;

    // Text on the image. add_text returns an id to update the string later, e.g. for a frame title
    int add_text(TextAnnotation annotation);
    void set_text(int id, std::string text);
    void remove_text(int id);

    // Renders the current state (save_png and show call it)
    void render();
    // Saves the current image as a PNG of size OutputSpec::size * OutputSpec::scale
    void save_png(std::string const &path);
    // Opens an interactive window (rotate with the mouse, q or e to close) and blocks until it closes.
    // The axes box follows the camera as in matplotlib
    void show();

    unsigned int n_qubits() const;
    // Number of valid triples in the symmetric space, and how many were visible in the last set_data
    std::size_t n_points() const;
    std::size_t n_visible() const;
    // Normalization used in the last set_data (max |v| shown at full radius)
    double vmax() const;

    // Implementation access for other renderers in the library (e.g. the animation writer). Returns
    // the vtkRenderWindow* as void* so this header stays free of VTK types
    void* vtk_render_window();

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace symplot

#endif
