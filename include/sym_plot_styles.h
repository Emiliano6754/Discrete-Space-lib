#ifndef SYM_PLOT_STYLES_H
#define SYM_PLOT_STYLES_H

// Plain configuration structs for SymSpacePlot (sym_plot.h). They hold no VTK types, so they can be
// built anywhere (and later exposed to Python) without pulling VTK headers in. All of them are
// aggregates with defaults, meant to be filled with designated initializers:
//     GlyphStyle{.size_by = SizeBy::Cbrt, .threshold = 0.1, .color = Color::hex(0x1f3fbf)}

#include<array>
#include<cmath>
#include<optional>
#include<string>
#include<vector>

namespace symplot {

struct Color {
    double r = 0, g = 0, b = 0;
    // Color from a 0xRRGGBB literal
    static constexpr Color hex(unsigned int rgb) {
        return {((rgb >> 16) & 0xFF) / 255.0, ((rgb >> 8) & 0xFF) / 255.0, (rgb & 0xFF) / 255.0};
    }
};

// A colormap given by control points (x in [0, 1], increasing), interpolated linearly in RGB
struct Colormap {
    struct Stop { double x; Color color; };
    std::vector<Stop> stops;
    bool cyclic = false; // For phases: the ends are expected to match

    static Colormap viridis();
    static Colormap inferno();
    static Colormap coolwarm();  // Diverging, for signed values
    static Colormap twilight();  // Cyclic, for phases
    static Colormap uniform(Color color);
};

// Text appearance. family is a fontconfig pattern ("Times", "Liberation Serif", "DejaVu Sans", ...), so
// any installed font can be named, and bold/italic select its real bold/italic faces. If fontconfig is
// not available, VTK's embedded "Times", "Arial" and "Courier" are used. font_file overrides family
// with a specific TrueType/OpenType file.
// Strings are UTF-8, so basic math can be written directly with precomposed characters, e.g. "μ", "ν",
// "φ", "⟨S_z⟩", "2ⁿ", "e^(iφ)", "√2", "≤". Combining diacritics (such as "Q̃" or "ρ̂") are not shaped by
// VTK and render misplaced. The font must contain the glyphs
struct TextStyle {
    std::string family = "Times";
    std::string font_file;  // Overrides family when not empty. See find_font()
    double size = 16;       // In pixels at OutputSpec::scale = 1
    Color color{0, 0, 0};
    bool bold = false;
    bool italic = false;
    double opacity = 1;
};

// Path of the installed font that best matches a fontconfig pattern, such as "STIX Two Math",
// "DejaVu Serif:italic" or "Liberation Serif:style=Italic". Returns an empty string if fontconfig
// (fc-match) is not available
std::string find_font(std::string const &pattern);

// How the value of each point maps to the radius of its sphere, as a function of x = |v| / vmax in [0, 1]
enum class SizeBy {
    Linear, // r ∝ x
    Sqrt,   // r ∝ √x (sphere area ∝ x)
    Cbrt,   // r ∝ ∛x (sphere volume ∝ x)
    Log,    // r ∝ max(0, 1 + log10(x) / log_decades)
};

// Which part of the field gives the value v of each point. Real fields always use their value
enum class Component { Real, Imag, Abs, Abs2 };

enum class ColorBy {
    Uniform, // GlyphStyle::color for every sphere
    Value,   // GlyphStyle::colormap over the value range (diverging maps suit signed values)
    Phase,   // GlyphStyle::colormap over arg(z) in [-π, π] (complex fields; a cyclic map suits it)
};

struct Range { double vmin, vmax; };

struct GlyphStyle {
    Component component = Component::Real;
    SizeBy size_by = SizeBy::Linear;
    double log_decades = 3;              // Only for SizeBy::Log
    double max_radius = std::sqrt(2.0) / 2; // Nearest valid neighbours are √2 apart, so spheres never overlap
    double threshold = 0.15;             // Points with |v| <= threshold (times vmax if relative) are hidden
    bool threshold_relative = true;
    // Normalization. Without a range, every frame is normalized to its own max |v|, and coloured over
    // [0, vmax], or [-vmax, vmax] if it has negative values. A fixed range keeps animations comparable:
    // the radius uses max(|vmin|, |vmax|) and colours span [vmin, vmax]
    std::optional<Range> range;
    // For distributions that are non-negative up to round-off (such as Q functions): without a fixed
    // range, colour over [0, vmax] even if tiny negative values appear, instead of [-vmax, vmax]
    bool nonnegative = false;
    ColorBy color_by = ColorBy::Uniform;
    Color color = Color::hex(0x1f3fbf);
    Colormap colormap = Colormap::viridis();
    double opacity = 1;
    double specular = 0.25;
    int resolution = 0; // Sphere subdivisions; 0 chooses from the number of qubits
};

enum class ZAxisSide { Auto, Left, Right };

// Matplotlib-like axes box: grey panes with a grid on the three far faces, and each axis drawn on the
// near edge of the box. The panes and edges are chosen from the camera direction on every render
struct AxesStyle {
    bool visible = true;
    std::array<std::string, 3> labels{"m", "n", "k"};
    // Tick positions for each axis; an empty vector chooses them automatically
    std::array<std::vector<double>, 3> ticks{};
    std::string tick_format = "{:g}"; // std::format specification for one double
    TextStyle label_text{.size = 22, .italic = true};
    TextStyle tick_text{.size = 17};
    Color line_color{0, 0, 0};
    double line_width = 1.5;
    double tick_length = 0.025;   // Fractions of the box side
    double tick_label_offset = 0.08;
    double label_offset = 0.18;
    bool grid = true;
    Color grid_color{0.78, 0.78, 0.78};
    double grid_width = 1;
    bool panes = true;
    Color pane_color{0.93, 0.93, 0.93};
    double pane_opacity = 1;
    ZAxisSide z_axis_side = ZAxisSide::Auto; // Auto puts the vertical axis on the right side of the box
};

// The symmetric space: tetrahedron with vertices (0,0,0), (N,N,0), (0,N,N), (N,0,N)
struct OutlineStyle {
    bool visible = true;
    Color face_color{0, 0, 0};
    double face_opacity = 0.1;
    Color edge_color{0, 0, 0};
    double edge_width = 2;
};

// Same convention as matplotlib's view_init(elev, azim): the camera looks at the focal point from the
// direction (cos(elev) cos(azim), cos(elev) sin(azim), sin(elev)), with the k axis up
struct CameraSpec {
    double elevation = 25;  // Degrees
    double azimuth = 125;   // Degrees
    double zoom = 1;        // > 1 zooms in, after fitting the axes box in view
    bool parallel = false;  // Orthographic projection
    double view_angle = 20; // Degrees, only for perspective projection
    std::optional<std::array<double, 3>> focal_point; // Defaults to the centre of the box
    // Fit the view to room for axis labels on every side of the box, instead of only where they are
    // for this camera. Slightly looser, but the framing no longer jumps when the camera moves and the
    // axes switch edges, which suits animations with a moving camera
    bool stable_fit = false;
};

// Text placed on the image, in normalized coordinates ((0,0) bottom left, (1,1) top right)
struct TextAnnotation {
    enum class Align { Start, Center, End };
    std::string text;
    std::array<double, 2> position{0.05, 0.92};
    TextStyle style{.size = 22};
    Align horizontal = Align::Start;
    Align vertical = Align::Center;
};

struct ColorbarStyle {
    bool visible = false; // Only drawn when GlyphStyle::color_by is not Uniform
    std::string title;
    TextStyle title_text{.size = 18};
    TextStyle label_text{.size = 15};
    std::array<double, 2> position{0.88, 0.15}; // Bottom left corner, normalized
    std::array<double, 2> size{0.06, 0.7};      // Normalized width and height
    int n_labels = 5;
    std::string label_format = "%-#6.3g";      // printf style, as VTK expects
};

struct OutputSpec {
    std::array<int, 2> size{1200, 900}; // Pixels at scale = 1
    // Multiplies the window size, and every font size and line width with it, so a figure can be
    // rendered at higher resolution without changing its layout
    double scale = 1;
    Color background{1, 1, 1};
    bool transparent_background = false; // Only affects saved PNGs
    bool off_screen = true;
    int multisamples = 8; // Antialiasing; 0 disables it
};

} // namespace symplot

#endif
