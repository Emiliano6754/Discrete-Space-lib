#include "sym_plot.h"

#include<algorithm>
#include<cmath>
#include<cstdio>
#include<format>
#include<iostream>
#include<map>
#include<stdexcept>
#include<vector>

#include<sym_space.h>

#include<vtkActor.h>
#include<vtkBitArray.h>
#include<vtkCallbackCommand.h>
#include<vtkCamera.h>
#include<vtkCellArray.h>
#include<vtkCommand.h>
#include<vtkCoordinate.h>
#include<vtkFloatArray.h>
#include<vtkGlyph3DMapper.h>
#include<vtkInteractorStyleTrackballCamera.h>
#include<vtkLookupTable.h>
#include<vtkNew.h>
#include<vtkPNGWriter.h>
#include<vtkPointData.h>
#include<vtkPoints.h>
#include<vtkPolyData.h>
#include<vtkPolyDataMapper.h>
#include<vtkProperty.h>
#include<vtkRenderWindow.h>
#include<vtkRenderWindowInteractor.h>
#include<vtkRenderer.h>
#include<vtkScalarBarActor.h>
#include<vtkSmartPointer.h>
#include<vtkSphereSource.h>
#include<vtkTextActor.h>
#include<vtkTextProperty.h>
#include<vtkWindowToImageFilter.h>

namespace symplot {

// ---------------------------------------------------------------------------
// Colormaps and fonts
// ---------------------------------------------------------------------------

// Control points sampled from matplotlib's colormaps of the same names
Colormap Colormap::viridis() {
    return {{{0, {0.2670, 0.0049, 0.3294}}, {0.0625, {0.2823, 0.0950, 0.4173}}, {0.125, {0.2788, 0.1755, 0.4834}},
             {0.1875, {0.2590, 0.2515, 0.5247}}, {0.25, {0.2297, 0.3224, 0.5457}}, {0.3125, {0.1994, 0.3876, 0.5546}},
             {0.375, {0.1727, 0.4488, 0.5579}}, {0.4375, {0.1490, 0.5081, 0.5573}}, {0.5, {0.1276, 0.5669, 0.5506}},
             {0.5625, {0.1206, 0.6258, 0.5335}}, {0.625, {0.1579, 0.6838, 0.5017}}, {0.6875, {0.2461, 0.7389, 0.4520}},
             {0.75, {0.3692, 0.7889, 0.3829}}, {0.8125, {0.5160, 0.8312, 0.2943}}, {0.875, {0.6785, 0.8637, 0.1895}},
             {0.9375, {0.8456, 0.8873, 0.0997}}, {1, {0.9932, 0.9062, 0.1439}}}};
}

Colormap Colormap::inferno() {
    return {{{0, {0.0015, 0.0005, 0.0139}}, {0.0625, {0.0423, 0.0281, 0.1411}}, {0.125, {0.1293, 0.0473, 0.2908}},
             {0.1875, {0.2383, 0.0366, 0.3964}}, {0.25, {0.3415, 0.0623, 0.4294}}, {0.3125, {0.4412, 0.0993, 0.4316}},
             {0.375, {0.5409, 0.1347, 0.4151}}, {0.4375, {0.6401, 0.1714, 0.3811}}, {0.5, {0.7357, 0.2159, 0.3302}},
             {0.5625, {0.8224, 0.2752, 0.2661}}, {0.625, {0.8943, 0.3534, 0.1936}}, {0.6875, {0.9470, 0.4492, 0.1153}},
             {0.75, {0.9784, 0.5579, 0.0349}}, {0.8125, {0.9879, 0.6753, 0.0653}}, {0.875, {0.9746, 0.7977, 0.2063}},
             {0.9375, {0.9476, 0.9174, 0.4107}}, {1, {0.9884, 0.9984, 0.6449}}}};
}

Colormap Colormap::coolwarm() {
    return {{{0, {0.2298, 0.2987, 0.7537}}, {0.0625, {0.3042, 0.4069, 0.8453}}, {0.125, {0.3837, 0.5102, 0.9178}},
             {0.1875, {0.4677, 0.6056, 0.9685}}, {0.25, {0.5543, 0.6901, 0.9955}}, {0.3125, {0.6408, 0.7608, 0.9978}},
             {0.375, {0.7240, 0.8149, 0.9757}}, {0.4375, {0.8006, 0.8504, 0.9300}}, {0.5, {0.8674, 0.8644, 0.8626}},
             {0.5625, {0.9256, 0.8255, 0.7711}}, {0.625, {0.9595, 0.7670, 0.6741}}, {0.6875, {0.9697, 0.6905, 0.5751}},
             {0.75, {0.9567, 0.5980, 0.4773}}, {0.8125, {0.9214, 0.4914, 0.3834}}, {0.875, {0.8654, 0.3711, 0.2958}},
             {0.9375, {0.7906, 0.2314, 0.2162}}, {1, {0.7057, 0.0156, 0.1502}}}};
}

// matplotlib's twilight_shifted, so a phase of 0 is the light centre and ±π the dark ends
Colormap Colormap::twilight() {
    return {{{0, {0.1874, 0.0771, 0.2162}}, {0.0625, {0.2701, 0.0755, 0.3606}}, {0.125, {0.3506, 0.1660, 0.5615}},
             {0.1875, {0.3699, 0.3164, 0.6770}}, {0.25, {0.3841, 0.4614, 0.7309}}, {0.3125, {0.4480, 0.5924, 0.7557}},
             {0.375, {0.5830, 0.7096, 0.7793}}, {0.4375, {0.7675, 0.8098, 0.8325}}, {0.5, {0.8857, 0.8500, 0.8857}},
             {0.5625, {0.8489, 0.7799, 0.7466}}, {0.625, {0.8003, 0.6410, 0.5373}}, {0.6875, {0.7626, 0.4872, 0.3868}},
             {0.75, {0.6981, 0.3383, 0.3221}}, {0.8125, {0.5966, 0.2072, 0.3126}}, {0.875, {0.4538, 0.1162, 0.3097}},
             {0.9375, {0.2913, 0.0749, 0.2576}}, {1, {0.1849, 0.0794, 0.2131}}},
            true};
}

Colormap Colormap::uniform(Color color) {
    return {{{0, color}, {1, color}}};
}

std::string find_font(std::string const &pattern) {
    // Quote the pattern for the shell; fontconfig patterns never need a single quote
    if (pattern.find('\'') != std::string::npos) {
        return {};
    }
    const std::string command = "fc-match -f '%{file}' '" + pattern + "' 2>/dev/null";
    std::FILE *output = popen(command.c_str(), "r");
    if (output == nullptr) {
        return {};
    }
    std::string path;
    char buffer[512];
    while (std::fgets(buffer, sizeof(buffer), output) != nullptr) {
        path += buffer;
    }
    pclose(output);
    return path;
}

// ---------------------------------------------------------------------------
// SymFieldView
// ---------------------------------------------------------------------------

template<typename T>
static SymFieldView view_from_tensor(Eigen::Tensor<T, 3> const &tensor, SymFieldView::Type type) {
    const auto &dims = tensor.dimensions();
    if (dims[0] < 1 || dims[0] != dims[1] || dims[0] != dims[2]) {
        throw std::invalid_argument("SymFieldView: the tensor must have dimensions (N+1, N+1, N+1)");
    }
    const std::ptrdiff_t side = dims[0];
    // Eigen tensors are column-major by default: the first index is contiguous
    return {tensor.data(), static_cast<unsigned int>(side - 1), type, {1, side, side * side}};
}

SymFieldView SymFieldView::from(Eigen::Tensor<double, 3> const &tensor) {
    return view_from_tensor(tensor, Type::Real);
}

SymFieldView SymFieldView::from(Eigen::Tensor<std::complex<double>, 3> const &tensor) {
    return view_from_tensor(tensor, Type::Complex);
}

SymFieldView SymFieldView::from(SymFunction<double> const &function) {
    SymFieldView view{function.data(), static_cast<unsigned int>(function.n_qubits()), Type::Real, {}};
    view.compact_offsets = function.layout().offset_table();
    return view;
}

SymFieldView SymFieldView::from(SymFunction<std::complex<double>> const &function) {
    SymFieldView view{function.data(), static_cast<unsigned int>(function.n_qubits()), Type::Complex, {}};
    view.compact_offsets = function.layout().offset_table();
    return view;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

namespace {

using Vec3 = std::array<double, 3>;

// find_font with a cache, since every label resolves its font
std::string cached_find_font(std::string const &pattern) {
    static std::map<std::string, std::string> cache;
    auto it = cache.find(pattern);
    if (it == cache.end()) {
        it = cache.emplace(pattern, find_font(pattern)).first;
    }
    return it->second;
}

void apply_text_style(vtkTextProperty *property, TextStyle const &style, double scale) {
    // An explicit file wins; otherwise the family is resolved with fontconfig, including the bold and
    // italic faces, and VTK's built-in families are the fallback when fontconfig is not available
    std::string file = style.font_file;
    if (file.empty() && !style.family.empty()) {
        file = cached_find_font(style.family + (style.bold ? ":bold" : "") + (style.italic ? ":italic" : ""));
    }
    if (!file.empty()) {
        property->SetFontFamily(VTK_FONT_FILE);
        property->SetFontFile(file.c_str());
    } else {
        property->SetFontFamilyAsString(style.family.c_str());
    }
    property->SetFontSize(std::max(1, static_cast<int>(std::lround(style.size * scale))));
    property->SetColor(style.color.r, style.color.g, style.color.b);
    property->SetBold(style.bold);
    property->SetItalic(style.italic);
    property->SetOpacity(style.opacity);
}

vtkSmartPointer<vtkLookupTable> make_lut(Colormap const &colormap, int n_colors = 256) {
    auto lut = vtkSmartPointer<vtkLookupTable>::New();
    lut->SetNumberOfTableValues(n_colors);
    auto const &stops = colormap.stops;
    for (int i = 0; i < n_colors; i++) {
        const double x = static_cast<double>(i) / (n_colors - 1);
        Color c = stops.empty() ? Color{} : stops.back().color;
        for (std::size_t s = 1; s < stops.size(); s++) {
            if (x <= stops[s].x) {
                const double width = stops[s].x - stops[s - 1].x;
                const double t = width > 0 ? (x - stops[s - 1].x) / width : 0;
                Color const &a = stops[s - 1].color, &b = stops[s].color;
                c = {a.r + t * (b.r - a.r), a.g + t * (b.g - a.g), a.b + t * (b.b - a.b)};
                break;
            }
        }
        lut->SetTableValue(i, c.r, c.g, c.b, 1.0);
    }
    lut->Build();
    return lut;
}

// Ticks 0, step, 2 step, ... <= side, with the smallest step in {1, 2, 4, 5} x 10^j giving at most 6 ticks after 0
std::vector<double> auto_ticks(double side) {
    double step = 1;
    for (double decade = 1; ; decade *= 10) {
        bool found = false;
        for (double base : {1.0, 2.0, 4.0, 5.0}) {
            if (side / (base * decade) <= 6) {
                step = base * decade;
                found = true;
                break;
            }
        }
        if (found) {
            break;
        }
    }
    std::vector<double> ticks;
    for (double t = 0; t <= side + 1e-9; t += step) {
        ticks.push_back(t);
    }
    return ticks;
}

std::string format_tick(std::string const &format, double value) {
    try {
        return std::vformat(format, std::make_format_args(value));
    } catch (std::format_error const &) {
        return std::format("{:g}", value);
    }
}

// Appends a line segment to points/lines
void add_segment(vtkPoints *points, vtkCellArray *lines, Vec3 const &a, Vec3 const &b) {
    const vtkIdType ia = points->InsertNextPoint(a.data());
    const vtkIdType ib = points->InsertNextPoint(b.data());
    const vtkIdType ids[2] = {ia, ib};
    lines->InsertNextCell(2, ids);
}

vtkSmartPointer<vtkActor> make_actor(vtkPolyData *data) {
    vtkNew<vtkPolyDataMapper> mapper;
    mapper->SetInputData(data);
    auto actor = vtkSmartPointer<vtkActor>::New();
    actor->SetMapper(mapper);
    return actor;
}

} // namespace

// ---------------------------------------------------------------------------
// Implementation
// ---------------------------------------------------------------------------

struct SymSpacePlot::Impl {
    unsigned int n_qubits;
    Config config;

    vtkNew<vtkRenderer> renderer;
    vtkNew<vtkRenderWindow> window;

    // Glyphs: fixed points, per-frame arrays
    std::vector<std::array<std::uint16_t, 3>> triples;
    vtkNew<vtkPoints> points;
    vtkNew<vtkPolyData> cloud;
    vtkNew<vtkFloatArray> scale_array;
    vtkNew<vtkBitArray> mask_array; // vtkGlyph3DMapper only honours bit array masks
    vtkNew<vtkFloatArray> color_array;
    vtkNew<vtkSphereSource> sphere;
    vtkNew<vtkGlyph3DMapper> glyph_mapper;
    vtkNew<vtkActor> glyph_actor;
    vtkSmartPointer<vtkLookupTable> lut;
    std::array<double, 2> color_range{0, 1};

    // Copy of the last field on the valid points, so glyph styles can be changed afterwards
    bool has_data = false;
    bool data_is_complex = false;
    std::vector<double> real_values;
    std::vector<std::complex<double>> complex_values;
    std::size_t visible = 0;
    double last_vmax = 0;

    // Outline
    vtkSmartPointer<vtkActor> outline_faces, outline_edges;

    // Axes box, rebuilt when the camera moves to another side
    vtkSmartPointer<vtkActor> panes_actor, grid_actor, axis_lines_actor;
    std::vector<vtkSmartPointer<vtkTextActor>> axis_texts;
    std::array<int, 4> axes_layout{-1, -1, -1, -1};
    // Box and every axis text position, to fit the view tightly around them
    std::array<double, 6> axes_bounds{};
    std::vector<Vec3> text_anchors;
    vtkNew<vtkCallbackCommand> camera_observer;

    // Annotations
    std::map<int, std::pair<TextAnnotation, vtkSmartPointer<vtkTextActor>>> texts;
    int next_text_id = 0;
    vtkNew<vtkScalarBarActor> colorbar;
    // 2D elements (texts, colorbar) live on an overlay layer covering the whole window, so the 3D
    // view can be narrowed to leave room for the colorbar
    vtkNew<vtkRenderer> overlay;
    // Clears the whole window, since the 3D renderer may cover only part of it
    vtkNew<vtkRenderer> background;

    Impl(unsigned int n_qubits, Config config) : n_qubits(n_qubits), config(std::move(config)) {
        if (n_qubits == 0 || n_qubits > 65534) {
            throw std::invalid_argument("SymSpacePlot: n_qubits must be between 1 and 65534");
        }
        build_points();

        glyph_mapper->SetInputData(cloud);
        glyph_mapper->SetSourceConnection(sphere->GetOutputPort());
        glyph_mapper->SetScaleArray("scale");
        glyph_mapper->SetScaleModeToScaleByMagnitude();
        glyph_mapper->SetMaskArray("mask");
        glyph_mapper->MaskingOn();
        glyph_mapper->OrientOff();
        glyph_actor->SetMapper(glyph_mapper);
        renderer->AddActor(glyph_actor);

        build_outline();
        window->SetNumberOfLayers(2);
        background->InteractiveOff();
        window->AddRenderer(background); // Rendered first in layer 0
        window->AddRenderer(renderer);
        overlay->SetLayer(1);
        overlay->InteractiveOff();
        window->AddRenderer(overlay);
        overlay->AddViewProp(colorbar);

        // Keep the axes box on the far side of the camera, as matplotlib does, also while interacting
        camera_observer->SetClientData(this);
        camera_observer->SetCallback([](vtkObject*, unsigned long, void *client, void*) {
            static_cast<Impl*>(client)->update_axes_layout(false);
        });
        renderer->AddObserver(vtkCommand::StartEvent, camera_observer);

        apply_output();
        apply_glyph_style();
        apply_outline_style();
        apply_colorbar();
        apply_camera();
    }

    double side() const { return n_qubits; }
    double scale() const { return config.output.scale; }

    void build_points() {
        points->SetDataTypeToFloat();
        sym_space_loop(n_qubits, [&](int m, int n, int k) {
            triples.push_back({static_cast<std::uint16_t>(m), static_cast<std::uint16_t>(n), static_cast<std::uint16_t>(k)});
        });
        const vtkIdType n_points = static_cast<vtkIdType>(triples.size());
        points->SetNumberOfPoints(n_points);
        for (vtkIdType i = 0; i < n_points; i++) {
            points->SetPoint(i, triples[i][0], triples[i][1], triples[i][2]);
        }
        cloud->SetPoints(points);

        scale_array->SetName("scale");
        scale_array->SetNumberOfValues(n_points);
        scale_array->FillValue(0);
        mask_array->SetName("mask");
        mask_array->SetNumberOfValues(n_points);
        std::fill_n(mask_array->GetPointer(0), (n_points + 7) / 8, 0);
        color_array->SetName("color");
        color_array->SetNumberOfValues(n_points);
        color_array->FillValue(0);
        cloud->GetPointData()->AddArray(scale_array);
        cloud->GetPointData()->AddArray(mask_array);
        cloud->GetPointData()->AddArray(color_array);
    }

    // ---- Data -------------------------------------------------------------

    void set_data(SymFieldView const &field) {
        if (field.data == nullptr) {
            throw std::invalid_argument("SymSpacePlot::set_data: empty field");
        }
        if (field.n_qubits != n_qubits) {
            throw std::invalid_argument(std::format("SymSpacePlot::set_data: the field has {} qubits but the plot has {}", field.n_qubits, n_qubits));
        }
        const std::ptrdiff_t n_points = static_cast<std::ptrdiff_t>(triples.size());
        data_is_complex = field.type == SymFieldView::Type::Complex;
        if (data_is_complex) {
            complex_values.resize(n_points);
            real_values.clear();
            real_values.shrink_to_fit();
            #pragma omp parallel for schedule(static)
            for (std::ptrdiff_t i = 0; i < n_points; i++) {
                complex_values[i] = field.at(triples[i][0], triples[i][1], triples[i][2]);
            }
        } else {
            real_values.resize(n_points);
            complex_values.clear();
            complex_values.shrink_to_fit();
            #pragma omp parallel for schedule(static)
            for (std::ptrdiff_t i = 0; i < n_points; i++) {
                real_values[i] = field.at(triples[i][0], triples[i][1], triples[i][2]).real();
            }
        }
        has_data = true;
        update_arrays();
    }

    std::complex<double> value_at(std::ptrdiff_t i) const {
        return data_is_complex ? complex_values[i] : std::complex<double>(real_values[i], 0);
    }

    double component_of(std::complex<double> z) const {
        switch (config.glyphs.component) {
            case Component::Real: return z.real();
            case Component::Imag: return z.imag();
            case Component::Abs:  return std::abs(z);
            case Component::Abs2: return std::norm(z);
        }
        return z.real();
    }

    double radius_fraction(double x) const {
        x = std::clamp(x, 0.0, 1.0);
        switch (config.glyphs.size_by) {
            case SizeBy::Linear: return x;
            case SizeBy::Sqrt:   return std::sqrt(x);
            case SizeBy::Cbrt:   return std::cbrt(x);
            case SizeBy::Log:    return x > 0 ? std::max(0.0, 1 + std::log10(x) / config.glyphs.log_decades) : 0.0;
        }
        return x;
    }

    // Recomputes the scale, mask and colour arrays from the stored field and the glyph style
    void update_arrays() {
        if (!has_data) {
            return;
        }
        GlyphStyle const &style = config.glyphs;
        const std::ptrdiff_t n_points = static_cast<std::ptrdiff_t>(triples.size());

        // Normalization and colour range
        double vmax = 0, vmin_seen = 0;
        if (style.range) {
            vmax = std::max(std::abs(style.range->vmin), std::abs(style.range->vmax));
        } else {
            #pragma omp parallel for reduction(max:vmax) reduction(min:vmin_seen) schedule(static)
            for (std::ptrdiff_t i = 0; i < n_points; i++) {
                const double v = component_of(value_at(i));
                vmax = std::max(vmax, std::abs(v));
                vmin_seen = std::min(vmin_seen, v);
            }
        }
        last_vmax = vmax;
        if (style.color_by == ColorBy::Phase) {
            color_range = {-M_PI, M_PI};
        } else if (style.range) {
            color_range = {style.range->vmin, style.range->vmax};
        } else {
            color_range = {vmin_seen < 0 && !style.nonnegative ? -vmax : 0.0, vmax > 0 ? vmax : 1.0};
        }

        const double cutoff = style.threshold_relative ? style.threshold * vmax : style.threshold;
        float *scales = scale_array->WritePointer(0, n_points);
        float *colors = color_array->WritePointer(0, n_points);
        std::vector<std::uint8_t> shown(n_points);
        std::size_t n_shown = 0;
        #pragma omp parallel for reduction(+:n_shown) schedule(static)
        for (std::ptrdiff_t i = 0; i < n_points; i++) {
            const std::complex<double> z = value_at(i);
            const double v = component_of(z);
            const double a = std::abs(v);
            const bool show = vmax > 0 && a > cutoff;
            shown[i] = show;
            n_shown += show;
            scales[i] = show ? static_cast<float>(style.max_radius * radius_fraction(a / vmax)) : 0.0f;
            colors[i] = static_cast<float>(style.color_by == ColorBy::Phase ? std::arg(z) : v);
        }
        visible = n_shown;

        // Pack the mask, most significant bit first as vtkBitArray stores it
        unsigned char *bits = mask_array->GetPointer(0);
        const std::ptrdiff_t n_bytes = (n_points + 7) / 8;
        #pragma omp parallel for schedule(static)
        for (std::ptrdiff_t b = 0; b < n_bytes; b++) {
            unsigned char byte = 0;
            for (int j = 0; j < 8 && 8 * b + j < n_points; j++) {
                byte |= static_cast<unsigned char>(shown[8 * b + j] << (7 - j));
            }
            bits[b] = byte;
        }

        scale_array->Modified();
        mask_array->Modified();
        color_array->Modified();
        cloud->Modified();
        glyph_mapper->SetScalarRange(color_range[0], color_range[1]);
        lut->SetTableRange(color_range[0], color_range[1]);
    }

    // ---- Styles -----------------------------------------------------------

    void apply_glyph_style() {
        GlyphStyle const &style = config.glyphs;
        int resolution = style.resolution;
        if (resolution <= 0) {
            resolution = n_qubits <= 40 ? 24 : n_qubits <= 120 ? 12 : 8;
        }
        sphere->SetRadius(1.0); // Scaled per point
        sphere->SetThetaResolution(resolution);
        sphere->SetPhiResolution(resolution);

        lut = make_lut(style.color_by == ColorBy::Uniform ? Colormap::uniform(style.color) : style.colormap);
        glyph_mapper->SetLookupTable(lut);
        if (style.color_by == ColorBy::Uniform) {
            glyph_mapper->ScalarVisibilityOff();
        } else {
            glyph_mapper->ScalarVisibilityOn();
            glyph_mapper->SetScalarModeToUsePointFieldData();
            glyph_mapper->SelectColorArray("color");
            glyph_mapper->UseLookupTableScalarRangeOff();
        }
        vtkProperty *property = glyph_actor->GetProperty();
        property->SetColor(style.color.r, style.color.g, style.color.b);
        property->SetOpacity(style.opacity);
        property->SetSpecular(style.specular);
        property->SetSpecularPower(30);
        colorbar->SetLookupTable(lut);
        update_arrays();
    }

    void build_outline() {
        const double L = side();
        vtkNew<vtkPoints> vertices;
        vertices->InsertNextPoint(0, 0, 0);
        vertices->InsertNextPoint(L, L, 0);
        vertices->InsertNextPoint(0, L, L);
        vertices->InsertNextPoint(L, 0, L);

        vtkNew<vtkCellArray> faces;
        const vtkIdType face_ids[4][3] = {{0, 1, 2}, {0, 2, 3}, {0, 1, 3}, {1, 2, 3}};
        for (auto const &f : face_ids) {
            faces->InsertNextCell(3, f);
        }
        vtkNew<vtkPolyData> face_data;
        face_data->SetPoints(vertices);
        face_data->SetPolys(faces);
        outline_faces = make_actor(face_data);

        vtkNew<vtkCellArray> edges;
        const vtkIdType edge_ids[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
        for (auto const &e : edge_ids) {
            edges->InsertNextCell(2, e);
        }
        vtkNew<vtkPolyData> edge_data;
        edge_data->SetPoints(vertices);
        edge_data->SetLines(edges);
        outline_edges = make_actor(edge_data);

        renderer->AddActor(outline_faces);
        renderer->AddActor(outline_edges);
    }

    void apply_outline_style() {
        OutlineStyle const &style = config.outline;
        outline_faces->SetVisibility(style.visible && style.face_opacity > 0);
        outline_edges->SetVisibility(style.visible && style.edge_width > 0);
        vtkProperty *faces = outline_faces->GetProperty();
        faces->SetColor(style.face_color.r, style.face_color.g, style.face_color.b);
        faces->SetOpacity(style.face_opacity);
        faces->LightingOff();
        vtkProperty *edges = outline_edges->GetProperty();
        edges->SetColor(style.edge_color.r, style.edge_color.g, style.edge_color.b);
        edges->SetLineWidth(static_cast<float>(style.edge_width * scale()));
        edges->LightingOff();
    }

    void apply_colorbar() {
        ColorbarStyle const &style = config.colorbar;
        const bool visible = style.visible && config.glyphs.color_by != ColorBy::Uniform;
        colorbar->SetVisibility(visible);
        // Narrow the 3D view so it ends just before the colorbar
        renderer->SetViewport(0, 0, visible ? std::clamp(style.position[0] - 0.01, 0.2, 1.0) : 1.0, 1);
        colorbar->SetTitle(style.title.c_str());
        colorbar->SetNumberOfLabels(style.n_labels);
        colorbar->SetLabelFormat(style.label_format.c_str());
        colorbar->GetPositionCoordinate()->SetCoordinateSystemToNormalizedViewport();
        colorbar->GetPositionCoordinate()->SetValue(style.position[0], style.position[1]);
        colorbar->SetWidth(style.size[0]);
        colorbar->SetHeight(style.size[1]);
        colorbar->UnconstrainedFontSizeOn();
        colorbar->SetBarRatio(0.4);
        apply_text_style(colorbar->GetTitleTextProperty(), style.title_text, scale());
        apply_text_style(colorbar->GetLabelTextProperty(), style.label_text, scale());
        colorbar->GetLabelTextProperty()->SetJustificationToLeft();
    }

    void apply_output() {
        OutputSpec const &out = config.output;
        window->SetOffScreenRendering(out.off_screen);
        window->SetSize(std::max(1, static_cast<int>(std::lround(out.size[0] * out.scale))),
                        std::max(1, static_cast<int>(std::lround(out.size[1] * out.scale))));
        window->SetMultiSamples(out.multisamples);
        window->SetAlphaBitPlanes(1);
        for (vtkRenderer *r : {renderer.Get(), background.Get()}) {
            r->SetBackground(out.background.r, out.background.g, out.background.b);
            r->SetBackgroundAlpha(out.transparent_background ? 0.0 : 1.0);
        }
        // Correct blending of the translucent tetrahedron, panes and spheres
        renderer->SetUseDepthPeeling(true);
        renderer->SetMaximumNumberOfPeels(16);
        renderer->SetOcclusionRatio(0.0);
    }

    // ---- Camera -----------------------------------------------------------

    Vec3 centre() const {
        const double c = 0.5 * side();
        return config.camera.focal_point.value_or(Vec3{c, c, c});
    }

    // Bounds that contain the box and the axis labels, used to fit the view
    std::array<double, 6> view_bounds() const {
        const double L = side();
        const double pad = 0.03 * L;
        if (config.axes.visible) {
            // Text extends past its anchor; pad by a bit more than the label offset scale
            const double text_pad = 0.05 * L;
            return {axes_bounds[0] - text_pad, axes_bounds[1] + text_pad, axes_bounds[2] - text_pad,
                    axes_bounds[3] + text_pad, axes_bounds[4] - text_pad, axes_bounds[5] + text_pad};
        }
        return {-pad, L + pad, -pad, L + pad, -pad, L + pad};
    }

    // Places the camera along dir so the box corners and every axis text anchor fill the 3D viewport,
    // computed exactly in camera coordinates (also for perspective). Centres the view on them, unless
    // a focal point was requested
    void fit_view(Vec3 const &dir) {
        vtkCamera *camera = renderer->GetActiveCamera();
        const double L = side();
        std::vector<Vec3> fit = {{0, 0, 0}, {L, 0, 0}, {0, L, 0}, {L, L, 0}, {0, 0, L}, {L, 0, L}, {0, L, L}, {L, L, L}};
        if (config.axes.visible && config.camera.stable_fit) {
            // Every edge where an axis or its labels could go, whatever the camera direction
            const double o = config.axes.label_offset * L;
            for (double x : {-o, L + o}) {
                for (double y : {-o, L + o}) {
                    for (double z : {0.0, L}) {
                        fit.push_back({x, y, z});
                    }
                }
            }
        } else if (config.axes.visible) {
            fit.insert(fit.end(), text_anchors.begin(), text_anchors.end());
        }
        // Camera basis: right = (-dir) x up, up orthogonalized
        double up_raw[3];
        camera->GetViewUp(up_raw);
        auto cross = [](Vec3 const &a, Vec3 const &b) { return Vec3{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; };
        auto dot = [](Vec3 const &a, Vec3 const &b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
        auto normalized = [&](Vec3 v) { const double n = std::sqrt(dot(v, v)); return Vec3{v[0] / n, v[1] / n, v[2] / n}; };
        const Vec3 back{-dir[0], -dir[1], -dir[2]};
        const Vec3 right = normalized(cross(back, {up_raw[0], up_raw[1], up_raw[2]}));
        const Vec3 up = cross(right, back);

        Vec3 focal = centre();
        double umin = 1e300, umax = -1e300, vmin = 1e300, vmax = -1e300;
        for (Vec3 const &p : fit) {
            const Vec3 q{p[0] - focal[0], p[1] - focal[1], p[2] - focal[2]};
            umin = std::min(umin, dot(q, right)); umax = std::max(umax, dot(q, right));
            vmin = std::min(vmin, dot(q, up));    vmax = std::max(vmax, dot(q, up));
        }
        double cu = 0, cv = 0;
        if (!config.camera.focal_point) {
            cu = 0.5 * (umin + umax);
            cv = 0.5 * (vmin + vmax);
            for (int i = 0; i < 3; i++) {
                focal[i] += cu * right[i] + cv * up[i];
            }
        }

        double viewport[4];
        renderer->GetViewport(viewport);
        OutputSpec const &out = config.output;
        const double aspect = (out.size[0] * (viewport[2] - viewport[0])) / (out.size[1] * (viewport[3] - viewport[1]));
        // Room for the text extents around their anchors
        const double pad = config.axes.visible ? 1.06 : 1.03;

        camera->SetFocalPoint(focal.data());
        if (config.camera.parallel) {
            double half = 0;
            for (Vec3 const &p : fit) {
                const Vec3 q{p[0] - focal[0], p[1] - focal[1], p[2] - focal[2]};
                half = std::max({half, std::abs(dot(q, up)) * pad, std::abs(dot(q, right)) * pad / aspect});
            }
            camera->SetParallelScale(half);
            const double distance = 3 * L;
            camera->SetPosition(focal[0] + distance * dir[0], focal[1] + distance * dir[1], focal[2] + distance * dir[2]);
        } else {
            // A point at depth w towards the camera is inside the frustum if its offset from the axis is at
            // most tan(angle / 2) (D - w), where D is the camera distance to the focal point
            const double t = std::tan(0.5 * config.camera.view_angle * M_PI / 180);
            double distance = 0;
            for (Vec3 const &p : fit) {
                const Vec3 q{p[0] - focal[0], p[1] - focal[1], p[2] - focal[2]};
                const double w = dot(q, dir);
                distance = std::max({distance, w + std::abs(dot(q, up)) * pad / t, w + std::abs(dot(q, right)) * pad / (t * aspect)});
            }
            camera->SetPosition(focal[0] + distance * dir[0], focal[1] + distance * dir[1], focal[2] + distance * dir[2]);
        }
    }

    void apply_camera() {
        CameraSpec const &spec = config.camera;
        const double elev = spec.elevation * M_PI / 180, azim = spec.azimuth * M_PI / 180;
        const Vec3 dir{std::cos(elev) * std::cos(azim), std::cos(elev) * std::sin(azim), std::sin(elev)};
        const Vec3 focal = centre();

        vtkCamera *camera = renderer->GetActiveCamera();
        camera->SetParallelProjection(spec.parallel);
        camera->SetViewAngle(spec.view_angle);
        // The position is set directly: rotating VTK's default camera (looking down -z) would make the
        // k axis parallel to the view direction and leave the camera degenerate
        camera->SetFocalPoint(focal.data());
        camera->SetPosition(focal[0] + dir[0], focal[1] + dir[1], focal[2] + dir[2]);
        camera->SetViewUp(std::abs(std::sin(elev)) > 0.9999 ? Vec3{-std::cos(azim), -std::sin(azim), 0}.data() : Vec3{0, 0, 1}.data());

        update_axes_layout(true);
        fit_view(dir);
        camera->Zoom(spec.zoom);
        const auto bounds = view_bounds();
        renderer->ResetCameraClippingRange(bounds.data());
    }

    // ---- Axes -------------------------------------------------------------

    void clear_axes() {
        for (auto *actor : {panes_actor.Get(), grid_actor.Get(), axis_lines_actor.Get()}) {
            if (actor != nullptr) {
                renderer->RemoveActor(actor);
            }
        }
        panes_actor = grid_actor = axis_lines_actor = nullptr;
        for (auto &text : axis_texts) {
            renderer->RemoveViewProp(text);
        }
        axis_texts.clear();
    }

    // Chooses the far panes and near edges from the camera direction, and rebuilds the axes if they
    // changed (or always, if force)
    void update_axes_layout(bool force) {
        AxesStyle const &style = config.axes;
        if (!style.visible) {
            if (!axis_texts.empty() || panes_actor) {
                clear_axes();
            }
            axes_layout = {-1, -1, -1, -1};
            return;
        }
        vtkCamera *camera = renderer->GetActiveCamera();
        double position[3], focal[3];
        camera->GetPosition(position);
        camera->GetFocalPoint(focal);
        const Vec3 d{position[0] - focal[0], position[1] - focal[1], position[2] - focal[2]};

        // Far side of each axis (where its pane goes); the near side is the opposite
        const int x_far = d[0] > 0 ? 0 : 1, y_far = d[1] > 0 ? 0 : 1, z_far = d[2] > 0 ? 0 : 1;
        // Vertical axis on one of the two side corners: (x near, y far) or (x far, y near)
        // Corner 0 is (x near, y far), corner 1 is (x far, y near). Auto and Right take the one further
        // right on screen; screen right = view direction x up = (-d) x z
        const Vec3 right{-d[1], d[0], 0};
        const double L = side(), c = 0.5 * L;
        const Vec3 corner_a{(1 - x_far) * L - c, y_far * L - c, 0}, corner_b{x_far * L - c, (1 - y_far) * L - c, 0};
        const double sa = corner_a[0] * right[0] + corner_a[1] * right[1];
        const double sb = corner_b[0] * right[0] + corner_b[1] * right[1];
        const bool want_left = style.z_axis_side == ZAxisSide::Left;
        const int z_corner = (sa > sb) != want_left ? 0 : 1;
        const std::array<int, 4> layout{x_far, y_far, z_far, z_corner};
        if (!force && layout == axes_layout) {
            return;
        }
        axes_layout = layout;
        build_axes(x_far, y_far, z_far, z_corner);
    }

    void build_axes(int x_far, int y_far, int z_far, int z_corner) {
        clear_axes();
        AxesStyle const &style = config.axes;
        const double L = side(), c = 0.5 * L, s = scale();
        axes_bounds = {0, L, 0, L, 0, L};
        text_anchors.clear();
        auto extend_bounds = [&](Vec3 const &p) {
            for (int i = 0; i < 3; i++) {
                axes_bounds[2 * i] = std::min(axes_bounds[2 * i], p[i]);
                axes_bounds[2 * i + 1] = std::max(axes_bounds[2 * i + 1], p[i]);
            }
        };
        std::array<std::vector<double>, 3> ticks;
        for (int a = 0; a < 3; a++) {
            ticks[a] = style.ticks[a].empty() ? auto_ticks(L) : style.ticks[a];
        }
        const double xf = x_far * L, yf = y_far * L, zf = z_far * L;
        const double xn = L - xf, yn = L - yf;

        // Panes, pushed slightly outwards so the grid lines on them never z-fight
        if (style.panes) {
            const double eps = 0.002 * L;
            const double px = xf + (x_far ? eps : -eps), py = yf + (y_far ? eps : -eps), pz = zf + (z_far ? eps : -eps);
            vtkNew<vtkPoints> pts;
            vtkNew<vtkCellArray> quads;
            auto add_quad = [&](Vec3 a, Vec3 b, Vec3 c2, Vec3 d2) {
                vtkIdType ids[4];
                ids[0] = pts->InsertNextPoint(a.data());
                ids[1] = pts->InsertNextPoint(b.data());
                ids[2] = pts->InsertNextPoint(c2.data());
                ids[3] = pts->InsertNextPoint(d2.data());
                quads->InsertNextCell(4, ids);
            };
            add_quad({px, 0, 0}, {px, L, 0}, {px, L, L}, {px, 0, L});
            add_quad({0, py, 0}, {L, py, 0}, {L, py, L}, {0, py, L});
            add_quad({0, 0, pz}, {L, 0, pz}, {L, L, pz}, {0, L, pz});
            vtkNew<vtkPolyData> data;
            data->SetPoints(pts);
            data->SetPolys(quads);
            panes_actor = make_actor(data);
            vtkProperty *p = panes_actor->GetProperty();
            p->SetColor(style.pane_color.r, style.pane_color.g, style.pane_color.b);
            p->SetOpacity(style.pane_opacity);
            p->LightingOff();
            renderer->AddActor(panes_actor);
        }

        // Grid lines at the ticks of the two in-plane axes of each pane
        if (style.grid) {
            vtkNew<vtkPoints> pts;
            vtkNew<vtkCellArray> lines;
            for (double t : ticks[2]) { // z ticks on the x and y panes
                add_segment(pts, lines, {xf, 0, t}, {xf, L, t});
                add_segment(pts, lines, {0, yf, t}, {L, yf, t});
            }
            for (double t : ticks[1]) { // y ticks on the x and z panes
                add_segment(pts, lines, {xf, t, 0}, {xf, t, L});
                add_segment(pts, lines, {0, t, zf}, {L, t, zf});
            }
            for (double t : ticks[0]) { // x ticks on the y and z panes
                add_segment(pts, lines, {t, yf, 0}, {t, yf, L});
                add_segment(pts, lines, {t, 0, zf}, {t, L, zf});
            }
            vtkNew<vtkPolyData> data;
            data->SetPoints(pts);
            data->SetLines(lines);
            grid_actor = make_actor(data);
            vtkProperty *p = grid_actor->GetProperty();
            p->SetColor(style.grid_color.r, style.grid_color.g, style.grid_color.b);
            p->SetLineWidth(static_cast<float>(style.grid_width * s));
            p->LightingOff();
            renderer->AddActor(grid_actor);
        }

        // Axis edges, ticks and labels. Each axis: start and end of its edge, and the outward direction
        const double zc_x = z_corner == 0 ? xn : xf, zc_y = z_corner == 0 ? yf : yn;
        const double inv_sqrt2 = 1 / std::sqrt(2.0);
        struct AxisGeometry { Vec3 start, end, out; };
        const std::array<AxisGeometry, 3> axes{{
            {{0, yn, zf}, {L, yn, zf}, {0, yn > c ? 1.0 : -1.0, 0}},
            {{xn, 0, zf}, {xn, L, zf}, {xn > c ? 1.0 : -1.0, 0, 0}},
            {{zc_x, zc_y, 0}, {zc_x, zc_y, L}, {(zc_x > c ? 1 : -1) * inv_sqrt2, (zc_y > c ? 1 : -1) * inv_sqrt2, 0}},
        }};

        vtkNew<vtkPoints> pts;
        vtkNew<vtkCellArray> lines;
        auto add_text = [&](std::string const &text, Vec3 const &position, TextStyle const &text_style) {
            extend_bounds(position);
            text_anchors.push_back(position);
            // 2D text anchored at a world position: drawn pixel-aligned on top of the scene, as in matplotlib
            auto actor = vtkSmartPointer<vtkTextActor>::New();
            actor->SetInput(text.c_str());
            actor->GetPositionCoordinate()->SetCoordinateSystemToWorld();
            actor->GetPositionCoordinate()->SetValue(position[0], position[1], position[2]);
            apply_text_style(actor->GetTextProperty(), text_style, s);
            actor->GetTextProperty()->SetJustificationToCentered();
            actor->GetTextProperty()->SetVerticalJustificationToCentered();
            renderer->AddViewProp(actor);
            axis_texts.push_back(actor);
        };
        for (int a = 0; a < 3; a++) {
            AxisGeometry const &g = axes[a];
            add_segment(pts, lines, g.start, g.end);
            for (double t : ticks[a]) {
                if (t < -1e-9 || t > L + 1e-9) {
                    continue;
                }
                Vec3 p = g.start;
                p[a] = t;
                Vec3 tick_end = p, label = p;
                for (int i = 0; i < 3; i++) {
                    tick_end[i] += g.out[i] * style.tick_length * L;
                    label[i] += g.out[i] * style.tick_label_offset * L;
                }
                add_segment(pts, lines, p, tick_end);
                add_text(format_tick(style.tick_format, t), label, style.tick_text);
            }
            if (!style.labels[a].empty()) {
                Vec3 label = g.start;
                label[a] = 0.5 * L;
                for (int i = 0; i < 3; i++) {
                    label[i] += g.out[i] * style.label_offset * L;
                }
                add_text(style.labels[a], label, style.label_text);
            }
        }
        vtkNew<vtkPolyData> data;
        data->SetPoints(pts);
        data->SetLines(lines);
        axis_lines_actor = make_actor(data);
        vtkProperty *p = axis_lines_actor->GetProperty();
        p->SetColor(style.line_color.r, style.line_color.g, style.line_color.b);
        p->SetLineWidth(static_cast<float>(style.line_width * s));
        p->LightingOff();
        renderer->AddActor(axis_lines_actor);
    }

    // ---- Text -------------------------------------------------------------

    void apply_text(TextAnnotation const &annotation, vtkTextActor *actor) {
        actor->SetInput(annotation.text.c_str());
        actor->GetPositionCoordinate()->SetCoordinateSystemToNormalizedViewport();
        actor->GetPositionCoordinate()->SetValue(annotation.position[0], annotation.position[1]);
        vtkTextProperty *property = actor->GetTextProperty();
        apply_text_style(property, annotation.style, scale());
        using Align = TextAnnotation::Align;
        switch (annotation.horizontal) {
            case Align::Start:  property->SetJustificationToLeft(); break;
            case Align::Center: property->SetJustificationToCentered(); break;
            case Align::End:    property->SetJustificationToRight(); break;
        }
        switch (annotation.vertical) {
            case Align::Start:  property->SetVerticalJustificationToBottom(); break;
            case Align::Center: property->SetVerticalJustificationToCentered(); break;
            case Align::End:    property->SetVerticalJustificationToTop(); break;
        }
    }

    void reapply_texts() {
        for (auto &[id, entry] : texts) {
            apply_text(entry.first, entry.second);
        }
    }
};

// ---------------------------------------------------------------------------
// Public interface
// ---------------------------------------------------------------------------

SymSpacePlot::SymSpacePlot(unsigned int n_qubits, Config config) : impl(std::make_unique<Impl>(n_qubits, std::move(config))) {}
SymSpacePlot::~SymSpacePlot() = default;
SymSpacePlot::SymSpacePlot(SymSpacePlot &&) noexcept = default;
SymSpacePlot& SymSpacePlot::operator=(SymSpacePlot &&) noexcept = default;

void SymSpacePlot::set_data(SymFieldView field) {
    impl->set_data(field);
}

void SymSpacePlot::set_glyph_style(GlyphStyle style) {
    impl->config.glyphs = std::move(style);
    impl->apply_glyph_style();
    impl->apply_colorbar();
    impl->apply_camera(); // The colorbar may have appeared or disappeared, changing the 3D viewport
}

void SymSpacePlot::set_axes_style(AxesStyle style) {
    impl->config.axes = std::move(style);
    impl->apply_camera(); // The label offsets change the framing
}

void SymSpacePlot::set_outline_style(OutlineStyle style) {
    impl->config.outline = std::move(style);
    impl->apply_outline_style();
}

void SymSpacePlot::set_camera(CameraSpec camera) {
    impl->config.camera = std::move(camera);
    impl->apply_camera();
}

void SymSpacePlot::set_colorbar_style(ColorbarStyle style) {
    impl->config.colorbar = std::move(style);
    impl->apply_colorbar();
    impl->apply_camera();
}

void SymSpacePlot::set_output(OutputSpec output) {
    impl->config.output = std::move(output);
    impl->apply_output();
    // Font sizes and line widths depend on the output scale
    impl->apply_outline_style();
    impl->apply_colorbar();
    impl->reapply_texts();
    impl->apply_camera();
}

SymSpacePlot::Config const& SymSpacePlot::config() const {
    return impl->config;
}

int SymSpacePlot::add_text(TextAnnotation annotation) {
    auto actor = vtkSmartPointer<vtkTextActor>::New();
    impl->apply_text(annotation, actor);
    impl->overlay->AddViewProp(actor);
    const int id = impl->next_text_id++;
    impl->texts.emplace(id, std::make_pair(std::move(annotation), actor));
    return id;
}

void SymSpacePlot::set_text(int id, std::string text) {
    auto it = impl->texts.find(id);
    if (it == impl->texts.end()) {
        throw std::out_of_range(std::format("SymSpacePlot::set_text: no text with id {}", id));
    }
    it->second.first.text = std::move(text);
    it->second.second->SetInput(it->second.first.text.c_str());
}

void SymSpacePlot::remove_text(int id) {
    auto it = impl->texts.find(id);
    if (it != impl->texts.end()) {
        impl->overlay->RemoveViewProp(it->second.second);
        impl->texts.erase(it);
    }
}

void SymSpacePlot::render() {
    impl->window->Render();
}

void SymSpacePlot::save_png(std::string const &path) {
    render();
    vtkNew<vtkWindowToImageFilter> grab;
    grab->SetInput(impl->window);
    if (impl->config.output.transparent_background) {
        grab->SetInputBufferTypeToRGBA();
    } else {
        grab->SetInputBufferTypeToRGB();
    }
    grab->ReadFrontBufferOff();
    grab->Update();
    vtkNew<vtkPNGWriter> writer;
    writer->SetFileName(path.c_str());
    writer->SetInputConnection(grab->GetOutputPort());
    writer->Write();
    if (writer->GetErrorCode() != 0) {
        throw std::runtime_error("SymSpacePlot::save_png: could not write " + path);
    }
}

void SymSpacePlot::show() {
    vtkRenderWindow *window = impl->window;
    const bool was_off_screen = window->GetOffScreenRendering();
    window->SetOffScreenRendering(false);
    window->SetShowWindow(true);
    vtkNew<vtkRenderWindowInteractor> interactor;
    vtkNew<vtkInteractorStyleTrackballCamera> style;
    interactor->SetInteractorStyle(style);
    interactor->SetRenderWindow(window);
    interactor->Initialize();
    window->Render();
    interactor->Start();
    interactor->TerminateApp();
    window->SetShowWindow(!was_off_screen);
    window->SetOffScreenRendering(was_off_screen);
}

unsigned int SymSpacePlot::n_qubits() const { return impl->n_qubits; }
std::size_t SymSpacePlot::n_points() const { return impl->triples.size(); }
std::size_t SymSpacePlot::n_visible() const { return impl->visible; }
double SymSpacePlot::vmax() const { return impl->last_vmax; }
void* SymSpacePlot::vtk_render_window() { return impl->window.Get(); }

} // namespace symplot
