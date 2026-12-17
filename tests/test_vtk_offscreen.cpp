// Smoke test for the VTK visualization stack: renders one glyph per valid (m, n, k) triple of the
// symmetric space off-screen, using GPU instancing (vtkGlyph3DMapper) with a per-point scale array and
// a mask array, and saves the result as a PNG. Checks that the image is not blank and reports timings.
// Usage: test_vtk_offscreen [n_qubits = 40] [output.png = test_vtk_offscreen.png] [frames = 10]
#include<chrono>
#include<cmath>
#include<cstdlib>
#include<iostream>
#include<string>

#include<sym_space.h>

#include<vtkActor.h>
#include<vtkBitArray.h>
#include<vtkCamera.h>
#include<vtkFloatArray.h>
#include<vtkGlyph3DMapper.h>
#include<vtkImageData.h>
#include<vtkNew.h>
#include<vtkPNGWriter.h>
#include<vtkPointData.h>
#include<vtkPoints.h>
#include<vtkPolyData.h>
#include<vtkProperty.h>
#include<vtkRenderWindow.h>
#include<vtkRenderer.h>
#include<vtkSphereSource.h>
#include<vtkVersion.h>
#include<vtkWindowToImageFilter.h>

using clock_type = std::chrono::steady_clock;

static double ms_since(clock_type::time_point start) {
    return std::chrono::duration<double, std::milli>(clock_type::now() - start).count();
}

// Smooth test field on the symmetric space: a Gaussian bump around the centre of the tetrahedron, moving with t
static float test_field(int m, int n, int k, unsigned int n_qubits, double t) {
    const double c = 0.5 * n_qubits, w = 0.2 * n_qubits;
    const double dm = m - c - 0.15 * n_qubits * std::cos(t), dn = n - c - 0.15 * n_qubits * std::sin(t), dk = k - c;
    return static_cast<float>(std::exp(-(dm * dm + dn * dn + dk * dk) / (2 * w * w)));
}

int main(int argc, char** argv) {
    const unsigned int n_qubits = argc > 1 ? std::stoul(argv[1]) : 40;
    const std::string out_path = argc > 2 ? argv[2] : "test_vtk_offscreen.png";
    const int n_frames = argc > 3 ? std::stoi(argv[3]) : 10;
    const float threshold = 0.15f;
    const double max_radius = std::sqrt(2.0) / 2; // Nearest valid neighbours are sqrt(2) apart

    std::cout << "VTK " << vtkVersion::GetVTKVersion() << ", n_qubits = " << n_qubits << std::endl;

    // Fixed geometry: every valid triple of the symmetric space, built once
    auto t0 = clock_type::now();
    vtkNew<vtkPoints> points;
    points->SetDataTypeToFloat();
    sym_space_loop(n_qubits, [&](int m, int n, int k) { points->InsertNextPoint(m, n, k); });
    const vtkIdType n_points = points->GetNumberOfPoints();

    vtkNew<vtkFloatArray> scale;
    scale->SetName("scale");
    scale->SetNumberOfValues(n_points);
    // vtkGlyph3DMapper only honours masks stored as vtkBitArray; other array types are silently ignored
    vtkNew<vtkBitArray> mask;
    mask->SetName("mask");
    mask->SetNumberOfValues(n_points);

    // Per-frame data: only the scale and mask arrays change
    auto fill_frame = [&](double t, float frame_threshold) {
        vtkIdType id = 0, visible = 0;
        sym_space_loop(n_qubits, [&](int m, int n, int k) {
            const float v = test_field(m, n, k, n_qubits, t);
            scale->SetValue(id, static_cast<float>(max_radius * std::cbrt(v)));
            const bool show = v > frame_threshold;
            mask->SetValue(id, show);
            visible += show;
            ++id;
        });
        scale->Modified();
        mask->Modified();
        return visible;
    };
    vtkIdType visible = fill_frame(0, threshold);

    vtkNew<vtkPolyData> cloud;
    cloud->SetPoints(points);
    cloud->GetPointData()->AddArray(scale);
    cloud->GetPointData()->AddArray(mask);
    std::cout << "Valid points: " << n_points << ", visible: " << visible
              << " (built in " << ms_since(t0) << " ms)" << std::endl;

    vtkNew<vtkSphereSource> sphere;
    sphere->SetRadius(1.0); // Scaled per point
    const int resolution = n_qubits > 100 ? 8 : 16;
    sphere->SetThetaResolution(resolution);
    sphere->SetPhiResolution(resolution);

    vtkNew<vtkGlyph3DMapper> mapper;
    mapper->SetInputData(cloud);
    mapper->SetSourceConnection(sphere->GetOutputPort());
    mapper->SetScaleArray("scale");
    mapper->SetScaleModeToScaleByMagnitude();
    mapper->SetMaskArray("mask");
    mapper->MaskingOn();
    mapper->OrientOff();
    mapper->ScalarVisibilityOff();

    vtkNew<vtkActor> actor;
    actor->SetMapper(mapper);
    actor->GetProperty()->SetColor(0.2, 0.35, 0.85);

    vtkNew<vtkRenderer> renderer;
    renderer->AddActor(actor);
    renderer->SetBackground(1, 1, 1);

    vtkNew<vtkRenderWindow> window;
    window->SetOffScreenRendering(1);
    window->SetSize(1200, 900);
    window->AddRenderer(renderer);

    // Same view as matplotlib's view_init(elev=25, azim=125): the camera looks at the centre of the cube
    // from the direction (cos(elev) cos(azim), cos(elev) sin(azim), sin(elev)), with z up.
    // The position is set explicitly; rotating the default camera (which looks down -z) would make z
    // parallel to the view direction and leave the camera degenerate
    const double elev = 25 * M_PI / 180, azim = 125 * M_PI / 180, c = 0.5 * n_qubits;
    vtkCamera* camera = renderer->GetActiveCamera();
    camera->SetFocalPoint(c, c, c);
    camera->SetPosition(c + std::cos(elev) * std::cos(azim), c + std::cos(elev) * std::sin(azim), c + std::sin(elev));
    camera->SetViewUp(0, 0, 1);
    renderer->ResetCamera(0, n_qubits, 0, n_qubits, 0, n_qubits); // Keeps the direction, fits the distance

    t0 = clock_type::now();
    window->Render();
    std::cout << "Render window: " << window->GetClassName() << ", first render " << ms_since(t0) << " ms" << std::endl;

    // Animation-style updates: change the arrays in place and re-render
    t0 = clock_type::now();
    for (int f = 1; f <= n_frames; f++) {
        fill_frame(2 * M_PI * f / n_frames, threshold);
        window->Render();
    }
    if (n_frames > 0) {
        std::cout << "Per frame (update + render): " << ms_since(t0) / n_frames << " ms" << std::endl;
    }

    vtkNew<vtkWindowToImageFilter> grab;
    grab->SetInput(window);
    grab->SetInputBufferTypeToRGB();
    grab->ReadFrontBufferOff();

    // Fraction of pixels that are not the white background
    auto drawn_fraction = [&]() {
        grab->Modified();
        grab->Update();
        vtkImageData* image = grab->GetOutput();
        auto* pixels = static_cast<unsigned char*>(image->GetScalarPointer());
        const int* dims = image->GetDimensions();
        const long long n_pixels = static_cast<long long>(dims[0]) * dims[1];
        long long drawn = 0;
        for (long long p = 0; p < n_pixels; p++) {
            drawn += !(pixels[3 * p] == 255 && pixels[3 * p + 1] == 255 && pixels[3 * p + 2] == 255);
        }
        return static_cast<double>(drawn) / n_pixels;
    };

    const double fraction = drawn_fraction();
    vtkNew<vtkPNGWriter> writer;
    writer->SetFileName(out_path.c_str());
    writer->SetInputConnection(grab->GetOutputPort());
    writer->Write();
    std::cout << "Saved " << out_path << ", drawn pixels: " << 100 * fraction << "%" << std::endl;
    if (fraction < 0.01) {
        std::cout << "FAILED: image is blank" << std::endl;
        return EXIT_FAILURE;
    }

    // Masking check: with every point masked out the image must be blank
    fill_frame(0, 2.0f);
    window->Render();
    const double masked_fraction = drawn_fraction();
    std::cout << "Drawn pixels with every point masked: " << 100 * masked_fraction << "%" << std::endl;
    if (masked_fraction > 0) {
        std::cout << "FAILED: masked points are still drawn" << std::endl;
        return EXIT_FAILURE;
    }
    std::cout << "All checks passed" << std::endl;
    return EXIT_SUCCESS;
}
