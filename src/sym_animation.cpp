#include "sym_animation.h"

#include<csignal>
#include<cstdio>
#include<cstdlib>
#include<filesystem>
#include<format>
#include<iostream>
#include<stdexcept>
#include<vector>

#include<vtkImageData.h>
#include<vtkNew.h>
#include<vtkPNGWriter.h>
#include<vtkRenderWindow.h>
#include<vtkWindowToImageFilter.h>

namespace symplot {

namespace {

// Quotes a string for the POSIX shell
std::string shell_quote(std::string const &s) {
    std::string quoted = "'";
    for (char c : s) {
        if (c == '\'') {
            quoted += "'\\''";
        } else {
            quoted += c;
        }
    }
    return quoted + "'";
}

bool can_run_ffmpeg(std::string const &ffmpeg) {
    return std::system((shell_quote(ffmpeg) + " -version >/dev/null 2>&1").c_str()) == 0;
}

std::string lower_extension(std::string const &path) {
    std::string ext = std::filesystem::path(path).extension().string();
    for (char &c : ext) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return ext;
}

// ffmpeg output options for the extension of path
std::string ffmpeg_output_args(std::string const &path, AnimationSpec const &spec) {
    const std::string ext = lower_extension(path);
    std::string args;
    if (ext == ".gif") {
        args = "-vf 'split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4' -loop 0";
    } else if (ext == ".webm") {
        args = std::format("-c:v {} -crf {} -b:v 0 -pix_fmt yuv420p -vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2'",
                           spec.codec.empty() ? "libvpx-vp9" : spec.codec, spec.crf);
    } else if (ext == ".mp4" || ext == ".mkv" || ext == ".mov" || ext == ".m4v") {
        // yuv420p needs even dimensions; pad by one pixel if needed
        args = std::format("-c:v {} -preset {} -crf {} -pix_fmt yuv420p -vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2'",
                           spec.codec.empty() ? "libx264" : spec.codec, shell_quote(spec.preset), spec.crf);
        if (ext != ".mkv") {
            args += " -movflags +faststart";
        }
    } else if (!spec.codec.empty()) {
        args = "-c:v " + shell_quote(spec.codec);
    }
    if (!spec.extra_args.empty()) {
        args += " " + spec.extra_args;
    }
    return args;
}

} // namespace

struct Animator::Impl {
    SymSpacePlot *plot;
    std::string path;
    AnimationSpec spec;
    AnimationSpec::Backend backend;
    vtkRenderWindow *window;
    vtkNew<vtkWindowToImageFilter> grab;
    int width = 0, height = 0;
    int frames = 0;
    bool finished = false;

    // FFmpeg backend
    std::FILE *pipe = nullptr;
    void (*previous_sigpipe)(int) = SIG_DFL;
    std::vector<unsigned char> row_buffer;

    // PNG backend
    std::string png_pattern;

    Impl(SymSpacePlot &plot, std::string path_, AnimationSpec spec_)
        : plot(&plot), path(std::move(path_)), spec(std::move(spec_)),
          window(static_cast<vtkRenderWindow*>(plot.vtk_render_window())) {
        if (!(spec.fps > 0)) {
            throw std::invalid_argument("Animator: fps must be positive");
        }
        backend = spec.backend;
        if (backend == AnimationSpec::Backend::Auto) {
            if (can_run_ffmpeg(spec.ffmpeg)) {
                backend = AnimationSpec::Backend::FFmpeg;
            } else {
                backend = AnimationSpec::Backend::PNGSequence;
                path = (std::filesystem::path(path).replace_extension("").string()) + "_frames";
                std::cerr << "Animator: ffmpeg not found, saving the frames as PNGs in " << path << std::endl;
            }
        }

        plot.render();
        grab->SetInput(window);
        grab->SetInputBufferTypeToRGB();
        grab->ReadFrontBufferOff();
        grab->ShouldRerenderOff(); // add_frame renders explicitly
        int const *size = window->GetSize();
        width = size[0];
        height = size[1];

        if (backend == AnimationSpec::Backend::FFmpeg) {
            open_ffmpeg();
        } else {
            open_png_sequence();
        }
    }

    void open_ffmpeg() {
        if (!can_run_ffmpeg(spec.ffmpeg)) {
            throw std::runtime_error("Animator: could not run " + spec.ffmpeg);
        }
        const std::filesystem::path parent = std::filesystem::path(path).parent_path();
        if (!parent.empty()) {
            std::filesystem::create_directories(parent);
        }
        const std::string command = std::format(
            "{} -hide_banner -loglevel error -y -f rawvideo -pix_fmt rgb24 -s {}x{} -framerate {} -i - {} {}",
            shell_quote(spec.ffmpeg), width, height, spec.fps, ffmpeg_output_args(path, spec), shell_quote(path));
        // A crashed ffmpeg must surface as an error, not kill this process with SIGPIPE
        previous_sigpipe = std::signal(SIGPIPE, SIG_IGN);
        pipe = popen(command.c_str(), "w");
        if (pipe == nullptr) {
            std::signal(SIGPIPE, previous_sigpipe);
            throw std::runtime_error("Animator: could not start ffmpeg: " + command);
        }
        row_buffer.resize(static_cast<std::size_t>(width) * 3);
    }

    void open_png_sequence() {
        if (path.find('%') != std::string::npos) {
            png_pattern = path;
            const std::filesystem::path parent = std::filesystem::path(path).parent_path();
            if (!parent.empty()) {
                std::filesystem::create_directories(parent);
            }
        } else {
            std::filesystem::create_directories(path);
            png_pattern = (std::filesystem::path(path) / "frame_%05d.png").string();
        }
    }

    void add_frame(int repeat) {
        if (finished) {
            throw std::logic_error("Animator::add_frame: the animation was already finished");
        }
        if (repeat <= 0) {
            return;
        }
        plot->render();
        int const *size = window->GetSize();
        if (size[0] != width || size[1] != height) {
            throw std::logic_error(std::format("Animator::add_frame: the window size changed from {}x{} to {}x{}", width, height, size[0], size[1]));
        }
        grab->Modified();
        grab->Update();
        vtkImageData *image = grab->GetOutput();
        auto const *pixels = static_cast<unsigned char const*>(image->GetScalarPointer());

        for (int r = 0; r < repeat; r++) {
            if (backend == AnimationSpec::Backend::FFmpeg) {
                // VTK images start at the bottom row; video frames at the top
                const std::size_t row_bytes = static_cast<std::size_t>(width) * 3;
                for (int y = height - 1; y >= 0; y--) {
                    if (std::fwrite(pixels + y * row_bytes, 1, row_bytes, pipe) != row_bytes) {
                        throw std::runtime_error("Animator: ffmpeg stopped accepting frames (see its error above)");
                    }
                }
            } else {
                char name[4096];
                std::snprintf(name, sizeof(name), png_pattern.c_str(), frames);
                vtkNew<vtkPNGWriter> writer;
                writer->SetFileName(name);
                writer->SetInputData(image);
                writer->Write();
                if (writer->GetErrorCode() != 0) {
                    throw std::runtime_error(std::string("Animator: could not write ") + name);
                }
            }
            frames++;
        }
    }

    // Returns ffmpeg's exit status (0 for the PNG backend)
    int close() {
        if (finished) {
            return 0;
        }
        finished = true;
        int status = 0;
        if (pipe != nullptr) {
            status = pclose(pipe);
            pipe = nullptr;
            std::signal(SIGPIPE, previous_sigpipe);
        }
        return status;
    }
};

Animator::Animator(SymSpacePlot &plot, std::string path, AnimationSpec spec)
    : impl(std::make_unique<Impl>(plot, std::move(path), std::move(spec))) {}

Animator::~Animator() {
    if (impl && !impl->finished) {
        const int status = impl->close();
        if (status != 0) {
            std::cerr << "Animator: ffmpeg failed while writing " << impl->path << std::endl;
        }
    }
}

Animator::Animator(Animator &&) noexcept = default;
Animator& Animator::operator=(Animator &&) noexcept = default;

void Animator::add_frame(int repeat) {
    impl->add_frame(repeat);
}

void Animator::finish() {
    if (impl->close() != 0) {
        throw std::runtime_error("Animator: ffmpeg failed while writing " + impl->path);
    }
}

int Animator::n_frames() const { return impl->frames; }
std::string const& Animator::path() const { return impl->path; }
AnimationSpec::Backend Animator::backend() const { return impl->backend; }

CameraSpec interpolate(CameraSpec const &a, CameraSpec const &b, double t) {
    auto lerp = [t](double x, double y) { return x + t * (y - x); };
    CameraSpec c = t < 0.5 ? a : b;
    c.elevation = lerp(a.elevation, b.elevation);
    c.azimuth = lerp(a.azimuth, b.azimuth);
    c.zoom = lerp(a.zoom, b.zoom);
    c.view_angle = lerp(a.view_angle, b.view_angle);
    if (a.focal_point && b.focal_point) {
        c.focal_point = std::array<double, 3>{lerp((*a.focal_point)[0], (*b.focal_point)[0]),
                                              lerp((*a.focal_point)[1], (*b.focal_point)[1]),
                                              lerp((*a.focal_point)[2], (*b.focal_point)[2])};
    }
    return c;
}

} // namespace symplot
