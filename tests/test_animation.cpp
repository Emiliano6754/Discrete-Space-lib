// Checks Animator (sym_animation.h): writes a short animation of a moving field as MP4 (H.264), GIF and
// a PNG sequence, and verifies the frame counts and sizes with ffprobe, including an odd window size
// (padded to even for yuv420p). Also checks camera interpolation and the error cases.
// Usage: test_animation [output directory = .]
#include<cmath>
#include<cstdio>
#include<cstdlib>
#include<filesystem>
#include<format>
#include<iostream>
#include<stdexcept>
#include<string>

#include<sym_animation.h>
#include<sym_plot.h>
#include<sym_space.h>

using namespace symplot;

static int failures = 0;

static void check(bool condition, std::string const &message) {
    std::cout << (condition ? "  ok   " : "  FAIL ") << message << std::endl;
    failures += !condition;
}

// Runs a command and returns its standard output
static std::string run(std::string const &command) {
    std::string output;
    if (std::FILE *pipe = popen(command.c_str(), "r")) {
        char buffer[256];
        while (std::fgets(buffer, sizeof(buffer), pipe) != nullptr) {
            output += buffer;
        }
        pclose(pipe);
    }
    while (!output.empty() && (output.back() == '\n' || output.back() == '\r')) {
        output.pop_back();
    }
    return output;
}

// "frames,width,height,codec" of the first video stream, counting the frames by decoding
static std::string probe(std::string const &path) {
    const std::string fields = run("ffprobe -v error -count_frames -select_streams v:0 -show_entries "
                                   "stream=nb_read_frames,width,height,codec_name -of csv=p=0 '" + path + "' 2>/dev/null");
    return fields;
}

int main(int argc, char **argv) {
    const std::filesystem::path out_dir = argc > 1 ? argv[1] : ".";
    std::filesystem::create_directories(out_dir);
    const bool have_ffmpeg = std::system("ffmpeg -version >/dev/null 2>&1") == 0;
    const bool have_ffprobe = std::system("ffprobe -version >/dev/null 2>&1") == 0;

    const unsigned int n_qubits = 16;
    Eigen::Tensor<double, 3> field(n_qubits + 1, n_qubits + 1, n_qubits + 1);
    auto fill = [&](double t) {
        field.setZero();
        const double c = 0.5 * n_qubits, w = 0.15 * n_qubits;
        const double cm = c + 0.25 * n_qubits * std::cos(t), cn = c + 0.25 * n_qubits * std::sin(t);
        sym_space_loop(n_qubits, [&](int m, int n, int k) {
            field(m, n, k) = std::exp(-((m - cm) * (m - cm) + (n - cn) * (n - cn) + (k - c) * (k - c)) / (2 * w * w));
        });
    };

    // Odd size on purpose: H.264 with yuv420p needs even dimensions, which the writer pads to
    SymSpacePlot plot(n_qubits, {.glyphs = {.size_by = SizeBy::Cbrt, .color_by = ColorBy::Value},
                                 .colorbar = {.visible = true},
                                 .output = {.size = {401, 301}}});
    const int title = plot.add_text({.text = "", .position = {0.03, 0.94}, .style = {.size = 14}});

    const int n_frames = 24;
    auto record = [&](std::string const &path, AnimationSpec spec, int frames) {
        Animator video(plot, path, spec);
        for (int f = 0; f < frames; f++) {
            const double t = 2 * M_PI * f / frames;
            fill(t);
            plot.set_data(field);
            plot.set_text(title, std::format("frame {}", f));
            plot.set_camera(interpolate({.azimuth = 125}, {.azimuth = 155}, static_cast<double>(f) / frames));
            video.add_frame(f == frames - 1 ? 3 : 1); // Hold the last frame
        }
        video.finish();
        return video.n_frames();
    };

    if (have_ffmpeg) {
        std::cout << "MP4" << std::endl;
        const std::string mp4 = (out_dir / "animation_test.mp4").string();
        const int written = record(mp4, {.fps = 12}, n_frames);
        check(written == n_frames + 2, std::format("{} frames written, including the held last frame", written));
        if (have_ffprobe) {
            const std::string info = probe(mp4);
            check(info == std::format("h264,402,302,{}", written), "ffprobe: " + info + " (expected h264, padded to 402x302)");
        }

        std::cout << "GIF" << std::endl;
        const std::string gif = (out_dir / "animation_test.gif").string();
        const int gif_frames = record(gif, {.fps = 8}, 8);
        if (have_ffprobe) {
            const std::string info = probe(gif);
            check(info == std::format("gif,401,301,{}", gif_frames), "ffprobe: " + info);
        } else {
            check(std::filesystem::file_size(gif) > 0, "GIF written");
        }

        std::cout << "Failure reporting" << std::endl;
        bool threw = false;
        try {
            Animator video(plot, (out_dir / "animation_test_bad.mp4").string(), {.codec = "no_such_codec"});
            for (int f = 0; f < 200 && !threw; f++) {
                video.add_frame();
            }
            video.finish();
        } catch (std::runtime_error const &e) {
            threw = true;
            std::cout << "  (expected error: " << e.what() << ")" << std::endl;
        }
        check(threw, "an ffmpeg failure is reported as an exception");
    } else {
        std::cout << "ffmpeg not found: skipping the video checks" << std::endl;
    }

    std::cout << "PNG sequence" << std::endl;
    const std::filesystem::path png_dir = out_dir / "animation_test_frames";
    std::filesystem::remove_all(png_dir);
    const int png_frames = record(png_dir.string(), {.backend = AnimationSpec::Backend::PNGSequence}, 5);
    int files = 0;
    for (auto const &entry : std::filesystem::directory_iterator(png_dir)) {
        files += entry.path().extension() == ".png";
    }
    check(files == png_frames && std::filesystem::exists(png_dir / "frame_00000.png"),
          std::format("{} PNG files for {} frames", files, png_frames));

    std::cout << "Errors and helpers" << std::endl;
    {
        Animator video(plot, (out_dir / "animation_test_frames_err").string(), {.backend = AnimationSpec::Backend::PNGSequence});
        video.add_frame();
        bool size_threw = false;
        plot.set_output({.size = {300, 300}});
        try {
            video.add_frame();
        } catch (std::logic_error const &) {
            size_threw = true;
        }
        check(size_threw, "changing the window size during an animation is rejected");
        video.finish();
        bool finished_threw = false;
        try {
            video.add_frame();
        } catch (std::logic_error const &) {
            finished_threw = true;
        }
        check(finished_threw, "adding frames after finish is rejected");
    }
    const CameraSpec mid = interpolate({.elevation = 10, .azimuth = 0, .zoom = 1}, {.elevation = 30, .azimuth = 360, .zoom = 2}, 0.25);
    check(std::abs(mid.elevation - 15) < 1e-12 && std::abs(mid.azimuth - 90) < 1e-12 && std::abs(mid.zoom - 1.25) < 1e-12,
          "camera interpolation is linear and keeps full orbits");

    if (failures > 0) {
        std::cout << failures << " checks FAILED" << std::endl;
        return EXIT_FAILURE;
    }
    std::cout << "All checks passed" << std::endl;
    return EXIT_SUCCESS;
}
