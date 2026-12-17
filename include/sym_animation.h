#ifndef SYM_ANIMATION_H
#define SYM_ANIMATION_H

// Writes the frames of a SymSpacePlot as a video, streaming them to ffmpeg as they are rendered, so an
// evolution can be animated while it is computed without storing frames or symmetric functions:
//
//     SymSpacePlot plot(N, {...});
//     Animator video(plot, "twisting.mp4", {.fps = 30});
//     for (...) {
//         q = step(q);
//         plot.set_data(q);
//         plot.set_text(title, std::format("t = {:.2f}", t));
//         video.add_frame();
//     }
//     video.finish(); // Also called by the destructor, which does not throw
//
// The container and codec follow the extension: .mp4/.mkv/.mov use H.264 (yuv420p, playable
// everywhere), .webm uses VP9 and .gif uses an optimized palette. Without ffmpeg, or with
// Backend::PNGSequence, the frames are saved as numbered PNGs instead

#include<memory>
#include<string>
#include "sym_plot.h"

namespace symplot {

struct AnimationSpec {
    enum class Backend {
        Auto,        // ffmpeg if it can be run, PNG sequence otherwise
        FFmpeg,      // Fails if ffmpeg can not be run
        PNGSequence, // path is a directory, or a pattern containing a printf integer such as "frame_%05d.png"
    };
    double fps = 30;
    Backend backend = Backend::Auto;
    int crf = 18;                   // Quality for H.264/VP9: lower is better (0 lossless for H.264)
    std::string preset = "medium";  // H.264 speed/size trade-off
    std::string codec;              // Overrides the codec chosen from the extension (ffmpeg -c:v)
    std::string extra_args;         // Appended to the ffmpeg output options verbatim
    std::string ffmpeg = "ffmpeg";  // Executable
};

class Animator {
public:
    // Starts the video. The frame size is the plot's window size at this point and must not change
    Animator(SymSpacePlot &plot, std::string path, AnimationSpec spec = {});
    ~Animator();
    Animator(Animator &&) noexcept;
    Animator& operator=(Animator &&) noexcept;
    Animator(Animator const &) = delete;
    Animator& operator=(Animator const &) = delete;

    // Renders the plot and appends the image, repeat times (to hold a frame)
    void add_frame(int repeat = 1);
    // Closes the video. Throws std::runtime_error if ffmpeg failed. Further frames are not allowed
    void finish();

    int n_frames() const;
    std::string const& path() const;
    AnimationSpec::Backend backend() const; // The backend in use (never Auto)

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// Camera between a (t = 0) and b (t = 1): angles, zoom and view angle interpolated linearly, focal
// points too when both are set. Azimuths take the given direction, so 0 -> 360 is a full orbit
CameraSpec interpolate(CameraSpec const &a, CameraSpec const &b, double t);

} // namespace symplot

#endif
