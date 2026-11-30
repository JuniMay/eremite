#ifndef EREMITE_PLATFORM_VIDEO_H
#define EREMITE_PLATFORM_VIDEO_H
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

// Channels per RGB video frame pixel.
static constexpr int VIDEO_RGB_CHANNELS = 3;

// Audio channels (stereo) encoded and decoded by the platform video layer.
static constexpr int VIDEO_AUDIO_CHANNELS = 2;

// Smallest and largest frame rates accepted by video encoding and decoding.
static constexpr int VIDEO_MIN_FPS = 1, VIDEO_MAX_FPS = 120;

// Smallest and largest audio sample rates accepted in Hz.
static constexpr int VIDEO_MIN_SAMPLE_RATE = 8000,
                     VIDEO_MAX_SAMPLE_RATE = 96000;

// Maximum frame count decoded from one uploaded video clip (150 s at 24 fps).
static constexpr int VIDEO_MAX_DECODE_FRAMES = 3600;

// Maximum audio duration decoded from one uploaded clip in seconds.
static constexpr int VIDEO_MAX_DECODE_AUDIO_SECONDS = 60;

// Maximum mono audio duration decoded for speech transcription in seconds.
static constexpr int AUDIO_MAX_DECODE_SECONDS = 3600;

// Default deadline in seconds for MP4 video and audio encoding waits.
static constexpr double VIDEO_ENCODE_DEFAULT_TIMEOUT_S = 120.0;

// Default deadline in seconds for AVFoundation media track discovery waits.
static constexpr double VIDEO_TRACK_LOAD_DEFAULT_TIMEOUT_S = 30.0;

// Sets the default deadline in seconds for AVFoundation media track discovery
// waits across audio and video decoders. Ignores non-positive or non-finite
// values.
void video_set_track_load_timeout(double timeout_seconds);

// Decoded video frames and optional stereo soundtrack from an input clip.
typedef struct {
  // Heap-allocated 8-bit RGB frames [frame_count, height, width, 3].
  uint8_t *rgb;
  // Number of decoded frames, allocated frame capacity of rgb, and frame
  // dimensions in pixels.
  int frame_count, frame_cap, width, height;
  // Heap-allocated planar stereo FP32 PCM [2, audio_samples] in [-1, 1], or
  // null when the input clip carries no audio track.
  float *audio_pcm;
  // Samples per channel and sample rate in Hz of audio_pcm.
  int audio_samples, audio_sample_rate;
} VideoDecoded;

// Releases decoded frame and audio buffers and zeroes all fields of decoded.
void video_decoded_free(VideoDecoded *decoded);

// Encodes frame_count RGB24 frames (width by height) at fps as an H.264 MP4
// file in a new buffer and sets *length. When audio_pcm is non-null and
// audio_samples > 0, muxes planar stereo FP32 PCM [2, audio_samples] at
// sample_rate as AAC stereo. Uses VIDEO_ENCODE_DEFAULT_TIMEOUT_S. Returns null
// with *error set on failure.
uint8_t *video_encode_mp4(const uint8_t *rgb, int frame_count, int width,
                          int height, int fps, const float *audio_pcm,
                          int audio_samples, int sample_rate, size_t *length,
                          const char **error);

// Encodes frame_count RGB24 frames (width by height) at fps as an H.264 MP4
// file in a new buffer and sets *length, bounding completion waits to
// timeout_seconds (positive) and aborting early when *cancelled becomes
// nonzero. Returns null with *error set on failure, cancellation, or timeout.
uint8_t *video_encode_mp4_with_timeout(const uint8_t *rgb, int frame_count,
                                       int width, int height, int fps,
                                       const float *audio_pcm,
                                       int audio_samples, int sample_rate,
                                       double timeout_seconds,
                                       const atomic_int *cancelled,
                                       size_t *length, const char **error);

// Resizes one src_width by src_height RGB24 frame into a newly allocated
// dst_width by dst_height RGB24 buffer freed with free, or returns null.
typedef uint8_t *(*VideoResizeRgbFn)(const uint8_t *src_rgb, int src_width,
                                     int src_height, int dst_width,
                                     int dst_height);

// Inspects source video track dimensions before frame buffers are allocated.
// out_width and out_height start at src_width and src_height and may be
// changed to request on-arrival resizing. Returns 1 to proceed or 0 with
// *error set to refuse before allocating frame buffers.
typedef int (*VideoDecodeConfigureFn)(int src_width, int src_height,
                                      int max_frames, int *out_width,
                                      int *out_height, void *context,
                                      const char **error);

// Frame bound, pre-allocation hook, resizer, and track discovery controls for
// video_decode_mp4_bounded.
typedef struct {
  // Maximum frames to decode; 0 uses VIDEO_MAX_DECODE_FRAMES and rejects
  // longer clips, while a positive value stops once that many frames are read.
  int max_frames;
  // Optional hook called after reading track dimensions and before allocating
  // frame buffers.
  VideoDecodeConfigureFn configure;
  // Caller context passed to configure.
  void *configure_ctx;
  // Frame resizer required whenever configure changes output dimensions.
  VideoResizeRgbFn resize_rgb;
  // Optional deadline in seconds for AVFoundation track discovery; 0 uses the
  // configured process default (VIDEO_TRACK_LOAD_DEFAULT_TIMEOUT_S).
  double track_timeout_seconds;
  // Optional atomic cancellation flag polled while waiting for track discovery.
  const atomic_int *cancelled;
} VideoDecodeOptions;

// Decodes an encoded video clip into target_fps RGB24 frames and optional
// planar stereo FP32 audio at target_sample_rate (when > 0). Returns 1 on
// success or 0 with *error set on failure.
int video_decode_mp4(const void *data, size_t len, int target_fps,
                     int target_sample_rate, VideoDecoded *out,
                     const char **error);

// Decodes an encoded video clip with optional frame count bound, pre-decode
// configuration hook, and on-arrival RGB24 frame resizing. Returns 1 on
// success or 0 with *error set on failure.
int video_decode_mp4_bounded(const void *data, size_t len, int target_fps,
                             int target_sample_rate,
                             const VideoDecodeOptions *options,
                             VideoDecoded *out, const char **error);

// Decodes an encoded audio clip into planar stereo FP32 PCM [2, *out_samples]
// at target_sample_rate in a new buffer. Returns null with *error set on
// failure.
float *audio_decode_pcm(const void *data, size_t len, int target_sample_rate,
                        int *out_samples, const char **error);

// Decodes an encoded audio clip into planar stereo FP32 PCM [2, *out_samples]
// at target_sample_rate in a new buffer, bounding track discovery to
// timeout_seconds (0 uses the configured default) and aborting early when
// *cancelled becomes nonzero. Returns null with *error set on failure.
float *audio_decode_pcm_with_timeout(const void *data, size_t len,
                                     int target_sample_rate,
                                     double timeout_seconds,
                                     const atomic_int *cancelled,
                                     int *out_samples, const char **error);

// Decodes an encoded audio or video clip into mono FP32 PCM [*out_samples] in
// [-1, 1] at target_sample_rate in a new buffer, rejecting clips longer than
// max_seconds. Returns null with *error set on failure.
float *audio_decode_pcm_mono(const void *data, size_t len,
                             int target_sample_rate, int max_seconds,
                             int *out_samples, const char **error);

#endif
