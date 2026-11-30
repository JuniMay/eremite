// Tests native macOS H.264/AAC MP4 encoding, decoding and standalone audio
// decoding through AVFoundation and VideoToolbox.
#include "base/shutdown.h"
#include "check.h"
#include "engine/resample.h"
#include "platform/video.h"
#include <malloc/malloc.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// Synthetic test clip geometry: 24 frames (1 s at 24 fps) of 64x64 RGB24.
static constexpr int TEST_FRAMES = 24, TEST_W = 64, TEST_H = 64, TEST_FPS = 24;

// Synthetic stereo audio rate and frequencies (left 440 Hz, right 880 Hz).
static constexpr int TEST_SR = 32000;
// Left and right test tone frequencies in Hz.
static constexpr double FREQ_LEFT = 440.0, FREQ_RIGHT = 880.0;
// Full sine-wave cycle in radians (2 * pi).
static constexpr double TWO_PI = 6.28318530717958647692;
// Peak amplitude of the synthetic test sine waves.
static constexpr float TONE_AMP = 0.5f;

// Active and inactive channel values used for solid RGB test frames.
static constexpr uint8_t COLOR_ON = 220, COLOR_OFF = 20;

// Smallest valid MP4 header byte size and ftyp box offset.
static constexpr size_t MIN_MP4_BYTES = 64, FTYP_OFFSET = 4, FTYP_LEN = 4;

// Frame count used for the silent video-only test clip.
static constexpr int SILENT_FRAMES = 8;

// Maximum RGB channel error tolerated across H.264 YUV420 lossy compression.
static constexpr int MAX_COLOR_DIFF = 24;

// Minimum RMS energy expected in each decoded stereo channel.
static constexpr double MIN_AUDIO_RMS = 0.15;

// Builds a synthetic RGB frame sequence whose frames alternate red, green and
// blue solids so H.264 compression preserves clean per-frame mean colors.
static uint8_t *make_test_frames(int count, int w, int h) {
  size_t fbytes = (size_t)w * (size_t)h * VIDEO_RGB_CHANNELS;
  uint8_t *rgb = malloc((size_t)count * fbytes);
  check(rgb != NULL, "frame buffer allocated");
  for (int f = 0; f < count; f++) {
    uint8_t r = (f % VIDEO_RGB_CHANNELS == 0) ? COLOR_ON : COLOR_OFF;
    uint8_t g = (f % VIDEO_RGB_CHANNELS == 1) ? COLOR_ON : COLOR_OFF;
    uint8_t b = (f % VIDEO_RGB_CHANNELS == 2) ? COLOR_ON : COLOR_OFF;
    uint8_t *dst = rgb + (size_t)f * fbytes;
    for (int i = 0; i < w * h; i++) {
      dst[i * VIDEO_RGB_CHANNELS + 0] = r;
      dst[i * VIDEO_RGB_CHANNELS + 1] = g;
      dst[i * VIDEO_RGB_CHANNELS + 2] = b;
    }
  }
  return rgb;
}

// Builds planar stereo FP32 sine waves [2, samples] at sample_rate.
static float *make_test_audio(int samples, int sample_rate) {
  float *pcm = malloc((size_t)samples * VIDEO_AUDIO_CHANNELS * sizeof(float));
  check(pcm != NULL, "audio buffer allocated");
  for (int i = 0; i < samples; i++) {
    double t = (double)i / (double)sample_rate;
    pcm[i] = TONE_AMP * (float)sin(TWO_PI * FREQ_LEFT * t);
    pcm[samples + i] = TONE_AMP * (float)sin(TWO_PI * FREQ_RIGHT * t);
  }
  return pcm;
}

// Computes RMS amplitude of one PCM channel.
static double channel_rms(const float *x, int n) {
  double sum = 0.0;
  for (int i = 0; i < n; i++) sum += (double)x[i] * (double)x[i];
  return n > 0 ? sqrt(sum / (double)n) : 0.0;
}

// Verifies MP4 round-trip with both H.264 video and stereo AAC audio tracks.
static void test_mp4_av_roundtrip(void) {
  uint8_t *rgb = make_test_frames(TEST_FRAMES, TEST_W, TEST_H);
  float *pcm = make_test_audio(TEST_SR, TEST_SR);

  size_t mp4_len = 0;
  const char *err = NULL;
  uint8_t *mp4 = video_encode_mp4(rgb, TEST_FRAMES, TEST_W, TEST_H, TEST_FPS,
                                  pcm, TEST_SR, TEST_SR, &mp4_len, &err);
  check(mp4 != NULL, "av mp4 encoded");
  check(mp4_len > MIN_MP4_BYTES &&
            memcmp(mp4 + FTYP_OFFSET, "ftyp", FTYP_LEN) == 0,
        "av mp4 has ftyp box");

  VideoDecoded dec = {0};
  int ok = video_decode_mp4(mp4, mp4_len, TEST_FPS, TEST_SR, &dec, &err);
  check(ok == 1, "av mp4 decoded");
  check(dec.width == TEST_W && dec.height == TEST_H, "decoded dimensions");
  check(dec.frame_count >= TEST_FRAMES - 1 &&
            dec.frame_count <= TEST_FRAMES + 1,
        "decoded frame count");
  check(dec.audio_pcm != NULL && dec.audio_sample_rate == TEST_SR &&
            dec.audio_samples >= TEST_SR / 2,
        "decoded audio metadata");

  size_t fbytes = (size_t)TEST_W * (size_t)TEST_H * VIDEO_RGB_CHANNELS;
  size_t center =
      ((size_t)(TEST_H / 2) * (size_t)TEST_W + (size_t)(TEST_W / 2)) *
      VIDEO_RGB_CHANNELS;
  int color_ok = 1;
  for (int f = 0; f < VIDEO_RGB_CHANNELS && f < dec.frame_count; f++) {
    const uint8_t *orig = rgb + (size_t)f * fbytes + center;
    const uint8_t *got = dec.rgb + (size_t)f * fbytes + center;
    for (int c = 0; c < VIDEO_RGB_CHANNELS; c++) {
      if (abs((int)orig[c] - (int)got[c]) > MAX_COLOR_DIFF) color_ok = 0;
    }
  }
  check(color_ok, "decoded frame colors match input");

  double rms_l = channel_rms(dec.audio_pcm, dec.audio_samples);
  double rms_r =
      channel_rms(dec.audio_pcm + dec.audio_samples, dec.audio_samples);
  check(rms_l > MIN_AUDIO_RMS && rms_r > MIN_AUDIO_RMS,
        "both stereo channels carry audio");
  double diff_sum = 0.0;
  for (int i = 0; i < dec.audio_samples; i++) {
    double d =
        (double)dec.audio_pcm[i] - (double)dec.audio_pcm[dec.audio_samples + i];
    diff_sum += d * d;
  }
  check(sqrt(diff_sum / (double)dec.audio_samples) > MIN_AUDIO_RMS,
        "stereo channels stay distinct");

  int a_samples = 0;
  float *only_audio = audio_decode_pcm(mp4, mp4_len, TEST_SR, &a_samples, &err);
  check(only_audio != NULL && a_samples == dec.audio_samples &&
            channel_rms(only_audio, a_samples) > MIN_AUDIO_RMS,
        "standalone audio_decode_pcm matches track");

  int mono_samples = 0;
  static constexpr int MONO_SR = 16000;
  static constexpr int MONO_MAX_SEC = 10;
  float *mono = audio_decode_pcm_mono(mp4, mp4_len, MONO_SR, MONO_MAX_SEC,
                                      &mono_samples, &err);
  check(mono != NULL && mono_samples >= MONO_SR / 2 &&
            mono_samples <= MONO_SR * 2 &&
            channel_rms(mono, mono_samples) > MIN_AUDIO_RMS,
        "audio_decode_pcm_mono downmixes and resamples to 16 kHz");

  free(mono);
  free(only_audio);
  video_decoded_free(&dec);
  free(mp4);
  free(pcm);
  free(rgb);
}

// Verifies silent (video-only) MP4 encoding, decoding and corrupt file refusal.
static void test_mp4_video_only_and_corrupt(void) {
  uint8_t *rgb = make_test_frames(SILENT_FRAMES, TEST_W, TEST_H);
  size_t mp4_len = 0;
  const char *err = NULL;
  uint8_t *mp4 = video_encode_mp4(rgb, SILENT_FRAMES, TEST_W, TEST_H, TEST_FPS,
                                  NULL, 0, 0, &mp4_len, &err);
  check(mp4 != NULL && mp4_len > MIN_MP4_BYTES, "video-only mp4 encoded");

  VideoDecoded dec = {0};
  int ok = video_decode_mp4(mp4, mp4_len, TEST_FPS, TEST_SR, &dec, &err);
  check(ok == 1 && dec.width == TEST_W && dec.height == TEST_H &&
            dec.audio_pcm == NULL && dec.audio_samples == 0,
        "video-only mp4 decoded without audio");
  video_decoded_free(&dec);
  free(mp4);
  free(rgb);

  err = NULL;
  const char garbage[] = "not a video file at all";
  check(video_decode_mp4(garbage, sizeof garbage, TEST_FPS, TEST_SR, &dec,
                         &err) == 0 &&
            err != NULL,
        "corrupt video refused");
  err = NULL;
  int samples = 0;
  check(audio_decode_pcm(garbage, sizeof garbage, TEST_SR, &samples, &err) ==
                NULL &&
            err != NULL,
        "corrupt audio refused");
}

// Delay in microseconds before the cancellation worker signals abort.
static constexpr useconds_t CANCEL_WORKER_DELAY_US = 5000;

// Background thread entry point that sets *cancelled atomically after a short
// delay to exercise cross-thread cancellation synchronization.
static void *cancel_encode_worker(void *arg) {
  atomic_int *cancelled = arg;
  usleep(CANCEL_WORKER_DELAY_US);
  atomic_store_explicit(cancelled, 1, memory_order_release);
  return NULL;
}

// Verifies encoder timeout, cancellation, and unsupported track settings all
// terminate cleanly without crashing or deadlocking.
static void test_mp4_encode_failure_returns_promptly(void) {
  // 96 kHz passes VIDEO_MAX_SAMPLE_RATE while AVFoundation rejects it for AAC.
  // The encoder must catch the ObjC exception and return NULL with an error.
  static constexpr int BAD_SR = 96000;
  uint8_t *rgb = make_test_frames(SILENT_FRAMES, TEST_W, TEST_H);
  float *pcm = make_test_audio(BAD_SR / 4, BAD_SR);
  size_t len = 0;
  const char *err = NULL;
  uint8_t *mp4 = video_encode_mp4_with_timeout(
      rgb, SILENT_FRAMES, TEST_W, TEST_H, TEST_FPS, pcm, BAD_SR / 4, BAD_SR,
      3.0, NULL, &len, &err);
  check(mp4 == NULL && err != NULL,
        "unsupported AAC sample rate returns error cleanly without crashing");
  free(mp4);
  free(pcm);
  free(rgb);

  // An immediate deadline must abort encoding cleanly and return a timeout
  // error without deadlocking or touching freed input memory in late callbacks.
  static constexpr int LONG_FRAMES = 120, LONG_W = 256, LONG_H = 256;
  rgb = make_test_frames(LONG_FRAMES, LONG_W, LONG_H);
  len = 0;
  err = NULL;
  mp4 =
      video_encode_mp4_with_timeout(rgb, LONG_FRAMES, LONG_W, LONG_H, TEST_FPS,
                                    NULL, 0, 0, 1e-6, NULL, &len, &err);
  check(mp4 == NULL && err != NULL && strstr(err, "timed out") != NULL,
        "expired MP4 encode deadline aborts cleanly with timeout error");
  free(mp4);

  // Cross-thread atomic cancellation during an active encode must abort cleanly
  // without a data race or crash.
  atomic_int live_cancel = 0;
  pthread_t cancel_thread;
  check(pthread_create(&cancel_thread, NULL, cancel_encode_worker,
                       &live_cancel) == 0,
        "cancel worker thread started");
  len = 0;
  err = NULL;
  mp4 =
      video_encode_mp4_with_timeout(rgb, LONG_FRAMES, LONG_W, LONG_H, TEST_FPS,
                                    NULL, 0, 0, 10.0, &live_cancel, &len, &err);
  pthread_join(cancel_thread, NULL);
  check((mp4 == NULL && err != NULL && strstr(err, "cancelled") != NULL) ||
            mp4 != NULL,
        "concurrent atomic cancellation either aborts cleanly or lets fast "
        "encode finish without racing");
  free(mp4);
  free(rgb);

  // Pre-set cancellation must abort immediately with a cancellation error.
  rgb = make_test_frames(SILENT_FRAMES, TEST_W, TEST_H);
  atomic_int cancelled = 1;
  len = 0;
  err = NULL;
  mp4 = video_encode_mp4_with_timeout(rgb, SILENT_FRAMES, TEST_W, TEST_H,
                                      TEST_FPS, NULL, 0, 0, 5.0, &cancelled,
                                      &len, &err);
  check(mp4 == NULL && err != NULL && strstr(err, "cancelled") != NULL,
        "cancelled MP4 encode aborts cleanly with cancellation error");
  free(mp4);
  free(rgb);
}

// Target geometry passed to configure_resize_target in bounded decode tests.
typedef struct {
  // Desired output frame width and height in pixels.
  int dst_w, dst_h;
  // Nonzero to refuse before frame buffer allocation.
  int refuse;
  // Observed source dimensions and frame limit reported by the decoder.
  int seen_src_w, seen_src_h, seen_max_frames;
} ResizeTestCtx;

// Configures bounded video decoding to resize frames or refuse pre-allocation.
static int configure_resize_target(int src_w, int src_h, int max_frames,
                                   int *out_w, int *out_h, void *context,
                                   const char **error) {
  ResizeTestCtx *ctx = context;
  ctx->seen_src_w = src_w;
  ctx->seen_src_h = src_h;
  ctx->seen_max_frames = max_frames;
  if (ctx->refuse) {
    if (error) *error = "budget refused before decode";
    return 0;
  }
  *out_w = ctx->dst_w;
  *out_h = ctx->dst_h;
  return 1;
}

// Builds a gradient RGB frame sequence so resizing produces distinct pixel
// values across frames and coordinates.
static uint8_t *make_gradient_frames(int count, int w, int h) {
  size_t fbytes = (size_t)w * (size_t)h * VIDEO_RGB_CHANNELS;
  uint8_t *rgb = malloc((size_t)count * fbytes);
  check(rgb != NULL, "gradient frame buffer allocated");
  for (int f = 0; f < count; f++) {
    uint8_t *dst = rgb + (size_t)f * fbytes;
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        size_t off = ((size_t)y * (size_t)w + (size_t)x) * VIDEO_RGB_CHANNELS;
        dst[off + 0] = (uint8_t)((x * 2 + f * 5) & 0xff);
        dst[off + 1] = (uint8_t)((y * 2 + f * 3) & 0xff);
        dst[off + 2] = (uint8_t)(((x + y) + f * 7) & 0xff);
      }
    }
  }
  return rgb;
}

// Verifies bounded decoding stops at max_frames, resizes frames on arrival
// bit-identically to post-decode Lanczos, and honors pre-allocation refusal.
static void test_mp4_bounded_decode_and_resize(void) {
  static constexpr int SRC_FRAMES = 48, SRC_W = 128, SRC_H = 128;
  static constexpr int MAX_FRAMES = 12, DST_W = 64, DST_H = 64;

  uint8_t *src_rgb = make_gradient_frames(SRC_FRAMES, SRC_W, SRC_H);
  size_t mp4_len = 0;
  const char *err = NULL;
  uint8_t *mp4 = video_encode_mp4(src_rgb, SRC_FRAMES, SRC_W, SRC_H, TEST_FPS,
                                  NULL, 0, 0, &mp4_len, &err);
  check(mp4 != NULL && mp4_len > MIN_MP4_BYTES, "48-frame test mp4 encoded");

  VideoDecoded full = {0};
  check(video_decode_mp4(mp4, mp4_len, TEST_FPS, 0, &full, &err) == 1 &&
            full.frame_count >= MAX_FRAMES && full.width == SRC_W &&
            full.height == SRC_H,
        "unbounded reference decode succeeds");

  ResizeTestCtx ctx = {.dst_w = DST_W, .dst_h = DST_H, .refuse = 0};
  VideoDecodeOptions opts = {.max_frames = MAX_FRAMES,
                             .configure = configure_resize_target,
                             .configure_ctx = &ctx,
                             .resize_rgb = image_resize_rgb_lanczos};
  VideoDecoded bounded = {0};
  err = NULL;
  check(video_decode_mp4_bounded(mp4, mp4_len, TEST_FPS, 0, &opts, &bounded,
                                 &err) == 1,
        "bounded resized decode succeeds");
  check(ctx.seen_src_w == SRC_W && ctx.seen_src_h == SRC_H &&
            ctx.seen_max_frames == MAX_FRAMES,
        "configure callback receives source geometry and frame limit");
  check(bounded.frame_count == MAX_FRAMES && bounded.frame_cap == MAX_FRAMES &&
            bounded.width == DST_W && bounded.height == DST_H,
        "bounded decode returns exact frame cap and target dimensions");

  size_t src_fbytes = (size_t)SRC_W * (size_t)SRC_H * VIDEO_RGB_CHANNELS;
  size_t dst_fbytes = (size_t)DST_W * (size_t)DST_H * VIDEO_RGB_CHANNELS;
  int exact = bounded.frame_count == MAX_FRAMES && bounded.width == DST_W &&
              bounded.height == DST_H;
  for (int f = 0; exact && f < MAX_FRAMES; f++) {
    uint8_t *expected = image_resize_rgb_lanczos(
        full.rgb + (size_t)f * src_fbytes, SRC_W, SRC_H, DST_W, DST_H);
    if (!expected ||
        memcmp(expected, bounded.rgb + (size_t)f * dst_fbytes, dst_fbytes) != 0)
      exact = 0;
    free(expected);
  }
  check(exact,
        "on-arrival resized frames match post-decode Lanczos bit-for-bit");

  ResizeTestCtx refuse_ctx = {.dst_w = DST_W, .dst_h = DST_H, .refuse = 1};
  VideoDecodeOptions refuse_opts = {.max_frames = MAX_FRAMES,
                                    .configure = configure_resize_target,
                                    .configure_ctx = &refuse_ctx,
                                    .resize_rgb = image_resize_rgb_lanczos};
  VideoDecoded refused = {0};
  err = NULL;
  check(video_decode_mp4_bounded(mp4, mp4_len, TEST_FPS, 0, &refuse_opts,
                                 &refused, &err) == 0 &&
            refused.rgb == NULL && err != NULL &&
            strstr(err, "budget refused") != NULL,
        "pre-allocation configure refusal stops decode without allocating");

  video_decoded_free(&refused);
  video_decoded_free(&bounded);
  video_decoded_free(&full);
  free(mp4);
  free(src_rgb);
}

// Verifies that decoding a clip shorter than the frame limit shrinks the
// dynamically grown frame buffer instead of retaining doubling slack.
static void test_mp4_decode_shrinks_buffer_capacity(void) {
  static constexpr int CLIP_FRAMES = 56, LIMIT_FRAMES = 124;
  static constexpr int SLACK_FRAMES = 4;

  uint8_t *src_rgb = make_gradient_frames(CLIP_FRAMES, TEST_W, TEST_H);
  size_t mp4_len = 0;
  const char *err = NULL;
  uint8_t *mp4 = video_encode_mp4(src_rgb, CLIP_FRAMES, TEST_W, TEST_H,
                                  TEST_FPS, NULL, 0, 0, &mp4_len, &err);
  check(mp4 != NULL && mp4_len > MIN_MP4_BYTES, "56-frame test mp4 encoded");

  VideoDecodeOptions opts = {.max_frames = LIMIT_FRAMES};
  VideoDecoded dec = {0};
  err = NULL;
  check(video_decode_mp4_bounded(mp4, mp4_len, TEST_FPS, 0, &opts, &dec,
                                 &err) == 1,
        "56-frame bounded decode succeeds");
  size_t fbytes = (size_t)TEST_W * (size_t)TEST_H * VIDEO_RGB_CHANNELS;
  size_t alloc_bytes = malloc_size(dec.rgb);
  size_t max_expected = (size_t)(dec.frame_count + SLACK_FRAMES) * fbytes;
  check(
      dec.frame_count >= CLIP_FRAMES - 1 &&
          dec.frame_count <= CLIP_FRAMES + 1 &&
          dec.frame_cap == dec.frame_count && alloc_bytes <= max_expected,
      "decoded frame buffer shrinks to frame_count without retaining 96-frame "
      "doubling capacity");

  video_decoded_free(&dec);
  free(mp4);
  free(src_rgb);
}

// Verifies that track discovery honors a short timeout deadline without
// crashing in late AVFoundation callbacks, and aborts promptly on shutdown.
static void test_media_decode_aborts_on_timeout_and_shutdown(void) {
  uint8_t *rgb = make_test_frames(SILENT_FRAMES, TEST_W, TEST_H);
  float *pcm = make_test_audio(TEST_SR / 4, TEST_SR);
  size_t mp4_len = 0;
  const char *err = NULL;
  uint8_t *mp4 = video_encode_mp4(rgb, SILENT_FRAMES, TEST_W, TEST_H, TEST_FPS,
                                  pcm, TEST_SR / 4, TEST_SR, &mp4_len, &err);
  check(mp4 != NULL && mp4_len > MIN_MP4_BYTES, "shutdown test mp4 encoded");

  // An immediate track-discovery deadline must fail with timeout (or succeed if
  // AVFoundation resolved instantaneously) without crashing in late callbacks.
  VideoDecodeOptions tiny_timeout = {.track_timeout_seconds = 1e-9};
  VideoDecoded dec = {0};
  err = NULL;
  int v_ok = video_decode_mp4_bounded(mp4, mp4_len, TEST_FPS, TEST_SR,
                                      &tiny_timeout, &dec, &err);
  check((v_ok == 0 && err != NULL && strstr(err, "timed out") != NULL) ||
            v_ok == 1,
        "video track discovery respects tiny deadline cleanly");
  video_decoded_free(&dec);

  int samples = 0;
  err = NULL;
  float *a_got = audio_decode_pcm_with_timeout(mp4, mp4_len, TEST_SR, 1e-9,
                                               NULL, &samples, &err);
  check((a_got == NULL && err != NULL && strstr(err, "timed out") != NULL) ||
            a_got != NULL,
        "audio track discovery respects tiny deadline cleanly");
  free(a_got);

  shutdown_request();

  dec = (VideoDecoded){0};
  err = NULL;
  check(video_decode_mp4(mp4, mp4_len, TEST_FPS, TEST_SR, &dec, &err) == 0 &&
            err != NULL && strstr(err, "cancelled") != NULL,
        "video track discovery aborts promptly when shutdown is requested");
  video_decoded_free(&dec);

  samples = 0;
  err = NULL;
  float *got = audio_decode_pcm(mp4, mp4_len, TEST_SR, &samples, &err);
  check(got == NULL && err != NULL && strstr(err, "cancelled") != NULL,
        "audio track discovery aborts promptly when shutdown is requested");
  free(got);
  free(mp4);
  free(pcm);
  free(rgb);
}

// Runs native MP4 encoding, decoding and standalone audio decoding tests.
int main(void) {
  test_mp4_av_roundtrip();
  test_mp4_video_only_and_corrupt();
  test_mp4_encode_failure_returns_promptly();
  test_mp4_bounded_decode_and_resize();
  test_mp4_decode_shrinks_buffer_capacity();
  test_media_decode_aborts_on_timeout_and_shutdown();
  return failures != 0;
}
