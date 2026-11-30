// Tests CPU-side validation of platform video and audio helpers.
#include "check.h"
#include "platform/video.h"
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

// Verifies invalid encoding and decoding arguments are refused before touching
// AVFoundation or VideoToolbox hardware services.
int main(void) {
  const char *err = NULL;
  size_t len = 0;
  uint8_t pixel[12] = {0};

  check(video_encode_mp4(NULL, 1, 16, 16, 24, NULL, 0, 0, &len, &err) == NULL &&
            err != NULL,
        "null rgb refused");
  err = NULL;
  check(video_encode_mp4(pixel, 0, 16, 16, 24, NULL, 0, 0, &len, &err) ==
                NULL &&
            err != NULL,
        "zero frames refused");
  err = NULL;
  check(video_encode_mp4(pixel, 1, 3, 4, 24, NULL, 0, 0, &len, &err) == NULL &&
            err != NULL,
        "odd width refused");
  err = NULL;
  check(video_encode_mp4(pixel, 1, 16, 16, 0, NULL, 0, 0, &len, &err) == NULL &&
            err != NULL,
        "zero fps refused");
  err = NULL;
  float sample[2] = {0.0f, 0.0f};
  check(video_encode_mp4(pixel, 1, 16, 16, 24, sample, 1, 100, &len, &err) ==
                NULL &&
            err != NULL,
        "bad audio sample rate refused");
  err = NULL;
  check(video_encode_mp4_with_timeout(pixel, 1, 16, 16, 24, NULL, 0, 0, 0.0,
                                      NULL, &len, &err) == NULL &&
            err != NULL,
        "non-positive encode timeout refused");
  err = NULL;
  atomic_int cancelled = 1;
  check(video_encode_mp4_with_timeout(pixel, 1, 16, 16, 24, NULL, 0, 0, 5.0,
                                      &cancelled, &len, &err) == NULL &&
            err != NULL,
        "already-cancelled video encode refuses promptly");

  err = NULL;
  VideoDecoded dec = {0};
  check(video_decode_mp4(NULL, 0, 24, 32000, &dec, &err) == 0 && err != NULL,
        "empty video refused");
  err = NULL;
  check(video_decode_mp4(pixel, sizeof pixel, 0, 32000, &dec, &err) == 0 &&
            err != NULL,
        "bad decode fps refused");
  err = NULL;
  VideoDecodeOptions neg_frames = {.max_frames = -1};
  check(video_decode_mp4_bounded(pixel, sizeof pixel, 24, 32000, &neg_frames,
                                 &dec, &err) == 0 &&
            err != NULL && strstr(err, "frame count") != NULL,
        "negative decode max_frames refused");
  err = NULL;
  VideoDecodeOptions too_many_frames = {.max_frames =
                                            VIDEO_MAX_DECODE_FRAMES + 1};
  check(video_decode_mp4_bounded(pixel, sizeof pixel, 24, 32000,
                                 &too_many_frames, &dec, &err) == 0 &&
            err != NULL && strstr(err, "frame count") != NULL,
        "excessive decode max_frames refused");
  err = NULL;
  VideoDecodeOptions bad_timeout = {.track_timeout_seconds = -1.0};
  check(video_decode_mp4_bounded(pixel, sizeof pixel, 24, 32000, &bad_timeout,
                                 &dec, &err) == 0 &&
            err != NULL && strstr(err, "timeout") != NULL,
        "negative decode track timeout refused");
  err = NULL;
  VideoDecodeOptions nan_timeout = {.track_timeout_seconds = NAN};
  check(video_decode_mp4_bounded(pixel, sizeof pixel, 24, 32000, &nan_timeout,
                                 &dec, &err) == 0 &&
            err != NULL && strstr(err, "timeout") != NULL,
        "non-finite decode track timeout refused");
  err = NULL;
  VideoDecodeOptions cancelled_decode = {.cancelled = &cancelled};
  check(video_decode_mp4_bounded(pixel, sizeof pixel, 24, 32000,
                                 &cancelled_decode, &dec, &err) == 0 &&
            err != NULL && strstr(err, "cancelled") != NULL,
        "already-cancelled video decode refuses promptly");

  err = NULL;
  int samples = 0;
  check(audio_decode_pcm(NULL, 0, 32000, &samples, &err) == NULL && err != NULL,
        "empty audio refused");
  err = NULL;
  check(audio_decode_pcm(pixel, sizeof pixel, 100, &samples, &err) == NULL &&
            err != NULL,
        "bad decode sample rate refused");
  err = NULL;
  check(audio_decode_pcm_with_timeout(pixel, sizeof pixel, 32000, -1.0, NULL,
                                      &samples, &err) == NULL &&
            err != NULL && strstr(err, "timeout") != NULL,
        "negative audio track timeout refused");
  err = NULL;
  check(audio_decode_pcm_with_timeout(pixel, sizeof pixel, 32000, 5.0,
                                      &cancelled, &samples, &err) == NULL &&
            err != NULL && strstr(err, "cancelled") != NULL,
        "already-cancelled audio decode refuses promptly");

  err = NULL;
  check(audio_decode_pcm_mono(NULL, 0, 16000, 60, &samples, &err) == NULL &&
            err != NULL,
        "empty mono audio refused");
  err = NULL;
  check(audio_decode_pcm_mono(pixel, sizeof pixel, 16000, 0, &samples, &err) ==
                NULL &&
            err != NULL,
        "zero mono duration refused");
  err = NULL;
  check(audio_decode_pcm_mono(pixel, sizeof pixel, 16000,
                              AUDIO_MAX_DECODE_SECONDS + 1, &samples,
                              &err) == NULL &&
            err != NULL,
        "excessive mono duration refused");

  video_decoded_free(&dec);
  return failures != 0;
}
