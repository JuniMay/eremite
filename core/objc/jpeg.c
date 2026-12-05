#include "base/error.h"
#include <stdio.h>
#include <jpeglib.h>
#include <jerror.h>
#include <setjmp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

// Maximum accepted image pixel count (twice Pillow's MAX_IMAGE_PIXELS).
static constexpr double MAX_IMAGE_PIXELS = 178956970.0;

// RGB channels per decoded or encoded JPEG pixel.
static constexpr size_t RGB_CHANNELS = 3;

// Error state bridging libjpeg's setjmp/longjmp unwind safely inside C.
typedef struct {
  // Base libjpeg error manager; must stay the first field.
  struct jpeg_error_mgr mgr;
  // Jump target restored by jpeg_fail on fatal decode or encode error.
  jmp_buf back;
  // Non-zero when libjpeg warns that the input ended prematurely.
  int cut_short;
} JpegErr;

// Unwinds libjpeg back into the enclosing C frame on fatal errors.
static void jpeg_fail(j_common_ptr c) { longjmp(((JpegErr *)c->err)->back, 1); }

// Records libjpeg's truncated-file warning while allowing benign warnings.
static void jpeg_note(j_common_ptr c, int level) {
  if (level < 0 && c->err->msg_code == JWRN_JPEG_EOF)
    ((JpegErr *)c->err)->cut_short = 1;
}

// Decodes a non-CMYK JPEG into newly allocated 8-bit RGB bytes (freed with
// free). Returns NULL with *err == NULL for CMYK/YCCK so callers fall back to
// ImageIO; returns NULL with *err != NULL on error.
uint8_t *eremite_jpeg_decode_rgb(const void *bytes, size_t len, int *width,
                                 int *height, const char **err) {
  *width = 0;
  *height = 0;
  *err = NULL;
  struct jpeg_decompress_struct c;
  JpegErr je;
  uint8_t *volatile out = NULL;
  c.err = jpeg_std_error(&je.mgr);
  je.mgr.error_exit = jpeg_fail;
  je.mgr.emit_message = jpeg_note;
  je.cut_short = 0;
  if (setjmp(je.back)) {
    jpeg_destroy_decompress(&c);
    free(out);
    *err = "the JPEG image could not be decoded";
    return NULL;
  }
  jpeg_create_decompress(&c);
  jpeg_mem_src(&c, (const unsigned char *)bytes, (unsigned long)len);
  jpeg_read_header(&c, TRUE);
  if (c.jpeg_color_space == JCS_CMYK || c.jpeg_color_space == JCS_YCCK) {
    jpeg_destroy_decompress(&c);
    return NULL;
  }
  if ((double)c.image_width * (double)c.image_height > MAX_IMAGE_PIXELS) {
    jpeg_destroy_decompress(&c);
    *err = "the image has more than 178,956,970 pixels";
    return NULL;
  }
  c.out_color_space = JCS_RGB;
  jpeg_start_decompress(&c);
  out =
      xmalloc((size_t)c.output_width * (size_t)c.output_height * RGB_CHANNELS);
  while (c.output_scanline < c.output_height) {
    JSAMPROW row =
        out + (size_t)c.output_scanline * (size_t)c.output_width * RGB_CHANNELS;
    jpeg_read_scanlines(&c, &row, 1);
  }
  jpeg_finish_decompress(&c);
  int w = (int)c.output_width;
  int h = (int)c.output_height;
  jpeg_destroy_decompress(&c);
  if (je.cut_short) {
    free(out);
    *err = "the JPEG file is cut short or damaged";
    return NULL;
  }
  *width = w;
  *height = h;
  return out;
}

// Encodes 8-bit RGB rows into a newly allocated JPEG buffer (freed with free).
// Returns NULL with *err set on failure.
uint8_t *eremite_jpeg_encode_rgb(const uint8_t *pixels, int width, int height,
                                 int quality, size_t *length,
                                 const char **err) {
  *length = 0;
  *err = NULL;
  struct jpeg_compress_struct c;
  JpegErr je;
  unsigned char *volatile file = NULL;
  unsigned long file_length = 0;
  c.err = jpeg_std_error(&je.mgr);
  je.mgr.error_exit = jpeg_fail;
  if (setjmp(je.back)) {
    jpeg_destroy_compress(&c);
    free(file);
    *err = "the JPEG image could not be encoded";
    return NULL;
  }
  jpeg_create_compress(&c);
  jpeg_mem_dest(&c, (unsigned char **)&file, &file_length);
  c.image_width = (JDIMENSION)width;
  c.image_height = (JDIMENSION)height;
  c.input_components = (int)RGB_CHANNELS;
  c.in_color_space = JCS_RGB;
  jpeg_set_defaults(&c);
  jpeg_set_quality(&c, quality, TRUE);
  jpeg_start_compress(&c, TRUE);
  while (c.next_scanline < c.image_height) {
    JSAMPROW row = (JSAMPROW)(pixels + (size_t)c.next_scanline * (size_t)width *
                                           RGB_CHANNELS);
    jpeg_write_scanlines(&c, &row, 1);
  }
  jpeg_finish_compress(&c);
  jpeg_destroy_compress(&c);
  *length = (size_t)file_length;
  return file;
}
