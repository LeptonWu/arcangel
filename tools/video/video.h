#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Synchronous. RGB24 is tightly packed and valid only during the callback.
// sample_us is the requested sample time in microseconds from the first frame.
// Return nonzero from either callback to cancel. No pointer survives the call.
typedef int (*ink_video_frame)(void *, const uint8_t *, int width, int height, int64_t sample_us);
typedef int (*ink_video_cancel)(void *);
// budget limits visual tokens; available also includes timestamps and markers.
int ink_video_decode_budget(const uint8_t *data, size_t size, int budget, int available,
                            ink_video_frame frame,
                           ink_video_cancel cancel, void *user, char *error, size_t error_size);
#ifdef __cplusplus
}
#endif
