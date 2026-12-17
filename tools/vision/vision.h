#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ink_vision ink_vision;

// One CPU projector per handle. Serialize calls on the same handle, including free.
// Init returns NULL and process returns -1 on error. Read the calling thread's
// diagnostic before the next init/process call.
ink_vision * ink_vision_init(const char * model, const char * projector, int threads);
const char * ink_vision_error(void);
void ink_vision_free(ink_vision * vision);

// Provide room for up to 1024 rows of 2048 floats. capacity is measured in
// floats. On success, width*height rows belong to the caller and survive reuse.
int ink_vision_process(ink_vision * vision, const unsigned char * bytes, size_t length,
                       float * rows, size_t capacity, uint32_t * width, uint32_t * height);

// Two contiguous RGB24 frames with identical, 32-aligned dimensions.
int ink_vision_process_pair(ink_vision * vision, const unsigned char * bytes, size_t length, uint32_t w, uint32_t h,
                       float * rows, size_t capacity, uint32_t * width, uint32_t * height);

#ifdef __cplusplus
}
#endif
