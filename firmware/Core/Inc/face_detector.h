#ifndef FACE_DETECTOR_H
#define FACE_DETECTOR_H
#include <stdint.h>

#define FACE_LIMIT 12
typedef struct {
    int16_t x1, y1, x2, y2; /* Inclusive coordinates on the upright 240 x 320 LCD. */
    float score;
} FaceBox;

/* Input: native OV7670 RGB565 snapshot, 320 x 240. Not reentrant. */
int face_detect(const uint16_t *camera, FaceBox boxes[FACE_LIMIT]);
#endif
