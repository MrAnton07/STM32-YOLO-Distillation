#include "face_detector.h"
#include <math.h>
#include <stddef.h>
#include <string.h>

/* The stock Release project favours size; these kernels dominate frame latency. */
#if defined(__GNUC__) && defined(__arm__)
#pragma GCC optimize("O3")
#endif

#include "detector_config.h"
#if USE_STUDENT
#include "student_impl.h"
#else
typedef enum { FIRST, POINT, DEPTH, POOL, UP_ADD } Operation;
typedef struct {
    Operation op;
    int relu, stride, ih, iw, ic, h, w, ch;
    int input, skip, output;
    const int8_t *weights;
    const int32_t *bias;
    const float *multiplier;
    float up_scale, skip_scale;
} Layer;
typedef struct {
    int stride, cls, obj, box;
    float cls_scale, obj_scale, box_scale;
} Head;
#include "face_model.inc"

#ifdef __arm__
static int8_t arena[FACE_ARENA_BYTES] __attribute__((section(".face_arena"), aligned(32)));
#else
static int8_t arena[FACE_ARENA_BYTES];
#endif

static inline int8_t quantize(float x, int relu) {
    if (x >= 127.f)
        return 127;
    if (x <= (relu ? 0.f : -127.f))
        return relu ? 0 : -127;
    return (int8_t)(int)(x + (x >= 0 ? .5f : -.5f));
}

static inline int dot(const int8_t *a, const int8_t *b, int length, int acc) {
#ifdef __ARM_FEATURE_DSP
    for (int i = 0; i < length; i += 4) { /* All pointwise input depths are divisible by four. */
        uint32_t x, y, xe, ye, xo, yo;
        memcpy(&x, a + i, 4);
        memcpy(&y, b + i, 4);
        __asm__("sxtb16 %0,%4\n\tsxtb16 %1,%5\n\tsxtb16 %2,%4,ror #8\n\tsxtb16 %3,%5,ror #8"
                : "=&r"(xe), "=&r"(ye), "=&r"(xo), "=&r"(yo)
                : "r"(x), "r"(y));
        __asm__("smlad %0,%1,%2,%0" : "+r"(acc) : "r"(xe), "r"(ye));
        __asm__("smlad %0,%1,%2,%0" : "+r"(acc) : "r"(xo), "r"(yo));
    }
#else
    for (int i = 0; i < length; i++)
        acc += a[i] * b[i];
#endif
    return acc;
}

static void run_layer(const Layer *l) {
    const int8_t *src = arena + l->input, *skip = arena + l->skip;
    int8_t *dst = arena + l->output;
    for (int y = 0; y < l->h; y++) {
        for (int x = 0; x < l->w; x++) {
            int out = (y * l->w + x) * l->ch;
            if (l->op == POINT) {
                const int8_t *p = src + (y * l->iw + x) * l->ic;
                for (int c = 0; c < l->ch; c++) {
                    int sum = dot(p, l->weights + c * l->ic, l->ic, l->bias[c]);
                    dst[out + c] = quantize(sum * l->multiplier[c], l->relu);
                }
            } else if (l->op == POOL) {
                const int8_t *p = src + (2 * y * l->iw + 2 * x) * l->ic;
                for (int c = 0; c < l->ch; c++) {
                    int8_t a = p[c], b = p[l->ic + c], d = p[l->iw * l->ic + c],
                           e = p[(l->iw + 1) * l->ic + c];
                    a = a > b ? a : b;
                    d = d > e ? d : e;
                    dst[out + c] = a > d ? a : d;
                }
            } else if (l->op == UP_ADD) {
                const int8_t *p = src + ((y / 2) * l->iw + x / 2) * l->ic;
                for (int c = 0; c < l->ch; c++)
                    dst[out + c] = quantize(p[c] * l->up_scale + skip[out + c] * l->skip_scale, 0);
            } else {
                int sy = y * l->stride - 1, sx = x * l->stride - 1;
                for (int c = 0; c < l->ch; c++) {
                    int sum = l->bias[c];
                    int first = (l->op == FIRST);
                    const int8_t *k = l->weights + c * 9 * (first ? 3 : 1);
                    for (int dy = 0; dy < 3; dy++) {
                        if ((unsigned)(sy + dy) >= (unsigned)l->ih)
                            continue;
                        for (int dx = 0; dx < 3; dx++) {
                            if ((unsigned)(sx + dx) >= (unsigned)l->iw)
                                continue;
                            const int8_t *p = src + ((sy + dy) * l->iw + sx + dx) * l->ic;
                            int tap = dy * 3 + dx;
                            if (first)
                                sum += p[0] * k[tap] + p[1] * k[9 + tap] + p[2] * k[18 + tap];
                            else
                                sum += p[c] * k[tap];
                        }
                    }
                    dst[out + c] = quantize(sum * l->multiplier[c], l->relu);
                }
            }
        }
    }
}

static void prepare(const uint16_t *pixels) {
    /* Integrate a 2 x 2 area while rotating 90 degrees counter-clockwise.
       BGR channels use a symmetric input scale of 255/127. */
    for (int y = 0; y < 160; y++) {
        int8_t *row = arena + y * 128 * 3;
        for (int x = 0; x < 120; x++) {
            const uint16_t *p = pixels + 2 * x * 320 + (318 - 2 * y);
            int red = 0, green = 0, blue = 0;
            for (int j = 0; j < 2; j++)
                for (int i = 0; i < 2; i++) {
                    unsigned v = p[320 * j + i];
                    red += v >> 11;
                    green += (v >> 5) & 63;
                    blue += v & 31;
                }
            row[3 * x] = (blue * 127 + 62) / 124;
            row[3 * x + 1] = (green * 127 + 126) / 252;
            row[3 * x + 2] = (red * 127 + 62) / 124;
        }
        memset(row + 360, 0, 24);
    }
}

static float sigmoid(float logit) { return 1.f / (1.f + expf(-logit)); }
static int bound(int v, int hi) { return v < 0 ? 0 : (v > hi ? hi : v); }
static int area(FaceBox b) { return (b.x2 - b.x1 + 1) * (b.y2 - b.y1 + 1); }
static int overlaps(FaceBox a, FaceBox b) {
    int w = (a.x2 < b.x2 ? a.x2 : b.x2) - (a.x1 > b.x1 ? a.x1 : b.x1) + 1;
    int h = (a.y2 < b.y2 ? a.y2 : b.y2) - (a.y1 > b.y1 ? a.y1 : b.y1) + 1;
    return w > 0 && h > 0 && w * h > .3f * (area(a) + area(b) - w * h);
}

static int decode(FaceBox result[FACE_LIMIT]) {
    /* Top candidates in descending score, across all pyramid levels, before NMS. */
    FaceBox candidates[64];
    int used = 0;
    for (unsigned level = 0; level < sizeof(heads) / sizeof(heads[0]); level++) {
        const Head *h = &heads[level];
        int width = 128 / h->stride, height = 160 / h->stride;
        for (int k = 0; k < width * height; k++) {
            float score2 = sigmoid(arena[h->cls + k] * h->cls_scale) *
                           sigmoid(arena[h->obj + k] * h->obj_scale);
            if (score2 < .36f)
                continue;
            const int8_t *p = arena + h->box + 4 * k;
            float cx = (k % width + p[0] * h->box_scale) * h->stride;
            float cy = (k / width + p[1] * h->box_scale) * h->stride;
            float w = expf(p[2] * h->box_scale) * h->stride;
            float ht = expf(p[3] * h->box_scale) * h->stride;
            FaceBox b = {bound((int)floorf(cx * 2 - w), 239), bound((int)floorf(cy * 2 - ht), 319),
                         bound((int)ceilf(cx * 2 + w) - 1, 239),
                         bound((int)ceilf(cy * 2 + ht) - 1, 319), sqrtf(score2)};
            if (b.x1 >= b.x2 || b.y1 >= b.y2)
                continue;
            int at = used;
            while (at && candidates[at - 1].score < b.score)
                at--;
            if (at == 64)
                continue;
            if (used < 64)
                used++;
            memmove(candidates + at + 1, candidates + at, (used - at - 1) * sizeof(b));
            candidates[at] = b;
        }
    }
    int n = 0;
    for (int i = 0; i < used && n < FACE_LIMIT; i++) {
        int keep = 1;
        for (int j = 0; j < n; j++)
            if (overlaps(candidates[i], result[j])) {
                keep = 0;
                break;
            }
        if (keep)
            result[n++] = candidates[i];
    }
    return n;
}

int face_detect(const uint16_t *camera, FaceBox boxes[FACE_LIMIT]) {
    prepare(camera);
    for (unsigned i = 0; i < sizeof(layers) / sizeof(layers[0]); i++)
        run_layer(&layers[i]);
    return decode(boxes);
}
#endif
