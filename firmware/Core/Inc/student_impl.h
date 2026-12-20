/* Included once by face_detector.c. Data layout HWC, kernels OHWI. */
#if STUDENT_FP32
typedef float Pixel;
typedef float Acc;
#else
typedef int8_t Pixel;
typedef int32_t Acc;
#endif
typedef struct {
    int in, out, stride;
    const Pixel *weights;
    const float *bias, *mult;
} StudentLayer;
#if STUDENT_FP32
#include <student_fp32.inc>
#else
#include <student_int8.inc>
#endif

#if STUDENT_REUSE
static const unsigned offset[] = {0, 19200, 0, 19200, 0, 19200, 0};
#define SAMPLES 57600
#else
static const unsigned offset[] = {0, 19200, 57600, 72000, 76800, 84000, 93600};
#define SAMPLES 103200
#endif
#ifdef __arm__
#include "stm32h7xx.h"
#define D2 __attribute__((section(".face_arena"), aligned(32)))
__attribute__((aligned(32))) volatile uint32_t student_cycles[16];
static inline uint32_t ticks(void) { return DWT->CYCCNT; }
#else
#define D2
static uint32_t student_cycles[16];
static inline uint32_t ticks(void) { return 0; }
#endif
static Pixel workspace[SAMPLES] D2;
#if STUDENT_DSP && !STUDENT_FP32
static int8_t patch[288] D2;
#endif
static float logits[300][5] D2;

static void preprocess(const uint16_t *camera) {
    for (int y = 0; y < 160; y++)
        for (int x = 0; x < 120; x++) {
            const uint16_t *p = camera + 640 * x + 318 - 2 * y;
            int sum = 0;
            for (int j = 0; j < 2; j++)
                for (int i = 0; i < 2; i++) {
                    uint16_t a = p[320 * j + i];
                    int r = a >> 11, g = (a >> 5) & 63, b = a & 31;
                    sum += 77 * ((r << 3) | (r >> 2)) + 150 * ((g << 2) | (g >> 4)) +
                           29 * ((b << 3) | (b >> 2));
                }
            int val = ((sum + 512) >> 10) - 128;
            workspace[y * 120 + x] = STUDENT_FP32 ? val * (1.f / 128) : val;
        }
}

static void convolution(int layer, int h, int w) {
    const StudentLayer *l = model + layer;
    int s = l->stride, ic = l->in, oc = l->out, head = layer == 6, r = head ? 0 : 1;
    const Pixel *input = workspace + offset[layer];
    Pixel *output = head ? NULL : workspace + offset[layer + 1];
    int index = 0;
    for (int y = 0; y < h; y += s)
        for (int x = 0; x < w; x += s, index++) {
#if STUDENT_DSP && !STUDENT_FP32
            /* One patch for all filters. Zero padding, at most 3x3x32 samples. */
            int8_t *dst = patch;
            for (int dy = -r; dy <= r; dy++)
                for (int dx = -r; dx <= r; dx++, dst += ic) {
                    if ((unsigned)(y + dy) >= (unsigned)h || (unsigned)(x + dx) >= (unsigned)w)
                        memset(dst, 0, ic);
                    else
                        memcpy(dst, input + ((y + dy) * w + x + dx) * ic, ic);
                }
#endif
            const Pixel *k = l->weights;
            for (int f = 0; f < oc; f++) {
                Acc sum = 0;
#if STUDENT_DSP && !STUDENT_FP32
                const int n = (2 * r + 1) * (2 * r + 1) * ic;
                int c = 0;
                for (; c + 4 <= n; c += 4) {
                    uint32_t av, kv;
                    memcpy(&av, patch + c, 4);
                    memcpy(&kv, k + c, 4);
#ifdef __arm__
                    sum = __SMLAD(__SXTB16(av), __SXTB16(kv), sum);
                    sum = __SMLAD(__SXTB16(__ROR(av, 8)), __SXTB16(__ROR(kv, 8)), sum);
#else
                    for (int j = 0; j < 32; j += 8)
                        sum += (int8_t)(av >> j) * (int8_t)(kv >> j);
#endif
                }
                for (; c < n; c++)
                    sum += patch[c] * k[c];
                k += n;
#else

                for (int dy = -r; dy <= r; dy++)
                    for (int dx = -r; dx <= r; dx++, k += ic) {
                        if ((unsigned)(y + dy) >= (unsigned)h || (unsigned)(x + dx) >= (unsigned)w)
                            continue;
                        const Pixel *a = input + ((y + dy) * w + x + dx) * ic;
                        for (int c = 0; c < ic; c++)
                            sum += a[c] * k[c];
                    }
#endif
#if STUDENT_FP32
                float v = sum + l->bias[f];
#else
                float v = sum * l->mult[f] + l->bias[f];
#endif
                if (head)
                    logits[index][f] = v;
                else {
#if STUDENT_FP32
                    output[index * oc + f] = v > 0 ? v : 0;
#else
                    output[index * oc + f] = v <= 0 ? 0 : v >= 127 ? 127 : (int)(v + .5f);
#endif
                }
            }
        }
}

static int suppress(FaceBox a, FaceBox b) {
    int w = (a.x2 < b.x2 ? a.x2 : b.x2) - (a.x1 > b.x1 ? a.x1 : b.x1) + 1;
    int h = (a.y2 < b.y2 ? a.y2 : b.y2) - (a.y1 > b.y1 ? a.y1 : b.y1) + 1;
    int area = (a.x2 - a.x1 + 1) * (a.y2 - a.y1 + 1) + (b.x2 - b.x1 + 1) * (b.y2 - b.y1 + 1);
    return w > 0 && h > 0 && w * h > .3f * (area - w * h);
}

#ifndef __arm__
float host_threshold = STUDENT_THRESHOLD;
void set_threshold(float t) { host_threshold = t; }
#define THRESHOLD host_threshold
#else
#define THRESHOLD STUDENT_THRESHOLD
#endif
static int decode_student(FaceBox *out) {
    int count = 0;
    float limit = logf(THRESHOLD / (1 - THRESHOLD));
    while (count < FACE_LIMIT) {
        int best = -1;
        for (int i = 0; i < 300; i++)
            if (logits[i][0] >= limit && (best < 0 || logits[i][0] > logits[best][0]))
                best = i;
        if (best < 0)
            break;
        float *a = logits[best], x = (best % 15 + .5f + a[1]) * 16,
              y = (best / 15 + .5f + a[2]) * 16;
        float w = 24 * expf(a[3]), h = 24 * expf(a[4]);
        FaceBox b = {fmaxf(0, floorf(x - w)), fmaxf(0, floorf(y - h)), fminf(239, ceilf(x + w) - 1),
                     fminf(319, ceilf(y + h) - 1), 1 / (1 + expf(-a[0]))};
        a[0] = -INFINITY;
        int keep = b.x1 < b.x2 && b.y1 < b.y2;
        for (int j = 0; j < count; j++)
            if (suppress(b, out[j]))
                keep = 0;
        if (keep)
            out[count++] = b;
    }
    return count;
}

int face_detect(const uint16_t *camera, FaceBox boxes[FACE_LIMIT]) {
#ifdef __arm__
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
#endif
    uint32_t t = ticks();
    preprocess(camera);
    student_cycles[1] = ticks() - t;
    int h = 160, w = 120;
    for (int i = 0; i < 7; i++) {
        t = ticks();
        convolution(i, h, w);
        student_cycles[i + 2] = ticks() - t;
        w /= model[i].stride;
        h /= model[i].stride;
    }
    t = ticks();
    int n = decode_student(boxes);
    student_cycles[9] = ticks() - t;
    student_cycles[0]++;
    student_cycles[15] = student_cycles[0];
#ifdef __arm__
    SCB_CleanDCache_by_Addr((uint32_t *)student_cycles, sizeof student_cycles);
#endif
    return n;
}
