#pragma once
/* Set one variant for the whole build. */
#ifndef USE_STUDENT
#define USE_STUDENT 1
#endif
#ifndef STUDENT_FP32
#define STUDENT_FP32 0
#endif
#ifndef STUDENT_REUSE
#define STUDENT_REUSE 1
#endif
#ifndef STUDENT_THRESHOLD
#define STUDENT_THRESHOLD 0.40f
#endif
#ifndef STUDENT_DSP
#define STUDENT_DSP 1
#endif
