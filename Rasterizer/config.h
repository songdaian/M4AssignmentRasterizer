#pragma once

#define SIMD_DRAW 1
#define SIMD_MATRIX_CALCULATION 0

#define CLEAR_STRATEGY_FILL_N 1

#define ENABLE_UNROLL 1
#define STRINGIFY(x) #x
#define TOSTRING(x) STRINGIFY(x)
#if ENABLE_UNROLL
#define UNROLL(n) _Pragma(TOSTRING(unroll n))
#else
#define UNROLL(n) 
#endif

