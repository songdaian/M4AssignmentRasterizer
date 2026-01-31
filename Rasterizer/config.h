#pragma once

#define SIMD_DRAW 1
#define CLEAR_STRATEGY_FILL_N 0
#define ENABLE_UNROLL 0
#define USE_SOA 0
#define MULTITHREADS 1


#if MULTITHREADS
#undef  SIMD_DRAW
#define SIMD_DRAW             1

#undef  CLEAR_STRATEGY_FILL_N
#define CLEAR_STRATEGY_FILL_N 1

#undef  ENABLE_UNROLL
#define ENABLE_UNROLL         1

#undef  USE_SOA
#define USE_SOA               1
#endif

#define STRINGIFY(x) #x
#define TOSTRING(x) STRINGIFY(x)
#if ENABLE_UNROLL
#define UNROLL(n) _Pragma(TOSTRING(unroll n))
#else
#define UNROLL(n) 
#endif

const int tileSize = 64;
const int numThreads = 22;