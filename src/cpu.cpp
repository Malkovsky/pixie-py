#include <nanobind/nanobind.h>

NB_MODULE(_cpu, m) {
  __builtin_cpu_init();
  const char* backend = "._core_sse2";
  if (__builtin_cpu_supports("x86-64-v4") &&
      __builtin_cpu_supports("avx512vpopcntdq") &&
      __builtin_cpu_supports("avx512bitalg") &&
      __builtin_cpu_supports("avx512vbmi") &&
      __builtin_cpu_supports("avx512vbmi2")) {
    backend = "._core_avx512_full";
  } else if (__builtin_cpu_supports("x86-64-v3")) {
    backend = "._core_x86_64_v3";
  } else if (__builtin_cpu_supports("avx2")) {
    backend = "._core_avx2";
  }
  m.attr("backend") = backend;
}
