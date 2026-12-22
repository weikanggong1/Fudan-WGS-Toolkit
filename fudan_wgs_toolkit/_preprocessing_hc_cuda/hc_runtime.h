#pragma once
#include <cstdint>
// Modules share one CUDA device. Bytes include all live explicit buffers
// from this module. One HaplotypeCaller traversal owns the library.
namespace hc {
void device();
void record(int stage, std::uint64_t units, std::uint64_t launches, std::uint64_t bytes);
}
