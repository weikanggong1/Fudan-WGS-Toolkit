#pragma once
#include <cstdint>
#include <cstddef>
namespace fw_align {
struct SeedStats {
    unsigned long long reads=0, fallback=0, intervals=0, suffixes=0, launches=0;
    unsigned long long retried=0, recovered=0, length=0, frontier=0, dense=0;
    size_t bytes=0;
    double seconds=0;
    bool cpu=false, prefetched=false;
    int64_t first_read=0;
};
const int* seed_order(int count);
void finish_seeds();
SeedStats prepare_seeds(const char* uuid,size_t extension_capacity);
}
