// Bounded private transport for the GPU extension stage in paired BWA-MEM.
#pragma once
#include <cstdint>
#include <cstddef>
namespace fw_align {
constexpr int MaxQ = 512;
constexpr int MaxT = 4096;
constexpr int Capacity = 512;
constexpr int BulkMax = 4096;
struct Extension {
    int qlen, tlen, bytes_at;
    int del_open, del_cost, ins_open, ins_cost, width, bonus, drop, seed;
    int8_t matrix[25];
};
struct Result {
    int score, query, target, global_target, global_score, max_offset;
};
struct Arena {
    Extension* requests;
    uint8_t* seq;
    Result* responses;
    void* state;
    size_t capacity_bytes;
};
Arena allocate(const char* uuid, int capacity, bool pipeline=false);
// Alternate host view, same stream and device storage. The owning arena
// must outlive both views and is the only one passed to release().
Arena alternate(const Arena& arena);
void enqueue(Arena& arena, int count, size_t bases);
void wait(Arena& arena);
void evaluate(Arena& arena, int count, size_t bases);
void release(Arena& arena);
}
