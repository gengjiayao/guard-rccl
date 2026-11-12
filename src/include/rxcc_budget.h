// Experimental node/NIC receive-grant budget. One file per job and selected HCA.
// The sampler creates it before ranks start; no process resets a live counter.
#ifndef RCCL_RXCC_BUDGET_H_
#define RCCL_RXCC_BUDGET_H_
#include <stdint.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>

struct RxccBudgetState {
  uint64_t magic, used, peak, reserved, released, blocked, borrowed, arReserved;
};
static_assert(sizeof(RxccBudgetState) == 64, "RXCC budget ABI");
static_assert(__atomic_always_lock_free(8, 0), "RXCC needs process-shared 64-bit atomics");

struct RxccBudget {
  RxccBudgetState* state = nullptr;
  bool initialized = false;
  uint64_t reserved = 0, released = 0, blocked = 0, borrowed = 0, arReserved = 0;
  void initialize(const char* path) {
    if (initialized) return;
    initialized = true;
    if (!path || !*path) return;
    int fd = open(path, O_RDWR | O_CLOEXEC);
    if (fd < 0) return;
    struct stat st;
    if (fstat(fd, &st) == 0 && st.st_size == sizeof(RxccBudgetState)) {
      void* p = mmap(nullptr, sizeof(RxccBudgetState), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
      if (p != MAP_FAILED) {
        state = static_cast<RxccBudgetState*>(p);
        if (__atomic_load_n(&state->magic, __ATOMIC_ACQUIRE) != 0x5258434342554432ULL) {
          munmap(state, sizeof(*state));
          state = nullptr;
        }
      }
    }
    close(fd);
  }
  bool acquire(uint64_t bytes, uint64_t limit, bool progressFloor, bool ar, uint64_t* held) {
    *held = 0;
    if (!state || bytes == 0) return true; // Missing mapping fails open.
    uint64_t old = __atomic_load_n(&state->used, __ATOMIC_RELAXED);
    for (int attempt = 0; attempt < 16; attempt++) {
      bool over = old > limit || bytes > limit-old;
      if (over && !progressFloor) { blocked++; return false; }
      if (UINT64_MAX-old < bytes) { blocked++; return false; }
      uint64_t next = old+bytes;
      if (__atomic_compare_exchange_n(&state->used, &old, next, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
        *held = bytes;
        reserved += bytes;
        if (ar) arReserved += bytes;
        if (over) borrowed++;
        uint64_t peak = __atomic_load_n(&state->peak, __ATOMIC_RELAXED);
        while (peak < next && !__atomic_compare_exchange_n(&state->peak, &peak, next, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
        return true;
      }
    }
    blocked++;
    return false; // Retry in a later proxy poll; never spin indefinitely.
  }
  void release(uint64_t* held) {
    if (*held) {
      __atomic_fetch_sub(&state->used, *held, __ATOMIC_RELAXED);
      released += *held;
      *held = 0;
    }
  }
  ~RxccBudget() {
    if (!state) return;
    __atomic_fetch_add(&state->reserved, reserved, __ATOMIC_RELAXED);
    __atomic_fetch_add(&state->released, released, __ATOMIC_RELAXED);
    __atomic_fetch_add(&state->blocked, blocked, __ATOMIC_RELAXED);
    __atomic_fetch_add(&state->borrowed, borrowed, __ATOMIC_RELAXED);
    __atomic_fetch_add(&state->arReserved, arReserved, __ATOMIC_RELAXED);
    munmap(state, sizeof(*state));
  }
};
#endif
