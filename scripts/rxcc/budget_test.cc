#include "rxcc_budget.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <sched.h>
#include <sys/wait.h>

int main() {
  char path[] = "/tmp/rxcc-budget-test-XXXXXX";
  int fd = mkstemp(path);
  assert(fd >= 0);
  RxccBudgetState initial = {0x5258434342554432ULL, 0, 0, 0, 0, 0, 0, 0};
  assert(write(fd, &initial, sizeof(initial)) == sizeof(initial));
  close(fd);
  {
    RxccBudget b;
    b.initialize(path);
    assert(b.state);
    uint64_t held = 0, denied = 0;
    assert(b.acquire(4096, 4096, false, true, &held));
    assert(!b.acquire(1, 4096, false, false, &denied));
    assert(denied == 0);
    assert(b.acquire(1024, 4096, true, false, &denied));
    assert(b.state->used == 5120); // Progress floor deliberately borrows.
    b.release(&denied);
    b.release(&held); // Also covers refund on a cancelled/null irecv.
    b.release(&held); // A cleared slot must not refund twice.
    assert(b.state->used == 0);
  }
  for (int n=0; n<8; n++) {
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
      {
        RxccBudget b;
        b.initialize(path);
        assert(b.state);
        for (int i=0; i<10000; i++) {
          uint64_t held;
          while (!b.acquire(4096, 16384, false, false, &held)) sched_yield();
          b.release(&held);
        }
      }
      _exit(0);
    }
  }
  for (int n=0; n<8; n++) {
    int status;
    assert(wait(&status) > 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0);
  }
  {
    RxccBudget b;
    b.initialize(path);
    assert(b.state->used == 0);
    assert(b.state->reserved == 5120+8ULL*10000*4096);
    assert(b.state->reserved == b.state->released);
    assert(b.state->peak <= 16384);
    assert(b.state->borrowed == 1 && b.state->arReserved == 4096);
    printf("PASS: 8 processes, 80000 reservations; used=0, reserved=released=%llu\n",
           (unsigned long long)b.state->reserved);
  }
  unlink(path);
  {
    RxccBudget missing;
    missing.initialize(path);
    uint64_t held = 99;
    assert(missing.acquire(1, 0, false, false, &held) && held == 0);
  }
}
