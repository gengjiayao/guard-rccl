#include "rxcc_semantic.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <vector>

int main() {
  // Complete matching rounds must remain a permutation: no duplicated or
  // omitted peer round, including non-power-of-two node counts.
  for (int nodes = 1; nodes <= 16; ++nodes) {
    for (int locals = 1; locals <= 16; ++locals) {
      const int ranks = nodes * locals;
      for (int order = 0; order <= 3; ++order) {
        std::vector<int> seen(ranks, 0);
        for (int index = 0; index < ranks; ++index) {
          int round = rxccA2aRound(index, ranks, locals, order);
          assert(round >= 0 && round < ranks);
          ++seen[round];
          if (order == 0) assert(round == index);
        }
        assert(std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }));
      }
    }
  }
  for (int index = 0; index < 13; ++index) {
    assert(rxccA2aRound(index, 13, 8, 1) == index);
    assert(rxccA2aRound(index, 13, 0, 1) == index);
  }
  for (unsigned phase : {1u, 4u, 39u, 47u}) {
    assert(rxccArStageAt(0, phase, 0) == 1);
    assert(rxccArStageAt(0, phase, phase - 1) == 1);
    assert(rxccArStageAt(0, phase, phase) == 2);
    assert(rxccArStageAt(0, phase, 2 * phase - 1) == 2);
    assert(rxccArStageAt(0, phase, 2 * phase) == 1);
    assert(rxccArStageAt(1, phase, phase) == 1);
    assert(rxccArStageAt(2, phase, 0) == 2);
  }
  assert(rxccArStageAt(0, 0, 100) == 0);
  assert(!rxccArSendPriority(0, 1, 2));
  assert(rxccArSendPriority(1, 2, 2));
  assert(!rxccArSendPriority(1, 3, 2));
  assert(rxccArSendPriority(2, 100, 2));
  assert(!rxccArServicePriority(0, 2, true));
  assert(rxccArServicePriority(2, 2, false));
  assert(!rxccArServicePriority(2, 1, true));
  assert(rxccArServicePriority(3, 1, true));
  puts("PASS: 1024 round permutations, uneven-layout fallback and phase boundaries");
}
