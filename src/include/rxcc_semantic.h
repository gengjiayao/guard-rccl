#ifndef RCCL_RXCC_SEMANTIC_H_
#define RCCL_RXCC_SEMANTIC_H_

// Reorder complete matching rounds, keeping each round's original channel and
// connection identity. Every rank uses the same permutation on uniform nodes.
inline int rxccA2aRound(int index, int ranks, int locals, int order) {
  if (locals <= 0 || ranks % locals != 0) return index;
  int nodes = ranks / locals;
  if (order == 1) return (index % nodes) * locals + index / nodes;
  if (order == 2) return (index + locals) % ranks;
  if (order == 3) return ((index % nodes + 1) % nodes) * locals + index / nodes;
  return index;
}

inline bool rxccArSendPriority(int mode, unsigned long long remaining,
                               unsigned long long tailSteps) {
  return mode == 2 || (mode == 1 && remaining <= tailSteps);
}

// Ring repeats reduce-scatter then all-gather for every chunk loop. Tree
// direction comes from the collective DAG, not from packet/transport counters.
inline int rxccArStageAt(int treeStage, unsigned phaseSteps,
                        unsigned long long step) {
  if (treeStage == 1 || treeStage == 2) return treeStage;
  if (phaseSteps) return 1 + (step / phaseSteps) % 2;
  return 0;
}

inline bool rxccArServicePriority(int mode, int stage, bool tail) {
  return mode == 5 || (mode == 1 && tail) || (mode == 2 && stage == 2) ||
    (mode == 3 && (stage == 2 || tail)) || (mode == 4 && stage == 1);
}
#endif
