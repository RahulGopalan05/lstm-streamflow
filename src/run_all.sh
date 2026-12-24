#!/bin/bash
# Trains every model used in the paper (finished runs are skipped). About an hour on an RTX 4070 SUPER.
cd "$(dirname "$0")"; J=${1:-4}
{ for s in 0 1 2 3 4 5 6 7 8 9; do for q in Q noQ; do for m in lstm phys resid; do echo F_${q}_${m}_s$s; done; done; done
  for s in 0 1 2 3 4; do for q in Q noQ; do for m in lstm phys resid; do echo P_${q}_${m}_s$s; done; done; done
  for s in 0 1 2 3 4; do for y in 6 2; do for q in Q noQ; do for m in lstm phys resid; do echo F_${q}_${m}_y${y}_s$s; done; done; done; done
} | xargs -P $J -n 1 python3 train.py
