#!/bin/bash
# GR4J-as-teacher experiment (finished runs are skipped).
cd "$(dirname "$0")"; J=${1:-4}
{ for s in 0 1 2 3 4; do
  for y in 2 6 24; do for q in noQ Q; do for k in teach shuf long; do echo ${k}_${q}_y${y}_s$s; done; done; done
  for f in 0 1 2 3 4; do echo uteach_f${f}_s$s; done
  for q in noQ Q; do echo fbase_${q}_y2_s$s; echo fteach_${q}_y2_s$s; done
done; } | xargs -P $J -n 1 python3 teacher.py
