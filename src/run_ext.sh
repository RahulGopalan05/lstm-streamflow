#!/bin/bash
# Additional experiments (finished runs are skipped).
cd "$(dirname "$0")"; [ -f ../outputs_v3/ext.npz ] && [ -f ../outputs_v3/prepared_loose.npz ] || python3 extensions.py prepare || exit 1
for s in 0 1 2 3 4; do for m in lstm phys resid; do
  for k in 0 1 2 3 4; do echo ung_f${k}_${m}_s$s; done
  for q in Q noQ; do for l in lead2 lead3 loose; do echo ${l}_${q}_${m}_s$s; done; done
done; done | xargs -P ${1:-4} -n 1 python3 extensions.py
