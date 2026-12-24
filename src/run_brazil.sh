#!/bin/bash
# The one-time Brazil test (docs/brazil_test_plan.md). Finished runs are skipped.
cd "$(dirname "$0")"
for s in 0 1 2 3 4; do for g in 0 1 2 3 4 5 6; do for q in noQ Q; do for t in none gr4j hbv lin own2 own6; do echo brazil_g${g}_${t}_${q}_s$s; done; done; done; done | xargs -P ${1:-4} -n 1 python3 two_country.py
