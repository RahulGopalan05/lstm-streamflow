#!/bin/bash
# India development runs that set the training lengths for Brazil (2005-2009 only). Finished runs are skipped.
cd "$(dirname "$0")"
for s in 91 92 93; do for q in Q noQ; do for t in none gr4j hbv; do echo india_g0_${t}_${q}_s$s; done; done; done | xargs -P ${1:-4} -n 1 python3 two_country.py
