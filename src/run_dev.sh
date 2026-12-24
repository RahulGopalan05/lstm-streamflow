#!/bin/bash
cd "$(dirname "$0")"
for s in 91 92 93; do for y in 2 6; do for q in noQ Q; do for l in 10 3; do for k in none own gr4j hbv; do echo ${k}_${q}_y${y}_l${l}_s$s; done; done; done; done; done | xargs -P ${1:-4} -n 1 python3 dev_recipe.py
