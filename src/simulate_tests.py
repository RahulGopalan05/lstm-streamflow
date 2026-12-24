"""False-positive rates of the Wilcoxon signed-rank test and the basin sign-flip test when there is no true effect.
Simulated change at a gauge = basin effect (sd 1) + gauge effect (sd s), with the real assignment of the 98 Indian gauges to 14 river basins.
s = 0.5 is strong correlation within basins (0.80); larger s makes the gauges more independent. Writes outputs_v3/tables/table16_test_simulation.csv."""
import numpy as np, pandas as pd, evaluate as e, hydro as h
from scipy import stats
N, FLIPS = 2000, 999
def run(s, seed):
    rng = np.random.default_rng(seed); u, k = np.unique(e.BASIN, return_inverse=True); w = f = 0
    for i in range(N):
        d = rng.normal(size=len(u))[k] + s * rng.normal(size=e.G); w += stats.wilcoxon(d).pvalue < .05; f += e.basin_signflip(d, n=FLIPS, seed=seed * 100000 + i) < .05
    return {'gauge sd': s, 'correlation within basins': 1 / (1 + s ** 2), 'simulations': N, 'Wilcoxon, false positives (%)': 100 * w / N, 'basin sign-flip, false positives (%)': 100 * f / N}
if __name__ == '__main__':
    t = pd.DataFrame([run(s, j) for j, s in enumerate((.5, 1, 2, 3))]); t.to_csv(h.OUT / 'tables/table16_test_simulation.csv', index=False); print(t.round(3).to_string(index=False))
