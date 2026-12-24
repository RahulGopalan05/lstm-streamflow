import nbformat as nbf,json,os
TXT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'notebook_text.json')
T=json.load(open(TXT)) if os.path.exists(TXT) else {}
C=[];md=lambda k,s:C.append(nbf.v4.new_markdown_cell(s+('\n\n'+T[k] if k in T else '')));code=lambda s:C.append(nbf.v4.new_code_cell(s.strip()))
md('intro','''# When does a physics model help an LSTM forecast river flow?
**One-day-ahead streamflow forecasting with conceptual models and regional LSTMs, India and Brazil**

The code is in `src/`; this notebook runs the checks, scores the models and makes every table and figure.''')
md('protocol','''## Study design

| Item | Choice |
|---|---|
| Task | Forecast day *t* flow at the end of day *t-1* |
| Periods | Train 1981-2004, validate 2005-2009, test 2010-2020 (1980 is GR4J warm-up) |
| Main setting | Nothing from day *t* is used by any model. A second setting gives day-*t* weather to **every** model |
| Models | LSTM; LSTM + GR4J inputs; LSTM predicting GR4J's error. All use the same size, training and gauges |
| Discharge access | Each model is trained with and without observed flow up to *t-1* |
| Baselines | Persistence, linear regression, GR4J, GR4J + error correction |
| Tuning | Size and dropout chosen on validation years with separate seeds. No choice uses test scores |
| Seeds | 10 in the main experiment, 5 elsewhere; the forecast is the seed average |
| Main test | Median change in NSE across gauges, sign-flip test by river basin, Holm-corrected over 7 planned comparisons |

Soil-moisture reanalysis is deliberately left out of the inputs: it is itself model output, so it would give the "no physics" LSTM hidden physics.''')
code('''
import sys, subprocess; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import matplotlib.dates as mdates
import hydro as h
if not (h.OUT / 'prepared.npz').exists(): subprocess.run([sys.executable, 'src/prepare.py'], check=True)
subprocess.run(['bash', 'src/run_all.sh', '4'], check=True, capture_output=True)      # skips finished runs
subprocess.run(['bash', 'src/run_ext.sh', '4'], check=True, capture_output=True)      # both together: about 2 h from scratch
import evaluate as e, figures as f
from IPython.display import display
TAB = h.OUT / 'tables'; pd.options.display.float_format = '{:.3f}'.format
print(len(list((h.OUT / 'runs').glob('F_*_s[0-9].npz'))) + len(list((h.OUT / 'runs').glob('P_*_s[0-9].npz'))), 'trained models,', e.G, 'gauges,', len(set(e.BASIN)), 'river basins')''')
md('tests','## 1. Code checks\nGR4J against an independent implementation, water-balance closure, no use of future data, and metrics.')
code('''
import test_hydro
for n in dir(test_hydro):
    if n.startswith('test_'): getattr(test_hydro, n)(); print('PASS', n)
r = subprocess.run([sys.executable, 'src/test_train.py'], capture_output=True, text=True); print(r.stdout); assert r.returncode == 0, r.stderr
r = subprocess.run([sys.executable, 'src/test_extensions.py'], capture_output=True, text=True); print(r.stdout); assert r.returncode == 0, r.stderr
r = subprocess.run([sys.executable, 'src/test_teacher.py'], capture_output=True, text=True); print(r.stdout); assert r.returncode == 0, r.stderr''')
md('qc','## 2. Data quality control\nThe rules look only at observations and rainfall, never at model scores.')
code('''
qc = pd.read_csv(TAB / 'qc_all_gauges.csv', index_col=0); qc['reasons'] = qc.reasons.fillna('')
print('Kept', qc.keep.sum(), 'of', len(qc)); display(pd.Series(h.QC, name='threshold').to_frame())
display(qc.reasons[qc.reasons != ''].str.split(', ').explode().value_counts().rename('gauges failing (a gauge can fail several)').to_frame())
allA = h.attrs(); old = {8013: 'Kantamal', 8036: 'Sundergarh', 3071: 'Pathagudem', 3005: 'Ashti', 4021: 'Karad'}
display(qc.loc[list(old), ['max_annual_rr', 'median_rr', 'max_daily', 'keep', 'reasons']].rename(index=old))
ids, Qraw, met, _, _ = h.load_raw(); i = list(ids).index(3071)
d = pd.DataFrame({'year': h.YEAR, 'flow': Qraw[i], 'rain': met[i, :, 0]}).dropna().groupby('year').agg(flow=('flow', 'sum'), rain=('rain', 'sum'), days=('flow', 'size'))
d = d[d.days >= 300]
fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.6), width_ratios=[1, 1.15])
P = f.catchment_polygons(); a = ax[0]; a.grid(False)
for keep, col, z in ((False, '#dddddd', 1), (True, f.BLUE, 2)):
    for g in sorted(qc.index[qc.keep == keep], key=lambda g: -allA.ghi_area[g]):
        for ring in P[g][:1]: a.fill(*ring[::20].T, fc=col, ec='white', lw=.3, alpha=.55 if keep else 1, zorder=z)
s = allA.loc[qc.index[qc.keep]]; a.plot(s.ghi_lon, s.ghi_lat, 'o', ms=3, c=f.INK, zorder=3)
a.set_aspect(1 / np.cos(np.radians(18))); a.set_xlabel('Longitude (°E)'); a.set_ylabel('Latitude (°N)'); a.set_title(f'(a) {len(s)} gauges kept (blue), {len(qc) - len(s)} rejected (grey)')
a = ax[1]; a.plot(d.index, d.rain, c=f.BLUE, lw=2); a.plot(d.index, d.flow, c=f.ORANGE, lw=2); a.set_yscale('log'); a.set_ylabel('mm per year'); a.set_title('(b) Rejected gauge: Pathagudem')
a.text(1983, 2600, 'Rainfall'); a.text(1994, 265, 'Recorded flow'); a.set_ylim(200, 12000); fig.tight_layout(); f.save(fig, 'fig1_map_and_qc')''')
md('skill','## 3. Main result: forecast skill without future rainfall\nPI is skill relative to persistence: above 0 means better than assuming tomorrow equals today. CSI, POD and FAR describe days above each gauge\'s 98th percentile of training flow.')
code('''
M = e.mask(PERIOD); NAMES = {'lstm': 'LSTM', 'phys': 'LSTM + GR4J inputs', 'resid': 'LSTM on GR4J error'}
def collect(rain='F', suffix='', years=24):
    p = {(k, 'recent flow' if k != 'GR4J' else 'no recent flow'): v for k, v in e.baselines(years, rain).items()}
    for q, ql in (('noQ', 'no recent flow'), ('Q', 'recent flow')):
        for m, ml in NAMES.items(): p[ml, ql] = e.lstm(f'{rain}_{q}_{m}{suffix}').mean(0)
    return p
def skill(p):
    s = {k: e.scores(v, M) for k, v in p.items()}; r = {}
    for k, x in s.items():
        r[k] = {**x.median().to_dict(), 'NSE 25%': x.NSE.quantile(.25), 'NSE 75%': x.NSE.quantile(.75), 'NSE > 0.5 (%)': 100 * (x.NSE > .5).mean(), 'beats persistence (%)': 100 * (x.PI > 0).mean(), '|PBIAS|': x.PBIAS.abs().median()}
    t = pd.DataFrame(r).T; t.index.names = ['model', 'information']; return s, t[['NSE', 'NSE 25%', 'NSE 75%', 'NSE > 0.5 (%)', 'KGE', '|PBIAS|', 'PI', 'beats persistence (%)', 'CSI', 'POD', 'FAR', 'peak_bias']].sort_index(level=1, sort_remaining=False)
pF = collect(); sF, tF = skill(pF); tF.to_csv(TAB / 'table1_skill.csv'); display(tF)
nF = {k: v.NSE.values for k, v in sF.items()}
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.7), sharey=True)
for a, ql, extra, t in ((ax[0], 'no recent flow', [('GR4J', 'no recent flow')], '(a) Without recent observed flow'), (ax[1], 'recent flow', [('Persistence', 'recent flow'), ('GR4J + error correction', 'recent flow')], '(b) With recent observed flow')):
    for k, c, ls in zip(extra, ('#8a8a8a', '#444444'), ('-', '--')): f.cdf(a, nF[k], color=c, ls=ls, label=k[0])
    for m, c in zip(NAMES.values(), (f.BLUE, f.ORANGE, f.AQUA)): f.cdf(a, nF[m, ql], color=c, label=m)
    a.set_xlim(-.5, 1); a.set_xlabel('NSE, test period'); a.set_title(t); a.legend(loc='upper left', fontsize=8)
ax[0].set_ylabel('Share of gauges at or below'); fig.tight_layout(); f.save(fig, 'fig2_nse_distributions')''')
md('compare','## 4. Does physics help? Planned comparisons\nThe sign-flip test treats each river basin as one unit. The Wilcoxon test is shown for reference only: on simulated basin-correlated noise it gave false positives far above 5%.')
code('''
n, r = 'no recent flow', 'recent flow'
planned = [('GR4J inputs vs LSTM, no recent flow', (NAMES['phys'], n), ('LSTM', n)), ('GR4J error model vs LSTM, no recent flow', (NAMES['resid'], n), ('LSTM', n)),
           ('GR4J inputs vs LSTM, recent flow', (NAMES['phys'], r), ('LSTM', r)), ('GR4J error model vs LSTM, recent flow', (NAMES['resid'], r), ('LSTM', r)),
           ('LSTM vs GR4J, no recent flow', ('LSTM', n), ('GR4J', n)), ('LSTM vs persistence, recent flow', ('LSTM', r), ('Persistence', r)), ('LSTM vs GR4J + error correction, recent flow', ('LSTM', r), ('GR4J + error correction', r))]
c = e.compare(planned, nF); c.to_csv(TAB / 'table2_planned_comparisons.csv'); display(c)
rows = {}                                              # does the conclusion depend on the random seed?
for q, ql in (('noQ', n), ('Q', r)):
    base = [e.nse_all(p, M) for p in e.lstm(f'F_{q}_lstm')]
    for m in ('phys', 'resid'):
        x = [np.median(e.nse_all(p, M) - b) for p, b in zip(e.lstm(f'F_{q}_{m}'), base)]; rows[NAMES[m], ql] = dict(seeds=len(x), lowest=min(x), median=np.median(x), highest=max(x), seeds_positive=int(np.sum(np.array(x) > 0)))
sd = pd.DataFrame(rows).T; sd.to_csv(TAB / 'table2b_seed_robustness.csv'); display(sd)
fig, ax = plt.subplots(2, 1, figsize=(7.4, 3.9), height_ratios=[4, 3])
for a, x, t in ((ax[0], c.iloc[:4], '(a) Adding GR4J to the LSTM'), (ax[1], c.iloc[4:], '(b) LSTM against simple baselines (wider axis)')):
    y = np.arange(len(x))[::-1]; a.axvline(0, c='#999999', lw=1); a.hlines(y, x['CI low'], x['CI high'], color=f.BLUE, lw=2); a.plot(x['median change in NSE'], y, 'o', c=f.BLUE, ms=7, mec='white', mew=1.2)
    a.set_yticks(y, x.index); a.set_ylim(-.6, len(x) - .4); a.grid(axis='y', visible=False); a.set_title(t)
ax[0].set_xticks([-.015, -.01, -.005, 0]); ax[1].set_xlabel('Median change in NSE across gauges (95% CI, resampling river basins)'); fig.tight_layout(); f.save(fig, 'fig3_planned_comparisons')''')
md('scarcity','## 5. Does physics help more when training data are scarce?\nGR4J is recalibrated on the same shortened record. Validation years are unchanged. All rows use 5 seeds.')
code('''
rows, dd = [], {}
for y in (2, 6, 24):
    sfx = '' if y == 24 else f'_y{y}'
    for q, ql in (('noQ', n), ('Q', r)):
        v = {m: e.nse_all(e.lstm(f'F_{q}_{m}{sfx}', range(5)).mean(0), M) for m in NAMES}
        for m in ('phys', 'resid'):
            d_ = v[m] - v['lstm']; lo, hi = e.basin_ci(d_); dd[y, q, m] = d_
            rows.append({'training years': y, 'information': ql, 'model': NAMES[m], 'LSTM NSE': np.median(v['lstm']), 'model NSE': np.median(v[m]), 'median change': np.median(d_), 'CI low': lo, 'CI high': hi, 'p (basin sign-flip)': e.basin_signflip(d_)})
sc = pd.DataFrame(rows); sc['p, Holm'] = e.holm(sc['p (basin sign-flip)']); sc.to_csv(TAB / 'table3_data_scarcity.csv', index=False); display(sc)
fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.2), sharey=True)
for a, ql, t in ((ax[0], n, '(a) Without recent observed flow'), (ax[1], r, '(b) With recent observed flow')):
    a.axhline(0, c='#999999', lw=1)
    for m, col, o in ((NAMES['phys'], f.ORANGE, -.06), (NAMES['resid'], f.AQUA, .06)):
        x = sc[(sc.information == ql) & (sc.model == m)]; X = np.arange(3) + o
        a.vlines(X, x['CI low'], x['CI high'], color=col, lw=2); a.plot(X, x['median change'], 'o-', c=col, ms=7, lw=1.2, mec='white', label=m)
    a.set_xticks(range(3), ['2', '6', '24']); a.set_xlabel('Training years'); a.set_title(t); a.grid(axis='x', visible=False)
ax[0].set_ylabel('Change in NSE vs LSTM'); fig.legend(*ax[0].get_legend_handles_labels(), loc='upper center', ncol=2, fontsize=8, bbox_to_anchor=(.5, 1.06)); fig.tight_layout(); f.save(fig, 'fig4_data_scarcity')''')
md('perfect','## 6. If day-*t* weather were known perfectly\nAn upper bound: observed day-*t* weather stands in for a perfect weather forecast, for every model.')
code('''
pP = collect('P'); sP, tP = skill(pP); tP.to_csv(TAB / 'table4_skill_perfect_weather.csv'); display(tP)
nP = {k: v.NSE.values for k, v in sP.items()}; cP = e.compare(planned[:4], nP); cP.to_csv(TAB / 'table4b_comparisons_perfect_weather.csv'); display(cP)''')
md('where','## 7. Where does physics help?\nExploratory: rank correlation of the NSE change (GR4J inputs minus LSTM) with catchment properties. Benjamini-Hochberg correction across all rows. The p-values treat gauges as independent, so they are optimistic.')
code('''
from scipy import stats
A = e.A; tr = h.period(h.TRAIN); val = e.nse_all(e.baselines()['GR4J'], e.mask(h.VAL))
X = pd.DataFrame({'Area': A.ghi_area, 'Mean slope': A.slope_mean, 'Aridity (PET/P)': e.Z['pet'][:, tr].mean(1) / e.Z['met'][:, tr, 0].mean(1), 'Reservoir storage per area': A.total_storage.fillna(0) / A.ghi_area,
    'Irrigated fraction of dam use': A.irrigation_frac, 'Cropland': A.crops_frac, 'Forest': A.trees_frac, 'Runoff ratio (training)': np.nanmean(e.Q[:, tr], 1) / e.Z['met'][:, tr, 0].mean(1),
    'Flow lag-1 correlation (training)': [pd.Series(q[tr]).autocorr(1) for q in e.Q], 'GR4J NSE (validation)': val}, index=e.IDS)
rows = []
for ql in (n, r):
    d_ = nF[NAMES['phys'], ql] - nF['LSTM', ql]
    for k in X: ok = X[k].notna().values; s = stats.spearmanr(X[k][ok], d_[ok]); rows.append({'information': ql, 'property': k, 'Spearman rho': s.statistic, 'p': s.pvalue})
w = pd.DataFrame(rows); w['p, BH'] = e.bh(w.p); w.to_csv(TAB / 'table5_where_physics_helps.csv', index=False); display(w.pivot(index='property', columns='information', values=['Spearman rho', 'p, BH']))
fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.3), sharey=True)
for a, k, t in ((ax[0], 'GR4J NSE (validation)', '(a) By GR4J skill'), (ax[1], 'Flow lag-1 correlation (training)', '(b) By flow persistence')):
    a.axhline(0, c='#999999', lw=1)
    for ql, col in ((n, f.BLUE), (r, f.ORANGE)): a.plot(X[k], nF[NAMES['phys'], ql] - nF['LSTM', ql], 'o', ms=5.5, c=col, mec='white', mew=.6, alpha=.85, label=ql.capitalize())
    a.set_xlabel(k); a.set_title(t); a.set_ylim(-.3, .3)
out = sum((np.abs(nF[NAMES['phys'], q] - nF['LSTM', q]) > .3).sum() for q in (n, r)); print(out, 'points lie outside the plotted range')
ax[0].set_xlim(-1, 1); print((val < -1).sum(), 'gauges have GR4J validation NSE below -1 and are not drawn in (a)')
ax[0].set_ylabel('Change in NSE from GR4J inputs'); ax[0].legend(fontsize=8); fig.tight_layout(); f.save(fig, 'fig5_where_physics_helps')''')
md('posthoc','### Added after seeing the results\nTwo follow-up checks that were not planned. **(i) Can this design detect a useful input?** Adding recent flow to the LSTM is scored in the same way as adding GR4J. **(ii) Change in NSE from GR4J inputs by thirds of the gauges**, without recent flow.')
code('''
d_ = nF['LSTM', r] - nF['LSTM', n]; lo, hi = e.basin_ci(d_)
display(pd.Series({'median change in NSE': np.median(d_), 'CI low': lo, 'CI high': hi, 'gauges improved (%)': 100 * (d_ > 0).mean(), 'p (basin sign-flip)': e.basin_signflip(d_)}, name='Recent flow added to LSTM').to_frame())
d_ = nF[NAMES['phys'], n] - nF['LSTM', n]
t3 = pd.DataFrame({k: pd.Series(d_, index=e.IDS).groupby(pd.qcut(X[k], 3, labels=['lowest third', 'middle third', 'highest third']), observed=True).median() for k in ('Area', 'Aridity (PET/P)', 'Flow lag-1 correlation (training)')}).T
t3.to_csv(TAB / 'table5b_thirds.csv'); display(t3)''')
md('ungauged','## 8. Rivers never seen in training\nWhole river basins are held out in 5 folds. No model input uses observed flow. GR4J parameters for a gauge come from its 5 most similar gauges in *other* river basins, during training as well as testing.')
code('''
import extensions as x, evaluate_ext as ee
ug = {'GR4J, borrowed parameters': ee.ungauged_gr4j(), **{NAMES[m]: ee.ungauged(m) for m in NAMES}}
uS = {k: e.scores(v, M) for k, v in ug.items()}; tU = pd.DataFrame({k: {**v[['NSE', 'KGE', 'CSI']].median(), 'NSE 25%': v.NSE.quantile(.25), 'NSE 75%': v.NSE.quantile(.75), 'NSE > 0 (%)': 100 * (v.NSE > 0).mean()} for k, v in uS.items()}).T
tU.to_csv(TAB / 'table6_ungauged.csv'); display(tU); nU = {k: v.NSE.values for k, v in uS.items()}
cU = e.compare([('GR4J inputs vs LSTM, ungauged', NAMES['phys'], 'LSTM'), ('GR4J error model vs LSTM, ungauged', NAMES['resid'], 'LSTM'), ('LSTM vs GR4J, ungauged', 'LSTM', 'GR4J, borrowed parameters')], nU); cU.to_csv(TAB / 'table6b_ungauged_comparisons.csv'); display(cU)
fig, a = plt.subplots(figsize=(5, 3.6))
for (k, v), c_, ls in zip(nU.items(), ('#444444', f.BLUE, f.ORANGE, f.AQUA), ('--', '-', '-', '-')): f.cdf(a, v, color=c_, ls=ls, label=k)
a.set_xlim(-1, 1); a.set_xlabel('NSE in unseen river basins'); a.set_ylabel('Share of gauges at or below'); a.legend(fontsize=8, loc='upper left'); f.save(fig, 'fig6_ungauged')''')
md('lead','## 9. Two and three days ahead\nNo information from after the issue day is used. All rows use 5 seeds and the days common to all leads.')
code('''
LB = {l: ee.lead(l) for l in (1, 2, 3)}; ML = M & LB[2][1] & LB[3][1]; rows, D = [], []
for l in (1, 2, 3):
    p = {(k, r if k != 'GR4J' else n): v for k, v in LB[l][0].items()}
    for q, ql in (('noQ', n), ('Q', r)):
        for m in NAMES: p[NAMES[m], ql] = e.lstm(f'F_{q}_{m}', range(5)).mean(0) if l == 1 else ee.runs(f'lead{l}_{q}_{m}')
    v = {k: e.nse_all(a, ML) for k, a in p.items()}; rows += [{'lead (days)': l, 'model': k[0], 'information': k[1], 'median NSE': np.median(a)} for k, a in v.items()]
    for ql in (n, r):
        for m in ('phys', 'resid'): d_ = v[NAMES[m], ql] - v['LSTM', ql]; lo, hi = e.basin_ci(d_); D.append({'lead (days)': l, 'information': ql, 'model': NAMES[m], 'median change': np.median(d_), 'CI low': lo, 'CI high': hi, 'p (basin sign-flip)': e.basin_signflip(d_)})
tL = pd.DataFrame(rows).pivot(index=['information', 'model'], columns='lead (days)', values='median NSE'); tL.to_csv(TAB / 'table7_lead_time.csv'); display(tL)
cL = pd.DataFrame(D); cL['p, Holm'] = e.holm(cL['p (basin sign-flip)']); cL.to_csv(TAB / 'table7b_lead_time_comparisons.csv', index=False); display(cL)
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True)
for a, ql, ks, t in ((ax[0], n, ['GR4J'], '(a) Without recent observed flow'), (ax[1], r, ['Persistence', 'GR4J + error correction'], '(b) With recent observed flow')):
    for k, c_, ls in list(zip(ks, ('#8a8a8a', '#444444'), ('-', '--'))) + list(zip(NAMES.values(), (f.BLUE, f.ORANGE, f.AQUA), '---')): a.plot([1, 2, 3], tL.loc[(ql, k)], 'o', ls=ls, c=c_, lw=2, ms=6, mec='white', label=k)
    a.set_xticks([1, 2, 3]); a.set_xlabel('Lead time (days)'); a.set_title(t); a.legend(fontsize=7.5)
ax[0].set_ylabel('Median NSE'); fig.tight_layout(); f.save(fig, 'fig7_lead_time')''')
md('robust','## 10. Do the findings depend on the quality rules?\n**Looser rules:** models retrained on the larger set. **Stricter rules:** the original models, scored only on gauges that pass.')
code('''
qa = pd.read_csv(TAB / 'qc_all_gauges.csv', index_col=0); st = np.isin(e.IDS, qa.index[x.rekeep(qa, x.STRICT)]); lo_ = ee.Loose(); rows = []
for q, ql in (('noQ', n), ('Q', r)):
    a5 = {m: e.nse_all(e.lstm(f'F_{q}_{m}', range(5)).mean(0), M) for m in NAMES}; aL = {m: lo_.nse(ee.runs(f'loose_{q}_{m}'), PERIOD) for m in NAMES}
    for lab, v, B in (('Main rules', a5, e.BASIN), ('Stricter rules', {m: a[st] for m, a in a5.items()}, e.BASIN[st]), ('Looser rules', aL, lo_.basin)):
        for m in ('phys', 'resid'): d_ = v[m] - v['lstm']; lo, hi = e.basin_ci(d_, basin=B); rows.append({'rules': lab, 'gauges': len(d_), 'information': ql, 'model': NAMES[m], 'LSTM NSE': np.median(v['lstm']), 'median change': np.median(d_), 'CI low': lo, 'CI high': hi, 'p (basin sign-flip)': e.basin_signflip(d_, basin=B)})
tR = pd.DataFrame(rows); tR.to_csv(TAB / 'table8_quality_rules.csv', index=False); display(tR); display(pd.DataFrame({'looser': x.LOOSE, 'main': h.QC, 'stricter': x.STRICT}))''')
md('published','## 11. Against the LSTM published with CAMELS-IND\nThat model was trained on 1991-2015, so only 2016-2020 is unseen by both. It uses same-day weather and no observed flow, so it is matched with our LSTM under perfect day-*t* weather and no recent flow. Ours stopped training in 2004.')
code('''
P2 = PERIOD if PERIOD != h.TEST else (2016, 2020); m2 = e.mask(P2); ok = m2.sum(1) >= 365; safe = np.where(ok[:, None], m2, True & e.COMMON)
a, b = (e.nse_all(p, safe)[ok] for p in (pP['LSTM', n], ee.published_lstm())); lo, hi = e.basin_ci(a - b, basin=e.BASIN[ok])
tPub = pd.Series({'gauges': ok.sum(), 'our LSTM, median NSE': np.median(a), 'published LSTM, median NSE': np.median(b), 'median difference': np.median(a - b), 'CI low': lo, 'CI high': hi, 'p (basin sign-flip)': e.basin_signflip(a - b, basin=e.BASIN[ok])}, name='2016-2020').to_frame(); tPub.to_csv(TAB / 'table9_published_lstm.csv'); display(tPub)''')
md('hydro','## 12. Example forecasts\nThree large rivers from different basins or sub-basins that pass quality control, for the wettest monsoon in the test period with at least 110 observed days. Not chosen by model performance.')
code('''
fig, ax = plt.subplots(3, 1, figsize=(8.6, 7)); DT = h.DATES[e.T0:]
for a, g in zip(ax, (8013, 8036, 3005)):
    i = list(e.IDS).index(g); js = lambda y: (DT.year == y) & (DT.month >= 6) & (DT.month <= 9)
    ok = [y for y in range(max(PERIOD[0], 2005), PERIOD[1] + 1) if e.COMMON[i][js(y)].sum() >= 110]; y = max(ok, key=lambda y: np.nansum(e.OBS[i][js(y)])); k = js(y)
    a.plot(DT[k], e.OBS[i][k], c=f.INK, lw=1.6, label='Observed'); a.plot(DT[k], pF['LSTM', r][i][k], c=f.BLUE, lw=1.6, label='LSTM, recent flow'); a.plot(DT[k], pF[NAMES['phys'], r][i][k], c=f.ORANGE, lw=1.6, label='LSTM + GR4J inputs, recent flow')
    a.set_title(f'{old[g]}, {y}'); a.set_ylabel('Flow (mm/day)'); a.xaxis.set_major_locator(mdates.MonthLocator()); a.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax[0].legend(fontsize=8); fig.tight_layout(); f.save(fig, 'fig8_hydrographs')
display(pd.DataFrame({old[g]: {f'{k[0]} ({k[1]})': v[list(e.IDS).index(g)] for k, v in nF.items()} for g in (8013, 8036, 3005)}))''')
md('teacher','## 13. GR4J as a teacher\nThe LSTM first practises for 15 epochs on GR4J simulated flow for 1981-2004, then trains on observed flow as usual. No observed flow is seen while practising. The method was developed on validation years, and the comparisons were fixed in `docs/teacher_test_plan.md` before any test score was computed. 5 seeds.')
code('''
import evaluate_teacher as et
tP, tS, tV = et.tables(PERIOD); tP.to_csv(TAB / 'table10_teacher_primary.csv'); tS.to_csv(TAB / 'table11_teacher_secondary.csv')
display(tP); display(tS)
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.3), sharey=True)
for a, q, t in ((ax[0], 'noQ', '(a) Without recent observed flow'), (ax[1], 'Q', '(b) With recent observed flow')):
    a.axhline(0, c='#999999', lw=1)
    for m_, lab, col, o in (('teach', 'GR4J as teacher', f.BLUE, -.12), ('phys', 'GR4J as input', f.ORANGE, 0), ('resid', 'GR4J as first guess', f.AQUA, .12)):
        d_ = [tV[y, q][m_] - tV[y, q]['lstm'] for y in et.YRS]; ci = np.array([e.basin_ci(z) for z in d_]); X_ = np.arange(3) + o
        a.vlines(X_, ci[:, 0], ci[:, 1], color=col, lw=2); a.plot(X_, [np.median(z) for z in d_], 'o', c=col, ms=7, mec='white', label=lab)
    a.set_xticks(range(3), et.YRS); a.set_xlabel('Training years'); a.set_title(t); a.grid(axis='x', visible=False)
ax[0].set_ylabel('Median change in NSE vs LSTM'); fig.legend(*ax[0].get_legend_handles_labels(), loc='upper center', ncol=3, fontsize=8, bbox_to_anchor=(.5, 1.06)); fig.tight_layout(); f.save(fig, 'fig9_teacher')''')
md('brazil','## 14. Teachers without calibration: one-time test in Brazil\nThe LSTM practises on GR4J or HBV-type models with **randomly drawn parameters**, which need no flow data. The method was developed on India 2005-2009. The plan (`docs/brazil_test_plan.md`) and code were fixed before any Brazilian model was trained; fingerprints are in `docs/brazil_freeze.txt`. 717 gauges, 420 models, scored once.')
code('''
import two_score as ts, brazil_report as br
r = subprocess.run([sys.executable, 'src/test_two_country.py'], capture_output=True, text=True); print(r.stdout); assert r.returncode == 0, r.stderr
b1, b2, _ = ts.brazil(); saved = pd.read_csv(TAB / 'table12_brazil_primary.csv'); assert np.allclose(b1['median change'], saved['median change'], atol=1e-9); print('Matches the saved one-time scores')
display(b1); display(b2); print('India, development years 2005-2009'); display(br.india_dev()); br.figure()''')
md('brazil2','### Added after the Brazil scores were seen\nSimple baselines, KGE and high-flow scores. CSI is for days above the 98th percentile of 1981-2004 flow.')
code('''
b3, b4 = br.added_later(); display(b3); display(b4)''')
md('concl','## 15. Conclusions')
md('limits','''## 16. Limitations
- The test years had already been used for the first experiments when the teacher method was planned. Its test plan was fixed before scoring.
- Leads of 2 and 3 days assume no rain in between. Operational use would add a rainfall forecast.
- IMD daily rainfall is measured over 24 hours ending in the morning, so "day *t*" rainfall and flow do not align exactly.
- Quality control uses the full flow record, including test years, and favours gauges with a consistent water balance. Results may not carry over to the 144 rejected gauges.
- GR4J is one lumped model without reservoirs or irrigation; its exchange parameter reaches the search limit at many gauges.
- In Brazil, training lengths came from India and were too short for the plain LSTM. The 2-year gain survives a severe check, but its size depends on training length.
- In Brazil, a 2-year LSTM, with or without a teacher, detects high flows less well than persistence.
- All gauges in an experiment have equally short records. One short record among long ones is untested.
- Test years are shared across models, and 14 river basins limit statistical power.

## 17. Reproducing this
`bash src/run_all.sh`, `bash src/run_ext.sh` and `bash src/run_teacher.sh`; for Brazil `brazil_prepare.py`, `brazil_calibrate.py` and `bash src/run_brazil.sh`; then run this notebook. GR4J needs `gcc`; LSTMs need PyTorch (a GPU is strongly advised). All models finish in about seven hours on an RTX 4070 SUPER.

Data: Mangukiya et al. (2025), *Earth System Science Data* 17, 461-491, doi:10.5194/essd-17-461-2025; Chagas et al. (2020), *Earth System Science Data* 12, 2075-2096, doi:10.5194/essd-12-2075-2020. GR4J: Perrin et al. (2003), *Journal of Hydrology* 279, 275-289.''')
import sys
src='PERIOD = h.%s'%(sys.argv[2] if len(sys.argv)>2 else 'TEST')
C[2].source+='\n'+src
nb=nbf.v4.new_notebook(cells=C,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}});nbf.write(nb,sys.argv[1])
