"""Map of the Brazilian gauges used in the test. Reads the CAMELS-BR catchment boundaries (GeoPackage) without extra packages. Writes fig11_brazil_map."""
import sqlite3, struct, tempfile, zipfile, numpy as np, matplotlib.pyplot as plt, figures as f, two_country as C, hydro as h
def rings(b):
    """Outer rings of a little-endian GeoPackage multipolygon."""
    p = 8 + {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(b[3] >> 1) & 7]; n = struct.unpack('<I', b[p + 5:p + 9])[0]; p += 9; out = []
    for _ in range(n):
        k = struct.unpack('<I', b[p + 5:p + 9])[0]; p += 9
        for j in range(k):
            m = struct.unpack('<I', b[p:p + 4])[0]; xy = np.frombuffer(b, '<f8', 2 * m, p + 4).reshape(-1, 2); p += 4 + 16 * m
            if j == 0: out.append(xy)
    return out
if __name__ == '__main__':
    used = set(int(i) for i in C.data('brazil')['ids'])
    with tempfile.TemporaryDirectory() as t:
        z = zipfile.ZipFile(next((h.ROOT / 'data/camels_br').glob('12_*.zip'))); path = z.extract(next(n for n in z.namelist() if n.endswith('.gpkg')), t); db = sqlite3.connect(path)
        rows = db.execute('select gauge_id, geom, gauge_lat, gauge_lon from camels_br_catchments').fetchall(); db.close()
    R = [(int(g), rings(b), float(y), float(x)) for g, b, y, x in rows]; size = lambda r: sum(np.prod(np.ptp(k, 0)) for k in r[1])
    fig, a = plt.subplots(figsize=(5.4, 5.2)); a.grid(False)
    for keep, col, zo in ((False, '#dddddd', 1), (True, f.BLUE, 2)):
        for r in sorted((r for r in R if (r[0] in used) == keep), key=lambda r: -size(r)):
            for k in r[1]: a.fill(*k[::max(1, min(6, len(k) // 40))].T, fc=col, ec='white', lw=.25, alpha=.55 if keep else 1, zorder=zo)
    s = np.array([(r[3], r[2]) for r in R if r[0] in used]); a.plot(*s.T, 'o', ms=1.8, c=f.INK, zorder=3)
    a.set_aspect(1 / np.cos(np.radians(15))); a.set_xlabel('Longitude (°E)'); a.set_ylabel('Latitude (°N)'); fig.tight_layout(); f.save(fig, 'fig11_brazil_map'); print(len(s), 'used,', len(R) - len(s), 'not used')
