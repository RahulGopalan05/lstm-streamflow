import struct, numpy as np, matplotlib.pyplot as plt, hydro as h
BLUE, ORANGE, AQUA, INK, MUTE, GRID = '#257de0', '#f47230', '#00b894', '#191919', '#666666', '#e4e4e4'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#999999', 'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': MUTE, 'ytick.color': MUTE,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .6, 'axes.axisbelow': True,
    'legend.frameon': False, 'figure.dpi': 110, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'pdf.fonttype': 42, 'axes.titlesize': 9.5, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left'})
def save(fig, name):
    d = h.OUT / 'figures'; d.mkdir(exist_ok=True)
    for e in ('png', 'pdf'): fig.savefig(d / f'{name}.{e}')
def catchment_polygons():
    b = h.DATA / 'shapefiles_catchment'; raw = (b / 'catchments.dbf').read_bytes(); n, hl, rl = struct.unpack('<IHH', raw[4:12])
    ids = [int(raw[hl + i * rl + 1:hl + (i + 1) * rl].strip()) for i in range(n)]; s = (b / 'catchments.shp').read_bytes(); pos, out = 100, {}
    for g in ids:
        ln = struct.unpack('>i', s[pos + 4:pos + 8])[0] * 2; c = s[pos + 8:pos + 8 + ln]; pos += 8 + ln
        np_, npt = struct.unpack('<2i', c[36:44]); parts = list(np.frombuffer(c, '<i4', np_, 44)) + [npt]; xy = np.frombuffer(c, '<f8', npt * 2, 44 + 4 * np_).reshape(-1, 2)
        out[g] = [xy[a:b_] for a, b_ in zip(parts, parts[1:])]
    return out
def cdf(ax, x, **k):
    x = np.sort(x); ax.step(x, np.arange(1, len(x) + 1) / len(x), where='post', lw=2, **k)
