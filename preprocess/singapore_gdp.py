"""Allocate 2019 raster cell totals to Singapore polygons by overlap area."""

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pyproj
import rasterio
from shapely.geometry import box
from shapely.ops import transform, unary_union
from rasterio.windows import from_bounds

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--regions", type=Path, required=True)
parser.add_argument("--raster", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
if not __debug__:
    raise RuntimeError("Enable validation checks by running Python without -O")
split = json.loads((Path(__file__).resolve().parents[1] / "splits/Singapore.json").read_text())
with args.regions.open("rb") as f:
    ref = pickle.load(f)
tif = args.raster
h = hashlib.sha256()
with tif.open("rb") as f:
    for block in iter(lambda: f.read(4 << 20), b""):
        h.update(block)
assert h.hexdigest() == "bcd9c12c79695c2c6dfdf237cfce200f081b7a7023a52ede7af18e414936cc80"
ids = sorted(ref)
train = set(split["training_region_ids"])
ev = set(split["evaluation_region_ids"])
assert len(train) == 260 and len(ev) == 2341 and not train & ev and train | ev == set(ids)


def proj(src, dst):
    return pyproj.Transformer.from_crs(src, dst, always_xy=True).transform


ll = proj(32648, 4326)
eq = proj(4326, 6933)
geo = {i: transform(ll, ref[i]["region_shape"]) for i in ids}
invalid = [i for i in ids if not geo[i].is_valid]
print("INVALID", len(invalid))
for i in invalid:
    clean = geo[i].buffer(0)
    assert clean.is_valid and abs(clean.area - geo[i].area) < 1e-7 * clean.area
    geo[i] = clean
polys = {i: transform(eq, g) for i, g in geo.items()}
assert all(g.area > 0 and g.is_valid for g in polys.values())
lo, bot, hi, top = np.array([g.bounds for g in geo.values()]).T
print("SG bbox", lo.min(), bot.min(), hi.max(), top.max())
assert 103 < lo.min() < hi.max() < 105 and 1 < bot.min() < top.max() < 2
with rasterio.open(tif) as ds:
    assert (
        ds.crs.to_epsg() == 4326 and ds.count == 1 and ds.scales == (1.0,) and ds.offsets == (0.0,)
    )
    assert np.allclose(ds.res, [1 / 120] * 2) and ds.transform.e < 0
    win = (
        from_bounds(
            lo.min() - 0.02, bot.min() - 0.02, hi.max() + 0.02, top.max() + 0.02, ds.transform
        )
        .round_offsets()
        .round_lengths()
    )
    a = ds.read(1, window=win, masked=True).astype("float64")
    t = ds.window_transform(win)
    assert not np.ma.getmaskarray(a).any() and np.isfinite(a).all() and a.min() >= 0
    print("SG source", a.shape, float(a.min()), float(a.max()), "zero", int((a == 0).sum()))
cells = {}


def bounds(g):
    x, y, x2, y2 = g.bounds
    c0, r0 = ~t * (x, y2)
    c1, r1 = ~t * (x2, y)
    assert c0 >= 0 and r0 >= 0 and c1 < a.shape[1] and r1 < a.shape[0]
    for row in range(int(r0), int(r1) + 1):
        for col in range(int(c0), int(c1) + 1):
            key = row, col
            if key not in cells:
                cells[key] = box(*eq(*(t * (col, row + 1))), *eq(*(t * (col + 1, row))))
            yield key, cells[key]


records = []
totals = []
paths = {}
for i, g in polys.items():
    total = coverage = 0.0
    for key, c in bounds(geo[i]):
        u = g.intersection(c).area
        assert 0 <= u <= c.area * (1 + 1e-8)
        total += u / c.area * float(a[key])
        coverage += u
        if u > 0:
            paths.setdefault(key, []).append(i)
    assert abs(coverage / g.area - 1) < 1e-7, (i, coverage / g.area)
    area = g.area / 1e6
    density = total / 1e6 / area
    records.append((i, int(i in ev), area, total, density))
    totals.append(total)
# Conservation: intersect the union separately, retaining an explicit overlap diagnostic.
union = unary_union(list(polys.values()))
alloc = sum(union.intersection(c).area / c.area * float(a[key]) for key, c in cells.items())
excess = sum(totals) - alloc
print(
    "UNION total, sum, overlap",
    alloc,
    sum(totals),
    excess,
    "area overlap m2",
    sum(x.area for x in polys.values()) - union.area,
)
assert -1e-7 < excess / alloc < 1e-3
evrows = [x for x in records if x[1]]
valid = [x[0] for x in evrows if x[4] > 0]
assert len(valid) > 0 and all(np.isfinite(r[2:]).all() for r in records)
labels = {row[0]: {"gdp": float(row[4])} for row in records}
args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open("xb") as f:
    pickle.dump(labels, f)
print("Positive evaluation labels", len(valid))
