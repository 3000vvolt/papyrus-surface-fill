"""Rank small TIFXYZ repairs using the official exporter and renderer.
Run with local inputs. Only writes to a new output directory.
"""
import argparse
import csv
import json
import itertools
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from surface_fill import propose, read_grid, save, valid


def dump(folder, p):
    folder.mkdir(parents=True)
    for i, axis in enumerate("xyz"):
        Image.fromarray(np.ascontiguousarray(p[..., i], dtype="<f4")).save(folder / (axis + ".tif"))
    meta = dict(type="seg", uuid=folder.name, format="tifxyz", scale=[0.05, 0.05])
    (folder / "meta.json").write_text(json.dumps(meta))


def call(cmd, path):
    with path.open("wb") as f:
        result = subprocess.run([str(x) for x in cmd], stdout=f, stderr=subprocess.STDOUT,
                                env={**os.environ, "OMP_NUM_THREADS":"4"}, timeout=150,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        raise RuntimeError("Native tool failed. See " + str(path))


def reference(batch, folder, exporter):
    # Isolated tiles have a full three-cell context before outer padding.
    source = folder / "source"
    dump(source, batch)
    obj = folder / "baseline.obj"
    call([exporter, source, obj, "--inpaint"], folder / "export.log")
    points, uvs = [], []
    with obj.open(encoding="utf8") as f:
        for line in f:
            if line.startswith("v "):
                points.append(list(map(float, line.split()[1:])))
            elif line.startswith("vt "):
                uvs.append(list(map(float, line.split()[1:3])))
    out = np.full_like(batch, -1)
    indices = np.rint(np.array(uvs)[:, ::-1] / 20).astype(int)
    if (len(indices) != len(points) or len(np.unique(indices, axis=0)) != len(points)
            or (indices < 0).any() or (indices >= batch.shape[:2]).any()):
        raise ValueError("Unexpected OBJ vertex layout")
    out[tuple(indices.T)] = points
    known = valid(batch)
    if not np.allclose(batch[known], out[known], rtol=0, atol=1e-5):
        raise ValueError("OBJ changed known coordinates")
    return out


def layers(grid, folder, volume, renderer):
    dump(folder, grid)
    target = folder / "slices"
    target.mkdir()
    args = ["-v", volume, "-s", folder, "--scale", 1, "-g", 0, "--cache-gb", 1,
            "-n", 9, "--surface-interpolation", "bicubic", "--tif-output", target]
    call([*renderer, *(p.as_posix() if isinstance(p, Path) else p for p in args)], folder / "render.log")
    files = sorted(target.glob("*.tif"))
    if len(files) != 9:
        raise ValueError("Expected exactly nine slices")
    a = np.stack([np.asarray(Image.open(p)) for p in files])
    if a.shape != (9, grid.shape[0] * 20, grid.shape[1] * 20) or a.dtype != np.uint8:
        raise ValueError("Expected an 8-bit map at native resolution")
    return a


def rates(a, mask):
    y, x = np.mgrid[:mask.shape[0] * 20, :mask.shape[1] * 20]
    roi = ndimage.map_coordinates(mask.astype(float), [(y+.5)/20, (x+.5)/20], order=1) >= .5
    return [float(np.mean(a[4-d:5+d, roi].max(0) >= 128)) for d in (1, 4)]


def accept(stock, alt):
    return alt[0] - stock[0] >= .10 and alt[1] >= .90 and alt[1] >= stock[1] - .01


def map_available(volume, spec, first, second):
    """Require non-empty local chunks around the hole and its one-cell rim.

    Missing chunks can mean zero fill or an incomplete download. Abstain in
    either case. This is a local presence test, not a check of registration.
    """
    xyz = np.vstack([a[2:-2, 2:-2].reshape(-1, 3) for a in (first, second)])
    lo = np.floor(xyz.min(axis=0)).astype(int)[::-1] - 9
    hi = np.ceil(xyz.max(axis=0)).astype(int)[::-1] + 9
    if (lo < 0).any() or (hi >= spec["shape"]).any():
        return False
    sep = spec.get("dimension_separator", ".")
    chunks = np.asarray(spec["chunks"], dtype=int)
    if sep not in (".", "/") or chunks.shape != (3,) or (chunks <= 0).any():
        raise ValueError("Invalid Zarr v2 chunk layout")
    axis = [range(a, b + 1) for a, b in zip(lo // chunks, hi // chunks)]
    for idx in itertools.product(*axis):
        path = volume / "0" / sep.join(map(str, idx))
        if not path.is_file() or path.stat().st_size == 0:
            return False
    return True


def evaluate(src, dest, volume, exporter, renderer, only=None):
    src, dest, volume = map(Path, (src, dest, volume))
    for path in (src, volume):
        if path.resolve() in [dest.resolve(), *dest.resolve().parents]:
            raise ValueError("The output must be separate from both inputs")
    grid, meta = read_grid(src)
    if not np.allclose(meta["scale"], .05):
        raise ValueError("Only grids with a step of 20 level-zero voxels are supported")
    spec = json.loads((volume / "0" / ".zarray").read_bytes())
    if (spec["dtype"] not in ("|u1", "uint8") or len(spec["shape"]) != 3
            or spec.get("zarr_format") != 2 or spec.get("order") != "C"):
        raise ValueError("Expected uint8 Z,Y,X at level zero")
    dest.mkdir(parents=True, exist_ok=False)
    proposal, decisions = propose(grid, "blend", only)
    if only and set(only) != {(r["row"], r["col"]) for r in decisions}:
        raise ValueError("A requested location is not an interior gap origin")
    queue = [r for r in decisions if r["status"] == "proposed"]
    accepted = set()
    for start in range(0, len(queue), 36):
        block = queue[start:start+36]
        folder = dest / ("batch_%04d" % start)
        ncol = min(6, len(block))
        shape = (16 * ((len(block)+ncol-1)//ncol), 16*ncol, 3)
        before = np.full(shape, -1, dtype=np.float32)
        after = before.copy()
        tiles = []
        for j, record in enumerate(block):
            y, x, h, w = (record[k] for k in ("row", "col", "height", "width"))
            sl = np.s_[y-3:y+h+3, x-3:x+w+3]
            loc = ~valid(grid[sl])
            if (proposal[sl] < 0).any() or (proposal[sl] >= np.asarray(spec["shape"])[::-1]-1).any():
                record["status"] = "outside"
                continue
            ty, tx = divmod(j, ncol)
            ty, tx = ty*16, tx*16
            p = np.s_[ty:ty+h+6, tx:tx+w+6]
            before[p], after[p] = grid[sl], proposal[sl]
            tiles.append((record, loc, ty, tx))
        if not tiles:
            continue
        stock = reference(before, folder, exporter)
        if not np.array_equal(valid(stock), valid(after)):
            raise ValueError("Unexpected invalid or extra output vertices")
        complete = []
        for record, mask, ty, tx in tiles:
            tile = np.s_[ty:ty+mask.shape[0], tx:tx+mask.shape[1]]
            if not map_available(volume, spec, stock[tile], after[tile]):
                record["status"] = "missing_map"
            else:
                complete.append((record, mask, ty, tx))
        tiles = complete
        if not tiles:
            continue
        for name, coords in (("stock", stock), ("blend", after)):
            a = layers(coords, folder/name, volume, renderer)
            for record, mask, ty, tx in tiles:
                layer = a[:, ty*20:(ty+mask.shape[0])*20, tx*20:(tx+mask.shape[1])*20]
                record[name+"_1"], record[name+"_4"] = rates(layer, mask)
        for record, _, _, _ in tiles:
            if accept((record["stock_1"], record["stock_4"]), (record["blend_1"], record["blend_4"])):
                accepted.add((record["row"], record["col"]))
                record["status"] = "candidate"
            else:
                record["status"] = "no_clear_gain"
    with (dest / "ranking.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=["row","col","height","width","nodes","status",
                                        "relative_mad","stock_1","stock_4","blend_1","blend_4"])
        w.writeheader()
        w.writerows(decisions)
    if accepted:
        save(src, dest / "preview", "blend", accepted)
    print(len(accepted), "candidates. Check continuity in the original scan before use.")
    return decisions


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("volume", type=Path, help="Local aligned M7 probability volume, not raw CT")
    ap.add_argument("--exporter", default="vc_tifxyz2obj")
    ap.add_argument("--renderer", default="vc_render_tifxyz")
    ap.add_argument("--only", type=int, nargs=2, metavar=("ROW","COL"), action="append")
    args = ap.parse_args()
    try:
        evaluate(args.input, args.output, args.volume, args.exporter, [args.renderer],
                 set(map(tuple, args.only)) if args.only else None)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.TimeoutExpired) as error:
        ap.error(str(error))


if __name__ == "__main__":
    main()

