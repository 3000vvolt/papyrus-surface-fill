"""Opt-in offline TIFXYZ small-hole proposal generator. No changes to input."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image
from scipy import ndimage


def valid(a):
    return np.isfinite(a).all(axis=-1) & (a[..., 0] != -1)


def read_grid(src):
    meta = json.loads((src / "meta.json").read_bytes())
    if meta.get("format") != "tifxyz":
        raise ValueError("Expected a TIFXYZ metadata file")
    if meta.get("channels") or any(src.glob("*mask*")):
        raise ValueError("A sidecar mask or additional channels need a separate conversion")
    scale = np.asarray(meta.get("scale"), dtype=float)
    if scale.shape != (2,) or not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("Expected two positive finite scales")
    arrays = []
    for axis in "xyz":
        with Image.open(src / (axis + ".tif")) as image:
            if image.mode != "F" or image.n_frames != 1:
                raise ValueError("Only single-frame float32 coordinates are supported")
            arrays.append(np.array(image, dtype=np.float32))
    return np.stack(arrays, axis=-1), meta


@lru_cache(maxsize=64)
def operators(shape, mask_bytes):
    mask = np.frombuffer(mask_bytes, dtype=np.bool_).reshape(shape)
    eye = np.eye(mask.size).reshape(*shape, -1)
    lap = (4 * eye[1:-1, 1:-1] - eye[:-2, 1:-1] - eye[2:, 1:-1]
           - eye[1:-1, :-2] - eye[1:-1, 2:]).reshape(-1, mask.size)
    third = np.vstack([np.diff(eye, 3, axis=i).reshape(-1, mask.size) for i in (0, 1)])
    for_unknown = mask.ravel()
    result = []
    for a in (lap, third):
        a = a[np.any(a[:, for_unknown] != 0, axis=1)]
        coef, _, rank, _ = np.linalg.lstsq(a[:, for_unknown], -a[:, ~for_unknown], rcond=None)
        if rank != mask.sum():
            raise ValueError("Underdetermined gap")
        result.append(coef)
    return tuple(result)


def proposal(p, mask):
    """Both linear fits depend only on observed samples."""
    lap, third = operators(mask.shape, mask.tobytes())
    obs = np.asarray(p[~mask], dtype=np.float64)
    return (lap @ obs + third @ obs) / 2


def check_shape(p, m, candidate):
    work = p.astype(float)
    work[m] = candidate
    if not valid(work).all():
        return "nonfinite", 0.0
    observed, new = [], []
    for axis in (0, 1):
        edges = np.linalg.norm(np.diff(work, axis=axis), axis=-1)
        v = m if axis == 0 else m.T
        unknown = v[:-1] | v[1:]
        edges = edges if axis == 0 else edges.T
        observed.extend(edges[~unknown])
        new.extend(edges[unknown])
    step = float(np.median(observed))
    if step < 1e-9:
        return "degenerate", 0.0
    mad = float(np.median(np.abs(np.array(observed) / step - 1)))
    if min(new) < 0.70 * step or max(new) > 1.30 * step:
        return "stretch", mad
    a, b, c, d = work[:-1, :-1], work[1:, :-1], work[:-1, 1:], work[1:, 1:]
    n0, n1 = np.cross(b - a, c - a), np.cross(c - d, b - d)
    affected = m[:-1, :-1] | m[1:, :-1] | m[:-1, 1:] | m[1:, 1:]
    rim = ndimage.binary_dilation(affected) & ~affected
    direction = (n0[rim] + n1[rim]).mean(axis=0)
    length = np.linalg.norm(direction)
    if length < 1e-10:
        return "ambiguous_normal", mad
    for normals in (n0, n1):
        signed = normals[affected] @ (direction / length)
        if np.min(signed) < 0.25 * step ** 2:
            return "fold", mad
    return "ok", mad


def propose(grid, mode="guarded", only=None):
    good = valid(grid)
    lab, _ = ndimage.label(~good, np.ones((3, 3)))
    output = grid.copy()
    rows = []
    for i, (ys, xs) in enumerate(ndimage.find_objects(lab), 1):
        y, x, h, w = ys.start, xs.start, ys.stop - ys.start, xs.stop - xs.start
        if only is not None and (y, x) not in only:
            continue
        clearance = min(y, x, good.shape[0] - ys.stop, good.shape[1] - xs.stop)
        if clearance == 0:
            continue
        row = dict(row=y, col=x, height=h, width=w, nodes=int((lab[ys, xs] == i).sum()),
                   status="too_large", relative_mad=None)
        rows.append(row)
        if max(h, w) > 7:
            continue
        if clearance < 3:
            row["status"] = "border"
            continue
        sl = np.s_[y-3:ys.stop+3, x-3:xs.stop+3]
        m = lab[sl] == i
        if not good[sl][~m].all():
            row["status"] = "other_gap"
            continue
        point = proposal(grid[sl], m).astype(np.float32)
        result, mad = check_shape(grid[sl], m, point)
        row["relative_mad"] = mad
        row["status"] = result
        if result != "ok":
            continue
        if mode == "guarded" and mad < 0.0025:
            row["status"] = "regular_grid"
            continue
        output[sl][m] = point
        row["status"] = "proposed"
    return output, rows


def save(src, dst, mode="guarded", only=None):
    src, dst = Path(src).resolve(), Path(dst).resolve()
    if dst == src or src in dst.parents:
        raise ValueError("Choose an output directory outside the input")
    if dst.exists():
        raise FileExistsError("Choose a new directory. Existing files are never replaced.")
    grid, meta = read_grid(src)
    out, log = propose(grid, mode, only)
    if only and set(only) != {(r["row"], r["col"]) for r in log}:
        raise ValueError("A requested location is not the top left of an interior gap's bounding box")
    mask = ~valid(grid) & valid(out)
    if not np.any(mask):
        raise ValueError("No eligible holes. No output created. " + str(log[:4]))
    dst.mkdir(parents=True)
    new = dst / "surface"
    new.mkdir()
    for index, axis in enumerate("xyz"):
        Image.fromarray(np.ascontiguousarray(out[..., index], dtype="<f4")).save(new / (axis + ".tif"))
    xyz = out[valid(out)]
    metadata = dict(format="tifxyz", type="seg", scale=meta["scale"], uuid=uuid4().hex,
                    bbox=[xyz.min(0).tolist(), xyz.max(0).tolist()])
    (new / "meta.json").write_text(json.dumps(metadata, indent=2))
    np.save(dst / "inferred.npy", mask, allow_pickle=False)
    with (dst / "decisions.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(log[0]))
        writer.writeheader()
        writer.writerows(log)
    provenance = dict(source_uuid=meta.get("uuid"), mode=mode, proposed_nodes=int(mask.sum()),
                      units="source voxel coordinates", data_status="inferred, not observed",
                      inputs={k:hashlib.sha256((src / k).read_bytes()).hexdigest()
                              for k in ["meta.json","x.tif","y.tif","z.tif"]})
    (dst / "provenance.json").write_text(json.dumps(provenance, indent=2))
    readback, _ = read_grid(new)
    if not np.array_equal(out, readback, equal_nan=True):
        raise RuntimeError("TIFXYZ readback failed")
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=["guarded","blend"], default="guarded")
    parser.add_argument("--only", type=int, nargs=2, metavar=("ROW","COL"), action="append",
                        help="Only process this zero-based hole bounding box origin. Repeatable.")
    args = parser.parse_args()
    try:
        info = save(args.input, args.output, args.mode, set(map(tuple, args.only)) if args.only else None)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.error(str(error))
    print("Wrote", info["proposed_nodes"], "inferred nodes. Inspect the new surface against CT.")


if __name__ == "__main__":
    main()
