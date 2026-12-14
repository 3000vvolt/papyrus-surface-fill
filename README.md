# Surface Fill · Review small gaps in papyrus meshes

Surface Fill creates a **separate TIFXYZ preview** for small holes in a surface mesh. The original and every observed coordinate stay intact. A per-vertex mask identifies estimates. The goal is to help tracers decide whether a proposed fill follows the same sheet when virtual unwrapping encounters a gap.

## See it on a real gap

The example runs two VC3D tools on five real sites, checks a predicted surface map and produces three proposed repairs. For a 36-point gap in PHerc0500P2 it also reconstructs an interactive cross-section and two views along the candidate surfaces from a second CT acquisition. Use the Z slider, turn both curves off and compare the fibres at equal offsets. Four sections are outside the gap. White marks indicate the common part of the two projected masks and can be discontinuous.

Use Linux, Python 3.10 or newer and the native tools `vc_tifxyz2obj` and `vc_render_tifxyz` on PATH. See [VC3D releases](https://github.com/ScrollPrize/villa/releases/tag/latest). The reference build was [f182f60](https://github.com/ScrollPrize/villa/tree/f182f60bde294c50583515b7a1e97e44386af848), tested on Ubuntu in WSL. The native Windows renderer stalled on exit in an earlier pilot.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s . -p 'test*.py'
python audit.py
python example.py ../inputs ../trial --with-ct
```

Open `../trial/review.html` locally in a current Chrome or Edge. For a smaller example, omit `--with-ct`. The small example uses about 6.14 MB, the second scan adds 192.70 MB. The downloader checks all files against SHA-256 hashes. Use a new output directory each time. Reuse the input cache.

The example writes separate folders for PHerc0500P2 and PHerc1447. Read `ranking.csv` to see all five decisions. Inspect `preview/surface`, `preview/inferred.npy` and `preview/provenance.json` together. Only coordinates and minimal metadata are preserved in the new TIFXYZ surface. Unsupported channels and masks require separate handling. Keep the original.

## Use on another mesh

```sh
python choose.py /path/to/tifxyz ../preview /path/to/aligned-m7.zarr
```

The selective mode expects a 20-voxel grid and an aligned C-order uint8 Zarr v2 map in ZYX order. The public examples contain sparse map subsets that only cover their specified sites. Missing chunks cause abstention. Check alignment yourself. Use `--only ROW COL` repeatedly to limit inspection to zero-based bounding-box origins. To try curvature continuation without the map or native tools, use `python surface_fill.py /path/to/tifxyz ../geometry --mode blend`. This bypasses the map decision and has a different risk profile.

## What changed in testing

| Test | Native inpaint | Selective preview | Better / worse / unchanged |
|---|---:|---:|---:|
| Mean 3D error across 504 masked windows, voxels | 1.580 | 1.484 | 42 / 6 / 456 |
| Windows containing a point over 4 voxels off | 75 | 63 | |
| Mean CT error across 483 complete windows, scale 0–255 | 14.38 | 13.46 | 41 / 7 / 435 |

The geometry test hid observed samples under real hole shapes on 21 segments from six scrolls. Forty-eight changes were selected. Errors are averaged per window. The reference is the original mesh, which can itself be wrong. The CT comparison measures distance from renderings made with the intact mesh. Twenty-one windows lacked complete CT coverage. The sites can share tissue, model errors and acquisition conditions. See [all scalar measurements](measurements.csv). The offline audit recomputes the counts and means. It does not run 504 native reconstructions from scratch.

The five genuine gaps have no hidden ground truth. The visual example was selected after looking at the first acquisition. The registration and the views of the second scan can help reject a bad proposal. They do not prove sheet identity, newly legible text or improved reading speed. The map is a learned prediction. Visually inspect both alternatives in the underlying CT.

## How the decision works

Only interior holes up to seven by seven nodes with a three-node rim of valid observations qualify. Two least-squares fits minimize squared discrete Laplacians and squared third differences. Their mean is checked for excessive stretch and folding. VC3D exports its own inpaint and renders both estimates in nine layers against the aligned M7 map. At threshold 128 out of 255, coverage within one voxel must improve by at least ten percentage points. Coverage within four voxels must reach 90% and lose at most one percentage point. Otherwise the existing workflow is left alone.

The second scan viewer fits a local affine transform on 2,096 corresponding vertices and checks 270 withheld correspondences. It then resamples native CT sections and surface-aligned views. Registration accuracy describes correspondence of the two meshes. It does not establish which layer a gap belongs to. The M7 and intensity comparisons in the captions are prior observations from the same experiment. The example regenerates the visual evidence.

## Attribution and scope

Giorgio Angelotti et al., [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data), Vesuvius Challenge. [Catalogue](https://vesuvius-challenge-open-data.s3.amazonaws.com/metadata.min.json). The scan volumes used here are listed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Respect the terms of the individual meshes and probability maps. The generated HTML contains cropped and resampled scan data, overlays and calculated positions.

PHerc0500P2 uses segment 20250609204953 and scans 20250820143440 and 20250526151718. PHerc1447 uses segment 20251105093211 and scan 20250521151220. The examples retrieve original assets from the project servers using [example sources](sources.json) and [CT and registration sources](ct-sources.json). The original TIFXYZ data, CT blocks, M7 chunks, VC3D binaries and third-party packages are excluded.

This independent tool was developed with substantial assistance from OpenAI GPT-6 in Codex. It is not endorsed by the Vesuvius Challenge. No licence is granted here for third-party material.
