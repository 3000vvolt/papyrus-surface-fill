"""One-command five-site example plus optional native CT review. No writes to input data."""
from pathlib import Path
import argparse, shutil
from choose import evaluate
from fetch_examples import fetch
from review import figure

def demo(cache, output, with_ct):
    cache=cache.resolve();output=output.resolve()
    if output.exists() or cache in output.parents or output in cache.parents or cache==output:
        raise ValueError("Use a new output directory outside the cache")
    for exe in ("vc_tifxyz2obj","vc_render_tifxyz"):
        if not shutil.which(exe):raise FileNotFoundError("Put "+exe+" on PATH first")
    fetch(cache)
    output.mkdir(parents=True)
    cases=[("0500P2_20250609204953",[(96,100),(184,44),(188,110)],["candidate","no_clear_gain","no_clear_gain"]),
           ("1447_20251105093211",[(166,15),(177,113)],["candidate","candidate"])]
    for label,sites,expected in cases:
        folder=cache/label
        rows=evaluate(folder/"original",output/label.split("_")[0],folder/"map.zarr",
                      "vc_tifxyz2obj",["vc_render_tifxyz"],set(sites))
        for r in rows:print(label,r["row"],r["col"],r["status"])
        if [(r["row"],r["col"])for r in rows]!=sites or [r["status"]for r in rows]!=expected:
            raise ValueError("Unexpected outcome. Check native version, registration and input hashes.")
    if with_ct:
        figure(output,cache/"second-scan",output/"review.html",fetch=True)
    print("Example finished. Review the candidates before any use.")

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache",type=Path,help="Reusable cache of public input files")
    ap.add_argument("output",type=Path,help="New output folder")
    ap.add_argument("--with-ct",action="store_true",help="Fetch 193 MB of public second-scan inputs and build review.html")
    args=ap.parse_args()
    demo(args.cache,args.output,args.with_ct)
