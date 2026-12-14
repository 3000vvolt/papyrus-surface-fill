"""Optional download of two examples from Vesuvius Challenge public data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

HOST = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"


def transfer(job):
    base, item = job
    target = (base / item["path"]).resolve()
    if base not in target.parents or not item["url"].startswith(HOST):
        raise ValueError("Unexpected source or path")
    if target.is_file():
        raw = target.read_bytes()
    else:
        with urlopen(item["url"], timeout=30) as response:
            if not response.geturl().startswith(HOST):
                raise ValueError("Unexpected redirect")
            raw = response.read(20_000_001)
    if len(raw)>20_000_000 or sha256(raw).hexdigest()!=item["sha256"]:
        raise ValueError("Checksum mismatch for " + item["url"])
    if not target.exists():
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open("xb") as stream:
            stream.write(raw)
    return len(raw)


def fetch(dest):
    dest=dest.resolve()
    jobs=json.loads(Path(__file__).with_name("sources.json").read_bytes())
    for job in jobs:
        folder=(dest/job["name"]).resolve()
        if dest not in folder.parents:
            raise ValueError("Invalid target")
        with ThreadPoolExecutor(4) as pool:
            size=sum(pool.map(transfer,[(folder,item) for item in job["files"]]))
        attrs={"multiscales":[{"version":"0.4","axes":[{"name":k,"type":"space","unit":"micrometer"}
                for k in "zyx"],"datasets":[{"path":"0","coordinateTransformations":[{"type":"scale",
                "scale":[job["spacing"]]*3}]}]}],"subset_note":"Sparse data for these examples only"}
        mesh={"format":"tifxyz","scale":[0.05,0.05],"type":"seg","uuid":job["name"]}
        for filename,meta in [("original/meta.json",mesh),("map.zarr/.zgroup",{"zarr_format":2}),
                              ("map.zarr/.zattrs",attrs)]:
            p=folder/filename
            if p.exists():
                if json.loads(p.read_bytes())!=meta:
                    raise FileExistsError(str(p))
            else:
                with p.open("x",encoding="utf8") as stream:
                    json.dump(meta,stream,indent=2)
        print("Verified",job["name"],size,"bytes")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination",type=Path)
    args=parser.parse_args()
    fetch(args.destination)
