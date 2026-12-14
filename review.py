"""Render the real PHerc0500P2 F07 example directly from the public inputs.

Run after example.py. The second CT and the six registration channels are only
requested when --fetch-ct is given. This program makes no network requests
when using a previously verified cache. No raw data are embedded in the source.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
import argparse
import json
import zlib
import base64
import csv
import numpy as np
from scipy import ndimage as ndi
from PIL import Image
from surface_fill import valid
from fetch_examples import transfer

HERE = Path(__file__).resolve().parent
def stack_grid(directory):
    axes = []
    for c in "xyz":
        with Image.open(directory / (c + ".tif")) as im:
            axes.append(np.array(im, dtype=float))
    return np.stack(axes, -1)

def read_blocks(root, files, fetch):
    if not fetch and not all((root / item["path"]).is_file() for item in files):
        raise ValueError("A verified local CT cache or --fetch-ct is required")
    with ThreadPoolExecutor(4) as pool:
        total = sum(pool.map(transfer, [(root, item) for item in files]))
    print("Verified",len(files),"registration and CT inputs,",total,"bytes")

def registered_tiles(example, root):
    idx = example / "0500P2" / "batch_0000"
    base, fill = [stack_grid(idx / s)[:12, :12] for s in ("stock", "blend")]
    with (example/"0500P2"/"ranking.csv").open(encoding="utf8") as f:
        first=next(csv.DictReader(f))
    if (first["row"],first["col"],first["nodes"],first["status"])!=("96","100","36","candidate"):
        raise ValueError("Run the five published example cases, in the original order")
    missing = ~valid(stack_grid(idx/"source")[:12,:12])
    expected = np.zeros((12,12),bool)
    expected[3:9,3:9] = True
    if not np.array_equal(missing,expected) or not np.array_equal(base[~missing],fill[~missing]):
        raise ValueError("Unexpected hole or coordinates")
    # Same segment, two separately published T2 transformations share the same vertex indexing.
    low,high = [stack_grid(root/k) for k in ("low","high")]
    if low.shape != high.shape or not np.array_equal(valid(low),valid(high)):
        raise ValueError("Registration grid mismatch")
    x=low[valid(low)]
    y=high[valid(high)]/4.0
    d=np.linalg.norm(x-fill[missing].mean(0),axis=1)
    ring=(d<260)&(d>=105)
    design=np.c_[x,np.ones(len(x))]
    matrix,_,rank,_=np.linalg.lstsq(design[ring],y[ring],rcond=None)
    error=np.linalg.norm(design@matrix-y,axis=1)
    if rank!=4 or ring.sum()!=2096 or (d<105).sum()!=270 or np.percentile(error[d<105],95)>.04:
        raise ValueError("F07 registration is outside the measured range")
    print("Registration check, 95th percentile in native voxels:", np.percentile(error[d<105],95)*4)
    return [(g@matrix[:3]+matrix[3])*4 for g in (base,fill)]

def crop(root,files,base,fill):
    points=np.vstack([g[2:-2,2:-2].reshape(-1,3) for g in (base,fill)])
    start=np.floor(points.min(0)).astype(int)-[12,90,14]
    end=np.ceil(points.max(0)).astype(int)+[12,90,14]
    if tuple(end-start)!=(643,327,598):
        raise ValueError("Unexpected crop size")
    out=np.empty((end-start)[::-1],dtype="u1")
    needed=set()
    for z in range(start[2]//128,(end[2]-1)//128+1):
        for y in range(start[1]//128,(end[1]-1)//128+1):
            for x in range(start[0]//128,(end[0]-1)//128+1):
                needed.add((z,y,x))
    for item in files:
        if not item["path"].startswith("ct/"):continue
        key=tuple(map(int,item["path"].split("/")[1:]))
        needed.remove(key)
        org=np.array(key)*128
        part=(root/item["path"]).read_bytes()
        if len(part)!=128**3 or sha256(part).hexdigest()!=item["sha256"]:
            raise ValueError("Incorrect native CT block")
        lo=np.maximum(start[::-1],org)
        hi=np.minimum(end[::-1],org+128)
        def sl(z):return tuple(slice(u,v) for u,v in zip(lo-z,hi-z))
        out[sl(start[::-1])]=np.frombuffer(part,dtype='u1').reshape((128,)*3)[sl(org)]
    if needed:raise ValueError("Missing native blocks")
    return start,out

# Catmull-Rom interpolation, its derivatives and mesh inversion in the XZ plane.
def weights(t,method):
    t=t[:,None]
    z=np.zeros_like(t)
    if method=='linear':return np.hstack([z,1-t,t,z]),np.hstack([z,z-1,z+1,z])
    return (np.hstack([-t+2*t*t-t**3,2-5*t*t+3*t**3,t+4*t*t-3*t**3,-t*t+t**3])/2,
            np.hstack([-1+4*t-3*t*t,-10*t+9*t*t,1+8*t-9*t*t,-2*t+3*t*t])/2)
def interp(a,ij,method):
    ij0=np.floor(ij).astype(int)
    offsets=np.arange(-1,3)[None,:]
    i,j=(ij0[:,k,None]+offsets for k in (0,1))
    if i.min()<0 or j.min()<0 or i.max()>=len(a) or j.max()>=a.shape[1]:raise ValueError('edge')
    parts=a[i[:,:,None],j[:,None,:]]
    if not valid(parts).all():raise ValueError('gap')
    u,v=(ij-ij0).T
    p,dp=weights(u,method)
    q,dq=weights(v,method)
    def dot(x,y):return np.einsum('bi,bj,bijc->bc',x,y,parts)
    return dot(p,q),np.stack([dot(dp,q),dot(p,dq)],axis=2)
def heights(a,xz):
    # Invert the continuous mesh in the XZ plane. Neither intensity nor M7 used.
    uv=np.indices(a.shape[:2]).reshape(2,-1).T
    points=a.reshape(-1,3)[:,[0,2]]
    fit=np.linalg.lstsq(np.c_[points,np.ones(len(points))],uv,rcond=None)[0]
    t=np.c_[xz,np.ones(len(xz))]@fit
    for _ in range(6):
        t=np.clip(t,1.005,9.995)
        xyz,j=interp(a,t,'cubic')
        j0=j[:,[0,2]]
        dx=xyz[:,[0,2]]-xz
        step=np.linalg.solve(j0+np.eye(2)*1e-9,dx[:,:,None])[:,:,0]
        t-=np.clip(step,-.5,.5)
    isgood=(np.max(np.abs(dx),axis=1)<.005)&(np.linalg.det(j0)>0)&(t.min(1)>=1.2)&(t.max(1)<9.8)
    inside=(t.min(1)>=2.5)&(t.max(1)<8.5)
    return np.where(isgood,xyz[:,1],np.nan),inside&isgood


def pack(a):
    return base64.b64encode(zlib.compress(np.ascontiguousarray(a,dtype="u1").tobytes(),4)).decode()

def intervals(mask):
    """Inclusive runs of common support. An empty cross-section has no runs."""
    row=np.asarray(mask,dtype=np.int8)
    if row.ndim!=1:raise ValueError("Expected a single row")
    boundaries=np.flatnonzero(np.diff(np.r_[0,row,0]))
    return [[int(a),int(b-1)] for a,b in boundaries.reshape(-1,2)]

def figure(example,root,output,fetch=False):
    example=Path(example).resolve()
    root=Path(root).resolve()
    if output.exists():raise FileExistsError("Choose a new HTML output")
    files=json.loads((HERE/'ct-sources.json').read_bytes())
    read_blocks(root,files,fetch)
    base,fill=registered_tiles(example,root)
    start,ct=crop(root,files,base,fill)
    h,ny,w=ct.shape
    maps={}
    for label,grid in [("stock",base),("blend",fill)]:
        zz=[]; masks=[]
        for i in range(0,h,20):
            z,x=np.mgrid[i:min(i+20,h),0:w]
            y,m=heights(grid,np.c_[x.ravel(),z.ravel()]+start[[0,2]])
            zz.append(y.reshape(z.shape)-start[1])
            masks.append(m.reshape(z.shape))
        maps[label]=np.vstack(zz)
        maps[label+"_mask"]=np.vstack(masks)
    rows=[]
    for i in [h//2+16*n for n in range(-17,18)]:
        roi=maps["stock_mask"][i]&maps["blend_mask"][i]
        rows.append(dict(z=i,scan=pack(ct[i]),stock=np.round(maps["stock"][i],2).tolist(),
                         blend=np.round(maps["blend"][i],2).tolist(),
                         spans=intervals(roi)))
    depths=list(range(-20,21,5))
    z,x=np.indices((h,w))
    plan={label:[pack(ndi.map_coordinates(ct,[z,maps[label]+a,x],order=1)) for a in depths]
          for label in ("stock","blend")}
    sites=[]
    for label in ("0500P2","1447"):
        with (example/label/"ranking.csv").open(encoding="utf8") as fp:
            for r in csv.DictReader(fp):
                if r["status"] not in ("candidate","no_clear_gain"):
                    raise ValueError("Expected five complete comparisons")
                sites.append(dict(name="PHerc"+label,row=int(r["row"]),col=int(r["col"]),
                                  before=float(r["stock_1"]),after=float(r["blend_1"]),
                                  proposed=r["status"]=="candidate"))
    if len(sites)!=5:raise ValueError("Expected five sites")
    values=dict(w=w,h=h,height=ny,start=start.tolist(),rows=rows,depths=depths,plan=plan,sites=sites)
    page=(HERE/"review.template").read_text(encoding="utf8")
    if page.count("__DATA__")!=1:raise RuntimeError("Invalid template")
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",encoding="utf8",newline="\n") as f:
        f.write(page.replace("__DATA__",json.dumps(values,separators=(",",":"),allow_nan=False)))
    print("Local interactive comparison:",output)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example",type=Path)
    parser.add_argument("cache",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--fetch-ct",action="store_true")
    a=parser.parse_args()
    figure(a.example,a.cache,a.output,a.fetch_ct)
