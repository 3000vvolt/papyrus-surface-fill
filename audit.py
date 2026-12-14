"""Recount evaluation results from the frozen scalar measurements. Standard library only."""
from pathlib import Path
from statistics import mean
from collections import Counter
import csv,math,json

def compare(rows,left,right):
    b=[float(r[left])for r in rows]
    p=[float(r[right])for r in rows]
    if not all(math.isfinite(v) and v>=0 for v in b+p):
        raise ValueError("Invalid distance or intensity error")
    return dict(n=len(b),baseline=mean(b),preview=mean(p),reduction_pct=100*(1-mean(p)/mean(b)),
                improved=sum(j<i for i,j in zip(b,p)),worsened=sum(j>i for i,j in zip(b,p)),
                unchanged=sum(i==j for i,j in zip(b,p)))

def audit(file):
    with Path(file).open(encoding="utf8") as f:
        data=list(csv.DictReader(f))
    assert len(data)==504 and len({r["case"] for r in data})==504
    assert len({(r['scroll'],r['segment']) for r in data})==21
    assert all(bool(r['ct_baseline'])==bool(r['ct_proposed_policy']) for r in data)
    selected=[r for r in data if r['decision']=="candidate"]
    assert all(r['baseline']==r['proposed_policy'] for r in data if r['decision']!="candidate")
    assert all(r['ct_baseline']==r['ct_proposed_policy'] for r in data if r['decision']!="candidate")
    complete=[r for r in data if r['ct_baseline']]
    assert len(selected)==48 and len(complete)==483
    sample=compare(data,'baseline','proposed_policy')
    ct=compare(complete,'ct_baseline','ct_proposed_policy')
    assert [sample[k]for k in ('improved','worsened','unchanged')]==[42,6,456]
    assert [ct[k]for k in ('improved','worsened','unchanged')]==[41,7,435]
    assert round(sample['reduction_pct'],2)==6.06 and round(ct['reduction_pct'],2)==6.43
    over4=[sum(float(r[k])>4 for r in data) for k in ('max_baseline','max_proposed_policy')]
    assert over4==[75,63]
    groups={s:compare([r for r in data if r["scroll"]==s],'baseline','proposed_policy')for s in sorted({r['scroll'] for r in data})}
    return dict(decisions=Counter(r['decision'] for r in data),overall=sample,over_four_voxels=over4,
                ct_subset=ct,locations_by_scroll=groups)
if __name__=="__main__":
    if not __debug__: raise SystemExit("Run without -O")
    print(json.dumps(audit(Path(__file__).with_name("measurements.csv")),indent=2))
