"""Compare capacity policies at a snapshot, without sharing across requests."""
from workload import BLOCK, CONTEXT, KV_BYTES, prompts
import csv, math, sys

def snapshot(lengths, limit=CONTEXT, block=BLOCK):
    if not lengths or min(lengths)<1 or max(lengths)>limit or block<1:
        raise ValueError("Each active request must fit the context, block > 0")
    used=sum(lengths)
    for policy,capacity in [('reserved',len(lengths)*limit),
                            ('paged',block*sum(math.ceil(t/block) for t in lengths))]:
        yield dict(policy=policy, used=used, capacity=capacity,
                   unused=capacity-used, unused_pct=round(100*(1-used/capacity),4),
                   kv_mib=round(capacity*KV_BYTES/2**20,5))

def rows():
    base=[len(p) for p in list(prompts())[:4]]
    for step in [0,1,8,15,16,17,31,32]:
        for r in snapshot([n+step for n in base]):
            yield dict(extra_kv_tokens=step, **r)

if __name__=='__main__':
    data=list(rows())
    w=csv.DictWriter(sys.stdout,fieldnames=list(data[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(data)
