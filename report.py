"""Make paired comparisons for completed, error-free runs only."""
from pathlib import Path
import csv,sys

def summarize(root):
    with (root/'summary.csv').open() as f:
        rows=list(csv.DictReader(f))
    pairs={}
    for row in rows:
        if row['phase']!='repeat' or int(row['errors']): continue
        key=(row['rep'],row['workload'],row['concurrency'])
        pairs.setdefault(key,{})[row['apc']]=row
    output=[]
    for (rep,load,c),pair in pairs.items():
        if set(pair)!={'0','1'}:continue
        a,b=pair['0'],pair['1']
        if a['ok']!=b['ok']:continue
        record=dict(rep=rep,workload=load,concurrency=c,n=int(a['ok']))
        for k in ['ttft_p50_ms','ttft_p95_ms','output_tok_s']:
            x,y=float(a[k]),float(b[k])
            record[k+'_off']=round(x,3)
            record[k+'_on']=round(y,3)
            if k.startswith('ttft'):
                record[k+'_reduction_pct']=round(100*(1-y/x),2) if x else None
        record['hit_rate_on']=b['hit_rate']
        output.append(record)
    if not output: raise ValueError('No complete pairs')
    with (root/'paired.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]))
        w.writeheader()
        w.writerows(output)
    print((root/'paired.csv').read_text())

if __name__=='__main__':
    summarize(Path(sys.argv[1]))
