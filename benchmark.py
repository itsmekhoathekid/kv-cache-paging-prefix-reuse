"""One GPU, one local vLLM engine, client-side SSE timings and server counters."""
import argparse, concurrent.futures as futures, csv, json, math, os, re
import signal, subprocess as sp, sys, time, urllib.request as http
from contextlib import contextmanager
from pathlib import Path
from workload import BLOCK, CONTEXT, COUNT, MODEL, OUTPUT, REV, fingerprint, prompts

VERSION = '0.18.0'
IMAGE = 'vllm/vllm-openai:v'+VERSION
URL = 'http://127.0.0.1:8765'
CLOCK = time.perf_counter
KEYS = ['prefix_cache_queries_total','prefix_cache_hits_total','request_prefill_kv_computed_tokens_sum',
        'request_queue_time_seconds_sum','request_prefill_time_seconds_sum','num_preemptions_total']

def arguments(on):
    return [MODEL,'--revision',REV,'--tokenizer-revision',REV,'--port','8765',
            '--dtype','half','--max-model-len',str(CONTEXT),'--block-size',str(BLOCK),
            '--max-num-seqs','4','--gpu-memory-utilization','0.85','--enforce-eager',
            '--enable-prefix-caching' if on else '--no-enable-prefix-caching']

def wait_server(proc):
    for _ in range(900):
        if proc.poll() is not None:
            raise RuntimeError("Engine exited. Inspect the run's server log.")
        try:
            with http.urlopen(URL+'/health',timeout=2) as r:
                if r.status==200: return
        except OSError: pass
        time.sleep(1)
    raise TimeoutError('vLLM startup exceeded the limit')

@contextmanager
def engine(mode,on,log):
    import socket
    with socket.socket() as sock:
        if not sock.connect_ex(('127.0.0.1',8765)):
            raise RuntimeError("Port 8765 already in use")
    name=f'kv-lab-{os.getpid()}'
    if mode=='docker':
        cmd=['docker','run','--rm','--name',name,'--gpus','device=0','--shm-size','2g',
             '-p','127.0.0.1:8765:8765','-v','kv-lab-model:/root/.cache/huggingface',IMAGE,
             *arguments(on),'--host','0.0.0.0']
    else:
        cmd=[str(Path(sys.executable).with_name('vllm')),'serve',*arguments(on),'--host','127.0.0.1']
    with log.open('w') as f:
        proc=sp.Popen(cmd,stdout=f,stderr=sp.STDOUT,start_new_session=True,
                      env={**os.environ,'PATH':str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH'],
                           'CUDA_VISIBLE_DEVICES':'0','VLLM_NO_USAGE_STATS':'1'})
        try:
            wait_server(proc)
            yield
        finally:
            if proc.poll() is None:
                if mode=='docker':
                    sp.run(['docker','stop','-t','15',name],timeout=45,check=False)
                else:
                    os.killpg(proc.pid,signal.SIGTERM)
                try: proc.wait(timeout=40)
                except sp.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()

def parse_metrics(body):
    out={}
    for line in body.splitlines():
        m=re.match(r'^vllm:(\w+)(?:\{.*\})?\s+([-+.\deE]+)',line)
        if m and m[1] in KEYS:
            out[m[1]]=out.get(m[1],0)+float(m[2])
    return out

def counters():
    with http.urlopen(URL+'/metrics',timeout=15) as r:
        return parse_metrics(r.read().decode())

def complete(ids):
    body={'model':MODEL,'prompt':ids,'max_tokens':OUTPUT,'temperature':0,
          'ignore_eos':True,'stream':True,'stream_options':{'include_usage':True}}
    request=http.Request(URL+'/v1/completions',json.dumps(body).encode(),
                         {'Content-Type':'application/json'})
    first=last=None
    usage={}
    start=CLOCK()
    with http.urlopen(request,timeout=240) as r:
        for line in r:
            if not line.startswith(b'data:'): continue
            raw=line[5:].strip()
            if raw==b'[DONE]': break
            chunk=json.loads(raw)
            if 'error' in chunk: raise ValueError('API error')
            if chunk.get('usage'): usage=chunk['usage']
            if chunk.get('choices') and chunk['choices'][0].get('text'):
                last=CLOCK()
                if first is None: first=last
    if first is None or usage.get('completion_tokens')!=OUTPUT or usage.get('prompt_tokens')!=len(ids):
        raise ValueError(f'Unexpected stream or token count: {usage}')
    return dict(ttft_ms=1000*(first-start),tpot_ms=1000*(last-first)/(OUTPUT-1),
                total_ms=1000*(CLOCK()-start),output=OUTPUT)

def percentile(v,q):
    return sorted(v)[max(0,math.ceil(q*len(v))-1)] if v else None

def measure(batch,c,tag,details):
    before=counters()
    def invoke(x):
        try: return complete(x)
        except Exception as exc: return {'error':str(exc)[:160]}
    with futures.ThreadPoolExecutor(max_workers=c) as pool:
        t=CLOCK()
        rows=list(pool.map(invoke,batch))
        seconds=CLOCK()-t
    after=counters()
    def delta(index):
        k=KEYS[index]
        return after[k]-before[k] if k in before and k in after else None
    for i,row in enumerate(rows):
        details.write(json.dumps({**tag,'idx':i,**row})+'\n')
    details.flush()
    valid=[r for r in rows if 'error' not in r]
    times=[r['ttft_ms'] for r in valid]
    q,h=delta(0),delta(1)
    return dict(**tag,ok=len(valid),errors=len(rows)-len(valid),seconds=seconds,
                ttft_p50_ms=percentile(times,.5),ttft_p95_ms=percentile(times,.95),
                tpot_p50_ms=percentile([r['tpot_ms'] for r in valid],.5),
                output_tok_s=sum(r['output'] for r in valid)/seconds,
                queries=q,hits=h,hit_rate=h/q if q and h is not None else None,
                new_prefill_tokens=delta(2),queue_s_sum=delta(3),prefill_s_sum=delta(4),
                preemptions=delta(5))

def run(args):
    root=Path(args.out)
    root.mkdir(parents=True,exist_ok=False)
    gpu=sp.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version',
                         '--format=csv,noheader','-i','0'],text=True).strip()
    if args.mode=='native':
        from importlib.metadata import version
        if version('vllm').split('+')[0]!=VERSION: raise ValueError('Check pinned vLLM version')
    meta=dict(gpu=gpu,model=MODEL,revision=REV,fixture=fingerprint(),version=VERSION,
              config=vars(args),args_on=arguments(True),args_off=arguments(False))
    (root/'config.json').write_text(json.dumps(meta,indent=2))
    with (root/'requests.jsonl').open('w') as details,(root/'summary.csv').open('w') as table:
        writer=None
        for rep in range(args.repeats):
            for on in ([False,True] if rep%2==0 else [True,False]):
                print('Starting',rep,'APC',on,flush=True)
                with engine(args.mode,on,root/f'server-{rep}-{on}.log'):
                    # Separate warmup, no matching full first block.
                    warm=next(prompts())
                    warm[5:8]=[24,24,24]
                    complete(warm)
                    for ci,c in enumerate([1,4]):
                        # Distinct first block per concurrency. Each has a cold and warm phase.
                        for shared in [True,False]:
                            lines=list(prompts(shared))
                            start=ci*(args.n+1)
                            data=lines[start:start+args.n+1]
                            for p in data: p[5]=[17,15,18,16][2*ci+int(shared)]
                            for phase,batch in [('first',data[:1]),('repeat',data[1:])]:
                                tag=dict(rep=rep,apc=int(on),concurrency=c,
                                         workload='shared' if shared else 'control',phase=phase)
                                result=measure(batch,c,tag,details)
                                if writer is None:
                                    writer=csv.DictWriter(table,fieldnames=list(result))
                                    writer.writeheader()
                                writer.writerow(result)
                                table.flush()
                                print(tag, 'p50',result['ttft_p50_ms'],'hit',result['hit_rate'],flush=True)
                                if result['errors']: raise RuntimeError('Invalid run. See requests.jsonl')
    from report import summarize
    summarize(root)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--mode',choices=['docker','native'],required=True)
    cli.add_argument('--out',default='runs/gpu')
    cli.add_argument('--n',type=int,default=32,help='measured requests per cell, 4..63')
    cli.add_argument('--repeats',type=int,default=2)
    args=cli.parse_args()
    if not 4<=args.n<COUNT//2 or args.repeats<1: cli.error('invalid n or repeats')
    run(args)
