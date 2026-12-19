"""Compare the bounded Cython path reconstruction against the original on every graph."""
import os
import time
from multiprocessing import Pool
import numpy as np
import torch
from ..tasks import ROOT, SINGLE
from ..run import data_graph, file_sha, save_json
from dataloaders import algos, algos_limited
from dataloaders.graphormer_transform import convert_to_single_emb

def check(ds):
    data=data_graph(ds)
    old=new=0.
    pairs=0
    for i in range(len(data)):
        r=data[i]
        n=r.x.shape[0]
        src,dst=r.edge_index.numpy()
        adj=np.zeros((n,n),dtype=bool);adj[src,dst]=True
        feat=np.zeros((n,n,2),dtype=np.int64)
        feat[src,dst]=convert_to_single_emb(r.edge_attr[:,:2].long()).numpy()+1
        d,path=algos.floyd_warshall(adj)
        limit=min(5,int(np.max(d)))
        ts=time.perf_counter()
        a=algos.gen_edge_input(limit,path,feat)
        mid=time.perf_counter()
        b=algos_limited.gen_edge_input(limit,path,feat)
        end=time.perf_counter()
        old+=mid-ts;new+=end-mid;pairs+=n*n
        if not np.array_equal(a,b):raise ValueError(f'path mismatch at {ds} molecule {i}')
    result=dict(dataset=ds,molecules=len(data),atom_pairs=pairs,reference_seconds=old,optimized_seconds=new)
    print(result,flush=True)
    return result

def main():
    torch.set_num_threads(1)
    with Pool(2) as workers:
        results=list(workers.imap_unordered(check,['hiv',*[name for name in SINGLE if name!='hiv'],'tox21']))
    source='dataloaders/algos_limited.pyx'
    save_json(ROOT/'results/pilot/path-prefix-equivalence.json',dict(
        implementation=source,sha256=file_sha(ROOT.parent/source),native_sha256=file_sha(ROOT.parent/'dataloaders/algos.pyx'),
        max_hops=5,results=sorted(results,key=lambda r:r['dataset'])))
if __name__=='__main__':main()
