"""Union recorded GPU-worker fit intervals to avoid double-counting shared GPU hours."""
from datetime import datetime,timezone
import csv
from ..tasks import ROOT

def main():
    records=[]
    for stage in ('6.1','6.2','6.3','6.4','6.5'):
        starts={}
        logs=ROOT/'results/logs'
        paths=sorted(logs.glob(f'{stage}-gpu-*.log'))
        trial=logs/f'{stage}-throughput.log'
        if trial.is_file():
            paths.append(trial)
        for path in paths:
            with path.open(errors='replace') as f:
                for line in f:
                    if line.startswith('Start '):
                        _,stamp,key=line.split()
                        starts[key]=max(starts.get(key,0.),datetime.fromisoformat(stamp).timestamp())
        intervals=[]
        for key,start in starts.items():
            result=ROOT/'results/formal'/key/'result.json'
            if result.is_file():
                finish=result.stat().st_mtime
                if finish>=start:intervals.append((start,finish))
        if not intervals:continue
        merged=[]
        for start,finish in sorted(intervals):
            if merged and start<=merged[-1][1]:
                merged[-1]=(merged[-1][0],max(merged[-1][1],finish))
            else:merged.append((start,finish))
        records.append(dict(batch=stage,distinct_fit_intervals=len(intervals),
                first_start_utc=datetime.fromtimestamp(merged[0][0],timezone.utc).isoformat(),
                last_result_utc=datetime.fromtimestamp(merged[-1][1],timezone.utc).isoformat(),
                occupied_hours=sum(b-a for a,b in merged)/3600,span_hours=(merged[-1][1]-merged[0][0])/3600))
    p=ROOT/'analysis/tables/gpu_walltime.csv'
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=['batch','distinct_fit_intervals','first_start_utc','last_result_utc','occupied_hours','span_hours'])
        w.writeheader();w.writerows(records)
if __name__=='__main__':main()
