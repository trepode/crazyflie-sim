from pathlib import Path
import json, re
import numpy as np
import pandas as pd
from load_data import load_run
from compute_metrics import compute_metrics


def collect(root):
    root = Path(root)
    if not root.is_dir():
        raise SystemExit(f'Input directory not found: {root}')
    folders = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith('EXP'))
    if not folders:
        raise SystemExit(f'No EXP* directories in {root}')
    for folder in folders:
        records=[]; runs={}; signatures=set(); seen=set(); statuses=[]
        for path in sorted(folder.rglob('*.json')):
            if not path.name.startswith('run_'): continue
            key=re.sub(r'\(\d+\)$','',path.stem)
            if key in seen:
                print(f'WARNING duplicate run ignored: {path}'); continue
            try:
                meta=json.loads(path.read_text(encoding='utf-8-sig'))
                seen.add(key); statuses.append(meta.get('status','UNKNOWN'))
                run=load_run(path); row=compute_metrics(*run)
                params={k:v for k,v in meta['parameters'].items() if k not in ('SERVER_IP','CLIENT_IP')}
                signatures.add(json.dumps([params,{k:meta['arguments'].get(k) for k in ('kp','kd','duration')}],sort_keys=True))
                row.update(run_id=key,run_label=f'R{len(statuses)}',experiment=folder.name)
                records.append(row); runs[key]=run
            except Exception as e: print(f'WARNING {path}: {e}')
        if len(signatures)>1: print(f'WARNING {folder.name}: mixed parameters; runs retained together as requested. Interpret comparisons accordingly.')
        print(f'{folder.name}: {statuses.count("GOALS_REACHED")}/{len(statuses)} logged successes; {len(records)} runs with usable data')
        if records: yield folder.name,pd.DataFrame(records),runs,len(statuses)
        else: yield folder.name,pd.DataFrame(),{},len(statuses)


def choose_example(df):
    valid=df[df.success & df.normalized_time.notna() & df.min_distance.notna()]
    safe=valid[valid.normalized_min_distance>=1]
    if not safe.empty:
        return safe.sort_values(['normalized_time','speed_rmse','run_id'],na_position='last').iloc[0], 'Best observed-safe successful run'
    if not valid.empty:
        return valid.sort_values(['normalized_min_distance','normalized_time'],ascending=[False,True]).iloc[0], 'Successful example; observed 2R violation'
    return df.sort_values(['final_goal_error_max','run_id'],na_position='last').iloc[0], 'Illustrative run; no qualifying success'
