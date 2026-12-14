from pathlib import Path
import json
import re
import pandas as pd
import numpy as np

def load_run(path):
    path = Path(path)
    meta = json.loads(path.read_text(encoding='utf-8-sig'))
    # Prefer the explicitly SI-converted export when both exist.
    stem = re.sub(r'\(\d+\)$', '', path.stem)
    candidates = sorted([f for f in path.parent.glob('*.csv') if re.sub(r'_SI$', '', re.sub(r'\(\d+\)$', '', f.stem)) == stem], key=lambda f: ('_SI' not in f.stem, f.name))
    csv = next((p for p in candidates if p.exists()), None)
    if csv is None: raise FileNotFoundError(f'No matching CSV for {path}')
    df = pd.read_csv(csv).sort_values(['t','cf'])
    required = {'t','phase','cf','rb_id','motive_x','motive_y','separation','pref_vx','pref_vy','orca_vx','orca_vy'}
    if not required <= set(df): raise ValueError(f'Missing columns: {required-set(df)}')
    nav = df[df.phase.isin(['orca','tracking_pause'])].copy()
    active = nav[nav.phase.eq('orca')]
    if active.empty: raise ValueError('No ORCA samples')
    t0 = active.t.min()
    nav = nav[nav.t >= t0].copy()
    nav['time'] = nav.t-t0
    ids = meta['arguments']['ids']
    goals = dict(zip(ids,meta['goals_xy_m']))
    starts = dict(zip(ids,meta['starts_xy_m']))
    if len(ids)!=len(meta['goals_xy_m']) or len(ids)!=len(meta['starts_xy_m']) or set(nav.rb_id)!=set(ids): raise ValueError('Drone IDs and goals do not match')
    nav['goal_error'] = np.hypot(nav.motive_x-nav.rb_id.map({i:g[0] for i,g in goals.items()}), nav.motive_y-nav.rb_id.map({i:g[1] for i,g in goals.items()}))
    nav['correction'] = np.hypot(nav.orca_vx-nav.pref_vx,nav.orca_vy-nav.pref_vy).where(nav.phase.eq('orca'))
    return meta,nav,starts,goals

def intervals(nav, dt):
    # One row per control timestamp; do not double count drones.
    s=nav.groupby('time').agg(phase=('phase','first'), separation=('separation','min')).reset_index()
    s['width']=s.time.shift(-1)-s.time
    # Do not assume unobserved gaps are valid measurements.
    s['covered']=s.width.where(s.width<=2.5*dt,0).fillna(0)
    return s


def drone_speeds(meta):
    p=meta['parameters']; ids=meta['arguments']['ids']
    return {i: float(p[f'PREF_SPEED_{k}'] if f'PREF_SPEED_{k}' in p else p['PREF_SPEED']) for k,i in enumerate(ids,1)}
