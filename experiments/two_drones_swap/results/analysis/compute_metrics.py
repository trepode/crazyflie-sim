import numpy as np
from load_data import intervals, drone_speeds

def compute_metrics(meta,nav,starts,goals):
    p=meta['parameters']; a=nav[nav.phase.eq('orca')]; dt=float(p['DT']); speeds=drone_speeds(meta); speed=np.mean(list(speeds.values())); radius=float(p['RADIUS']); s=intervals(nav,dt)
    if min(speeds.values())<=0 or radius<=0: raise ValueError('Nonpositive speed or radius')
    success=meta.get('status')=='GOALS_REACHED'
    elapsed=float(nav.time.max()); direct=max(np.linalg.norm(np.array(goals[i])-starts[i]) for i in goals)
    ideal_time=max(np.linalg.norm(np.array(goals[i])-starts[i])/speeds[i] for i in goals)
    valid=s.phase.eq('orca') & s.separation.notna(); observed=s.loc[valid,'covered'].sum()
    below=s.loc[valid & (s.separation<2*radius),'covered'].sum()
    dmin=a.separation.min()
    out=dict(status=meta.get('status','UNKNOWN'), success=success, radius=radius,pref_speed=speed,max_speed=p.get('MAX_SPEED'),tau=p.get('TAU'),kp=meta['arguments'].get('kp'),kd=meta['arguments'].get('kd'),goal_radius=p.get('GOAL_RADIUS'),min_separation_threshold=p.get('MIN_SEPARATION'),orca_flag=meta['arguments'].get('orca'),bias_activations=meta.get('bias_activations'),landing_completed=meta.get('landing_sequence_completed'),observed_duration=elapsed,completion_time=elapsed if success else np.nan,ideal_time=ideal_time,normalized_time=elapsed/ideal_time if success and ideal_time>0 else np.nan,min_distance=dmin,normalized_min_distance=dmin/(2*radius),safety_violation=bool(dmin<2*radius) if np.isfinite(dmin) else np.nan,violation_time_observed=below,violation_fraction=below/observed if observed>0 else np.nan,tracking_pause_time_observed=s.loc[s.phase.eq('tracking_pause'),'covered'].sum(),unobserved_interval_time=elapsed-s.covered.sum(),orca_correction_mean=a.correction.mean(),orca_correction_normalized=(a.correction/a.rb_id.map(speeds)).mean(),height=p.get("HEIGHT"),pref_speed_1=list(speeds.values())[0],pref_speed_2=list(speeds.values())[1],max_speed_1=p.get("MAX_SPEED_1",p.get("MAX_SPEED")),max_speed_2=p.get("MAX_SPEED_2",p.get("MAX_SPEED")))
    errors=[]; ratios=[]; rms=[]; norm_rms=[]; speed_rms=[]
    for i,g in a.groupby('rb_id'):
        g=g.sort_values('time'); xy=g[['motive_x','motive_y']].to_numpy(); delta=np.linalg.norm(np.diff(xy,axis=0),axis=1); gaps=np.diff(g.time); good=(gaps<=2.5*dt)&np.isfinite(delta)
        length=delta[good].sum(); ideal=np.linalg.norm(np.array(goals[i])-starts[i]); error=g.goal_error.iloc[-1]; errors.append(error)
        # A partial observed path is not a full path length.
        complete=bool(good.all()) and len(g)>1
        ratio=length/ideal if success and complete and ideal>0 else np.nan
        ratios.append(ratio)
        out.update({f'path_observed_{i}':length,f'path_complete_{i}':complete,f'path_ratio_{i}':ratio,f'goal_error_{i}':error})
        if {'motive_vx','motive_vy'}<=set(g):
            e=np.hypot(g.motive_vx-g.orca_vx,g.motive_vy-g.orca_vy); rms.extend(e.dropna().tolist()); norm_rms.extend((e/speeds[i]).dropna().tolist())
            es=np.hypot(g.motive_vx,g.motive_vy)-np.hypot(g.orca_vx,g.orca_vy); speed_rms.extend(es.dropna().tolist())
            out[f'speed_rmse_{i}']=np.sqrt(np.mean(es.dropna()**2))
            out[f'normalized_correction_{i}']=g.correction.mean()/speeds[i]
        out[f'initial_yaw_deg_{i}']=g.motive_yaw_deg.iloc[0] if 'motive_yaw_deg' in g else np.nan
    out['final_goal_error_max']=max(errors) if all(np.isfinite(errors)) else np.nan
    out['path_ratio_mean']=np.mean(ratios) if all(np.isfinite(ratios)) else np.nan
    out['orca_vs_motive_velocity_rmse']=np.sqrt(np.mean(np.square(rms))) if rms else np.nan
    out['normalized_velocity_rmse']=np.sqrt(np.mean(np.square(norm_rms))) if norm_rms else np.nan
    out['speed_rmse']=np.sqrt(np.mean(np.square(speed_rms))) if speed_rms else np.nan
    return out
