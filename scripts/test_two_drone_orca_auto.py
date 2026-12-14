#!/usr/bin/env python3
"""Experimental two-Crazyflie test, Z-up NatNet, independent onboard localization.
No external pose injection. Requires validated autonomous hover and unique marker
layouts. Never run unattended. ORCA is planar and is not a safety guarantee.
"""
import argparse
import csv
import importlib
import math
import time
from contextlib import ExitStack
from threading import Lock
from statistics import median
from pathlib import Path
import numpy as np
from reference_frame_converter import ReferenceFrameConverter

DT = .05
HEIGHT = .8
AGE = .25
RADIUS = .30
TAU = 3.
MAX_SPEED = .10
PREF_SPEED = .06
CAL_SPEED = .08
MIN_SEPARATION = .65


def fit(m, c):
    """Least squares planar rigid transformation from paired positions."""
    m, c = np.asarray(m, float), np.asarray(c, float)
    if m.shape != c.shape or m.ndim != 2 or m.shape[1] != 3 or len(m) < 20:
        raise ValueError('Insufficient paired samples')
    if not np.isfinite(m).all() or not np.isfinite(c).all():
        raise ValueError('Nonfinite calibration data')
    a, b = m[:, :2]-m[:, :2].mean(0), c[:, :2]-c[:, :2].mean(0)
    if min(np.linalg.svd(a, compute_uv=False)[-1], np.linalg.svd(b, compute_uv=False)[-1])/math.sqrt(len(m)) < .018:
        raise ValueError('Insufficient independent motion on two axes')
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.diag([1., np.linalg.det(vt.T @ u.T)])
    r = vt.T @ d @ u.T
    angle = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    conv = ReferenceFrameConverter(angle, m.mean(0), c.mean(0))
    return conv, residual(conv, m, c)


def residual(conv, m, c):
    e = np.array([conv.position(p)[:2] for p in m])-np.asarray(c)[:, :2]
    return float(np.sqrt(np.mean(np.sum(e*e, axis=1)))), float(np.max(np.linalg.norm(e, axis=1)))


def validate_motion(conv, m, c):
    rms, peak = residual(conv, m, c)
    if rms > .045 or peak > .09:
        raise RuntimeError(f'Calibration rejected: RMS={rms:.3f}, peak={peak:.3f} m')
    return rms, peak


def self_test():
    rng = np.random.default_rng(42)
    m = np.column_stack((rng.uniform(-.12,.12,(100,2)), np.full(100,.8)))
    for angle in (90., -73.):
        known = ReferenceFrameConverter(angle, (0,0,0), (1,2,.1))
        c = np.array([known.position(p) for p in m])
        estimated, err = fit(m[:70],c[:70])
        assert err[0] < 1e-10
        assert validate_motion(estimated,m[70:],c[70:])[0] < 1e-10
        assert np.allclose(estimated.velocity((.1,0,0)), known.velocity((.1,0,0)))
    try:
        fit(np.zeros((30,3)), np.zeros((30,3)))
    except ValueError:
        pass
    else:
        raise AssertionError('Degenerate fit accepted')
    print('PASS: independent rotations, translations, held-out validation, degeneracy rejection')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--server', default='127.0.0.1')
    ap.add_argument('--client', default='127.0.0.1')
    ap.add_argument('--uri1')
    ap.add_argument('--uri2')
    ap.add_argument('--ids', nargs=2, type=int, default=[2,3], help='Candidate IDs; assigned sequentially at takeoff')
    ap.add_argument('--tracker-module', default='natnet_tracker')
    ap.add_argument('--multicast', action='store_true')
    ap.add_argument('--output', default='two_drone_orca_auto.csv')
    ap.add_argument('--duration', type=float, default=45.)
    ap.add_argument('--calibration-only', action='store_true')
    a = ap.parse_args()
    if a.self_test:
        self_test(); return
    if not a.uri1 or not a.uri2 or a.uri1 == a.uri2 or len(set(a.ids)) != 2 or not 0 < a.duration <= 90:
        ap.error('Two distinct radio URIs, two distinct candidate IDs and duration (0,90] required')
    from orca_lib import compute_orca_constraint, choose_orca_velocity
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    from cflib.crazyflie.log import LogConfig
    Tracker = importlib.import_module(a.tracker_module).NatNetTracker
    tracker = Tracker(server_ip=a.server, local_ip=a.client, use_multicast=a.multicast)
    lock = Lock(); states = {}; armed = set(); ids = {}; ground = {}; takeoff_xy = {}; origin = {}; converters = {}; last_p = {}; last_frame = None
    status = 'NOT_STARTED'; logs = []; rows = []
    cf = []

    def callback(i):
        def cb(ts,data,log):
            v = np.array([data['stateEstimate.'+k] for k in ('x','y','z','yaw')],float)
            if np.isfinite(v).all():
                with lock: states[i] = (time.monotonic(),v)
        return cb

    def state(i):
        with lock: s = states.get(i)
        if s is None or time.monotonic()-s[0] > AGE:
            raise RuntimeError(f'CF{i+1}: stale estimate')
        return s

    def snap():
        s = tracker.get_tracking_snapshot(a.ids)
        now = time.monotonic(); out = {}
        if s['received_at'] is not None and 0 <= now-s['received_at'] <= AGE:
            for k,b in s['bodies'].items():
                t = s['last_valid_at'].get(k)
                if b and b['tracked'] is True and b['position'] is not None and t is not None and 0 <= now-t <= AGE:
                    p = np.asarray(b['position'],float)
                    if p.shape == (3,) and np.isfinite(p).all(): out[k] = p
        return s, out

    def hover(i):
        cf[i].commander.send_hover_setpoint(0.,0.,0.,ground[i]+HEIGHT)

    def check(s, positions, calibrating=True):
        nonlocal last_frame
        for i,k in ids.items():
            if k not in positions:
                raise RuntimeError(f'CF{i+1}: locked ID {k} lost; no reassignment in flight')
            p = positions[k]; st = state(i)[1]
            if not .48 <= st[2]-ground[i] <= 1.10 or abs(p[2]-origin[i][2]) > .23:
                raise RuntimeError(f'CF{i+1}: altitude envelope')
            if calibrating and np.linalg.norm(p[:2]-origin[i][:2]) > .35:
                raise RuntimeError(f'CF{i+1}: calibration envelope exceeded')
            if s['frame'] != last_frame and i in last_p and np.linalg.norm(p-last_p[i]) > .12:
                raise RuntimeError(f'CF{i+1}: tracking jump')
            last_p[i] = p.copy()
            if i in converters and np.linalg.norm(converters[i].position(p)[:2]-st[:2]) > .12:
                raise RuntimeError(f'CF{i+1}: frame alignment drift')
        last_frame = s['frame']
        if len(ids)==2 and np.linalg.norm(positions[ids[0]][:2]-positions[ids[1]][:2]) < MIN_SEPARATION:
            raise RuntimeError('Minimum separation guard')

    def cmd(i,v):
        st = state(i)[1]
        vz = float(np.clip(1.5*(ground[i]+HEIGHT-st[2]),-.10,.10))
        cf[i].commander.send_velocity_world_setpoint(float(v[0]),float(v[1]),vz,0.)

    def takeoff(i):
        print(f'CF{i+1}: takeoff to {HEIGHT:.2f} m; finding new tracked ID')
        s, available = snap()
        if set(available)-set(ids.values()):
            raise RuntimeError('Unassigned candidate already tracked before launch: ambiguous identity')
        st=state(i)[1]; ground[i]=float(st[2]); takeoff_xy[i]=st[:2].copy()
        if abs(ground[i])>.10: raise RuntimeError('Ground estimate not near zero')
        cf[i].supervisor.send_arming_request(True); armed.add(i)
        start=time.monotonic(); stable=None; candidate=None; last_seen_frame=None; distinct=0
        while time.monotonic()-start<11:
            st=state(i)[1]; s,available=snap(); check(s,available)
            if np.linalg.norm(st[:2]-takeoff_xy[i])>.25 or not -.08<=st[2]-ground[i]<=1.1:
                raise RuntimeError('Takeoff envelope exceeded')
            for j in armed: hover(j)
            possible=set(available)-set(ids.values())
            if len(possible)>1: raise RuntimeError('Ambiguous rigid bodies during acquisition')
            if len(possible)==1 and abs(st[2]-ground[i]-HEIGHT)<.10:
                k=next(iter(possible)); p=available[k]
                if ids and any(np.linalg.norm(p[:2]-available[v][:2])<1.20 for v in ids.values()):
                    raise RuntimeError('Launch positions must be at least 1.20 m apart')
                if k!=candidate or stable is None:
                    candidate=k; stable=time.monotonic(); distinct=0; last_seen_frame=None
                if s['frame']!=last_seen_frame: distinct+=1; last_seen_frame=s['frame']
                if time.monotonic()-stable>=.5 and distinct>=5:
                    ids[i]=k; origin[i]=p.copy(); last_p[i]=p.copy()
                    print(f'CF{i+1} -> ID {k}, position {p}'); return
            else: stable=None; candidate=None
            time.sleep(DT)
        raise RuntimeError('Takeoff/tracking timeout')

    def phase(i,label,duration,v=(0.,0.)):
        m=[]; c=[]; previous=None; end=time.monotonic()+duration
        while time.monotonic()<end:
            tick=time.monotonic(); s,p=snap(); check(s,p)
            for j in armed: cmd(j,v if j==i else (0.,0.))
            ts,st=state(i)
            if abs(ts-s['received_at'])<=.08 and s['frame']!=previous:
                q=p[ids[i]]; m.append(q.copy()); c.append(st[:3].copy()); previous=s['frame']
                rows.append([tick,label,i+1,ids[i],*q,*st[:3],*v,'',''])
            time.sleep(max(0,DT-(time.monotonic()-tick)))
        return m,c

    def calibrate(i):
        print(f'CF{i+1}: calibration movements')
        m=[]; c=[]
        for k,v in enumerate([(CAL_SPEED,0),(-CAL_SPEED,0),(0,CAL_SPEED),(0,-CAL_SPEED)]):
            for tag,dur,vel in [('pulse',1.8,v),('settle',.8,(0,0))]:
                mm,cc=phase(i,f'fit_{k}_{tag}',dur,vel); m+=mm; c+=cc
        conv,(rms,peak)=fit(m,c)
        if rms>.04 or peak>.09: raise RuntimeError(f'CF{i+1}: poor fit {rms:.3f}/{peak:.3f}')
        # Independent diagonal motions, not used to fit.
        vm=[]; vc=[]
        for k,v in enumerate([(.055,.055),(-.055,-.055),(.055,-.055),(-.055,.055)]):
            mm,cc=phase(i,f'validate_{k}',1.5,v); vm+=mm; vc+=cc
            mm,cc=phase(i,f'validate_settle_{k}',.8); vm+=mm; vc+=cc
        # Require genuine planar displacement on held-out data, not just hover.
        for points in (vm,vc):
            ar=np.asarray(points)[:,:2]; ar-=ar.mean(0)
            if np.linalg.svd(ar,compute_uv=False)[-1]/math.sqrt(len(ar))<.012:
                raise RuntimeError('Held-out motion insufficient')
        vr,vp=validate_motion(conv,vm,vc); converters[i]=conv
        print(f'CF{i+1}: Motive -> CF yaw={conv.world.as_euler("zyx",degrees=True)[0]:.2f} deg; fit RMS={rms:.3f}; validation RMS={vr:.3f} m')

    def navigate():
        # ORCA operates ONLY in common Motive XY. Each command is transformed
        # from Motive to the corresponding independent estimator world.
        s,p=snap(); check(s,p); starts=[p[ids[i]][:2].copy() for i in range(2)]
        if np.linalg.norm(starts[0]-starts[1])<1.10: raise RuntimeError('Insufficient initial swap separation')
        goals=starts[::-1]; prev=None; stamp=None; v=np.zeros((2,2)); begin=time.monotonic(); hold=None
        low=np.min(starts,axis=0)-.40; high=np.max(starts,axis=0)+.40
        while time.monotonic()-begin<a.duration:
            tick=time.monotonic(); s,p=snap(); check(s,p,False)
            xy=np.array([p[ids[i]][:2] for i in range(2)])
            if np.any(xy<low) or np.any(xy>high): raise RuntimeError('Swap geofence exceeded')
            t=s['received_at']
            if prev is None: prev=xy.copy(); stamp=t
            elif t>stamp:
                raw=(xy-prev)/(t-stamp)
                if np.any(np.linalg.norm(raw,axis=1)>1.): raise RuntimeError('Implausible tracking velocity')
                v=.25*raw+.75*v; prev=xy.copy(); stamp=t
            pref=[]; errors=[]
            for i in range(2):
                e=goals[i]-xy[i]; d=np.linalg.norm(e); errors.append(d)
                pref.append(e*min(.8,PREF_SPEED/max(d,1e-9)))
            safe=[]
            for i in range(2):
                j=1-i; lp,ld,_=compute_orca_constraint(tuple(xy[i]),tuple(v[i]),tuple(xy[j]),tuple(v[j]),RADIUS,TAU,DT)
                safe.append(choose_orca_velocity(tuple(pref[i]),lp,ld,MAX_SPEED))
            for i in range(2):
                local=converters[i].velocity((*safe[i],0.))
                cmd(i,local[:2]); st=state(i)[1]
                rows.append([tick,'orca',i+1,ids[i],*p[ids[i]],*st[:3],*local[:2],*safe[i]])
            if max(errors)<.12 and max(np.linalg.norm(v,axis=1))<.04:
                if hold is None: hold=tick
                if tick-hold>=1.: return 'GOALS_REACHED'
            else: hold=None
            time.sleep(max(0,DT-(time.monotonic()-tick)))
        return 'TIMEOUT_OR_DEADLOCK'

    def land():
        if not armed: return
        print('Best-effort landing; safety pilot ready. Legacy firmware may still lock.')
        z={}
        for i in armed:
            try: z[i]=float(np.clip(state(i)[1][2],ground[i]+.02,ground[i]+1.1))
            except RuntimeError: z[i]=ground[i]+HEIGHT
        # Simultaneous zero-horizontal descent; does not depend on Motive.
        for _ in range(230):
            for i in armed:
                try: cf[i].commander.send_hover_setpoint(0.,0.,0.,z[i])
                except Exception as exc: print(f'Landing link error CF{i+1}: {exc}')
                z[i]=max(ground[i]+.02,z[i]-.006)
            if all(z[i]<=ground[i]+.021 for i in armed): break
            time.sleep(DT)
        for _ in range(20):
            for i in armed:
                try: cf[i].commander.send_hover_setpoint(0.,0.,0.,ground[i]+.02)
                except Exception: pass
            time.sleep(DT)
        for i in armed:
            try:
                cf[i].commander.send_stop_setpoint()
                cf[i].supervisor.send_arming_request(False)
            except Exception as exc: print(f'CF{i+1}: stop/disarm error {exc}')

    try:
        tracker.connect(); tracker.start_async(); cflib.crtp.init_drivers()
        with ExitStack() as stack:
            for i,uri in enumerate((a.uri1,a.uri2)):
                scf=stack.enter_context(SyncCrazyflie(uri,cf=Crazyflie(rw_cache='./cache'))); cf.append(scf.cf)
                log=LogConfig(name=f'AxisCF{i+1}',period_in_ms=50)
                for k in ('x','y','z','yaw'): log.add_variable('stateEstimate.'+k,'float')
                scf.cf.log.add_config(log); log.data_received_cb.add_callback(callback(i)); log.start(); logs.append(log)
            try:
                time.sleep(2); state(0); state(1)
                print('Requires unique marker layouts, verified autonomous hover without Motive, no external pose injection, >=1.2m launch spacing, clear swap corridor and independent emergency stop.')
                if input('Type FLY to start both drones: ')!='FLY': return
                takeoff(0); takeoff(1); calibrate(0); calibrate(1)
                status='CALIBRATION_OK' if a.calibration_only else navigate()
            except (Exception,KeyboardInterrupt) as exc:
                status=f'ABORT: {exc}'; print(status)
            finally:
                try: land()
                finally:
                    for log in logs: log.stop()
    finally:
        tracker.close()
        with Path(a.output).open('w',newline='') as f:
            w=csv.writer(f); w.writerow(['t','phase','cf','rb_id','motive_x','motive_y','motive_z','estimate_x','estimate_y','estimate_z','command_cf_x','command_cf_y','orca_motive_x','orca_motive_y']); w.writerows(rows)
        print('Status:',status,'CSV:',a.output)

if __name__=='__main__': main()
