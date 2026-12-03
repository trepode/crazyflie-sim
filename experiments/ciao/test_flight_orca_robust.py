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
import warnings
from contextlib import ExitStack
from threading import Lock, Event, Thread
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import json

warnings.filterwarnings("ignore", message=r"Using legacy TYPE_.*", category=DeprecationWarning)
# Keep firmware compatibility warnings visible once, rather than hiding them.
warnings.filterwarnings("once", message=r"The supervisor subsystem requires CRTP protocol version.*", category=UserWarning)

DT = .05
HEIGHT = .8
AGE = .25
RADIUS = .30
TAU = 3.
MAX_SPEED = .10
PREF_SPEED = .06
MIN_SEPARATION = .65
HOLD_KP = .8
HOLD_MAX_SPEED = .06


def landing_height(h0, step):
    """Gazebo ramp through step 70; finish the last 5 cm in steps 71–79."""
    if step <= 70:
        return max(.05, h0 * (1. - step / 70.))
    return .05 * max(0., (79 - step) / 9.)


def touchdown_prompt(indices):
    """Nonblocking operator confirmation, separate for each physical drone."""
    confirmed = {i: Event() for i in indices}
    def worker():
        while not all(e.is_set() for e in confirmed.values()):
            try:
                value = input('After actual touchdown ONLY, type LANDED <CF number>: ').strip().upper()
            except (EOFError, OSError):
                return
            for i, event in confirmed.items():
                if value == f'LANDED {i+1}': event.set()
    Thread(target=worker, daemon=True).start()
    return confirmed


def rotation(q):
    q = np.asarray(q, float)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1) > .05:
        raise ValueError('Invalid NatNet quaternion')
    return Rotation.from_quat(q)


def body_yaw(q, correction):
    r = rotation(q) * correction
    front = r.apply([1.,0.,0.]); up = r.apply([0.,0.,1.])
    if up[2] < .85 or np.linalg.norm(front[:2]) < .8:
        raise RuntimeError(f'Invalid corrected attitude: tilt={math.degrees(math.acos(float(np.clip(up[2], -1, 1)))):.1f} deg, front XY norm={np.linalg.norm(front[:2]):.3f}')
    return math.atan2(front[1],front[0])


def to_body(v, yaw):
    c,s = math.cos(yaw),math.sin(yaw)
    return np.array([c*v[0]+s*v[1],-s*v[0]+c*v[1]])


def self_test():
    correction = Rotation.from_matrix([[-1,0,0],[0,0,1],[0,1,0]])
    for deg in (0,90,-90,180,37):
        expected = Rotation.from_euler('z',deg,degrees=True)
        q = (expected*correction.inv()).as_quat()
        yaw = body_yaw(q,correction)
        assert np.allclose(to_body((.1,0),yaw),expected.inv().apply([.1,0,0])[:2])
        assert np.allclose(to_body((.1,0),yaw),to_body((.1,0),body_yaw(-q,correction)))
    heights=[landing_height(.8,k) for k in range(80)]
    assert heights[0]==.8 and heights[70]==.05 and heights[-1]==0.
    assert all(x>=y for x,y in zip(heights,heights[1:]))
    print('PASS: body correction, yaw, world-to-body, quaternion sign, landing ramp')


def read_pose(tracker, ids):
    # Existing tracker has no atomic quaternion field. Bracket the copy with
    # snapshots and accept only an unchanged frame, including validity flags.
    for _ in range(10):
        s=tracker.get_tracking_snapshot(ids)
        bodies=tracker.get_all_rigid_bodies()
        after=tracker.get_tracking_snapshot(ids)
        if s['frame']==after['frame']:
            out={}
            now=time.monotonic()
            if s['received_at'] is not None and 0<=now-s['received_at']<=AGE:
                for k,b in s['bodies'].items():
                    if b and b['tracked'] is True and b['position'] is not None and k in bodies:
                        t=s['last_valid_at'].get(k)
                        if t is not None and 0<=now-t<=AGE:
                            try:
                                q=np.asarray(bodies[k].rot,float); rotation(q)
                                out[k]=(np.asarray(b['position'],float),q)
                            except (ValueError,TypeError): pass
            return s,out
    raise RuntimeError('Cannot acquire coherent NatNet pose')


def bench(tracker,a):
    # No radio connection, no motor commands. Identify each asset physically.
    tracker.connect(); tracker.start_async()
    try:
        if not tracker.wait_for_first_frame(5.): raise RuntimeError('No NatNet frames')
        corrections={}
        for k in a.ids:
            input(f'ID {k}: motors OFF, level drone on support, nose along Motive +X. Enter: ')
            qs=[]; ps=[]; last=None; end=time.monotonic()+3
            while time.monotonic()<end:
                s,p=read_pose(tracker,[k])
                if k in p and s['frame']!=last:
                    ps.append(p[k][0]); qs.append(p[k][1]); last=s['frame']
                time.sleep(.03)
            if len(qs)<20: raise RuntimeError(f'ID {k}: insufficient tracking')
            rs=Rotation.from_quat(qs); mean=rs.mean(); spread=np.degrees((mean.inv()*rs).magnitude()).max()
            if spread>3 or np.max(np.linalg.norm(np.asarray(ps)-np.mean(ps,axis=0),axis=1))>.02:
                raise RuntimeError(f'ID {k}: unstable stationary pose')
            correction=mean.inv(); corrections[str(k)]=correction.as_quat().tolist()
            input(f'ID {k}: rotate by hand, level, nose along Motive +Y. Enter: ')
            ys=[]; end=time.monotonic()+2; last=None
            while time.monotonic()<end:
                s,p=read_pose(tracker,[k])
                if k in p and s['frame']!=last:
                    ys.append(body_yaw(p[k][1],correction)); last=s['frame']
                time.sleep(.03)
            if len(ys)<20 or max(abs(math.atan2(math.sin(y-math.pi/2),math.cos(y-math.pi/2))) for y in ys)>math.radians(10):
                raise RuntimeError(f'ID {k}: +Y orientation validation failed')
            print(f'ID {k}: orientation verified, spread {spread:.2f} deg')
        Path(a.corrections).write_text(json.dumps(corrections,indent=2))
        print('Saved',a.corrections)
    finally: tracker.close()


def takeoff_only(a):
    """Single-aircraft diagnostic, no NatNet and no external pose injection."""
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    from cflib.crazyflie.log import LogConfig
    from threading import Event
    warnings.filterwarnings('ignore', message=r'Using legacy TYPE_.*', category=DeprecationWarning)
    if not a.uri1 or a.uri2:
        raise SystemExit('--takeoff-only requires one URI (--uri1), no --uri2')
    cflib.crtp.init_drivers(enable_debug_driver=False)
    latest = None
    lock = Lock()
    lost = Event()
    rows = []
    status = 'NOT_STARTED'
    with SyncCrazyflie(a.uri1, cf=Crazyflie(rw_cache='./cache')) as scf:
        cf = scf.cf
        cf.connection_lost.add_callback(lambda *args: lost.set())
        def receive(ts, data, log):
            nonlocal latest
            with lock:
                latest = (time.monotonic(), float(data['stateEstimate.z']), float(data['stateEstimate.vz']))
        def sample():
            with lock: v = latest
            if lost.is_set() or v is None or time.monotonic()-v[0] > .4 or not all(math.isfinite(x) for x in v):
                raise RuntimeError('Radio or altitude telemetry unavailable; pilot takeover required')
            return v
        def tick(stage, target):
            t,z,vz = sample()
            rows.append((time.monotonic(),stage,target,z,vz,time.monotonic()-t))
            cf.commander.send_hover_setpoint(0.,0.,0.,float(target))
            time.sleep(DT)
            return z,vz
        log=LogConfig(name='LandingTest',period_in_ms=50)
        for k in ('z','vz'): log.add_variable('stateEstimate.'+k,'float')
        cf.log.add_config(log)
        if not log.valid: raise RuntimeError('Altitude log unavailable')
        log.data_received_cb.add_callback(receive); log.start()
        cf.param.set_value('stabilizer.controller','1')
        time.sleep(2)
        armed=False
        try:
            ground=sample()[1]
            if abs(ground)>.10: raise RuntimeError('Ground estimate not near zero')
            print('Single drone; clear arena, verified autonomous hover and independent pilot takeover required.')
            if input('Type FLY to start: ')!='FLY': return
            ground=sample()[1]
            if abs(ground)>.10: raise RuntimeError('Ground estimate changed')
            cf.supervisor.send_arming_request(True); armed=True
            print('Takeoff to 0.80 m')
            stable=None; deadline=time.monotonic()+10
            while time.monotonic()<deadline:
                z,vz=tick('takeoff',ground+HEIGHT)
                if not -.08<=z-ground<=1.10: raise RuntimeError('Altitude envelope')
                stable=(stable or time.monotonic()) if abs(z-ground-HEIGHT)<.08 else None
                if stable and time.monotonic()-stable>=1: break
            else: raise RuntimeError('TAKEOFF_FAILED')
            status='HOVER_OK'
        except (Exception,KeyboardInterrupt) as exc:
            status=f'ABORT: {exc}'; print(status)
        finally:
            try:
                if armed:
                    print('Landing now: 80-step ramp; no extra hover.')
                    h0=sample()[1]-ground
                    if not -.08<=h0<=1.10: raise RuntimeError('Unreliable landing altitude; pilot takeover required')
                    confirmed=touchdown_prompt([0])[0]
                    for step in range(80):
                        tick('landing',ground+landing_height(h0,step))
                    deadline=time.monotonic()+5
                    while not confirmed.is_set() and time.monotonic()<deadline:
                        tick('landing_check',ground)
                    if not confirmed.is_set(): raise RuntimeError('Touchdown not confirmed; independent pilot takeover required immediately')
                    sample()
                    cf.commander.send_stop_setpoint()
                    cf.supervisor.send_arming_request(False)
                    status+='; LANDED'
            except (Exception,KeyboardInterrupt) as exc:
                status+=f'; LANDING_ERROR: {exc}'; print('PILOT TAKEOVER REQUIRED:',exc)
            finally:
                log.stop()
                output=Path(a.output)
                with output.open('w',newline='') as f:
                    w=csv.writer(f); w.writerow(['t','phase','target_z','estimate_z','estimate_vz','telemetry_age']); w.writerows(rows)
                output.with_suffix('.status.txt').write_text(status+'\n',encoding='utf-8')
                print('Status:',status,'CSV:',output)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--bench', action='store_true')
    ap.add_argument('--corrections', default='body_corrections.json')
    modes=ap.add_mutually_exclusive_group()
    modes.add_argument('--orca', action='store_true', help='Simultaneous takeoff followed by ORCA position swap')
    modes.add_argument('--takeoff-only', action='store_true', help='Single drone, no Motive')
    ap.add_argument('--server', default='127.0.0.1')
    ap.add_argument('--client', default='127.0.0.1')
    ap.add_argument('--uri1')
    ap.add_argument('--uri2')
    ap.add_argument('--ids', nargs=2, type=int, default=[2,3], help='Verified IDs, ordered URI1 then URI2')
    ap.add_argument('--tracker-module', default='natnet_tracker')
    ap.add_argument('--multicast', action='store_true')
    ap.add_argument('--output', default='two_drone_orca_body.csv')
    ap.add_argument('--duration', type=float, default=45.)
    ap.add_argument('--kp', type=float, default=.8)
    ap.add_argument('--kd', type=float, default=1.2)
    a = ap.parse_args()
    if a.self_test:
        self_test(); return
    if not all(math.isfinite(x) and x >= 0 for x in (a.kp,a.kd)):
        ap.error('Invalid PD gains')
    if a.takeoff_only:
        takeoff_only(a); return
    if a.bench:
        Tracker=importlib.import_module(a.tracker_module).NatNetTracker
        bench(Tracker(server_ip=a.server,local_ip=a.client,use_multicast=a.multicast),a); return
    if not a.orca:
        ap.error('Select --orca for the two-drone experiment')
    corrections={int(k):rotation(q) for k,q in json.loads(Path(a.corrections).read_text()).items()}
    if not set(a.ids)<=set(corrections): ap.error('Missing verified body correction for candidate IDs')
    if not a.uri1 or not a.uri2 or a.uri1 == a.uri2 or len(set(a.ids)) != 2 or not 0 < a.duration <= 90:
        ap.error('Two distinct radio URIs, two distinct candidate IDs and duration (0,90] required')
    from orca_lib import compute_orca_constraint, choose_orca_velocity
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    from cflib.crazyflie.log import LogConfig
    Tracker = importlib.import_module(a.tracker_module).NatNetTracker
    tracker = Tracker(server_ip=a.server, local_ip=a.client, use_multicast=a.multicast)
    lock = Lock(); states = {}; ranges = {}; lost = set(); armed = set(); ids = {}; ground = {}; takeoff_xy = {}; origin = {}; yaws = {}; yaw_frame = {}; hold_targets = {}; last_p = {}; last_frame = None
    status = 'NOT_STARTED'; logs = []; rows = []; floor_range = {}
    cf = []

    def callback(i):
        def cb(ts,data,log):
            v = np.array([data['stateEstimate.'+k] for k in ('x','y','z','vx','vy','vz')],float)
            if np.isfinite(v).all():
                with lock: states[i] = (time.monotonic(),v)
        return cb

    def state(i):
        with lock: s = states.get(i)
        if i in lost or s is None or time.monotonic()-s[0] > AGE:
            raise RuntimeError(f'CF{i+1}: stale estimate')
        return s

    def range_callback(i):
        def cb(ts,data,log):
            with lock: ranges[i]=(time.monotonic(),float(data['range.zrange']))
        return cb

    def range_sample(i):
        with lock: sample=ranges.get(i)
        if sample is None or time.monotonic()-sample[0]>AGE or not math.isfinite(sample[1]) or not 0<=sample[1]<2000:
            raise RuntimeError(f'CF{i+1}: downward range unavailable')
        return sample[1]

    def snap():
        s,poses=read_pose(tracker,a.ids)
        for k,(p,q) in poses.items():
            try:
                y=body_yaw(q,corrections[k])
            except (RuntimeError, ValueError) as exc:
                raise RuntimeError(f'ID {k}: {exc}') from exc
            if k in ids.values() and k in yaws and yaw_frame[k]!=s['frame']:
                if abs(math.atan2(math.sin(y-yaws[k]),math.cos(y-yaws[k])))>math.radians(20):
                    raise RuntimeError(f'ID {k}: orientation jump')
            yaws[k]=y; yaw_frame[k]=s['frame']
        return s,{k:p for k,(p,q) in poses.items()}

    def record(stage, i, positions=None, command=('', ''), safe=('', '')):
        k = ids.get(i)
        q = (positions or {}).get(k, ('','',''))
        try: st = state(i)[1][:3]
        except RuntimeError: st = ('','','')
        rows.append([time.monotonic(),stage,i+1,k if k is not None else '',*q,*st,*command,*safe,math.degrees(yaws[k]) if k in yaws else ''])

    def hover(i):
        cf[i].commander.send_hover_setpoint(0.,0.,0.,ground[i]+HEIGHT)


    def check(s, positions, calibrating=True):
        nonlocal last_frame
        for i,k in ids.items():
            if k not in positions:
                raise RuntimeError(f'CF{i+1}: locked ID {k} lost; no reassignment in flight')
            p = positions[k]; st = state(i)[1]
            if not .48 <= st[2]-ground[i] <= 1.10 or abs(p[2]-origin[i][2]) > .23:
                raise RuntimeError(f'CF{i+1}: altitude envelope (onboard relative z={st[2]-ground[i]:.3f}, Motive delta z={p[2]-origin[i][2]:.3f})')
            # Keep a bounded flight area even when position estimates disagree.
            if calibrating and np.linalg.norm(p[:2]-origin[i][:2]) > .35:
                raise RuntimeError(f'CF{i+1}: hover geofence exceeded')
            if s['frame'] != last_frame and i in last_p and np.linalg.norm(p-last_p[i]) > .12:
                raise RuntimeError(f'CF{i+1}: tracking jump')
            last_p[i] = p.copy()
        last_frame = s['frame']
        if len(ids)==2 and np.linalg.norm(positions[ids[0]][:2]-positions[ids[1]][:2]) < MIN_SEPARATION:
            raise RuntimeError('Minimum separation guard')

    def cmd(i,v):
        state(i)  # altitude/telemetry guard only; no XY estimator feedback
        local=to_body(v,yaws[ids[i]])
        cf[i].commander.send_hover_setpoint(float(local[0]),float(local[1]),0.,ground[i]+HEIGHT)
        return local

    def hold_position(i, positions):
        world=HOLD_KP*(hold_targets[i][:2]-positions[ids[i]][:2])
        world*=min(1.,HOLD_MAX_SPEED/max(np.linalg.norm(world),1e-9))
        return cmd(i,world),world

    def checked(stage, snapshot, positions):
        try:
            check(snapshot, positions)
        except RuntimeError:
            for j in sorted(armed):
                record(stage + "_abort", j, positions)
            raise

    def takeoff(i):
        print(f'CF{i+1}: takeoff to {HEIGHT:.2f} m; finding new tracked ID')
        s, available = snap()
        if s['received_at'] is None or time.monotonic()-s['received_at'] > AGE:
            raise RuntimeError('No fresh NatNet frames (rigid bodies may be absent on ground)')
        if ids: check(s,available)
        if set(available)-set(ids.values()):
            raise RuntimeError('Unassigned candidate already tracked before launch: ambiguous identity')
        st=state(i)[1]; ground[i]=float(st[2]); takeoff_xy[i]=st[:2].copy()
        record('pre_takeoff',i,available)
        if abs(ground[i])>.10: raise RuntimeError('Ground estimate not near zero')
        cf[i].supervisor.send_arming_request(True); armed.add(i)
        start=time.monotonic(); stable=None; candidate=None; last_seen_frame=None; distinct=0
        while time.monotonic()-start<11:
            st=state(i)[1]; s,available=snap(); checked("takeoff_acquisition",s,available)
            if np.linalg.norm(st[:2]-takeoff_xy[i])>.25 or not -.08<=st[2]-ground[i]<=1.1:
                raise RuntimeError('Takeoff envelope exceeded')
            for j in sorted(armed):
                if j == i:
                    hover(j)
                    record('takeoff_acquisition',j,available,(0.,0.))
                else:
                    local, world = hold_position(j, available)
                    record('takeoff_hold',j,available,local,world)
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
                    ids[i]=k; origin[i]=p.copy(); last_p[i]=p.copy(); hold_targets[i]=p.copy()
                    print(f'CF{i+1} -> ID {k}, position {p}'); return
            else: stable=None; candidate=None
            time.sleep(DT)
        raise RuntimeError('Takeoff/tracking timeout')

    def takeoff_together():
        print('CF1 + CF2: simultaneous takeoff to 0.80 m')
        for i in range(2):
            st=state(i)[1]; ground[i]=float(st[2]); takeoff_xy[i]=st[:2].copy()
            if abs(ground[i])>.10: raise RuntimeError(f'CF{i+1}: ground estimate not near zero')
        ss,pp=snap()
        if ss['received_at'] is None or time.monotonic()-ss['received_at']>AGE:
            raise RuntimeError('No fresh NatNet frames')
        for i,k in enumerate(a.ids): ids[i]=k
        first={i:pp[k].copy() for i,k in ids.items() if k in pp}
        if len(first)==2 and np.linalg.norm(first[0][:2]-first[1][:2])<1.20:
            raise RuntimeError('Launch positions must be at least 1.20 m apart')
        for i in range(2):
            floor_range[i]=range_sample(i)
            if floor_range[i]>70: raise RuntimeError(f'CF{i+1}: not on floor according to range sensor')
        for i in range(2):
            record('pre_takeoff',i,pp)
            cf[i].supervisor.send_arming_request(True); armed.add(i)
        start=time.monotonic(); stable=None; frames=set(); samples=[]
        # Do not use the first detected pose as the drift reference.
        baseline_samples={i:[] for i in ids}; baseline={}; drift_hits={i:0 for i in ids}
        drift_frame={}
        while time.monotonic()-start<11.:
            tick=time.monotonic(); ss,pp=snap()
            if ss['received_at'] is None or tick-ss['received_at']>AGE:
                raise RuntimeError('NatNet frames lost during takeoff')
            ready=True
            for i,k in ids.items():
                st=state(i)[1]; dz=st[2]-ground[i]
                drift=np.linalg.norm(st[:2]-takeoff_xy[i])
                record('takeoff_simultaneous',i,pp,(0.,0.))
                if drift>.25 or not -.08<=dz<=1.10:
                    raise RuntimeError(f'CF{i+1}: takeoff envelope; onboard XY drift={drift:.3f} m, relative Z={dz:.3f} m')
                if k in pp:
                    if i not in first: first[i]=pp[k].copy()
                    if drift_frame.get(i)!=ss['frame']:
                        drift_frame[i]=ss['frame']
                        xy=pp[k][:2].copy()
                        if i not in baseline:
                            baseline_samples[i].append(xy)
                            if len(baseline_samples[i])==5:
                                baseline[i]=np.median(baseline_samples[i],axis=0)
                        else:
                            measured_drift=float(np.linalg.norm(xy-baseline[i]))
                            drift_hits[i]=drift_hits[i]+1 if measured_drift>.25 else 0
                            if drift_hits[i]==1:
                                print(f'CF{i+1}: Motive drift sample {measured_drift:.3f} m; checking persistence')
                            if drift_hits[i]>=3:
                                raise RuntimeError(f'CF{i+1}: persistent Motive takeoff drift {measured_drift:.3f} m')
                elif i in first:
                    raise RuntimeError(f'CF{i+1}: tracked ID {k} lost during takeoff')
                if k not in pp or abs(dz-HEIGHT)>=.10: ready=False
            if len(pp)==2 and np.linalg.norm(pp[a.ids[0]][:2]-pp[a.ids[1]][:2])<1.20:
                raise RuntimeError('Launch separation below 1.20 m')
            for i in range(2): hover(i)
            if ready:
                if stable is None: stable=tick; frames=set(); samples=[]
                if ss['frame'] not in frames:
                    samples.append((ss['received_at'], np.array([pp[ids[i]][:2] for i in range(2)])))
                frames.add(ss['frame'])
                samples=[sample for sample in samples if ss['received_at']-sample[0]<=.65]
                if tick-stable>=.5 and len(samples)>=5 and samples[-1][0]-samples[0][0]>=.35:
                    initial_v=(samples[-1][1]-samples[0][1])/(samples[-1][0]-samples[0][0])
                    if np.max(np.linalg.norm(initial_v,axis=1))>.10:
                        time.sleep(max(0.,DT-(time.monotonic()-tick)))
                        continue
                    for i,k in ids.items():
                        origin[i]=pp[k].copy(); last_p[i]=pp[k].copy(); hold_targets[i]=pp[k].copy()
                        print(f'CF{i+1} -> ID {k}, position {pp[k]}')
                    return initial_v
            else: stable=None
            time.sleep(max(0.,DT-(time.monotonic()-tick)))
        raise RuntimeError('Simultaneous takeoff/tracking timeout')

    def navigate(initial_v):
        # ORCA operates ONLY in common Motive XY. Each command is transformed
        # from Motive to the current physical heading of the drone.
        s,p=snap(); check(s,p); starts=[p[ids[i]][:2].copy() for i in range(2)]
        if np.linalg.norm(starts[0]-starts[1])<1.10: raise RuntimeError('Insufficient initial swap separation')
        goals=starts[::-1]; prev=None; stamp=None; v=np.asarray(initial_v,float).copy(); begin=time.monotonic(); hold=None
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
                measured = v[i]
                desired = a.kp*e-a.kd*measured
                pref.append(desired*min(1.,PREF_SPEED/max(np.linalg.norm(desired),1e-9)))
            safe=[]
            for i in range(2):
                j=1-i; lp,ld,_=compute_orca_constraint(tuple(xy[i]),tuple(v[i]),tuple(xy[j]),tuple(v[j]),RADIUS,TAU,DT)
                safe.append(choose_orca_velocity(tuple(pref[i]),lp,ld,MAX_SPEED))
            for i in range(2):
                local=cmd(i,safe[i]); record('orca',i,p,local,safe[i])
            if max(errors)<=.04 and max(np.linalg.norm(v,axis=1))<=.02:
                if hold is None: hold=tick
                if tick-hold>=1.: return 'GOALS_REACHED'
            else: hold=None
            time.sleep(max(0,DT-(time.monotonic()-tick)))
        return 'TIMEOUT_OR_DEADLOCK'

    def land():
        if not armed: return
        print('Landing now: 80-step ramp; automatic individual touchdown checks.')
        pending=set(armed)
        z={}
        for i in pending:
            h=float(state(i)[1][2]-ground[i])
            if not -.08<=h<=1.10:
                raise RuntimeError(f'CF{i+1}: unreliable landing altitude; pilot takeover required')
            z[i]=h
        stable_since={}
        def landing_tick(step):
            for i in sorted(pending):
                state(i)
                target=ground[i]+landing_height(z[i],step)
                cf[i].commander.send_hover_setpoint(0.,0.,0.,target)
                record('landing' if step<79 else 'landing_check',i,command=(0.,0.))
            if step>=79:
                for i in sorted(pending):
                    st=state(i)[1]
                    try: near_floor=range_sample(i)<=floor_range[i]+10
                    except RuntimeError: near_floor=False
                    grounded=near_floor and abs(st[2]-ground[i])<=.045 and abs(st[5])<=.05
                    if grounded:
                        stable_since.setdefault(i,time.monotonic())
                    else:
                        stable_since.pop(i,None)
                    if i in stable_since and time.monotonic()-stable_since[i]>=.5:
                        cf[i].commander.send_stop_setpoint()
                        cf[i].supervisor.send_arming_request(False)
                        armed.discard(i); pending.remove(i)
                        print(f'CF{i+1}: touchdown confirmed, disarmed')
            time.sleep(DT)
        for step in range(80): landing_tick(step)
        deadline=time.monotonic()+5.
        while pending and time.monotonic()<deadline: landing_tick(79)
        if pending:
            raise RuntimeError(f'Touchdown not confirmed for {[i+1 for i in sorted(pending)]}; independent pilot intervention required')

    try:
        tracker.connect(); tracker.start_async()
        if not tracker.wait_for_first_frame(5.): raise RuntimeError('No NatNet frames received')
        warnings.filterwarnings('ignore', message=r'Using legacy TYPE_.*', category=DeprecationWarning)
        cflib.crtp.init_drivers(enable_debug_driver=False)
        with ExitStack() as stack:
            for i,uri in enumerate((a.uri1,a.uri2)):
                scf=stack.enter_context(SyncCrazyflie(uri,cf=Crazyflie(rw_cache='./cache'))); cf.append(scf.cf)
                log=LogConfig(name=f'AxisCF{i+1}',period_in_ms=50)
                for k in ('x','y','z','vx','vy','vz'): log.add_variable('stateEstimate.'+k,'float')
                scf.cf.param.set_value('stabilizer.controller','1')
                scf.cf.log.add_config(log)
                if not log.valid: raise RuntimeError(f'CF{i+1}: stateEstimate log unavailable')
                log.data_received_cb.add_callback(callback(i)); log.start(); logs.append(log)
                scf.cf.connection_lost.add_callback(lambda *args,i=i: lost.add(i))
                range_log=LogConfig(name=f'RangeCF{i+1}',period_in_ms=50)
                range_log.add_variable('range.zrange','uint16_t')
                scf.cf.log.add_config(range_log)
                if not range_log.valid: raise RuntimeError(f'CF{i+1}: downward range log unavailable')
                range_log.data_received_cb.add_callback(range_callback(i)); range_log.start(); logs.append(range_log)
            try:
                time.sleep(2); state(0); state(1)
                print(f'Automatic ORCA: fixed ID mapping {a.uri1} -> {a.ids[0]}, {a.uri2} -> {a.ids[1]}')
                initial_v=takeoff_together()
                print('ORCA: starting position swap')
                status=navigate(initial_v)
            except (Exception,KeyboardInterrupt) as exc:
                status=f'ABORT: {exc}'; print(status)
            finally:
                try: land()
                except Exception as exc:
                    status += f'; LANDING_ERROR: {exc}'; print('PILOT TAKEOVER REQUIRED:',exc)
                finally:
                    for log in logs: log.stop()
    finally:
        try: tracker.close()
        except Exception as exc: print('Tracker close error:',exc)
        Path(a.output).with_suffix('.status.txt').write_text(status+'\n',encoding='utf-8')
        with Path(a.output).open('w',newline='') as f:
            w=csv.writer(f); w.writerow(['t','phase','cf','rb_id','motive_x','motive_y','motive_z','estimate_x','estimate_y','estimate_z','command_cf_x','command_cf_y','command_motive_x','command_motive_y','motive_yaw_deg']); w.writerows(rows)
        print('Status:',status,'CSV:',a.output)

if __name__=='__main__': main()
