#!/usr/bin/env python3
"""Two Crazyflie swap: Motive/NatNet Z-up, local EKF position fusion, PD + ORCA.
Single control/fusion loop. HLC takeoff and LAND; world velocity setpoints in hover/navigation.
No EKF reset; fixed per-drone transform estimated once after takeoff.
Experimental: requires independently verified onboard localization, rigid-body mounting axes,
physical arena clearance and working landing handoff on installed firmware. No guaranteed safe flight.
"""
import argparse
import contextlib
import csv
import math
import sys
import time
import threading
from collections import deque
from itertools import combinations
from pathlib import Path
import cflib.crtp
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from natnet_tracker import NatNetTracker
from orca_lib import compute_orca_constraint

DT = .05
TAKEOFF_TIME = 3.0
LANDING_TIME = 3.0
TRACKING_TIMEOUT = .40
def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def norm(v):
    return math.hypot(*v)

def clamp(value, lo, hi):
    return max(lo, min(hi, value))

def toward_goal(position, goal, speed, measured_velocity, kp, kd):
    """
    computation of preferred velocity with position feedback and velocity damping
    
    the resulting velocity is limited to the preferred speed
    """
    ex = goal[0] - position[0]
    ey = goal[1] - position[1]

    vx = kp * ex - kd * measured_velocity[0]
    vy = kp * ey - kd * measured_velocity[1]

    magnitude = math.hypot(vx, vy)

    if magnitude > speed:
        scale = speed / magnitude
        vx *= scale
        vy *= scale

    return (vx, vy)

def turn_right(v, degrees):
    """rotate preferred velocity clockwise"""
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    return (c * v[0] + s * v[1], -s * v[0] + c * v[1])

def solve_orca(preferred, constraints, max_speed):
    """
    Find the velocity closest to preferred subject to:
    - all ORCA half-plane constraints
    - maximum speed
    
    Questa funzione prende come input:
    - preferred = velocità calcolata dal controller PD, eventualmente modificata dal right-bias
    - constraints = lista di vincoli ORCA considerando tutti gli altri droni
    - max_speed = è il limite massimo del modulo della velocità che il drone può avere, indipendentemente dalla velocità preferita

    Simplified 2D multi-constraint solver
    """
    tol = 1e-08

    def dot(a, b):
        return a[0] * b[0] + a[1] * b[1]
    lines = []
    for point, direction in constraints:
        length = norm(direction)
        if length < 1e-12:
            raise ValueError('Invalid ORCA line')
        d = (direction[0] / length, direction[1] / length)
        normal = (-d[1], d[0])
        lines.append((point, d, normal, dot(normal, point)))

    def feasible(v):
        return norm(v) <= max_speed + tol and all((dot(n, v) >= c - tol for _, _, n, c in lines))
    pref_length = norm(preferred)
    if pref_length <= max_speed:
        initial = preferred
    else:
        initial = (preferred[0] * max_speed / pref_length, preferred[1] * max_speed / pref_length)
    candidates = [initial, (0.0, 0.0)]
    for point, direction, _, _ in lines:
        b = dot(point, direction)
        discriminant = b ** 2 + max_speed ** 2 - dot(point, point)
        if discriminant < -tol:
            continue
        root = math.sqrt(max(0.0, discriminant))
        low, high = (-b - root, -b + root)
        target_t = dot((preferred[0] - point[0], preferred[1] - point[1]), direction)
        for t in (clamp(target_t, low, high), low, high):
            candidates.append((point[0] + t * direction[0], point[1] + t * direction[1]))
    for (_, _, n1, c1), (_, _, n2, c2) in combinations(lines, 2):
        determinant = n1[0] * n2[1] - n1[1] * n2[0]
        if abs(determinant) < 1e-12:
            continue
        candidates.append(((c1 * n2[1] - n1[1] * c2) / determinant, (n1[0] * c2 - c1 * n2[0]) / determinant))
    valid = [v for v in candidates if feasible(v)]
    if not valid:
        raise ValueError('ORCA_INFEASIBLE: no feasible velocity')
    return min(valid, key=lambda v: (v[0] - preferred[0]) ** 2 + (v[1] - preferred[1]) ** 2)

def acceleration_constraints(previous, max_accel, dt, sides=12):
    """Inscribed polygon: all feasible commands satisfy |v-v_prev| <= a*dt.
    The existing ORCA solver accepts these as additional inward half-planes.
    """
    apothem = max_accel * dt * math.cos(math.pi/sides)
    constraints = []
    for k in range(sides):
        a = 2*math.pi*k/sides
        nx, ny = math.cos(a), math.sin(a)  # outward normal
        point = (previous[0]+apothem*nx, previous[1]+apothem*ny)
        constraints.append((point, (-ny, nx)))  # inward normal (-d_y,d_x)
    return constraints

class PairDeadlockDetector:
    """
    Questa classe implementa il rilevamento del deadlock tra due Crazyflie e la gestione dell'attivazione e disattivazione 
    del right-bias.
    """
    def __init__(self, pair, args):
        self.pair = pair
        self.args = args
        self.history = deque()
        self.active = False
        self.activated_at = None
        self.activations = 0

    def update(self, t, positions, goals, starts):
        i, j = self.pair

        errors = [distance(positions[k], goals[k]) for k in (i, j)]
        separation = distance(positions[i], positions[j])
        total_error = sum(errors)

        self.history.append((t, total_error))

        while len(self.history) > 1 and t - self.history[0][0] > self.args.stall_window:
            self.history.popleft()

        if self.active:
            axis = (
                starts[j][0] - starts[i][0],
                starts[j][1] - starts[i][1]
            )

            relative = (
                positions[j][0] - positions[i][0],
                positions[j][1] - positions[i][1]
            )

            passed = axis[0] * relative[0] + axis[1] * relative[1] < 0

            if (
                (passed and separation > 2 * self.args.radius + 0.06)
                or t - self.activated_at >= self.args.bias_timeout
            ):
                self.active = False
                self.history.clear()
                print(f't={t:.1f}s: pair {i+1}-{j+1} RIGHT-BIAS OFF')

        elif (
            len(self.history) >= 2
            and t - self.history[0][0] >= self.args.stall_window - 2 * DT
            and separation <= self.args.stall_distance
            and all(
                error > self.args.stall_min_goal_distance
                for error in errors
            )
        ):
            progress = self.history[0][1] - total_error

            if progress < self.args.stall_progress:
                self.active = True
                self.activated_at = t
                self.activations += 1
                print(f't={t:.1f}s: pair {i+1}-{j+1} STALL -> RIGHT-BIAS ON')

        return self.active

def pair_from_snapshot(snapshot, ids):
    """
    Estrae le due pose dallo stesso frame NatNet.

    Entrambi i Rigid Bodies devono avere:
    - tracking valido;
    - posizione numerica valida.
    """
    pair = []
    for rb_id in ids:
        rb = snapshot['bodies'][rb_id]
        if rb is None:
            return None
        if rb['tracked'] is not True:
            return None
        if rb['position'] is None:
            return None
        pair.append(rb['position'])
    return tuple(pair)

def unknown_tracking_ids(snapshot, ids):
    return [rb_id for rb_id in ids if snapshot['bodies'][rb_id] is not None and snapshot['bodies'][rb_id]['tracked'] is None]

def tracking_health(snapshot, ids, now, timeout=TRACKING_TIMEOUT):
    """
    Restituisce:

        OK:
            entrambi tracciati

        WAIT:
            tracking temporaneamente non valido;
            non inviare comandi ORCA

        LOST:
            tracking perso oltre il timeout;
            richiedere LAND a entrambi
    """
    last_frame = snapshot['received_at']
    if last_frame is None or now - last_frame > timeout:
        return ('LOST', 'Nessun nuovo frame NatNet')
    unknown = unknown_tracking_ids(snapshot, ids)
    if unknown:
        return ('LOST', f'Flag tracking assente per {unknown}')
    for rb_id in ids:
        last_valid = snapshot['last_valid_at'][rb_id]
        if last_valid is None or now - last_valid > timeout:
            return ('LOST', f'Rigid Body {rb_id} non tracciato validamente da oltre {timeout:.2f}s')
    pair = pair_from_snapshot(snapshot, ids)
    if pair is None:
        return ('WAIT', 'Tracking temporaneamente non valido')
    return ('OK', 'Entrambi i Rigid Bodies tracciati')

def transform(p, args):
    x, y, z = map(float, p)
    if args.frame == 'old-y-up':
        return (-z, -x, y - args.floor)
    return (x, y, z - args.floor)

def to_cf_frame(v, yaw_offset_deg):
    # yaw_offset = angle of the CF world +X measured CCW from Motive +X.
    # Convert Motive vector into that CF's world axes: R(-theta).
    a=math.radians(yaw_offset_deg)
    c,s=math.cos(a),math.sin(a)
    return (c*v[0]+s*v[1], -s*v[0]+c*v[1])

def wrap_deg(a):
    return (a+180.)%360.-180.

def qnorm(q):
    q=tuple(float(x) for x in q)
    if len(q)!=4 or not all(math.isfinite(x) for x in q):
        raise ValueError('Invalid NatNet quaternion')
    n=math.sqrt(sum(x*x for x in q))
    if not .8<n<1.2:
        raise ValueError('Invalid quaternion norm')
    return tuple(x/n for x in q)

def qmul(a,b):
    x,y,z,w=a; X,Y,Z,W=b
    return (w*X+x*W+y*Z-z*Y, w*Y-x*Z+y*W+z*X,
            w*Z+x*Y-y*X+z*W, w*W-x*X-y*Y-z*Z)

def qyaw(deg):
    a=math.radians(deg)/2
    return (0.,0.,math.sin(a),math.cos(a))

def yaw_deg(q):
    # Heading of the corrected rigid-body +X axis projected onto the Z-up XY plane.
    # This does not require sending Motive roll/pitch to the onboard estimator.
    x,y,z,w=qnorm(q)
    hx=1-2*(y*y+z*z)
    hy=2*(w*z+x*y)
    if math.hypot(hx,hy)<.70:
        raise ValueError('Rigid-body forward axis nearly vertical; check mounting axes')
    return math.degrees(math.atan2(hy,hx))

def circular_mean_deg(angles):
    a=[math.radians(x) for x in angles]
    c=sum(math.cos(x) for x in a); s=sum(math.sin(x) for x in a)
    if math.hypot(c,s)<.8*len(a):
        raise ValueError('Unstable yaw alignment')
    return wrap_deg(math.degrees(math.atan2(s,c)))

class PoseTracker(NatNetTracker):
    # Extend the existing tracker: same frame, same lock, no second NatNet client.
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._lock=threading.RLock()

    def get_tracking_snapshot(self, ids):
        with self._lock:
            snap=super().get_tracking_snapshot(ids)
            for rb_id in ids:
                body=snap['bodies'][rb_id]
                if body is not None:
                    try:
                        body['orientation']=qnorm(self.get_orientation(rb_id))
                    except (ValueError, TypeError, AttributeError):
                        body['orientation']=None
            return snap

def pose_pair(snap,args):
    if tracking_health(snap,args.ids,time.monotonic(),args.mocap_age)[0]!='OK':
        raise RuntimeError('Missing/stale Motive pose')
    poses=[]
    for i,rb_id in enumerate(args.ids):
        b=snap['bodies'][rb_id]
        if b.get('orientation') is None:
            raise RuntimeError(f'RB{rb_id}: invalid quaternion')
        p=transform(b['position'],args)
        # Rigid-body +X must be physical +X, or specify the measured mounting yaw.
        q=qnorm(qmul(b['orientation'],qyaw(args.mount_yaws[i])))
        if not all(math.isfinite(x) for x in p):
            raise RuntimeError('Invalid Motive position')
        poses.append((p,q))
    return poses

class Estimate:
    # 4 float variables fit in one CRTP log packet; same sample for xyz and yaw.
    def __init__(self,cf,i):
        self.lock=threading.Lock(); self.value=None; self.stamp=0.
        self.cfg=LogConfig(name=f'PoseEKF{i}',period_in_ms=50)
        for k in ('x','y','z','yaw'):
            self.cfg.add_variable('stateEstimate.'+k,'float')
        cf.log.add_config(self.cfg)
        if not self.cfg.valid:
            raise RuntimeError(f'CF{i}: stateEstimate pose logging unavailable')
        self.cfg.data_received_cb.add_callback(self.on_data)
        self.cfg.start()

    def on_data(self, timestamp,data,logconf):
        value=tuple(float(data['stateEstimate.'+k]) for k in ('x','y','z','yaw'))
        with self.lock:
            self.value=value; self.stamp=time.monotonic()

    def read(self):
        with self.lock:
            v,t=self.value,self.stamp
        if v is None or time.monotonic()-t>.35 or not all(map(math.isfinite,v)):
            raise RuntimeError('Missing/stale EKF telemetry')
        return v,t

    def close(self):
        self.cfg.stop()

def setup_estimator(scf):
    # Only disarmed, before takeoff; no reset. Avoid unbounded wait_for_params().
    deadline=time.monotonic()+12.
    while not scf.is_params_updated():
        if time.monotonic()>=deadline:
            raise RuntimeError('Crazyflie parameter download timeout')
        time.sleep(.05)
    cf=scf.cf
    key='stabilizer.estimator'
    if int(float(cf.param.get_value(key)))!=2:
        cf.param.set_value(key,'2')
        deadline=time.monotonic()+4.
        while int(float(cf.param.get_value(key)))!=2:
            if time.monotonic()>=deadline:
                raise RuntimeError('EKF selection not confirmed')
            time.sleep(.05)


class FrameAlignment:
    # Keep the existing local EKF frame; anchor at hover to avoid pose jumps.
    # ORCA remains in the common Motive world; each CF receives transformed poses.
    def __init__(self, p,q,state,theta=None):
        self.theta=wrap_deg(yaw_deg(q)-state[3]) if theta is None else wrap_deg(theta)
        self.m0=p[:2]; self.c0=state[:2]
        self.anchor_m=tuple(p); self.anchor_ekf=tuple(state[:3])
        if abs(p[2]-state[2])>.12:
            raise RuntimeError('Motive/EKF altitude mismatch; check floor')

    def pose(self,p,q):
        d=to_cf_frame((p[0]-self.m0[0],p[1]-self.m0[1]),self.theta)
        xyz=(self.c0[0]+d[0],self.c0[1]+d[1],
             self.anchor_ekf[2]+p[2]-self.anchor_m[2])
        return xyz,qnorm(qmul(qyaw(-self.theta),q))

def source_label(pd, preferred, safe):
    if math.dist(preferred,safe)>1e-6:
        return 'ORCA_SAFE'
    if math.dist(pd,preferred)>1e-6:
        return 'PREFERRED_BIAS'
    return 'PREFERRED'

def direction_cos(a,b):
    if norm(a)<1e-8 or norm(b)<1e-8:
        return None
    return clamp((a[0]*b[0]+a[1]*b[1])/(norm(a)*norm(b)),-1.,1.)

def send_cmd(cf, v, vz):
    # World velocity in the local EKF frame; yaw RATE zero, not absolute yaw zero.
    cf.commander.send_velocity_world_setpoint(v[0], v[1], vz, 0.0)

def land_pair(cfs, low_level=False):
    # Same timed HLC sequence as the user's previously working experiment.
    # This is a best-effort request, NOT a physical touchdown confirmation.
    print('[7] LANDING: both Crazyflie', flush=True)
    requested=[]
    priority_ok=True
    # Release low-level setpoint priority before HLC LAND; never issue STOP here.
    if low_level:
        for i,cf in enumerate(cfs,1):
            try: cf.commander.send_notify_setpoint_stop()
            except Exception as exc:
                priority_ok=False
                print(f'CF{i}: cannot release setpoint priority: {exc}; operator intervention required',file=sys.stderr,flush=True)
    for i, cf in enumerate(cfs,1):
        try:
            cf.high_level_commander.land(absolute_height_m=0.0,
                                        duration_s=LANDING_TIME, yaw=None)
            requested.append((i,cf))
        except Exception as exc:
            print(f'LAND failed CF{i}: {exc}', file=sys.stderr, flush=True)
    time.sleep(LANDING_TIME+0.5)
    # No timer-only motor cut: a delayed or failed descent is possible.
    # HLC STOP must be issued only after an operator verifies physical touchdown.
    print('LAND interval ended. Check both drones physically; use the lab STOP '
          'only once they are on the ground.', flush=True)
    return priority_ok and len(requested)==len(cfs)

# A single CSV writer per file. Fresh files even on an aborted flight.
POSE_FIELDS = ('t','phase','frame','drone','rb_id','motive_x','motive_y','motive_z',
               'ekf_x','ekf_y','ekf_z','motive_yaw','ekf_yaw','frame_offset',
               'target_x','target_y','target_z','position_error','yaw_error',
               'measured_vx','measured_vy','measured_vz','horizontal_speed',
               'height_reference','cmd_vz','sent_pairs_before','decision')
COMMAND_FIELDS = ('t','drone','source','bias','frame','x','y','goal_x','goal_y',
                  'goal_distance','separation','pd_vx','pd_vy','pref_vx','pref_vy',
                  'safe_vx','safe_vy','cmd_cf_vx','cmd_cf_vy','cmd_cf_vz',
                  'cmd_accel','observed_vx','observed_vy','frame_offset')

class CSVLog:
    def __init__(self, stack, path, fields):
        self.fp = stack.enter_context(path.open('w', newline='', encoding='utf-8'))
        self.writer = csv.DictWriter(self.fp, fieldnames=fields)
        self.writer.writeheader()
        self.fp.flush()

    def row(self, **data):
        self.writer.writerow(data)
        self.fp.flush()


class MotionMonitor:
    """Use the same short-window physical speed estimate in alignment and fusion.
    Horizontal and vertical motion are distinct. Only new frames are used.
    A gross sample discontinuity is rejected before fusion.
    """
    def __init__(self):
        self.history = deque()

    def update(self, stamp, positions):
        if self.history:
            old_t, old_ps = self.history[-1]
            dt = stamp - old_t
            if dt <= 0:
                raise RuntimeError('NatNet timestamp not increasing')
            for i, (p, old) in enumerate(zip(positions, old_ps), 1):
                jump = math.dist(p, old)
                limit = max(.035, .6*dt)
                if jump > limit:
                    raise RuntimeError(f'CF{i} | tracking jump {jump:.3f} m > {limit:.3f} m')
        self.history.append((stamp, positions))
        while len(self.history)>1 and stamp-self.history[1][0]>=.20:
            self.history.popleft()
        t0, old = self.history[0]
        dt = stamp-t0
        if dt < .15:
            return None
        return [tuple((a-b)/dt for a,b in zip(p,o)) for p,o in zip(positions,old)]


def check_speed(velocities, args):
    if velocities is None:
        return
    for i, v in enumerate(velocities, 1):
        xy, z = math.hypot(v[0],v[1]), abs(v[2])
        if xy > args.measured_speed_limit:
            raise RuntimeError(f'CF{i} | horizontal speed {xy:.3f} > {args.measured_speed_limit:.3f} m/s')
        if z > args.measured_speed_limit:
            raise RuntimeError(f'CF{i} | vertical speed {z:.3f} > {args.measured_speed_limit:.3f} m/s')


def pose_errors(alignment, pose, state):
    p, q = pose
    target, target_q = alignment.pose(p,q)
    return target, math.dist(target,state[:3]), abs(wrap_deg(yaw_deg(target_q)-state[3]))


def fit_alignment(samples):
    """One fixed local transform per drone, anchored at the latest synchronized sample.
    Samples are (stamp, poses, states). No estimator reset or world-origin change.
    """
    alignments=[]
    for i in range(2):
        offsets=[wrap_deg(yaw_deg(poses[i][1])-states[i][3]) for _,poses,states in samples]
        theta=circular_mean_deg(offsets)
        spread=max(abs(wrap_deg(o-theta)) for o in offsets)
        _,poses,states=samples[-1]
        try:
            a=FrameAlignment(*poses[i],states[i],theta=theta)
        except RuntimeError as exc:
            raise RuntimeError(f'CF{i+1} | {exc}') from exc
        residual=max(pose_errors(a,poses[i],states[i])[1] for _,poses,states in samples)
        if spread>5:
            raise RuntimeError(f'CF{i+1} | yaw variation {spread:.1f} > 5 deg')
        if residual>.05:
            raise RuntimeError(f'CF{i+1} | alignment residual {residual:.3f} > 0.050 m')
        alignments.append(a)
    return alignments


def height_command(state, reference):
    # Same world-velocity mode for all hover and navigation phases.
    return clamp(1.5*(reference-state[2]),-.06,.06)


def wait_tick(tick):
    elapsed=time.monotonic()-tick
    if elapsed<DT:
        time.sleep(DT-elapsed)


def write_pose(log, t, phase, frame, i, args, state, pose=None, velocity=None,
               alignment=None, reference=None, vz=None, sent=0, decision=''):
    row=dict(t=round(t,4),phase=phase,frame=frame,drone=f'CF{i+1}',rb_id=args.ids[i],
             ekf_x=state[0],ekf_y=state[1],ekf_z=state[2],ekf_yaw=state[3],
             height_reference=reference,cmd_vz=vz,sent_pairs_before=sent,decision=decision)
    if pose is not None:
        p,q=pose
        row.update(motive_x=p[0],motive_y=p[1],motive_z=p[2],motive_yaw=yaw_deg(q))
    if velocity is not None:
        row.update(measured_vx=velocity[0],measured_vy=velocity[1],measured_vz=velocity[2],horizontal_speed=norm(velocity[:2]))
    if alignment is not None and pose is not None:
        target,ep,ey=pose_errors(alignment,pose,state)
        row.update(frame_offset=alignment.theta,target_x=target[0],target_y=target[1],target_z=target[2],position_error=ep,yaw_error=ey)
    log.row(**row)


def flight_loop(args, tracker, cfs, estimates, poses_log, commands, phase, low_level):
    t0=time.monotonic()
    # Take off using the previously working High Level Commander.
    phase[0]='TAKEOFF'
    print('[2] TAKEOFF',flush=True)
    for cf in cfs:
        cf.high_level_commander.takeoff(absolute_height_m=args.height,duration_s=TAKEOFF_TIME,yaw=None)
    while time.monotonic()-t0<TAKEOFF_TIME+.5:
        tick=time.monotonic()
        for i,e in enumerate(estimates):
            state,_=e.read()
            write_pose(poses_log,tick-t0,phase[0],None,i,args,state,reference=args.height,decision='HLC_TAKEOFF')
        wait_tick(tick)
    # Match the vertical reference to the current estimated altitude at handover.
    # Do not impose a new position/yaw reference abruptly.
    states=[e.read()[0] for e in estimates]
    heights=[s[2] for s in states]
    for i,h in enumerate(heights,1):
        if abs(h-args.height)>.20:
            raise RuntimeError(f'CF{i} | onboard height {h:.3f} m, expected {args.height:.3f} m')
    phase[0]='ALIGNMENT'
    low_level[0]=True
    print('[3] WAIT MOTIVE (after takeoff)',flush=True)
    print('    Hover references: '+', '.join(f'CF{i+1} z={h:.3f}m' for i,h in enumerate(heights)),flush=True)
    deadline=time.monotonic()+args.acquire_timeout
    samples=deque(maxlen=8)
    monitor=MotionMonitor()
    last_frame=-1
    last_stamp=None
    first_positions=None
    previous_telemetry=None
    alignment=None
    last_reason='No fresh pair of Motive poses'
    while time.monotonic()<deadline:
        tick=time.monotonic()
        timed=[e.read() for e in estimates]
        states=[s for s,_ in timed]
        for i,cf in enumerate(cfs):
            send_cmd(cf,(0.,0.),height_command(states[i],heights[i]))
        snap=tracker.get_tracking_snapshot(args.ids)
        if tracking_health(snap,args.ids,tick,args.mocap_age)[0]!='OK':
            if first_positions is not None:
                raise RuntimeError('Tracking lost after first valid Motive frame')
            wait_tick(tick)
            continue
        if snap['frame']==last_frame:
            wait_tick(tick)
            continue
        last_frame=snap['frame']
        stamp=snap['received_at']
        pair=pose_pair(snap,args)
        positions=[p for p,_ in pair]
        velocities=monitor.update(stamp,positions)
        if first_positions is None:
            first_positions=positions
        for i in range(2):
            write_pose(poses_log,tick-t0,phase[0],last_frame,i,args,states[i],pair[i],
                       None if velocities is None else velocities[i],reference=heights[i],vz=height_command(states[i],heights[i]),decision='ALIGNMENT_SAMPLE')
        check_speed(velocities,args)
        sep=distance(*positions)
        if sep<args.initial_min_separation:
            raise RuntimeError(f'Initial separation {sep:.3f} < {args.initial_min_separation:.3f} m')
        for i,p in enumerate(positions):
            if abs(p[2]-args.height)>.20:
                raise RuntimeError(f'CF{i+1} | Motive height {p[2]:.3f} m, expected {args.height:.3f} m')
            drift=math.dist(p,first_positions[i])
            if drift>.10:
                raise RuntimeError(f'CF{i+1} | hover drift {drift:.3f} > 0.100 m')
        stamps=tuple(ts for _,ts in timed)
        if any(abs(ts-stamp)>.15 for ts in stamps) or (previous_telemetry is not None and any(ts<=old for ts,old in zip(stamps,previous_telemetry))):
            last_reason='Waiting for fresh synchronized onboard samples'
            wait_tick(tick)
            continue
        previous_telemetry=stamps
        samples.append((stamp,pair,states))
        if len(samples)>=6 and samples[-1][0]-samples[0][0]>=.25 and velocities is not None:
            try:
                alignment=fit_alignment(samples)
            except (ValueError,RuntimeError) as exc:
                last_reason=str(exc)
            if alignment is not None:
                break
        wait_tick(tick)
    if alignment is None:
        raise RuntimeError('Alignment timeout | '+last_reason)
    print('[4] FRAME ALIGNED | '+ ' | '.join(f'CF{i+1}: {a.theta:+.1f} deg' for i,a in enumerate(alignment)),flush=True)
    phase[0]='FUSION'
    print('[5] EKF ENABLED (external position only)',flush=True)
    # One loop for fusion and navigation: no asynchronous fault during LAND.
    fusion_start=time.monotonic()
    sent=0
    nav_start=None
    previous_safe=[(0.,0.),(0.,0.)]
    filtered=None
    starts=None; goals=None; detector=None; arrival_since=None
    last_print=-1.
    while True:
        tick=time.monotonic()
        if nav_start is not None and tick-nav_start>=args.duration:
            return 'TIMEOUT'
        # A stalled host must not issue a new command as if timing were normal.
        if last_stamp is not None and tick-last_stamp>args.mocap_age:
            raise RuntimeError('Motive/control update stale')
        snap=tracker.get_tracking_snapshot(args.ids)
        health,reason=tracking_health(snap,args.ids,tick,args.mocap_age)
        if health!='OK':
            raise RuntimeError('Tracking | '+reason)
        if snap['frame']==last_frame:
            # No repeated pose injections or reused navigation measurements.
            wait_tick(tick)
            continue
        last_frame=snap['frame']; stamp=snap['received_at']; last_stamp=stamp
        pair=pose_pair(snap,args)
        positions=[p for p,_ in pair]
        measured=monitor.update(stamp,positions)
        timed=[e.read() for e in estimates]
        states=[s for s,_ in timed]
        if any(abs(ts-stamp)>.15 for _,ts in timed):
            raise RuntimeError('Motive/EKF samples not synchronized')
        targets=[]; faults=[]
        for i,(a,pose,state) in enumerate(zip(alignment,pair,states)):
            target,ep,ey=pose_errors(a,pose,state)
            targets.append(target)
            if ep>.15:
                faults.append(f'CF{i+1} | position error {ep:.3f} > 0.150 m')
            if ey>15:
                faults.append(f'CF{i+1} | yaw error {ey:.1f} > 15 deg')
            write_pose(poses_log,tick-t0,phase[0],last_frame,i,args,state,pose,
                       None if measured is None else measured[i],a,heights[i],height_command(state,heights[i]),sent,
                       'REJECT' if ep>.15 or ey>15 else 'CHECKED')
        if faults:
            raise RuntimeError(' | '.join(faults))
        check_speed(measured,args)
        sep=distance(*positions)
        if sep<args.emergency_distance:
            raise RuntimeError(f'Separation {sep:.3f} < {args.emergency_distance:.3f} m')
        reference_positions=first_positions if starts is None else starts
        for i,p in enumerate(positions):
            drift=distance(p,reference_positions[i])
            limit=.10 if starts is None else args.geofence
            if drift>limit:
                raise RuntimeError(f'CF{i+1} | horizontal displacement {drift:.3f} > {limit:.3f} m')
            dz=abs(p[2]-reference_positions[i][2])
            if dz>.20:
                raise RuntimeError(f'CF{i+1} | altitude change {dz:.3f} > 0.200 m')
        if time.monotonic()-stamp>args.mocap_age:
            raise RuntimeError('Motive frame expired before fusion')
        for cf,target in zip(cfs,targets):
            cf.extpos.send_extpos(*target)
        sent+=1
        if nav_start is None:
            for i,cf in enumerate(cfs):
                send_cmd(cf,(0.,0.),height_command(states[i],heights[i]))
            # Brief monitored fusion period, not a second stricter convergence gate.
            if tick-fusion_start>=1.0 and sent>=10 and measured is not None:
                if args.hover_only:
                    return 'HOVER_ONLY_EKF_READY'
                starts=positions
                goals=[starts[1][:2],starts[0][:2]]
                if distance(*starts)<args.initial_min_separation:
                    raise RuntimeError('Initial separation after fusion too small')
                if distance(*starts)+args.goal_tolerance>=args.geofence:
                    raise RuntimeError('Swap goal outside radial geofence')
                nav_start=tick
                detector=PairDeadlockDetector((0,1),args)
                filtered=[v[:2] for v in measured]
                phase[0]='NAVIGATION'
                print('[6] ORCA NAVIGATION',flush=True)
                print('    Goals:',goals,flush=True)
            wait_tick(tick)
            continue
        # ORCA stays in Motive world; convert only the final safe velocity.
        if measured is None:
            raise RuntimeError('Missing Motive velocity')
        filtered=[tuple(.25*x+.75*y for x,y in zip(v[:2],f)) for v,f in zip(measured,filtered)]
        xy=[p[:2] for p in positions]
        errors=[distance(p,g) for p,g in zip(xy,goals)]
        t=tick-nav_start
        arrived=all(e<=args.goal_tolerance and norm(v)<=args.arrival_speed for e,v in zip(errors,filtered))
        if arrived:
            if arrival_since is None: arrival_since=t
            if t-arrival_since>=args.arrival_hold: return 'GOALS_REACHED'
        else: arrival_since=None
        pd=[toward_goal(p,g,s,v,args.kp,args.kd) for p,g,s,v in zip(xy,goals,args.speeds,filtered)]
        bias=args.strategy=='deadlock-right-bias' and detector.update(t,xy,goals,[p[:2] for p in starts])
        preferred=[turn_right(v,args.bias_angle) for v in pd] if bias else pd
        safe=[]; orca_only=[]
        for i in range(2):
            j=1-i
            point,direction,_=compute_orca_constraint(xy[i],filtered[i],xy[j],filtered[j],args.radius,args.horizon,DT)
            constraints=[(point,direction)]
            # Distinguish a collision constraint from the separate acceleration cap.
            orca_only.append(solve_orca(preferred[i],constraints,args.max_speed))
            safe.append(solve_orca(preferred[i],constraints+acceleration_constraints(previous_safe[i],args.max_accel,DT),args.max_speed))
        if time.monotonic()-stamp>args.mocap_age:
            raise RuntimeError('Motive frame expired before navigation command')
        for i,cf in enumerate(cfs):
            v=safe[i]; cmd=to_cf_frame(v,alignment[i].theta)
            accel=math.dist(v,previous_safe[i])/DT
            if not all(math.isfinite(x) for x in cmd) or norm(v)>args.max_speed+1e-7 or accel>args.max_accel+1e-6:
                raise RuntimeError(f'CF{i+1} | invalid command')
            label=source_label(pd[i],preferred[i],orca_only[i])
            if math.dist(v,orca_only[i])>1e-6:
                label += '+ACCEL_LIMIT'
            vz=height_command(states[i],heights[i])
            send_cmd(cf,cmd,vz)
            commands.row(t=round(t,4),drone=f'CF{i+1}',source=label,bias=int(bias),frame=last_frame,
                         x=xy[i][0],y=xy[i][1],goal_x=goals[i][0],goal_y=goals[i][1],goal_distance=errors[i],separation=sep,
                         pd_vx=pd[i][0],pd_vy=pd[i][1],pref_vx=preferred[i][0],pref_vy=preferred[i][1],safe_vx=v[0],safe_vy=v[1],
                         cmd_cf_vx=cmd[0],cmd_cf_vy=cmd[1],cmd_cf_vz=vz,cmd_accel=accel,observed_vx=measured[i][0],observed_vy=measured[i][1],frame_offset=alignment[i].theta)
            previous_safe[i]=v
            if t-last_print>=1.0:
                print(f'    t={t:5.1f}s CF{i+1} {label} | cmd=({cmd[0]:+.3f},{cmd[1]:+.3f}) | goal={errors[i]:.3f}m',flush=True)
        if t-last_print>=1.0: last_print=t
        wait_tick(tick)


def run(args):
    if not args.fly:
        print('No flight. Add --fly to authorize the experiment.')
        return
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    status='NOT_STARTED'; phase=['CONNECTION']; low_level=[False]
    with contextlib.ExitStack() as logs:
        poses_log=CSVLog(logs,out/'poses.csv',POSE_FIELDS)
        commands=CSVLog(logs,out/'commands.csv',COMMAND_FIELDS)
        (out/'status.txt').write_text('RUNNING\n',encoding='utf-8')
        tracker=None
        try:
            tracker=PoseTracker(server_ip=args.host,local_ip=args.local_ip,use_multicast=args.multicast)
            tracker.connect(); tracker.start_async()
            cflib.crtp.init_drivers(enable_debug_driver=False)
            with contextlib.ExitStack() as links:
                scfs=[links.enter_context(SyncCrazyflie(uri,cf=Crazyflie(rw_cache='./cache'))) for uri in args.uris]
                cfs=[scf.cf for scf in scfs]
                estimates=[]; attempted=False
                try:
                    for scf in scfs: setup_estimator(scf)
                    for i,cf in enumerate(cfs,1):
                        estimates.append(Estimate(cf,i))
                        print(f'CF{i}: RB={args.ids[i-1]} | CRTP={cf.platform.get_protocol_version()}',flush=True)
                    deadline=time.monotonic()+6.
                    while True:
                        try:
                            for e in estimates: e.read()
                            break
                        except RuntimeError:
                            if time.monotonic()>=deadline: raise
                            time.sleep(.05)
                    print('[1] CONNECTED | EKF selected, no reset',flush=True)
                    for cf in cfs: cf.supervisor.send_arming_request(True)
                    time.sleep(1.0)
                    attempted=True
                    status=flight_loop(args,tracker,cfs,estimates,poses_log,commands,phase,low_level)
                except KeyboardInterrupt:
                    status=f'INTERRUPTED | {phase[0]}'
                except Exception as exc:
                    status=f'ABORT | {phase[0]} | {exc}'
                    print(status,flush=True)
                finally:
                    if attempted:
                        try:
                            if not land_pair(cfs,low_level=low_level[0]): status+=' | LAND_REQUEST_FAILED'
                        except BaseException as exc:
                            status+=' | LAND_ERROR: '+str(exc)
                    for e in estimates:
                        try: e.close()
                        except Exception as exc: print('Log close:',exc,file=sys.stderr)
        except KeyboardInterrupt:
            status=f'INTERRUPTED | {phase[0]}'
        except Exception as exc:
            status=f'ABORT | {phase[0]} | {exc}'
        finally:
            (out/'status.txt').write_text(status+'\n',encoding='utf-8')
            print('Final status:',status,flush=True)
            if tracker is not None:
                # A shutdown failure must not erase the recorded flight result.
                try: tracker.close()
                except Exception as exc: print('NatNet close:',exc,file=sys.stderr)

def positive(value):
    x=float(value)
    if not math.isfinite(x) or x<=0: raise argparse.ArgumentTypeError('Expected positive finite value')
    return x

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host',default='127.0.0.1')
    p.add_argument('--local-ip',default='127.0.0.1')
    p.add_argument('--uris',nargs=2,default=['radio://0/80/2M/E7E7E7E7E9','radio://0/80/2M/E7E7E7E7E7'])
    p.add_argument('--ids',nargs=2,type=int,default=[2,3])
    p.add_argument('--multicast',action='store_true')
    p.add_argument('--frame',choices=['z-up'],default='z-up')
    p.add_argument('--floor',type=float,default=0.)
    p.add_argument('--rb-yaw1',type=float,default=0.,help='Fixed CF1 physical +X angle in rigid-body axes, CCW degrees')
    p.add_argument('--rb-yaw2',type=float,default=0.,help='Fixed CF2 physical +X angle in rigid-body axes, CCW degrees')
    p.add_argument('--fly',action='store_true')
    p.add_argument('--hover-only',action='store_true',help='Takeoff, align and check pose fusion, then LAND without ORCA motion')
    p.add_argument('--strategy',choices=['orca','deadlock-right-bias'],default='orca')
    for k,v in {'height':.80,'speed1':.05,'speed2':.05,'max-speed':.08,'max-accel':.15,'measured-speed-limit':.18,'radius':.30,'emergency-distance':.55,'initial-min-separation':.85,'geofence':2.,'horizon':3.,'kp':.8,'kd':1.2,'goal-tolerance':.04,'arrival-speed':.02,'arrival-hold':1.,'duration':120.,'stall-window':4.,'stall-progress':.02,'stall-distance':.90,'stall-min-goal-distance':.25,'bias-angle':45.,'bias-timeout':15.,'acquire-timeout':6.,'mocap-age':.15}.items():
        p.add_argument('--'+k,type=positive,default=v)
    p.add_argument('--output',default='real_orca_2_results')
    a=p.parse_args()
    a.speeds=[a.speed1,a.speed2]
    a.mount_yaws=[a.rb_yaw1,a.rb_yaw2]
    if not all(math.isfinite(x) for x in a.mount_yaws): p.error('Invalid rigid-body mounting angles')
    if not math.isfinite(a.floor): p.error('Invalid floor')
    if len(set(a.uris))!=2 or len(set(a.ids))!=2 or any(not u.startswith('radio://') for u in a.uris): p.error('Distinct radio URIs and rigid body IDs required')
    if max(a.speeds)>a.max_speed: p.error('Preferred speeds must be <= --max-speed')
    if a.max_speed>=a.measured_speed_limit: p.error('Measured speed limit must exceed max speed')
    if not a.emergency_distance<2*a.radius<a.initial_min_separation: p.error('Require emergency distance < 2*radius < initial separation')
    if a.bias_angle>90: p.error('Right-bias angle must be <= 90 degrees')
    run(a)

if __name__ == '__main__':
    main()
