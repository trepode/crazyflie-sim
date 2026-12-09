#!/usr/bin/env python3
"""Four real Crazyflies, two simultaneous pair swaps, Motive Z-up, planar ORCA. Supervised lab only.
Automatic takeoff. No external pose injection; no body correction.
Use a clear flight enclosure and independent pilot takeover. ORCA is not a guarantee.
"""
import argparse
import csv
import math
import time
from contextlib import ExitStack
from itertools import combinations
from threading import Lock, Thread
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

# Experiment parameters
HEIGHT = 1
TAKEOFF_SPEED = 0.20
HOVER_TIME = 2.0

TAKEOFF_TIME = HEIGHT / TAKEOFF_SPEED + HOVER_TIME
DT = 0.05
RADIUS = 0.15
TAU = 5.0
PREF_SPEED = 0.15
MAX_SPEED = 0.3
MIN_SEPARATION = 0.3
RIGHT_BIAS = 45.0
LAND_SPEED = 0.18
AGE = 0.35
TRACKING_TIMEOUT = 3.0  # seconds to recover Motive tracking while hovering
GEOFENCE_MARGIN = 0.60  # relative to the starting XY rectangle
SERVER_IP = "127.0.0.1"
CLIENT_IP = "127.0.0.1"

GOAL_RADIUS = 0.15
ARRIVAL_SPEED = 0.06

# Index order: E4, E9, EA, EB (Motive IDs 4, 9, 10, 11).
N_DRONES = 4
PAIRS = ((0, 1), (2, 3))
PARTNERS = (1, 0, 3, 2)
PAIR_INDEX = (0, 0, 1, 1)

def to_body(v, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c*v[0] + s*v[1], -s*v[0] + c*v[1]])


def turn_right(v, degrees):
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    return np.array([c*v[0] + s*v[1], -s*v[0] + c*v[1]])


def solve_orca(preferred, constraints, max_speed):
    """Closest velocity to preferred satisfying ALL ORCA half-planes and speed limit.

    In 2D the optimum is the unconstrained disk projection, a projection on
    a constraint line (clipped to the speed disk), or an intersection of two
    constraint lines. Do not select a velocity violating another neighbor.
    """
    tol = 1e-9
    preferred = np.asarray(preferred, dtype=float)
    if max_speed <= 0 or not math.isfinite(max_speed) or not np.isfinite(preferred).all():
        raise ValueError('Invalid ORCA input')
    lines = []
    for point, direction in constraints:
        point = np.asarray(point, dtype=float)
        direction = np.asarray(direction, dtype=float)
        length = np.linalg.norm(direction)
        if not np.isfinite(point).all() or not np.isfinite(direction).all() or length < 1e-12:
            raise ValueError('Invalid ORCA line')
        direction = direction / length
        normal = np.array([-direction[1], direction[0]])
        lines.append((point, direction, normal, float(normal @ point)))

    initial = preferred * min(1., max_speed / max(np.linalg.norm(preferred), 1e-12))

    def feasible(velocity):
        return (np.isfinite(velocity).all()
                and np.linalg.norm(velocity) <= max_speed + tol
                and all(normal @ velocity >= offset - tol
                        for _, _, normal, offset in lines))

    if feasible(initial):
        return initial
    candidates = []
    for point, direction, normal, offset in lines:
        # Point on the line nearest the origin; line/disk intersection.
        discriminant = max_speed**2 - offset**2
        if discriminant < -1e-12:
            continue
        center = offset * normal
        span = math.sqrt(max(0., discriminant))
        target = float(direction @ (preferred - center))
        for t in (np.clip(target, -span, span), -span, span):
            candidates.append(center + t * direction)

    for (_, _, n1, c1), (_, _, n2, c2) in combinations(lines, 2):
        determinant = n1[0]*n2[1] - n1[1]*n2[0]
        if abs(determinant) > 1e-12:
            candidates.append(np.array([
                (c1*n2[1] - n1[1]*c2) / determinant,
                (n1[0]*c2 - c1*n2[0]) / determinant
            ]))

    valid = [velocity for velocity in candidates if feasible(velocity)]
    if not valid:
        raise ValueError('ORCA infeasible: no velocity satisfies all neighbors and speed limit')
    return min(valid, key=lambda velocity: np.sum((velocity - preferred)**2))


def read_motive(tracker, ids):
    # The tracker supplies positions and quaternions through separate calls.
    for _ in range(10):
        snap = tracker.get_tracking_snapshot(ids)
        bodies = tracker.get_all_rigid_bodies()
        if snap['frame'] != tracker.get_tracking_snapshot(ids)['frame']:
            continue
        now = time.monotonic()
        stamp = snap['received_at']
        poses = {}
        if stamp is None or not 0 <= now-stamp <= AGE:
            return stamp, poses
        for k in ids:
            b = snap['bodies'].get(k)
            last = snap['last_valid_at'].get(k)
            if (not b or not b['tracked'] or b['position'] is None
                    or k not in bodies or last is None or not 0 <= now-last <= AGE):
                continue
            p = np.asarray(b['position'], float)
            q = np.asarray(bodies[k].rot, float)
            if (p.shape != (3,) or q.shape != (4,)
                    or not np.isfinite(p).all() or not np.isfinite(q).all()
                    or abs(np.linalg.norm(q)-1) > .05):
                continue
            front = Rotation.from_quat(q).apply([1., 0., 0.])
            if np.linalg.norm(front[:2]) < .5:
                continue
            poses[k] = (p, math.atan2(front[1], front[0]))
        return stamp, poses
    return None, {}


class Telemetry:
    def __init__(self, cf, index):
        from cflib.crazyflie.log import LogConfig
        self.lock = Lock()
        self.data = {}
        self.logs = []
        groups = [
            ('state', ['stateEstimate.'+k for k in ('x','y','z','vx','vy','vz')]),
            ('range', ['range.zrange']),
        ]
        try:
            for name, keys in groups:
                log = LogConfig(name=f'{name}{index}', period_in_ms=50)
                for key in keys:
                    log.add_variable(key)
                cf.log.add_config(log)
                if not log.valid:
                    raise RuntimeError(f'CF{index}: unavailable log {name}')
                log.data_received_cb.add_callback(self.receive)
                log.start()
                self.logs.append(log)
        except Exception:
            self.close()
            raise

    def receive(self, timestamp, data, log):
        with self.lock:
            for k, v in data.items():
                if math.isfinite(v):
                    self.data[k] = (time.monotonic(), float(v))

    def read(self, fresh=True):
        now = time.monotonic()
        with self.lock:
            return {k:v for k,(t,v) in self.data.items() if not fresh or now-t <= AGE}

    def close(self):
        for log in self.logs:
            log.stop()


def pause(tick):
    time.sleep(max(0., DT-(time.monotonic()-tick)))


def land(cfs, telemetry, ground, floor):
    """All connected drones receive landing setpoints concurrently.
    No timed motor cutoff. Stop only after ground evidence or visual confirmation.
    """
    if not cfs:
        return
    print('Landing...', flush=True)
    h = {}
    for i in cfs:
        z = telemetry[i].read().get('stateEstimate.z')
        if z is None:
            z = telemetry[i].read(fresh=False).get('stateEstimate.z', ground[i]+HEIGHT)
        h[i] = max(0., z-ground[i])
    start = time.monotonic()
    landed_at, stable = {}, {}
    pending = set(cfs)
    manual = set()
    manual_lock = Lock()
    prompted = False

    def confirm_touchdown():
        # Exceptional fallback only; NEVER confirm a drone still in the air.
        while True:
            try:
                answer = input('Only after physical touchdown, type LANDED 1, 2, 3 or 4: ').strip().upper()
            except (EOFError, OSError):
                return
            if answer in tuple(f'LANDED {i+1}' for i in cfs):
                with manual_lock:
                    manual.add(int(answer[-1])-1)

    while pending:
        tick = time.monotonic()
        for i in sorted(pending):
            cf = cfs[i]
            if i in landed_at:
                # Keep the low-level watchdog fed after actual touchdown.
                cf.commander.send_stop_setpoint()
                elapsed = tick-landed_at[i]
                if elapsed >= 4.0:
                    pending.remove(i)
                elif elapsed >= 3.0 and i in stable:
                    cf.supervisor.send_arming_request(False)
                    stable.pop(i, None)
                continue

            # A slightly below-ground target avoids holding a few cm above floor.
            # Slow down the last 15 cm; never stop motors based only on time.
            target = max(0.10, h[i] - LAND_SPEED * (tick - start))
            if target <= 0.10:
                cf.commander.send_velocity_world_setpoint(0., 0., -0.08, 0.)
            else:
                cf.commander.send_hover_setpoint(0., 0., 0., ground[i] + target)
            d = telemetry[i].read()
            z = d.get('stateEstimate.z', math.inf)-ground[i]
            vz = d.get('stateEstimate.vz', math.inf)
            rng = d.get('range.zrange', math.inf)
            on_floor = (
                0 <= rng <= floor[i] + 10
                and abs(z) <= 0.12
                and abs(vz) <= 0.12
            )
            if on_floor:
                stable.setdefault(i,tick)
            else:
                stable.pop(i,None)
            with manual_lock:
                confirmed = i in manual
            if confirmed or (i in stable and tick-stable[i] >= .15):
                cf.commander.send_stop_setpoint()
                landed_at[i] = tick
                stable[i] = tick  # marker for the one disarm request
                print(f'CF{i+1}: touchdown, zero setpoints for 4 s', flush=True)
        if not prompted and tick-start > max(h.values())/LAND_SPEED+12:
            if any(i not in landed_at for i in pending):
                prompted = True
                print('Touchdown not confirmed. Inspect drones; pilot takeover if still airborne.', flush=True)
                Thread(target=confirm_touchdown, daemon=True).start()
        pause(tick)
    print('Landing sequence completed (disarm requested).', flush=True)


def run(a):
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    from natnet_tracker import NatNetTracker
    from orca_lib import compute_orca_constraint

    tracker = NatNetTracker(server_ip=SERVER_IP, local_ip=CLIENT_IP, use_multicast=a.multicast)
    cflib.crtp.init_drivers(enable_debug_driver=False)
    rows = []
    status = 'NOT_STARTED'
    telemetry, cfs, armed = {}, {}, {}
    ground, floor = {}, {}
    t0 = time.monotonic()

    def separation(poses):
        # Minimum XY distance among all visible pairs (six when all are tracked).
        visible = [poses[k][0][:2] for k in a.ids if k in poses]
        return min((float(np.linalg.norm(p-q))
                    for p,q in combinations(visible, 2)), default=None)

    def record(phase, poses, measured=None, pref=None, safe=None, body=None):
        for i,k in enumerate(a.ids):
            p,yaw = poses.get(k, ([math.nan]*3, math.nan))
            d = telemetry[i].read()
            rows.append([time.monotonic()-t0,phase,i+1,k,*p,math.degrees(yaw),
                         *[d.get('stateEstimate.'+x,math.nan) for x in ('x','y','z','vx','vy','vz')],
                         *(measured[i] if measured is not None else (math.nan,math.nan)),
                         *(pref[i] if pref is not None else (0.,0.)),
                         *(safe[i] if safe is not None else (0.,0.)),
                         *(body[i] if body is not None else (0.,0.)),separation(poses)])

    try:
        tracker.connect(); tracker.start_async()
        if not tracker.wait_for_first_frame(5.):
            raise RuntimeError('No NatNet frames')
        with ExitStack() as stack:
            for i,uri in enumerate((a.uri1,a.uri2,a.uri3,a.uri4)):
                scf = stack.enter_context(SyncCrazyflie(uri,cf=Crazyflie(rw_cache='./cache')))
                scf.wait_for_params()
                cfs[i] = scf.cf
                scf.cf.param.set_value('stabilizer.controller','1')
                telemetry[i] = Telemetry(scf.cf,i+1)
                stack.callback(telemetry[i].close)
            time.sleep(2.)
            # A single preflight ground baseline, not a takeoff-height test.
            for i in cfs:
                d = telemetry[i].read()
                ground[i] = d['stateEstimate.z']
                floor[i] = d['range.zrange']
                if abs(ground[i]) > .10 or not 0 <= floor[i] <= 70:
                    raise RuntimeError(f'CF{i+1}: start on floor with valid range/estimate')
            print('Drone mapping:', ', '.join(f'{uri} -> ID {k}' for uri,k in zip((a.uri1,a.uri2,a.uri3,a.uri4),a.ids)), flush=True)
            try:
                # TAKEOFF
                print(f'Takeoff to {HEIGHT:.2f} m', flush=True)

                for i, cf in cfs.items():
                    cf.supervisor.send_arming_request(True)
                    armed[i] = cf
                    cf.commander.send_hover_setpoint(0., 0., 0., ground[i])
                begin = time.monotonic()

                while time.monotonic() - begin < TAKEOFF_TIME:
                    tick = time.monotonic()
                    elapsed = tick - begin
                    target_height = min(HEIGHT, TAKEOFF_SPEED * elapsed)

                    for i, cf in armed.items():
                        cf.commander.send_hover_setpoint(0., 0., 0., ground[i] + target_height)

                    stamp, poses = read_motive(tracker, a.ids)
                    record('takeoff', poses)
                    distance = separation(poses)
                    if distance is not None and distance < MIN_SEPARATION:
                        raise RuntimeError('Minimum separation guard')
                    pause(tick)
                if a.takeoff_only:
                    status = 'TAKEOFF_ONLY'
                    return

                # ORCA: positions and measured velocities in Motive world XY.
                acquisition_start = time.monotonic()
                while True:
                    tick = time.monotonic()
                    stamp,poses = read_motive(tracker,a.ids)
                    distance = separation(poses)
                    if distance is not None and distance < MIN_SEPARATION:
                        raise RuntimeError('Minimum separation guard')
                    if len(poses) == N_DRONES:
                        break
                    for i, cf in armed.items():
                        cf.commander.send_hover_setpoint(0., 0., 0., ground[i]+HEIGHT)
                    record('tracking_pause', poses)
                    if time.monotonic()-acquisition_start >= TRACKING_TIMEOUT:
                        raise RuntimeError(f'Motive tracking unavailable for {TRACKING_TIMEOUT:g} s before ORCA')
                    pause(tick)
                starts = np.array([poses[k][0][:2] for k in a.ids])
                goals = starts[list(PARTNERS)].copy()
                if separation(poses) <= 2 * RADIUS:
                    raise RuntimeError('Initial separation of every pair must exceed combined ORCA radius')
                swap_axes = np.array([starts[j] - starts[i] for i,j in PAIRS])
                swap_axes /= np.linalg.norm(swap_axes, axis=1)[:, None]
                passed = [False] * len(PAIRS)
                low,high = starts.min(axis=0)-GEOFENCE_MARGIN,starts.max(axis=0)+GEOFENCE_MARGIN
                prev = starts.copy()
                v = np.zeros((N_DRONES,2))
                begin = time.monotonic()
                last_print = -1.
                status = 'TIMEOUT_OR_DEADLOCK'
                print('Starts:',starts,'Goals:',goals)
                print('Swap pairs:', [(a.ids[i], a.ids[j]) for i,j in PAIRS], flush=True)
                print(f'Right-bias ON: {RIGHT_BIAS:.0f} deg for both pairs', flush=True)
                tracking_lost_since = None
                recovery_sample = None
                while time.monotonic()-begin < a.duration:
                    tick = time.monotonic()
                    t,poses = read_motive(tracker,a.ids)
                    if len(poses) != N_DRONES:
                        distance = separation(poses)
                        if distance is not None and distance < MIN_SEPARATION:
                            record('separation_abort', poses)
                            status = 'MIN_SEPARATION'
                            break
                        recovery_sample = None
                        if tracking_lost_since is None:
                            tracking_lost_since = tick
                            print(f'Motive: waiting up to {TRACKING_TIMEOUT:g} s for fresh poses...', flush=True)
                        for i, cf in armed.items():
                            cf.commander.send_hover_setpoint(0., 0., 0., ground[i]+HEIGHT)
                        record('tracking_pause', poses)
                        if time.monotonic()-tracking_lost_since >= TRACKING_TIMEOUT:
                            raise RuntimeError(f'Motive tracking unavailable for {TRACKING_TIMEOUT:g} s')
                        pause(tick)
                        continue
                    xy = np.array([poses[k][0][:2] for k in a.ids])
                    distance = separation(poses)
                    if distance < MIN_SEPARATION:
                        record('separation_abort',poses)
                        status = 'MIN_SEPARATION'
                        break
                    if np.any(xy < low) or np.any(xy > high):
                        raise RuntimeError('Flight area limit')
                    if tracking_lost_since is not None:
                        # Rebuild velocity from two fresh observations, not the blind interval.
                        if recovery_sample is None or t <= recovery_sample[0]:
                            if recovery_sample is None:
                                recovery_sample = (t, xy.copy())
                            for i, cf in armed.items():
                                cf.commander.send_hover_setpoint(0., 0., 0., ground[i]+HEIGHT)
                            record('tracking_pause', poses)
                            if time.monotonic()-tracking_lost_since >= TRACKING_TIMEOUT:
                                raise RuntimeError(f'Motive tracking unavailable for {TRACKING_TIMEOUT:g} s')
                            pause(tick)
                            continue
                        v = (xy-recovery_sample[1])/(t-recovery_sample[0])
                        if not np.isfinite(v).all() or np.max(np.linalg.norm(v,axis=1)) > 1.:
                            raise RuntimeError('Invalid tracking velocity')
                        prev,stamp = xy.copy(),t
                        recovery_sample = None
                        tracking_lost_since = None
                        print('Motive: tracking recovered', flush=True)
                    for pair_index, (i,j) in enumerate(PAIRS):
                        if not passed[pair_index] and np.dot(xy[j] - xy[i], swap_axes[pair_index]) <= 0:
                            passed[pair_index] = True
                            print(f'IDs {a.ids[i]} / {a.ids[j]} passed: right-bias OFF', flush=True)
                    if t > stamp:
                        raw = (xy-prev)/(t-stamp)
                        if not np.isfinite(raw).all() or np.max(np.linalg.norm(raw,axis=1)) > 1.:
                            raise RuntimeError('Invalid tracking velocity')
                        v = .25*raw+.75*v
                        prev,stamp = xy.copy(),t
                    errors = goals - xy

                    goal_distances = np.linalg.norm(errors, axis=1)
                    speeds = np.linalg.norm(v, axis=1)

                    if np.all(goal_distances <= GOAL_RADIUS) and np.all(speeds <= ARRIVAL_SPEED):
                        status = 'GOALS_REACHED'
                        print('All four drones reached their goals!', flush=True)
                        break
                    pref = []
                    safe = []
                    body = []
                    for i in range(N_DRONES):
                        desired = a.kp*errors[i]-a.kd*v[i]
                        desired *= min(1., PREF_SPEED/max(np.linalg.norm(desired),1e-9))
                        if not passed[PAIR_INDEX[i]]:
                            desired = turn_right(desired, RIGHT_BIAS)
                        pref.append(desired)
                        # Each drone avoids the three other drones, not just its partner.
                        constraints = []
                        for j in range(N_DRONES):
                            if j == i:
                                continue
                            point,direction,_ = compute_orca_constraint(tuple(xy[i]),tuple(v[i]),tuple(xy[j]),tuple(v[j]),RADIUS,TAU,DT)
                            constraints.append((point,direction))
                        vel = solve_orca(desired,constraints,MAX_SPEED)
                        if vel.shape != (2,) or not np.isfinite(vel).all() or np.linalg.norm(vel) > MAX_SPEED+1e-6:
                            raise RuntimeError('Invalid ORCA output')
                        safe.append(vel)
                        body.append(to_body(vel,poses[a.ids[i]][1]))
                    for i,cf in armed.items():
                        cf.commander.send_hover_setpoint(float(body[i][0]),float(body[i][1]),0.,ground[i]+HEIGHT)
                    record('orca',poses,v,pref,safe,body)
                    if tick-begin-last_print >= 1.:
                        last_print = tick-begin
                        print(f't={last_print:.1f}s d={distance:.2f}m | measured={np.round(v,3)} | ORCA={np.round(safe,3)}')
                    pause(tick)
            except (Exception,KeyboardInterrupt) as exc:
                status = f'ABORT: {exc}'
                print(status,flush=True)
            finally:
                # Always land before logging shutdown or closing radio links.
                land(armed,telemetry,ground,floor)
    finally:
        try:
            tracker.close()
        finally:
            with open(a.output,'w',newline='',encoding='utf-8') as f:
                w=csv.writer(f)
                w.writerow(['t','phase','cf','rb_id','motive_x','motive_y','motive_z','motive_yaw_deg',
                            'estimate_x','estimate_y','estimate_z','estimate_vx','estimate_vy','estimate_vz',
                            'motive_vx','motive_vy','pref_vx','pref_vy','orca_vx','orca_vy','body_vx','body_vy','separation'])
                w.writerows(rows)
            print('Status:',status,'CSV:',a.output)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--orca',action='store_true',help='Compatibility flag; ORCA is default')
    p.add_argument('--uri1',default='radio://0/80/2M/E7E7E7E7E4')
    p.add_argument('--uri2',default='radio://0/80/2M/E7E7E7E7E9')
    p.add_argument('--uri3', default='radio://0/80/2M/E7E7E7E7EA')
    p.add_argument('--uri4', default='radio://0/80/2M/E7E7E7E7EB')
    p.add_argument('--ids',nargs=N_DRONES,type=int,default=[4,9,10,11], help='Motive IDs in URI order; pair 1-2, pair 3-4')
    p.add_argument('--multicast',action='store_true')
    p.add_argument('--duration',type=float,default=60.)
    p.add_argument('--kp',type=float,default=.8)
    p.add_argument('--kd',type=float,default=1.2)
    # Create results directory
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    # Generate unique experiment filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    p.add_argument(
        '--output',
        default=str(results_dir / f"orca_experiment_{timestamp}.csv")
)
    p.add_argument('--takeoff-only',action='store_true',help='All four drones hover then land, without swap')
    a=p.parse_args()
    if (len({a.uri1, a.uri2, a.uri3, a.uri4}) != N_DRONES or len(set(a.ids)) != N_DRONES or not 0 < HEIGHT <= 1.5
            or not 0 < a.duration <= 90 or not all(math.isfinite(x) and x >= 0 for x in (a.kp,a.kd))):
        p.error('Invalid configuration')
    run(a)
