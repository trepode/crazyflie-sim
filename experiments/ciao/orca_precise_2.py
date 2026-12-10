#!/usr/bin/env python3
"""Two real Crazyflies, Motive Z-up, planar ORCA. Supervised lab only.
Automatic takeoff. No external pose injection; no body correction.
Use a clear flight enclosure and independent pilot takeover. ORCA is not a guarantee.
"""
import argparse
from collections import deque
import csv
import json
import math
import time
from contextlib import ExitStack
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
RADIUS = 0.30
TAU = 8.0
PREF_SPEED = 0.15
MAX_SPEED = 0.3
MIN_SEPARATION = 0.3
RIGHT_BIAS = 45.0
# Reactive right-bias: only after a measured stall.
STALL_WINDOW = 4.0
STALL_PROGRESS = 0.02
STALL_DISTANCE = 0.90
STALL_MIN_GOAL_DISTANCE = 0.25
STALL_SPEED = 0.04
BIAS_TIMEOUT = 15.0
LAND_SPEED = 0.18
AGE = 0.35
TRACKING_TIMEOUT = 3.0  # seconds to recover Motive tracking while hovering
GEOFENCE_MARGIN = 1.5  # relative to the starting XY rectangle
SERVER_IP = "127.0.0.1"
CLIENT_IP = "127.0.0.1"

GOAL_RADIUS = 0.15
ARRIVAL_SPEED = 0.06

# Ground reference and conservative takeoff position hold (Motive world XY).
PREFLIGHT_WINDOW = 1.0
PREFLIGHT_TIMEOUT = 5.0
PREFLIGHT_MIN_SAMPLES = 10
PREFLIGHT_POSITION_TOL = 0.02
PREFLIGHT_YAW_TOL_DEG = 5.0
YAW_JUMP_MARGIN_DEG = 10.0
YAW_MAX_RATE_DEG_S = 120.0
YAW_MAX_STEP_DEG = 45.0
TAKEOFF_POSITION_KP = 0.8
TAKEOFF_MAX_XY_SPEED = 0.08
TAKEOFF_XY_ENABLE_HEIGHT = 0.20

def to_body(v, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c*v[0] + s*v[1], -s*v[0] + c*v[1]])


def turn_right(v, degrees):
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    return np.array([c*v[0] + s*v[1], -s*v[0] + c*v[1]])


class PairDeadlockDetector:
    """Detect sustained lack of progress near the other drone, using Motive."""

    def __init__(self):
        self.history = deque()
        self.active = False
        self.activated_at = None
        self.activations = 0

    def reset(self):
        self.history.clear()
        self.active = False
        self.activated_at = None

    def update(self, t, xy, goals, v, swap_axis):
        if RIGHT_BIAS == 0.0:
            self.reset()
            return False
        errors = np.linalg.norm(goals - xy, axis=1)
        speeds = np.linalg.norm(v, axis=1)
        distance = float(np.linalg.norm(xy[1] - xy[0]))
        passed = np.dot(xy[1] - xy[0], swap_axis) <= 0.0

        if self.active:
            if ((passed and distance > 2 * RADIUS + 0.06)
                    or t - self.activated_at >= BIAS_TIMEOUT):
                self.reset()
                print('Right-bias OFF: passed or recovery timeout', flush=True)
            return self.active

        # Observe only continuous, valid tracking while the pair is in conflict.
        if (distance > STALL_DISTANCE or np.any(errors <= STALL_MIN_GOAL_DISTANCE)
                or (passed and distance > 2 * RADIUS + 0.06)):
            self.history.clear()
            return False
        if self.history and t <= self.history[-1][0]:
            return False
        if self.history and t - self.history[-1][0] > AGE:
            self.history.clear()
        self.history.append((t, float(errors.sum()), speeds.copy()))
        # Keep the sample immediately before the start of the full window.
        while len(self.history) > 1 and self.history[1][0] <= t - STALL_WINDOW:
            self.history.popleft()
        if t - self.history[0][0] < STALL_WINDOW:
            return False
        progress = self.history[0][1] - float(errors.sum())
        # Integrate speed over the observation interval (irregular Motive timestamps).
        samples = list(self.history)
        speed_integral = sum(((b[0] - a[0]) * (a[2] + b[2]) / 2
                              for a, b in zip(samples, samples[1:])), np.zeros(2))
        mean_speeds = speed_integral / (t - samples[0][0])
        if progress < STALL_PROGRESS and np.all(mean_speeds <= STALL_SPEED):
            self.active = True
            self.activated_at = t
            self.activations += 1
            self.history.clear()
            print(f'DEADLOCK DETECTED: progress={progress:.3f} m, '
                  f'mean speeds={np.round(mean_speeds, 3)} m/s, '
                  f'distance={distance:.3f} m -> Right-bias ON', flush=True)
        return self.active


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


def angle_delta(a, b):
    """Signed wrapped difference, radians."""
    return math.atan2(math.sin(a-b), math.cos(a-b))


def acquire_ground_reference(read, record, ids):
    """Require a continuous, stationary window of distinct valid Motive frames."""
    samples = []
    start = time.monotonic()
    while time.monotonic() - start < PREFLIGHT_TIMEOUT:
        tick = time.monotonic()
        stamp, poses = read()
        record('preflight', poses)
        if len(poses) != len(ids):
            samples.clear()
        else:
            xyz = np.array([poses[k][0] for k in ids])
            yaw = np.array([poses[k][1] for k in ids])
            if samples and (stamp < samples[-1][0] or stamp-samples[-1][0] > AGE):
                samples.clear()
            if not samples or stamp > samples[-1][0]:
                if samples and (
                    np.any(np.linalg.norm(xyz-samples[0][1], axis=1) > PREFLIGHT_POSITION_TOL)
                    or any(abs(angle_delta(a,b)) > math.radians(PREFLIGHT_YAW_TOL_DEG)
                           for a,b in zip(yaw,samples[0][2]))
                ):
                    samples.clear()
                samples.append((stamp, xyz, yaw))
            if (len(samples) >= PREFLIGHT_MIN_SAMPLES
                    and samples[-1][0]-samples[0][0] >= PREFLIGHT_WINDOW):
                xyz_mean = np.mean([x[1] for x in samples], axis=0)
                angles = np.array([x[2] for x in samples])
                yaw_mean = np.arctan2(np.sin(angles).mean(axis=0), np.cos(angles).mean(axis=0))
                return xyz_mean, yaw_mean, len(samples), stamp, poses
        pause(tick)
    raise RuntimeError('Preflight: both Motive poses must be stable and valid before arming')


class YawGuard:
    """Reject implausible yaw jumps without adopting the rejected orientation."""
    def __init__(self, stamp, poses):
        self.last = {k: (stamp, pose[1]) for k,pose in poses.items()}
        self.last_rejected = {}
        self.rejections = 0

    def filter(self, stamp, poses):
        accepted = {}
        for k, pose in poses.items():
            previous_t, previous_yaw = self.last[k]
            dt = stamp-previous_t
            limit = math.radians(min(YAW_MAX_STEP_DEG,
                                     YAW_JUMP_MARGIN_DEG+YAW_MAX_RATE_DEG_S*max(0.,dt)))
            delta = abs(angle_delta(pose[1], previous_yaw))
            if dt < 0 or delta > limit:
                if self.last_rejected.get(k) != stamp:
                    self.rejections += 1
                    if k not in self.last_rejected:
                        print(f'Motive ID {k}: rejected yaw jump {math.degrees(delta):.1f} deg', flush=True)
                    self.last_rejected[k] = stamp
                continue
            if dt > 0:
                self.last[k] = (stamp, pose[1])
            self.last_rejected.pop(k, None)
            accepted[k] = pose
        return accepted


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
                answer = input('Only after physical touchdown, type LANDED 1 or LANDED 2: ').strip().upper()
            except (EOFError, OSError):
                return
            if answer in ('LANDED 1', 'LANDED 2'):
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


def save_metadata(path, metadata):
    # Write atomically so an interrupted update does not corrupt the initial file.
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')
    temporary.replace(path)


def run(a, metadata):
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    from natnet_tracker import NatNetTracker
    from orca_lib import compute_orca_constraint, choose_orca_velocity

    tracker = NatNetTracker(server_ip=SERVER_IP, local_ip=CLIENT_IP, use_multicast=a.multicast)
    cflib.crtp.init_drivers(enable_debug_driver=False)
    rows = []
    detector = PairDeadlockDetector()
    status = 'NOT_STARTED'
    telemetry, cfs, armed = {}, {}, {}
    ground, floor = {}, {}
    t0 = time.monotonic()
    yaw_guard = None

    def read_validated():
        stamp, poses = read_motive(tracker, a.ids)
        return stamp, yaw_guard.filter(stamp, poses) if yaw_guard is not None else poses

    def separation(poses):
        if all(k in poses for k in a.ids):
            return float(np.linalg.norm(poses[a.ids[0]][0][:2]-poses[a.ids[1]][0][:2]))
        return None

    def record(phase, poses, measured=None, pref=None, safe=None, body=None):
        for i,k in enumerate(a.ids):
            p,yaw = poses.get(k, ([math.nan]*3, math.nan))
            d = telemetry[i].read()
            rows.append([time.monotonic()-t0,phase,i+1,k,*p,math.degrees(yaw),
                         *[d.get('stateEstimate.'+x,math.nan) for x in ('x','y','z','vx','vy','vz')],
                         *(measured[i] if measured is not None else (math.nan,math.nan)),
                         *(pref[i] if pref is not None else (0.,0.)),
                         *(safe[i] if safe is not None else (0.,0.)),
                         *(body[i] if body is not None else (0.,0.)),separation(poses), int(detector.active), detector.activations])

    try:
        tracker.connect(); tracker.start_async()
        if not tracker.wait_for_first_frame(5.):
            raise RuntimeError('No NatNet frames')
        with ExitStack() as stack:
            for i,uri in enumerate((a.uri1,a.uri2)):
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
            print(f'E4/E9 mapping: {a.uri1} -> ID {a.ids[0]}, {a.uri2} -> ID {a.ids[1]}')
            try:
                # Fixed ground references, acquired before any arming request.
                print('Preflight: acquiring stable ground poses...', flush=True)
                initial_xyz, initial_yaw, sample_count, stamp, poses = acquire_ground_reference(
                    lambda: read_motive(tracker, a.ids), record, a.ids)
                starts = initial_xyz[:, :2].copy()
                goals = starts[::-1].copy()
                metadata['starts_xy_m'] = starts.tolist()
                metadata['goals_xy_m'] = goals.tolist()
                metadata['ground_reference_xyz_m'] = initial_xyz.tolist()
                metadata['initial_yaw_deg'] = np.degrees(initial_yaw).tolist()
                metadata['preflight_samples'] = sample_count
                swap_axis = starts[1] - starts[0]
                initial_distance = np.linalg.norm(swap_axis)
                if initial_distance <= max(2 * RADIUS, MIN_SEPARATION):
                    raise RuntimeError('Preflight: initial separation must exceed ORCA radius sum and separation guard')
                swap_axis /= initial_distance
                low,high = starts.min(axis=0)-GEOFENCE_MARGIN,starts.max(axis=0)+GEOFENCE_MARGIN
                yaw_guard = YawGuard(stamp, poses)
                print('Ground starts:', starts, 'Goals:', goals, flush=True)
                print('Initial yaw (deg):', np.round(np.degrees(initial_yaw), 1), flush=True)
                # TAKEOFF
                print(f'Takeoff to {HEIGHT:.2f} m', flush=True)

                for i, cf in cfs.items():
                    cf.supervisor.send_arming_request(True)
                    armed[i] = cf
                    cf.commander.send_hover_setpoint(0., 0., 0., ground[i])
                begin = time.monotonic()
                ramp_elapsed = 0.
                previous_tick = begin
                takeoff_lost_since = None
                while ramp_elapsed < TAKEOFF_TIME:
                    tick = time.monotonic()
                    stamp, poses = read_validated()
                    if tick-begin > TAKEOFF_TIME + 2*TRACKING_TIMEOUT:
                        raise RuntimeError('Takeoff tracking interruptions exceeded time budget')
                    if len(poses) != 2:
                        if takeoff_lost_since is None:
                            takeoff_lost_since = tick
                            print('Takeoff: waiting for valid Motive poses', flush=True)
                        target_height = min(HEIGHT, TAKEOFF_SPEED*ramp_elapsed)
                        for i, cf in armed.items():
                            cf.commander.send_hover_setpoint(0., 0., 0., ground[i]+target_height)
                        record('takeoff_tracking_pause', poses)
                        if tick-takeoff_lost_since >= TRACKING_TIMEOUT:
                            raise RuntimeError('Motive tracking unavailable during takeoff')
                        previous_tick = tick
                        pause(tick)
                        continue
                    if takeoff_lost_since is not None:
                        if tick-takeoff_lost_since >= TRACKING_TIMEOUT:
                            raise RuntimeError('Motive tracking timeout during takeoff')
                        takeoff_lost_since = None
                        previous_tick = tick
                    xy = np.array([poses[k][0][:2] for k in a.ids])
                    distance = separation(poses)
                    if distance < MIN_SEPARATION:
                        record('separation_abort', poses)
                        raise RuntimeError('Minimum separation guard')
                    if np.any(xy < low) or np.any(xy > high):
                        raise RuntimeError('Flight area limit during takeoff')
                    ramp_elapsed += min(DT, max(0., tick-previous_tick))
                    previous_tick = tick
                    target_height = min(HEIGHT, TAKEOFF_SPEED*ramp_elapsed)
                    body = np.zeros((2,2))
                    for i, cf in armed.items():
                        k = a.ids[i]
                        # Keep original vertical ramp; no lateral correction close to floor.
                        if (target_height >= TAKEOFF_XY_ENABLE_HEIGHT
                                and poses[k][0][2]-initial_xyz[i,2] >= TAKEOFF_XY_ENABLE_HEIGHT):
                            desired = TAKEOFF_POSITION_KP*(starts[i]-xy[i])
                            desired *= min(1., TAKEOFF_MAX_XY_SPEED/max(np.linalg.norm(desired),1e-9))
                            body[i] = to_body(desired, poses[k][1])
                        cf.commander.send_hover_setpoint(float(body[i,0]), float(body[i,1]),
                                                         0., ground[i]+target_height)
                    record('takeoff', poses, body=body)
                    pause(tick)
                if a.takeoff_only:
                    status = 'TAKEOFF_ONLY'
                    return

                # ORCA: positions and measured velocities in Motive world XY.
                acquisition_start = time.monotonic()
                while True:
                    tick = time.monotonic()
                    stamp,poses = read_validated()
                    if len(poses) == 2:
                        break
                    for i, cf in armed.items():
                        cf.commander.send_hover_setpoint(0., 0., 0., ground[i]+HEIGHT)
                    record('tracking_pause', poses)
                    if time.monotonic()-acquisition_start >= TRACKING_TIMEOUT:
                        raise RuntimeError(f'Motive tracking unavailable for {TRACKING_TIMEOUT:g} s before ORCA')
                    pause(tick)
                # Keep the ground goals fixed, but initialize measured velocity from
                # the actual airborne position, never from the ground reference.
                airborne_xy = np.array([poses[k][0][:2] for k in a.ids])
                metadata['orca_start_xy_m'] = airborne_xy.tolist()
                metadata['takeoff_drift_xy_m'] = (airborne_xy-starts).tolist()
                metadata['takeoff_drift_norm_m'] = np.linalg.norm(airborne_xy-starts,axis=1).tolist()
                if separation(poses) <= max(2*RADIUS, MIN_SEPARATION):
                    raise RuntimeError('Separation insufficient before ORCA')
                prev = airborne_xy.copy()
                v = np.zeros((2,2))
                begin = time.monotonic()
                last_print = -1.
                status = 'TIMEOUT_OR_DEADLOCK'
                print('Starts:',starts,'Goals:',goals)
                print(f'ORCA pure at start; deadlock-triggered right-bias: {RIGHT_BIAS:.0f} deg', flush=True)
                tracking_lost_since = None
                recovery_sample = None
                while time.monotonic()-begin < a.duration:
                    tick = time.monotonic()
                    t,poses = read_validated()
                    if len(poses) != 2:
                        recovery_sample = None
                        detector.reset()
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
                        print('Both drones reached their goals!', flush=True)
                        break
                    bias_active = detector.update(t, xy, goals, v, swap_axis)
                    pref = []
                    safe = []
                    body = []
                    for i in range(2):
                        desired = a.kp*errors[i]-a.kd*v[i]
                        desired *= min(1., PREF_SPEED/max(np.linalg.norm(desired),1e-9))
                        if bias_active:
                            desired = turn_right(desired, RIGHT_BIAS)
                        pref.append(desired)
                        j = 1-i
                        point,direction,_ = compute_orca_constraint(tuple(xy[i]),tuple(v[i]),tuple(xy[j]),tuple(v[j]),RADIUS,TAU,DT)
                        vel = np.asarray(choose_orca_velocity(tuple(pref[i]),point,direction,MAX_SPEED),float)
                        if vel.shape != (2,) or not np.isfinite(vel).all() or np.linalg.norm(vel) > MAX_SPEED+1e-6:
                            raise RuntimeError('Invalid ORCA output')
                        safe.append(vel)
                        body.append(to_body(vel,poses[a.ids[i]][1]))
                    for i,cf in armed.items():
                        cf.commander.send_hover_setpoint(float(body[i][0]),float(body[i][1]),0.,ground[i]+HEIGHT)
                    record('orca',poses,v,pref,safe,body)
                    if tick-begin-last_print >= 1.:
                        last_print = tick-begin
                        print(f't={last_print:.1f}s d={distance:.2f}m | measured={np.round(v,3)} | ORCA={np.round(safe,3)} | bias={int(bias_active)}')
                    pause(tick)
            except (Exception,KeyboardInterrupt) as exc:
                status = f'ABORT: {exc}'
                print(status,flush=True)
            finally:
                # Always land before logging shutdown or closing radio links.
                land(armed,telemetry,ground,floor)
                metadata['landing_sequence_completed'] = bool(armed)
    finally:
        metadata['status'] = status
        metadata['yaw_rejected_samples'] = yaw_guard.rejections if yaw_guard is not None else 0
        metadata['bias_activations'] = detector.activations
        metadata['csv_rows'] = len(rows)
        try:
            tracker.close()
        finally:
            with open(a.output,'w',newline='',encoding='utf-8') as f:
                w=csv.writer(f)
                w.writerow(['t','phase','cf','rb_id','motive_x','motive_y','motive_z','motive_yaw_deg',
                            'estimate_x','estimate_y','estimate_z','estimate_vx','estimate_vy','estimate_vz',
                            'motive_vx','motive_vy','pref_vx','pref_vy','orca_vx','orca_vy','body_vx','body_vy','separation','bias_active','bias_activations'])
                w.writerows(rows)
            metadata['csv_saved'] = True
            print('Status:',status,'CSV:',a.output)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--orca',action='store_true',help='Compatibility flag; ORCA is default')
    p.add_argument('--uri1',default='radio://0/80/2M/E7E7E7E7E9')
    p.add_argument('--uri2',default='radio://0/80/2M/E7E7E7E7EA')
    p.add_argument('--ids',nargs=2,type=int,default=[9,10])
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
    p.add_argument('--takeoff-only',action='store_true',help='Both drones hover then land, without swap')
    a=p.parse_args()
    if (a.uri1 == a.uri2 or len(set(a.ids))!=2 or not 0 < HEIGHT <= 1.5
            or not 0 < a.duration <= 90 or not all(math.isfinite(x) and x >= 0 for x in (a.kp,a.kd))):
        p.error('Invalid configuration')
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    # Save the actual runtime configuration, including CLI overrides.
    metadata_path = Path(a.output).with_suffix('.json')
    metadata = {
        'experiment': Path(a.output).parent.name,
        'csv_file': Path(a.output).name,
        'started_at': datetime.now().astimezone().isoformat(),
        'parameters': {
            name: value for name, value in globals().items()
            if name.isupper() and isinstance(value, (int, float, str, bool))
        },
        'arguments': vars(a).copy(),
        'fixed_implementation_settings': {
            'stabilizer.controller': 1,
            'telemetry_period_ms': 50,
            'velocity_filter_new_sample_weight': 0.25,
            'velocity_filter_previous_weight': 0.75,
            'max_valid_tracking_speed_m_s': 1.0,
            'bias_release_extra_separation_m': 0.06,
            'motive_frame_wait_s': 5.0,
            'motive_snapshot_attempts': 10,
            'quaternion_norm_tolerance': 0.05,
            'min_horizontal_forward_projection': 0.5,
            'max_initial_estimated_ground_z_m': 0.10,
            'max_initial_range_mm': 70,
            'landing_slowdown_height_m': 0.10,
            'landing_final_descent_speed_m_s': 0.08,
            'landing_range_tolerance_mm': 10,
            'landing_z_tolerance_m': 0.12,
            'landing_vz_tolerance_m_s': 0.12,
            'landing_stable_time_s': 0.15,
            'landing_stop_setpoint_duration_s': 4.0,
            'landing_disarm_after_touchdown_s': 3.0,
            'landing_manual_confirmation_extra_time_s': 12.0,
        },
        'status': 'NOT_STARTED',
        'starts_xy_m': None,
        'goals_xy_m': None,
        'bias_activations': 0,
        'landing_sequence_completed': False,
        'csv_saved': False,
        'csv_rows': 0,
    }
    save_metadata(metadata_path, metadata)
    try:
        run(a, metadata)
    except BaseException as exc:
        metadata['unhandled_error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        metadata['finished_at'] = datetime.now().astimezone().isoformat()
        save_metadata(metadata_path, metadata)
        print('Metadata JSON:', metadata_path, flush=True)
