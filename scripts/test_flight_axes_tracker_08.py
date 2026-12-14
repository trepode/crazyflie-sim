#!/usr/bin/env python3
"""One-drone diagnostic. NatNet is READ ONLY; requires already validated localization.
No external pose injection, no automatic axis correction. Test in a cleared lab.
"""
import argparse
import csv
import math
import importlib
import time
from threading import Lock
from statistics import median


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--server', required=True)
    p.add_argument('--client', required=True)
    p.add_argument('--id', required=True, type=int)
    p.add_argument('--uri', required=True)
    p.add_argument('--up', default='z', choices=['y', 'z'], help='Verified Motive GLOBAL vertical axis (default: z)')
    p.add_argument('--mode', choices=['body', 'world'], default='world')
    p.add_argument('--multicast', action='store_true', help='Use multicast instead of default unicast')
    p.add_argument('--unicast', action='store_true', help='Compatibility option; unicast is default')
    p.add_argument('--tracker-module', default='natnet_tracker', help='Python module containing NatNetTracker (without .py)')
    p.add_argument('--output', default='flight_axes.csv')
    a = p.parse_args()
    if a.multicast and a.unicast:
        p.error("Choose either multicast or unicast")
    NatNetTracker = importlib.import_module(a.tracker_module).NatNetTracker
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    from cflib.crazyflie.log import LogConfig

    lock = Lock()
    state = None
    up = {'y': 1, 'z': 2}[a.up]
    height = .80
    speed = .08
    dt = .05
    origin = None
    ground_z = None
    rows = []
    results = []
    tracker = NatNetTracker(server_ip=a.server, local_ip=a.client,
                            use_multicast=a.multicast)

    def on_state(ts, data, logconf):
        nonlocal state
        v = tuple(data['stateEstimate.'+k] for k in ('x','y','z','yaw'))
        if all(math.isfinite(x) for x in v):
            with lock:
                state = (time.monotonic(), v)

    def read_state():
        with lock:
            if state is None or time.monotonic()-state[0] > .25:
                raise RuntimeError('Missing/stale Crazyflie estimate')
            return state[1]

    def read():
        snapshot = tracker.get_tracking_snapshot([a.id])
        now = time.monotonic()
        rb = snapshot['bodies'].get(a.id)
        received = snapshot['received_at']
        last_valid = snapshot['last_valid_at'].get(a.id)
        if (received is None or now-received > .25 or rb is None
                or rb['tracked'] is not True or rb['position'] is None
                or last_valid is None or now-last_valid > .25):
            raise RuntimeError('Missing/stale/invalid Motive tracking')
        return tuple(rb['position']), read_state()

    try:
        tracker.connect()
        tracker.start_async()
        # Motive may not see the rigid body (or send frames) until airborne.
        cflib.crtp.init_drivers()
        with SyncCrazyflie(a.uri, cf=Crazyflie(rw_cache='./cache')) as scf:
            cf = scf.cf
            log = LogConfig(name='AxisDiagnostic', period_in_ms=50)
            for k in ('x','y','z','yaw'):
                log.add_variable('stateEstimate.'+k, 'float')
            cf.log.add_config(log)
            log.data_received_cb.add_callback(on_state)
            log.start()
            armed = False
            try:
                time.sleep(2)
                s = read_state()
                ground_z = s[2]
                if abs(ground_z) > .10:
                    raise RuntimeError('Expected estimator z near zero on takeoff surface')
                print('Crazyflie ground state:', s)
                print('Motive tracking will be checked AFTER takeoff.')
                print('Requires independently validated positioning, altitude and attitude WITHOUT Motive during takeoff.')
                print('Clear test volume, single drone, safety pilot and independent emergency stop.')
                if input('Type FLY to arm and test: ') != 'FLY':
                    return
                s = read_state()
                ground_z = s[2]
                if abs(ground_z) > .10:
                    raise RuntimeError('Ground estimate changed')
                target_z = ground_z + height
                ground_xy = s[:2]
                initial_yaw = s[3]
                def check(pos, st):
                    d = [pos[k]-origin[k] for k in range(3)]
                    if math.sqrt(sum(d[k]**2 for k in range(3) if k != up)) > .45:
                        raise RuntimeError('Horizontal test envelope exceeded')
                    if abs(d[up]) > .25 or not (-.08 <= st[2]-ground_z <= 1.05):
                        raise RuntimeError('Vertical test envelope exceeded')
                def phase(label, duration, vx=0., vy=0., zref=None, takeoff=False):
                    end = time.monotonic()+duration
                    samples = []
                    while time.monotonic() < end:
                        pos, st = read()
                        check(pos, st)
                        z = target_z if zref is None else zref
                        if a.mode == 'body' or takeoff:
                            cf.commander.send_hover_setpoint(vx, vy, 0., z)
                            vz = None
                        else:
                            vz = max(-.10, min(.10, 1.5*(z-st[2])))
                            cf.commander.send_velocity_world_setpoint(vx, vy, vz, 0.)
                        rows.append([time.monotonic(), label, a.mode, vx, vy, vz, z, *pos, *st])
                        samples.append(pos)
                        time.sleep(dt)
                    if not samples:
                        raise RuntimeError('No samples in phase')
                    return tuple(median(s[k] for s in samples[-5:]) for k in range(3))
                cf.supervisor.send_arming_request(True)
                armed = True
                # No Motive requirement while ascending. Keep horizontal commands zero.
                print('Taking off to 0.80 m above the takeoff surface')
                start = time.monotonic()
                stable_since = None
                while time.monotonic()-start < 8.0:
                    st = read_state()
                    if math.hypot(st[0]-ground_xy[0], st[1]-ground_xy[1]) > .25:
                        raise RuntimeError('Excessive estimated horizontal drift during takeoff')
                    if not (-.08 <= st[2]-ground_z <= 1.05):
                        raise RuntimeError('Estimated altitude outside takeoff envelope')
                    cf.commander.send_hover_setpoint(0., 0., 0., target_z)
                    if abs(st[2]-target_z) <= .08:
                        if stable_since is None:
                            stable_since = time.monotonic()
                        if time.monotonic()-stable_since >= .5:
                            break
                    else:
                        stable_since = None
                    time.sleep(dt)
                else:
                    raise RuntimeError('Takeoff altitude not reached within timeout')

                print('Hovering: waiting for valid Motive tracking...')
                deadline = time.monotonic()+3.0
                stable_since = None
                last_error = None
                while time.monotonic() < deadline:
                    st = read_state()
                    if (math.hypot(st[0]-ground_xy[0], st[1]-ground_xy[1]) > .25
                            or abs(st[2]-target_z) > .12):
                        raise RuntimeError('Unstable hover while acquiring Motive')
                    cf.commander.send_hover_setpoint(0., 0., 0., target_z)
                    try:
                        pos, st = read()
                    except RuntimeError as exc:
                        last_error = exc
                        stable_since = None
                    else:
                        if stable_since is None:
                            stable_since = time.monotonic()
                        if time.monotonic()-stable_since >= .5:
                            origin = pos
                            initial_yaw = st[3]
                            break
                    time.sleep(dt)
                else:
                    raise RuntimeError(f'Motive tracking not acquired after takeoff: {last_error}')
                print('Motive acquired. Airborne origin:', origin)
                print('Starting horizontal axis test')
                for label, vx, vy in [('plus_x',speed,0.),('minus_x',-speed,0.),('plus_y',0.,speed),('minus_y',0.,-speed)]:
                    before = phase(label+'_before', 1.)
                    phase(label+'_pulse', 1.5, vx, vy)
                    after = phase(label+'_settle', 1.)
                    delta = tuple(b-a for a,b in zip(before, after))
                    yaw = read()[1][3]
                    if abs((yaw-initial_yaw+180)%360-180) > 15:
                        raise RuntimeError('Heading changed: cannot compare body-axis pulses reliably')
                    axis = max(range(3), key=lambda k: abs(delta[k]))
                    magnitude = math.sqrt(sum(v*v for v in delta))
                    verdict = ('INCONCLUSIVE' if magnitude < .04 or abs(delta[axis])/magnitude < .85 or axis == up
                               else ('+' if delta[axis]>0 else '-')+'XYZ'[axis])
                    results.append((label,delta,verdict))
                    print(label, 'Motive delta:', tuple(round(v,3) for v in delta), 'dominant:', verdict)
                # Vertical test uses a height target, not a pure +Vz pulse.
                before = phase('z_before', 1.)
                after = phase('z_up', 2., zref=target_z+.10)
                print('Height +0.10 m; Motive delta:', tuple(round(b-a,3) for a,b in zip(before,after)))
                phase('z_return', 2.)
            finally:
                if armed:
                    # Best-effort controlled descent using last estimator altitude.
                    # If localization has failed this is NOT a guaranteed safe landing.
                    print('Landing; safety pilot must intervene if tracking/control is lost.')
                    try:
                        with lock:
                            last = state[1][2] if state else ground_z+height
                        z = max(ground_z+.03,min(ground_z+1.05,last))
                        while z > ground_z+.03:
                            cf.commander.send_hover_setpoint(0.,0.,0.,z)
                            z -= .005
                            time.sleep(dt)
                        for _ in range(10):
                            cf.commander.send_hover_setpoint(0.,0.,0.,ground_z+.02)
                            time.sleep(dt)
                    finally:
                        cf.commander.send_stop_setpoint()
                        cf.supervisor.send_arming_request(False)
                log.stop()
    finally:
        tracker.close()
        with open(a.output,'w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['t_monotonic','phase','mode','cmd_vx','cmd_vy','cmd_vz','z_reference','motive_x','motive_y','motive_z','estimate_x','estimate_y','estimate_z','estimate_yaw'])
            w.writerows(rows)
        print('CSV:',a.output)
        for r in results:
            print(r)

if __name__ == '__main__':
    main()
