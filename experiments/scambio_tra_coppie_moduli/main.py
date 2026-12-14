"""
Esperimento specifico: CF1 <-> CF2 e CF3 <-> CF4 in CrazySim/Gazebo.

This main.py contains ONLY the configuration and logic for the swap
between two pairs of drones. The orca, navigation, flight_control and deadlock
modules are reusable.
"""

import argparse
import contextlib
import csv
import math
import time
from itertools import combinations
from pathlib import Path

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

from orca import compute_orca_constraint, solve_orca
from navigation import toward_goal, constant_speed_toward_goal
from deadlock import DeadlockConfig, PairDeadlockDetector, distance, turn_right
from flight_control import (
    DT, FLIGHT_HEIGHT, Telemetry, wait_for_telemetry,
    set_position_controller, takeoff, send_velocities,
    land, stop_and_disarm,
)

import warnings

warnings.filterwarnings(
    "ignore",
    message=r"Using legacy TYPE_.*",
    category=DeprecationWarning
)


def positive(value):
    v = float(value)
    if not math.isfinite(v) or v <= 0:
        raise argparse.ArgumentTypeError('Must be finite and > 0')
    return v


def nonnegative(value):
    v = float(value)
    if not math.isfinite(v) or v < 0:
        raise argparse.ArgumentTypeError('Must be finite and >= 0')
    return v


N_DRONES = 4
SWAP_PAIRS = ((0, 1), (2, 3))


def swap_goals(starts):
    """
    CF1 reaches the start of CF2 and vice versa; same for CF3 and CF4.
    """
    if len(starts) != N_DRONES:
        raise ValueError('This experiment requires exactly four drones')
    return [starts[1], starts[0], starts[3], starts[2]]


def make_detectors(args):
    if args.strategy != 'deadlock-right-bias':
        return []
    config = DeadlockConfig(
        stall_window=args.stall_window,
        stall_distance=args.stall_distance,
        stall_min_goal_distance=args.stall_min_goal_distance,
        stall_progress=args.stall_progress,
        release_distance=args.release_distance,
        recovery_window=args.recovery_window,
        recovery_progress=args.recovery_progress,
        bias_timeout=args.bias_timeout,
        cooldown=args.bias_cooldown,
        window_tolerance=args.window_tolerance,
    )
    return [PairDeadlockDetector(pair, config) for pair in SWAP_PAIRS]


def build_preferred(args, positions, goals, measured_velocities):
    out = []
    for i in range(N_DRONES):
        if args.navigation == 'pd':
            velocity = toward_goal(positions[i], goals[i], args.speeds[i],
                                   measured_velocities[i], args.kp, args.kd)
        else:
            velocity = constant_speed_toward_goal(
                positions[i], goals[i], args.speeds[i], args.goal_tolerance
            )
        out.append(velocity)
    return out


def apply_deadlock_bias(args, detectors, t, positions, goals, preferred):
    """Applica al massimo UNA rotazione per drone per tick."""
    affected = set()
    events = []
    for detector in detectors:
        active = detector.update(t, positions, goals)
        if detector.last_event is not None:
            events.append((detector.pair, detector.last_event))
        if active:
            affected.update(detector.pair)
    biased = list(preferred)
    for i in affected:
        biased[i] = turn_right(biased[i], args.bias_angle)
    return biased, affected, events


def compute_safe_velocities(args, t, positions, velocities, preferred):
    safe = []
    for i in range(N_DRONES):
        constraints = []
        for j in range(N_DRONES):
            if i == j:
                continue
            point, direction, _ = compute_orca_constraint(
                positions[i], velocities[i], positions[j], velocities[j],
                args.radius, args.time_horizon, DT,
            )
            constraints.append((point, direction))
        try:
            safe.append(solve_orca(preferred[i], constraints, args.max_speed))
        except ValueError as exc:
            print(f'\nORCA INFEASIBLE FOR CF{i + 1} at t={t:.3f}s')
            print('position=', positions[i], 'velocity=', velocities[i])
            print('preferred=', preferred[i], 'max_speed=', args.max_speed)
            for j in range(N_DRONES):
                if j != i:
                    print(f'Distance CF{i+1}-CF{j+1}: '
                          f'{distance(positions[i], positions[j]):.4f} m')
            for k, (point, direction) in enumerate(constraints, 1):
                print(f'Constraint {k}: point={point}, direction={direction}')
            raise ValueError('ORCA_INFEASIBLE: no feasible velocity') from exc
    return safe


def make_row(args, t, states, positions, goals, preferred, safe,
             measured_velocities, distances, arrived, affected, detectors):
    row = {
        't': round(t, 4), 'scenario': 'swap_two_pairs',
        'strategy': args.strategy, 'navigation': args.navigation,
        'min_distance': min(distances.values()) if distances else float('nan'),
        'all_arrived': int(all(arrived)),
        'active_deadlock_pairs': sum(d.active for d in detectors),
        'deadlock_activations': sum(d.activations for d in detectors),
    }
    for (i, j), separation in distances.items():
        row[f'distance_{i+1}_{j+1}'] = separation
    for i in range(N_DRONES):
        k = i + 1
        row.update({
            f'x{k}': positions[i][0], f'y{k}': positions[i][1],
            f'z{k}': states[i]['z'],
            f'goal_x{k}': goals[i][0], f'goal_y{k}': goals[i][1],
            f'goal_distance{k}': distance(positions[i], goals[i]),
            f'arrived{k}': int(arrived[i]),
            f'bias{k}': int(i in affected),
            f'pref_vx{k}': preferred[i][0], f'pref_vy{k}': preferred[i][1],
            f'orca_vx{k}': safe[i][0], f'orca_vy{k}': safe[i][1],
            f'orca_speed{k}': math.hypot(*safe[i]),
            f'measured_vx{k}': measured_velocities[i][0],
            f'measured_vy{k}': measured_velocities[i][1],
            f'measured_speed{k}': math.hypot(*measured_velocities[i]),
        })
    return row


def save_results(args, rows, status):
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'status.txt').write_text(status + '\n', encoding='utf-8')
    if not rows:
        return
    filename = folder / 'gazebo_orca_4_swap.csv'
    with filename.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('CSV:', filename.resolve())
    print('Minimum separation:', f'{min(r["min_distance"] for r in rows):.3f} m')


def run(args):
    cflib.crtp.init_drivers(enable_debug_driver=False)
    rows = []
    telemetry = []
    status = 'NOT_STARTED'
    takeoff_done = False
    takeoff_attempted = False
    start_time = None
    arrival_since = None
    last_print = -1.0

    uris = [f'udp://{args.host}:{args.base_port + i}' for i in range(N_DRONES)]
    print('URIs:', uris)
    with contextlib.ExitStack() as stack:
        scfs = [stack.enter_context(
            SyncCrazyflie(uri, cf=Crazyflie(rw_cache='./cache'))
        ) for uri in uris]
        try:
            set_position_controller(scfs)
            time.sleep(0.5)
            telemetry = [Telemetry(scf.cf, str(i + 1))
                         for i, scf in enumerate(scfs)]
            states = wait_for_telemetry(telemetry)
            if any(not all(math.isfinite(v) for v in state.values())
                   for state in states):
                raise RuntimeError('BAD_ESTIMATE')
            if any(abs(s['z'] - 0.02) > 0.20 for s in states):
                raise RuntimeError('Reset Gazebo: drones must start on ground')
            starts = [(s['x'], s['y']) for s in states]
            initial_distances = [distance(starts[i], starts[j])
                                 for i, j in combinations(range(N_DRONES), 2)]
            if initial_distances and min(initial_distances) < args.initial_min_separation:
                raise RuntimeError('Initial drone separation too small')
            print('Starting XY coordinates:', starts)

            takeoff_attempted = True
            takeoff(scfs, telemetry, flight_height=args.flight_height)
            takeoff_done = True
            if args.takeoff_only:
                status = 'TAKEOFF_ONLY'
                return status

            states = [tel.read() for tel in telemetry]
            starts = [(s['x'], s['y']) for s in states]
            heights = [s['z'] for s in states]
            goals = swap_goals(starts)
            detectors = make_detectors(args)
            print('Goals:', goals)
            print(f'Scenario=swap_two_pairs, Strategy={args.strategy}, '
                  f'Navigation={args.navigation}, Speeds={args.speeds}')
            status = 'TIMEOUT'
            start_time = time.monotonic()

            while True:
                tick = time.monotonic()
                t = tick - start_time
                if t >= args.duration:
                    break
                try:
                    states = [tel.read() for tel in telemetry]
                except RuntimeError as exc:
                    status = 'STALE_TELEMETRY'
                    print(exc)
                    break
                if any(not all(math.isfinite(v) for v in s.values())
                       for s in states):
                    status = 'BAD_ESTIMATE'
                    break
                positions = [(s['x'], s['y']) for s in states]
                measured = [(s['vx'], s['vy']) for s in states]
                speeds = [math.hypot(*v) for v in measured]
                separations = {(i, j): distance(positions[i], positions[j])
                               for i, j in combinations(range(N_DRONES), 2)}
                min_distance = min(separations.values()) if separations else math.inf

                if min_distance < args.emergency_distance:
                    status = 'SAFETY_STOP'
                    print(f'SAFETY_STOP at t={t:.2f}s: d_min={min_distance:.3f}m')
                    break
                if any(distance(p, start) > args.geofence
                       for p, start in zip(positions, starts)):
                    status = 'GEOFENCE'
                    break
                if any(abs(s['z'] - z) > args.max_vertical_change
                       for s, z in zip(states, heights)):
                    status = 'VERTICAL_CHANGE'
                    break

                arrived = [distance(positions[i], goals[i]) <= args.goal_tolerance
                           and speeds[i] <= args.arrival_speed
                           for i in range(N_DRONES)]
                if all(arrived):
                    if arrival_since is None:
                        arrival_since = t
                    if t - arrival_since >= args.arrival_hold:
                        status = 'GOALS_REACHED'
                        break
                else:
                    arrival_since = None

                # No VelocityEstimator: usiamo stateEstimate.vx/vy direttamente.
                preferred = build_preferred(args, positions, goals, measured)
                preferred, affected, events = apply_deadlock_bias(
                    args, detectors, t, positions, goals, preferred,
                )
                for pair, event in events:
                    print(f't={t:.1f}s pair {pair[0]+1}-{pair[1]+1}: {event}')

                try:
                    safe = compute_safe_velocities(
                        args, t, positions, measured, preferred
                    )
                except ValueError as exc:
                    status = 'ORCA_INFEASIBLE'
                    print(exc)
                    break
                send_velocities(scfs, safe, states, heights)
                rows.append(make_row(
                    args, t, states, positions, goals, preferred, safe,
                    measured, separations, arrived, affected, detectors,
                ))
                if t - last_print >= 1.0:
                    print(f't={t:5.1f}s | min_dist={min_distance:.3f}m | '
                          f'errors={[round(distance(p,g),2) for p,g in zip(positions,goals)]} | '
                          f'speeds={[round(v,2) for v in speeds]} | '
                          f'bias={sorted(i+1 for i in affected)}')
                    last_print = t
                wait = DT - (time.monotonic() - tick)
                if wait > 0:
                    time.sleep(wait)
            print('Final status:', status)
            return status

        except KeyboardInterrupt:
            status = 'INTERRUPTED'
            print('Interrupted')
            return status
        except Exception as exc:
            status = 'ERROR'
            print(f'ERROR: {exc}')
            raise
        finally:
            save_results(args, rows, status)
            try:
                if takeoff_done:
                    # Solo simulazione: durante land() ORCA non rimane attivo.
                    land(scfs, telemetry, flight_height=args.flight_height)
                elif takeoff_attempted:
                    stop_and_disarm(scfs)
            finally:
                for tel in telemetry:
                    try:
                        tel.close()
                    except Exception as exc:
                        print(f'Telemetry cleanup failed: {exc}')


def build_parser():
    parser = argparse.ArgumentParser(
        description='Scambio CF1-CF2 e CF3-CF4 in Gazebo con ORCA geometrico'
    )
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--base-port', type=int, default=19850)
    parser.add_argument('--strategy', choices=('orca', 'deadlock-right-bias'),
                        default='orca')
    parser.add_argument('--navigation', choices=('pd', 'constant-speed'), default='pd')
    parser.add_argument('--speed', type=positive, default=0.10,
                        help='Default preferred speed for all drones')
    for k in range(1, N_DRONES + 1):
        parser.add_argument(f'--speed{k}', type=positive, default=None,
                            help=f'Override speed for CF{k}')
    parser.add_argument('--max-speed', type=positive, default=0.15)
    parser.add_argument('--kp', type=positive, default=0.8)
    parser.add_argument('--kd', type=nonnegative, default=1.2)
    parser.add_argument('--time-horizon', type=positive, default=5.0)
    parser.add_argument('--goal-tolerance', type=positive, default=0.04)
    parser.add_argument('--arrival-speed', type=positive, default=0.02)
    parser.add_argument('--arrival-hold', type=positive, default=1.0)
    parser.add_argument('--radius', type=positive, default=0.25)
    parser.add_argument('--initial-min-separation', type=positive, default=0.8)
    parser.add_argument('--emergency-distance', type=positive, default=0.45)
    parser.add_argument('--geofence', type=positive, default=3.0)
    parser.add_argument('--max-vertical-change', type=positive, default=0.20)
    parser.add_argument('--flight-height', type=positive, default=FLIGHT_HEIGHT)
    parser.add_argument('--duration', type=positive, default=120.0)
    parser.add_argument('--output', default='results')
    parser.add_argument('--takeoff-only', action='store_true')
    parser.add_argument('--stall-window', type=positive, default=4.0)
    parser.add_argument('--stall-progress', type=nonnegative, default=0.02)
    parser.add_argument('--stall-distance', type=positive, default=0.90)
    parser.add_argument('--stall-min-goal-distance', type=nonnegative, default=0.25)
    parser.add_argument('--release-distance', type=positive, default=1.0)
    parser.add_argument('--recovery-window', type=positive, default=1.0)
    parser.add_argument('--recovery-progress', type=positive, default=0.04)
    parser.add_argument('--bias-timeout', type=positive, default=15.0)
    parser.add_argument('--bias-cooldown', type=nonnegative, default=2.0)
    parser.add_argument('--window-tolerance', type=nonnegative, default=0.10)
    parser.add_argument('--bias-angle', type=positive, default=45.0)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.speeds = [getattr(args, f'speed{i}') or args.speed
                   for i in range(1, N_DRONES + 1)]
    if max(args.speeds) > args.max_speed:
        parser.error('Preferred speeds must be <= --max-speed')
    if args.initial_min_separation <= 2 * args.radius:
        parser.error('--initial-min-separation must exceed 2 * --radius')
    if args.emergency_distance >= 2 * args.radius:
        parser.error('--emergency-distance must be < 2 * --radius')
    if args.bias_angle > 90:
        parser.error('--bias-angle must be <= 90')
    if args.release_distance < args.stall_distance:
        parser.error('--release-distance must be >= --stall-distance')
    if args.recovery_progress <= args.stall_progress:
        parser.error('--recovery-progress must exceed --stall-progress')
    if args.window_tolerance >= args.stall_window:
        parser.error('--window-tolerance must be less than --stall-window')
    if not (1 <= args.base_port <= 65535 - N_DRONES + 1):
        parser.error('Invalid --base-port for requested drone count')
    return run(args)


if __name__ == '__main__':
    main()
