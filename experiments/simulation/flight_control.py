"""
Flight control of Crazyflie drone.
Responsibilities: telemetry, data freshness check, takeoff, altitude control,
landing, sending XY velocities.
"""

import sys
import time
from threading import Lock

from cflib.crazyflie.log import LogConfig

import warnings

warnings.filterwarnings(
    "ignore",
    message=r"Using legacy TYPE_.*",
    category=DeprecationWarning
)

DT = 0.05
FLIGHT_HEIGHT = 0.50
MAX_TELEMETRY_AGE = 0.40
TELEMETRY_PERIOD_MS = 50


class Telemetry:
    """
    Receives the latest estimated state from the SITL firmware (not ground truth).
    """

    def __init__(self, cf, name, period_ms=TELEMETRY_PERIOD_MS,
                 max_age=MAX_TELEMETRY_AGE):
        self.name = name
        self.max_age = max_age
        self.lock = Lock()
        self.latest = None
        self.received_at = 0.0

        self.config = LogConfig(name=f'Gazebo4{name}', period_in_ms=period_ms)
        for variable in ('x', 'y', 'z', 'vx', 'vy', 'vz'):
            self.config.add_variable('stateEstimate.' + variable, 'float')

        cf.log.add_config(self.config)
        if not self.config.valid:
            raise RuntimeError(f'{name}: stateEstimate logging unavailable')

        self.config.data_received_cb.add_callback(self.on_data)
        self.config.error_cb.add_callback(self.on_error)
        self.config.start()

    def on_data(self, timestamp, data, logconf):
        entry = {
            key: float(data['stateEstimate.' + key])
            for key in ('x', 'y', 'z', 'vx', 'vy', 'vz')
        }
        with self.lock:
            self.latest = entry
            self.received_at = time.monotonic()

    def on_error(self, logconf, message):
        print(f'Telemetry {self.name}: {message}', file=sys.stderr)

    def read(self, required=True):
        with self.lock:
            state = self.latest.copy() if self.latest is not None else None
            age = time.monotonic() - self.received_at

        if required and (state is None or age > self.max_age):
            raise RuntimeError(
                f'{self.name}: stale/missing telemetry ({age:.2f}s)'
            )
        return state

    def close(self):
        self.config.stop()


def wait_for_telemetry(telemetry, timeout=8.0, dt=DT):
    """
    Waits for a first updated state from each drone
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            return [tel.read() for tel in telemetry]
        except RuntimeError:
            time.sleep(dt)
    raise RuntimeError('TELEMETRY_TIMEOUT')


def set_position_controller(scfs, controller='1'):
    for scf in scfs:
        scf.cf.param.set_value('stabilizer.controller', str(controller))


def arm(scfs):
    for scf in scfs:
        scf.cf.supervisor.send_arming_request(True)


def stop_and_disarm(scfs):
    first_error = None
    for scf in scfs:
        for send in (
            scf.cf.commander.send_stop_setpoint,
            lambda scf=scf: scf.cf.supervisor.send_arming_request(False),
        ):
            try:
                send()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
    if first_error is not None:
        raise RuntimeError('Stop/disarm command failed') from first_error


def takeoff(scfs, telemetry, flight_height=FLIGHT_HEIGHT,
            dt=DT, timeout=10.0, height_tolerance=0.08,
            stable_time=1.0):
    """Arma e decolla; ritorna quando tutti mantengono la quota richiesta.
    Vertical error < height_tolerance m per stable_time s. Timeout: timeout s.
    """
    arm(scfs)
    print('Takeoff to', flight_height, 'm')
    began = time.monotonic()
    stable_since = None
    try:
        while time.monotonic() - began < timeout:
            states = [tel.read() for tel in telemetry]
            for scf in scfs:
                scf.cf.commander.send_hover_setpoint(0.0, 0.0, 0.0, flight_height)
            if all(abs(s['z'] - flight_height) < height_tolerance for s in states):
                if stable_since is None:
                    stable_since = time.monotonic()
                if time.monotonic() - stable_since >= stable_time:
                    print('TAKEOFF_OK')
                    return
            else:
                stable_since = None
            time.sleep(dt)
        raise RuntimeError('TAKEOFF_FAILED')
    except BaseException:
        stop_and_disarm(scfs)
        raise


def vertical_velocity(target_height, measured_height, kp_z=1.5,
                      max_vertical_speed=0.12):
    vz = kp_z * (target_height - measured_height)
    return max(-max_vertical_speed, min(max_vertical_speed, vz))


def send_velocities(scfs, xy_velocities, states, target_heights,
                    kp_z=1.5, max_vertical_speed=0.12):
    n = len(scfs)
    if not (len(xy_velocities) == len(states) == len(target_heights) == n):
        raise ValueError('Mismatch in drone count for velocity commands')
    for scf, velocity, state, height in zip(scfs, xy_velocities, states, target_heights):
        vz = vertical_velocity(height, state['z'], kp_z, max_vertical_speed)
        scf.cf.commander.send_velocity_world_setpoint(
            velocity[0], velocity[1], vz, 0.0
        )


def land(scfs, telemetry, flight_height=FLIGHT_HEIGHT, dt=DT):
    print('Landing...')
    heights = []
    for tel in telemetry:
        state = tel.read(required=False)
        heights.append(max(0.05, state['z'] if state else flight_height))

    try:
        for step in range(80):
            fraction = min(1.0, step / 70)
            for scf, h0 in zip(scfs, heights):
                z = max(0.05, h0 * (1 - fraction))
                scf.cf.commander.send_hover_setpoint(0.0, 0.0, 0.0, z)
            time.sleep(dt)
    finally:
        stop_and_disarm(scfs)
