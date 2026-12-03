#!/usr/bin/env python3
"""Two Crazyflies: external XY velocity feedback using Motive, ORCA and attitude setpoints.
Independent implementation inspired by Crazyflie_test's external control architecture;
not its PB controller. Uses only the existing lab natnet_tracker and orca_lib.
No external pose injection or internal XY/yaw frame alignment. Onboard Z and attitude
control retained. Z-up streaming and physically face-to-face initial pose required.
Experimental controller: not flight validated. Use a protected flight volume and a
trained operator with independent emergency stop. LAND is a best-effort request.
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
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from natnet_tracker import NatNetTracker
from orca_lib import compute_orca_constraint

DT = .05
VELOCITY_WINDOW = .20
TAKEOFF_TIME = 3.
LANDING_TIME = 3.
TRACKING_CHECK_PERIOD = .01
TRACKING_TIMEOUT = .40
INITIAL_ACQUISITION_TIMEOUT = 10.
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
    tol = 1e-8

    def dot(a, b):
        return a[0] * b[0] + a[1] * b[1]

    lines = []

    for point, direction in constraints:
        length = norm(direction)

        if length < 1e-12:
            raise ValueError('Invalid ORCA line')

        d = (direction[0] / length, direction[1] / length)
        normal = (-d[1], d[0])
        
        # c = dot(normal, point) rappresenta la soglia del vincolo ORCA, ossia il valore minimo che il prodotto scalare
        # tra la normale e la velocità deve avere per essere considerata ammissibile 
        lines.append((point, d, normal, dot(normal, point)))

    def feasible(v):
        return norm(v) <= max_speed + tol and all(
            dot(n, v) >= c - tol for _, _, n, c in lines
        )

    pref_length = norm(preferred)

    # quando la velocità preferita è ammissibile, la usiamo. altrimenti, la proiettiamo sul cerchio di raggio max_speed
    if pref_length <= max_speed:
        initial = preferred
    else:
        initial = (
            preferred[0] * max_speed / pref_length,
            preferred[1] * max_speed / pref_length
        )

    # qui tra i candidati mettiamo anche la velocità nulla perchè in alcuni casi anche fermarsi può rispettare i vincoli.
    # d'altro canto questa velocità non è sempre sicura perchè se un altro drone si avvicina troppo, fermarsi potrebbe 
    # portare a una collisione.
    candidates = [initial, (0.0, 0.0)]

    for point, direction, _, _ in lines:
        b = dot(point, direction)
        discriminant = b ** 2 + max_speed ** 2 - dot(point, point)

        if discriminant < -tol:
            continue

        root = math.sqrt(max(0.0, discriminant))
        low, high = -b - root, -b + root

        # proiezione della velcoità preferita sulla retta del vincolo ORCA: supponendo che la velocità preferita non sia ammissibile,
        # il punto della retta più vicino a quella velocità lo troviamo proiettando la velocità preferita sulla retta del vincolo ORCA.
        # questa formula ci dice quanto dobbiamo spostarci lungo dal punto p lungo la direzione d per raggiungere la proiezione
        target_t = dot(
            (preferred[0] - point[0], preferred[1] - point[1]),
            direction
        )

        for t in (clamp(target_t, low, high), low, high):
            candidates.append((
                point[0] + t * direction[0],
                point[1] + t * direction[1]
            ))

    # avendo più droni dobbiamo calcolare le intersezioni tra le rette dei vincoli ORCA. per farlo usiamo la regola di Cramer per
    # risolvere il sistema lineare formato dalle due rette.
    # in particolare per CF1 consideriamo:
    # - vincolo di CF1 rispetto a CF2
    # - vincolo di CF1 rispetto a CF3
    # - vincolo di CF1 rispetto a CF4
    # e calcoliamo le intersezioni tra le rette dei vincoli ORCA di CF1 rispetto a CF2, CF3 e CF4. in questo modo otteniamo i ù
    # candidati per la velocità di CF1 che rispettano i vincoli ORCA rispetto a tutti
    for (_, _, n1, c1), (_, _, n2, c2) in combinations(lines, 2):
        determinant = n1[0] * n2[1] - n1[1] * n2[0]

        if abs(determinant) < 1e-12:
            continue

        candidates.append((
            (c1 * n2[1] - n1[1] * c2) / determinant,
            (n1[0] * c2 - c1 * n2[0]) / determinant
        ))

    valid = [v for v in candidates if feasible(v)]

    if not valid:
        raise ValueError('ORCA_INFEASIBLE: no feasible velocity')

    # qui cerchiamo di restituire la velocità più vicina a quella preferita tra quelle ammissibili, 
    # in modo da rispettare i vincoli ORCA e il limite di velocità massima, ma avvicinandoci il più possibile alla velocità preferita
    return min(
        valid,
        key=lambda v: (
            (v[0] - preferred[0]) ** 2 +
            (v[1] - preferred[1]) ** 2
        )
    )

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

        rb = snapshot["bodies"][rb_id]

        if rb is None:
            return None

        if rb["tracked"] is not True:
            return None

        if rb["position"] is None:
            return None

        pair.append(rb["position"])

    return tuple(pair)

def unknown_tracking_ids(snapshot, ids):

    return [
        rb_id
        for rb_id in ids
        if (
            snapshot["bodies"][rb_id] is not None
            and snapshot["bodies"][rb_id]["tracked"] is None
        )
    ]

def first_valid_pair_after_takeoff(
    tracker,
    ids,
    timeout=INITIAL_ACQUISITION_TIMEOUT
):
    """
    Chiamata SOLO dopo il decollo.

    Ignora i frame ricevuti prima di questa funzione.

    Attende il primo nuovo frame che contiene
    posizioni valide per entrambi i Crazyflie.
    """

    baseline = tracker.get_tracking_snapshot(ids)["frame"]

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        snap = tracker.get_tracking_snapshot(ids)

        if (
            snap["frame"] <= baseline
            or snap["received_at"] is None
        ):
            time.sleep(TRACKING_CHECK_PERIOD)
            continue

        baseline = snap["frame"]

        unknown = unknown_tracking_ids(snap, ids)

        if unknown:

            raise RuntimeError(
                "NatNet non espone tracking_valid "
                f"per i Rigid Bodies {unknown}. "
                "Impossibile verificare il tracking."
            )

        age = (
            time.monotonic()
            - snap["received_at"]
        )

        if age > TRACKING_TIMEOUT:

            time.sleep(TRACKING_CHECK_PERIOD)
            continue

        pair = pair_from_snapshot(
            snap,
            ids
        )

        if pair is not None:

            print(
                f"PRIMO FRAME VALIDO: {snap['frame']}"
            )

            return pair, snap["frame"]

        time.sleep(TRACKING_CHECK_PERIOD)

    raise RuntimeError(
        "Dopo il decollo Motive non ha ricevuto "
        "un nuovo frame valido con entrambi i droni."
    )

def tracking_health(
    snapshot,
    ids,
    now,
    timeout=TRACKING_TIMEOUT
):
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

    last_frame = snapshot["received_at"]

    # Nessun nuovo frame NatNet
    if (
        last_frame is None
        or now - last_frame > timeout
    ):

        return (
            "LOST",
            "Nessun nuovo frame NatNet"
        )

    unknown = unknown_tracking_ids(
        snapshot,
        ids
    )

    if unknown:

        return (
            "LOST",
            f"Flag tracking assente per {unknown}"
        )

    # Controlliamo CF1 e CF2 separatamente.
    for rb_id in ids:

        last_valid = snapshot["last_valid_at"][rb_id]

        if (
            last_valid is None
            or now - last_valid > timeout
        ):

            return (
                "LOST",
                f"Rigid Body {rb_id} "
                "non tracciato validamente "
                f"da oltre {timeout:.2f}s"
            )

    # Anche se non e' ancora scaduto il timeout,
    # non usiamo pose non valide per navigare.
    pair = pair_from_snapshot(
        snapshot,
        ids
    )

    if pair is None:

        return (
            "WAIT",
            "Tracking temporaneamente non valido"
        )

    return (
        "OK",
        "Entrambi i Rigid Bodies tracciati"
    )

def transform(p, args):
    x, y, z = map(float, p)
    if args.frame == 'old-y-up':
        return (-z, -x, y - args.floor)
    return (x, y, z - args.floor)

class VelocityEstimator:
    # At 20 Hz a single-frame derivative amplifies tracking noise. Use a
    # 200 ms displacement window and a time-aware low-pass filter.
    def __init__(self, position, stamp):
        self.history = deque([(stamp, position)])
        self.stamp = stamp
        self.velocity = (0., 0.)

    def update(self, position, stamp):
        dt = stamp - self.stamp
        if dt <= 0:
            return self.velocity
        self.history.append((stamp, position))
        while len(self.history)>1 and stamp-self.history[1][0]>=VELOCITY_WINDOW:
            self.history.popleft()
        t0,p0 = self.history[0]
        self.stamp = stamp
        window = stamp-t0
        if window < VELOCITY_WINDOW:
            return self.velocity
        raw = tuple((a-b)/window for a,b in zip(position,p0))
        if not all(math.isfinite(x) for x in raw) or norm(raw)>2.0:
            raise RuntimeError('Invalid Motive velocity')
        alpha = 1-math.exp(-dt/.15)
        self.velocity = tuple(alpha*a+(1-alpha)*b for a,b in zip(raw,self.velocity))
        return self.velocity

def world_to_body(v, yaw_offset_deg):
    # yaw_offset = physical body +X angle measured CCW from Motive +X.
    # Convert Motive vector into yaw-aligned body axes: R(-theta).
    a=math.radians(yaw_offset_deg)
    c,s=math.cos(a),math.sin(a)
    return (c*v[0]+s*v[1], -s*v[0]+c*v[1])

def rotation_matrix(q):
    x,y,z,w=map(float,q)
    n=math.sqrt(x*x+y*y+z*z+w*w)
    if not math.isfinite(n) or n<1e-8:
        raise ValueError('Invalid Motive quaternion')
    x,y,z,w=(v/n for v in (x,y,z,w))
    return ((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)),
            (2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)),
            (2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)))

def local_forward(q, world_forward):
    # R maps RB-local vectors into Motive world. Inverse = transpose.
    R=rotation_matrix(q)
    return tuple(sum(R[j][i]*world_forward[j] for j in range(3)) for i in range(3))

def motive_yaw(q, forward):
    R=rotation_matrix(q)
    hx,hy,hz=(sum(row[i]*forward[i] for i in range(3)) for row in R)
    if not all(math.isfinite(x) for x in (hx,hy,hz)) or math.hypot(hx,hy)<.7:
        raise ValueError('Forward vector not horizontal')
    return math.degrees(math.atan2(hy,hx))

def face_to_face_axes(snap,args):
    ps=[transform(p,args) for p in pair_from_snapshot(snap,args.ids)]
    dx,dy=ps[1][0]-ps[0][0],ps[1][1]-ps[0][1]
    d=math.hypot(dx,dy)
    if not math.isfinite(d) or d<args.initial_min_separation:
        raise ValueError('Invalid face-to-face baseline')
    world=[(dx/d,dy/d,0.),(-dx/d,-dy/d,0.)]
    return [local_forward(snap['bodies'][rb]['orientation'],v)
            for rb,v in zip(args.ids,world)]

def confirm_facing(tracker,args,guard):
    # Same airborne run, no movement commands, HLC remains in hover.
    # Poll the console rather than block tracking safety checks in input().
    if not sys.stdin.isatty():
        raise RuntimeError('Face-to-face confirmation requires an interactive terminal')
    if sys.platform=='win32':
        import msvcrt
        def key():
            if not msvcrt.kbhit(): return None
            k=msvcrt.getwch()
            if k=='\x03': raise KeyboardInterrupt
            return k
    else:
        import select
        def key():
            return sys.stdin.readline() if select.select([sys.stdin],[],[],0)[0] else None
    print('CONFIRM: both noses point directly at each other. Press ENTER only if true; otherwise let LAND occur.',flush=True)
    deadline=time.monotonic()+8.
    confirmed=False
    while time.monotonic()<deadline:
        snap=tracker.get_tracking_snapshot(args.ids)
        health,reason=tracking_health(snap,args.ids,time.monotonic(),args.mocap_age)
        if health=='LOST': raise RuntimeError('CONFIRM: '+reason)
        if health=='OK': guard.check(snap)
        k=key()
        if k in ('\r','\n'): confirmed=True
        if confirmed and health=='OK':
            args.forward_axes=face_to_face_axes(snap,args)
            print('FACE_TO_FACE_CONFIRMED',flush=True)
            return snap['frame']
        time.sleep(.05)
    raise RuntimeError('Face-to-face confirmation not received; no navigation')

class HeadingTracker(NatNetTracker):
    # The existing tracker protects snapshot and orientation by the same lock.
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._lock = threading.RLock()

    def get_tracking_snapshot(self, ids):
        with self._lock:
            snap = super().get_tracking_snapshot(ids)
            for rb in ids:
                body = snap['bodies'][rb]
                if body is not None:
                    q = self.get_orientation(rb)
                    body['orientation'] = tuple(q) if q is not None else None
            return snap

class MotionGuard:
    # Independent measured-motion check on fresh tracking frames, not the
    # ORCA command magnitude. Finite-window derivative limits noise.
    def __init__(self, args):
        self.args = args
        self.history = deque()
        self.frame = None
        self.origin = None
        self.horizontal_over_since = [None, None]
        self.horizontal_last_stamp = [None, None]

    def check_horizontal_speed(self, i, v, t):
        # Ignore isolated moderate excursions; retain immediate protection
        # for larger overspeed and abort if moderate overspeed persists.
        limit = self.args.measured_speed_limit
        hard_limit = 1.5 * limit
        persistence = .25
        k = i - 1
        if v > hard_limit:
            raise RuntimeError(f'CF{i}: severe horizontal Motive speed {v:.3f} > {hard_limit:.3f} m/s')
        last = self.horizontal_last_stamp[k]
        self.horizontal_last_stamp[k] = t
        if v <= limit:
            self.horizontal_over_since[k] = None
            return
        if last is None or t - last > .15:
            self.horizontal_over_since[k] = None
        if self.horizontal_over_since[k] is None:
            self.horizontal_over_since[k] = t
            print(f'WARNING CF{i}: horizontal Motive speed {v:.3f} > {limit:.3f} m/s', flush=True)
        elif t - self.horizontal_over_since[k] >= persistence:
            raise RuntimeError(f'CF{i}: sustained horizontal Motive speed {v:.3f} > {limit:.3f} m/s for {t-self.horizontal_over_since[k]:.2f}s')

    def check(self, snap):
        if snap['frame'] == self.frame:
            return
        self.frame = snap['frame']
        ps = [transform(p,self.args) for p in pair_from_snapshot(snap,self.args.ids)]
        if not all(math.isfinite(x) for p in ps for x in p):
            raise RuntimeError('Invalid Motive position')
        if self.origin is None:
            self.origin = ps
            if distance(*ps) < self.args.initial_min_separation:
                raise RuntimeError('Initial separation too small')
        if distance(*ps) < self.args.emergency_distance:
            raise RuntimeError('EMERGENCY_SEPARATION')
        t = snap['received_at']
        for i,(p,o) in enumerate(zip(ps,self.origin),1):
            if abs(p[2]-self.args.height) > .20:
                raise RuntimeError(f'CF{i}: unexpected Motive altitude {p[2]:.3f} m')
            if distance(p,o)>self.args.geofence:
                raise RuntimeError(f'CF{i}: GEOFENCE')
        self.history.append((t,ps))
        while len(self.history)>1 and t-self.history[1][0]>=.20:
            self.history.popleft()
        old_t,old_ps = self.history[0]
        dt = t-old_t
        if dt >= .20:
            for i,(p,o) in enumerate(zip(ps,old_ps),1):
                v = distance(p,o)/dt
                self.check_horizontal_speed(i, v, t)
                vz = abs(p[2]-o[2])/dt
                if vz>self.args.measured_speed_limit:
                    raise RuntimeError(f'CF{i}: vertical Motive speed {vz:.3f} > {self.args.measured_speed_limit:.3f} m/s')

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

def land_pair(cfs, low_level):
    # Same timed HLC sequence as the user's previously working experiment.
    # This is a best-effort request, NOT a physical touchdown confirmation.
    print('LANDING: requesting LAND for both Crazyflie', flush=True)
    requested=[]
    priority_ok=True
    # Low-level setpoints take priority over HLC. Release that priority
    # before LAND; never send a low-level command after the release.
    for i, (cf, active) in enumerate(zip(cfs,low_level),1):
        if active:
            try:
                cf.commander.send_notify_setpoint_stop()
            except Exception as exc:
                priority_ok=False
                print(f'CF{i}: priority release failed: {exc}; operator intervention required',file=sys.stderr,flush=True)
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

def positive(value):
    x=float(value)
    if not math.isfinite(x) or x<=0: raise argparse.ArgumentTypeError('Expected positive finite value')
    return x


class AltitudeLog:
    def __init__(self, cf, i):
        self.sample = None
        self.cfg = LogConfig(name=f'Altitude{i}', period_in_ms=50)
        self.cfg.add_variable('stateEstimate.z', 'float')
        cf.log.add_config(self.cfg)
        if not self.cfg.valid:
            raise RuntimeError(f'CF{i}: altitude telemetry unavailable')
        self.cfg.data_received_cb.add_callback(self.on_data)
        self.cfg.start()
    def on_data(self, timestamp, data, logconf):
        self.sample = (float(data['stateEstimate.z']), time.monotonic())
    def read(self):
        s = self.sample
        if s is None or time.monotonic()-s[1] > .35 or not math.isfinite(s[0]):
            raise RuntimeError('Missing/stale onboard altitude')
        return s[0]
    def close(self):
        self.cfg.stop()


def limit_vector(v, limit):
    n = norm(v)
    return tuple(x*min(1.,limit/n) for x in v) if n else (0.,0.)


def attitude_command(safe, measured, yaw, gain, max_tilt):
    # World velocity error -> body-horizontal acceleration. Crazyflie legacy
    # attitude convention: negative pitch accelerates +body X, negative roll
    # accelerates +body Y (see firmware position_controller_pid.c).
    # No world yaw from onboard estimator is used.
    acc = tuple(gain*(s-m) for s,m in zip(safe,measured))
    acc = limit_vector(acc,9.81*math.tan(math.radians(max_tilt)))
    ax,ay = world_to_body(acc,yaw)
    roll = -math.degrees(math.atan2(ay,9.81))
    pitch = -math.degrees(math.atan2(ax,9.81))
    return limit_vector((roll,pitch),max_tilt),acc


def send_attitude(cf, angles, height):
    # Generic zDistance packet: direct roll/pitch, onboard Z position loop.
    cf.commander.send_zdistance_setpoint(angles[0], angles[1], 0., height)


FIELDS = ('t','phase','drone','frame','x','y','z','onboard_z','height_reference',
          'goal_x','goal_y','goal_distance','separation','yaw_motive_deg','source',
          'pref_vx','pref_vy','safe_vx','safe_vy','observed_vx','observed_vy',
          'acc_x','acc_y','roll_deg','pitch_deg','goal_cos')


def run(args):
    if not args.fly:
        print('No flight. Use --fly for the experiment.'); return
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    status='NOT_STARTED'
    tracker=HeadingTracker(server_ip=args.host,local_ip=args.local_ip,use_multicast=args.multicast)
    try:
        with (out/'commands.csv').open('w',newline='',encoding='utf-8') as fp:
            writer=csv.DictWriter(fp,fieldnames=FIELDS); writer.writeheader(); fp.flush()
            (out/'status.txt').write_text('RUNNING\n',encoding='utf-8')
            (out/'calibration.csv').write_text('drone,frame,local_forward_x,local_forward_y,local_forward_z,motive_yaw_deg\n',encoding='utf-8')
            tracker.connect(); tracker.start_async()
            cflib.crtp.init_drivers(enable_debug_driver=False)
            with contextlib.ExitStack() as stack:
                cfs=[stack.enter_context(SyncCrazyflie(u,cf=Crazyflie(rw_cache='./cache'))).cf for u in args.uris]
                logs=[]; low=[False,False]; attempted=False
                try:
                    for i,cf in enumerate(cfs,1):
                        for method in ('send_zdistance_setpoint','send_notify_setpoint_stop'):
                            if not callable(getattr(cf.commander,method,None)):
                                raise RuntimeError(f'CF{i}: missing {method}')
                        log=AltitudeLog(cf,i); stack.callback(log.close); logs.append(log)
                    for cf in cfs: cf.supervisor.send_arming_request(True)
                    time.sleep(1.)
                    attempted=True
                    print('TAKEOFF',flush=True)
                    for cf in cfs: cf.high_level_commander.takeoff(absolute_height_m=args.height,duration_s=TAKEOFF_TIME,yaw=None)
                    time.sleep(TAKEOFF_TIME+.5)
                    print('WAIT_MOTIVE_AFTER_TAKEOFF',flush=True)
                    first_valid_pair_after_takeoff(tracker,args.ids,args.acquire_timeout)
                    guard=MotionGuard(args)
                    first_frame=confirm_facing(tracker,args,guard)
                    # Use the confirmed frame's body axes, then acquire a fresh pose.
                    snap=tracker.get_tracking_snapshot(args.ids)
                    health,reason=tracking_health(snap,args.ids,time.monotonic(),args.mocap_age)
                    if health!='OK': raise RuntimeError('Initial tracking: '+reason)
                    guard.check(snap)
                    starts=[transform(p,args) for p in pair_from_snapshot(snap,args.ids)]
                    starts_xy=[p[:2] for p in starts]
                    goals=starts_xy[::-1]
                    if not args.hover_only and distance(*starts_xy)+args.goal_tolerance>=args.geofence:
                        raise RuntimeError('Swap goals outside geofence; start closer')
                    # Same Z target as HLC takeoff. No external Z measurement injected.
                    for i,log in enumerate(logs,1):
                        if abs(log.read()-args.height)>.15:
                            raise RuntimeError(f'CF{i}: onboard altitude inconsistent with takeoff target')
                    with (out/'calibration.csv').open('a',newline='',encoding='utf-8') as cal:
                        w=csv.writer(cal)
                        for i,(rb,axis) in enumerate(zip(args.ids,args.forward_axes),1):
                            yaw=motive_yaw(snap['bodies'][rb]['orientation'],axis)
                            w.writerow([i,snap['frame'],*axis,yaw])
                            print(f'CF{i}: physical heading {yaw:+.1f} deg',flush=True)
                    print('MOTIVE_BODY_AXES_READY (no onboard XY/yaw calibration)',flush=True)
                    # Seed the filtered velocity from recent tracked hover frames when available.
                    est=[VelocityEstimator(p,snap['received_at']) for p in starts_xy]
                    angles=[(0.,0.),(0.,0.)]
                    detector=PairDeadlockDetector((0,1),args)
                    last_frame=snap['frame']; t0=time.monotonic(); next_command=t0; next_print=t0
                    arrival=None; swap_start=None
                    print('EXTERNAL_CONTROL_HOLD (same flight)',flush=True)
                    status='TIMEOUT'
                    while True:
                        now=time.monotonic(); t=now-t0
                        if t>=args.duration: break
                        snap=tracker.get_tracking_snapshot(args.ids)
                        health,reason=tracking_health(snap,args.ids,now,args.mocap_age)
                        if health=='LOST' or snap['received_at'] is None or now-snap['received_at']>.15:
                            raise RuntimeError('NAVIGATION tracking lost/stale: '+reason)
                        if health!='OK':
                            # Without a valid heading/position, do not continue tilting.
                            if any(low): raise RuntimeError('NAVIGATION tracking invalid: '+reason)
                            time.sleep(.01); continue
                        guard.check(snap)
                        if now<next_command or snap['frame']<=last_frame:
                            time.sleep(.01); continue
                        ps=[transform(p,args) for p in pair_from_snapshot(snap,args.ids)]
                        pos=[p[:2] for p in ps]; sep=distance(*pos)
                        stamp=snap['received_at']
                        vel=[e.update(p,stamp) for e,p in zip(est,pos)]
                        yaw=[motive_yaw(snap['bodies'][rb]['orientation'],axis) for rb,axis in zip(args.ids,args.forward_axes)]
                        onboard_z=[l.read() for l in logs]
                        # Short continuous stabilization phase before swap, not a separate flight.
                        hold=t<1.5 or args.hover_only
                        if args.hover_only and t>=3.:
                            status='HOVER_COMPLETE'; break
                        target=starts_xy if hold else goals
                        if not hold and swap_start is None:
                            swap_start=t; print('SWAP_STARTED: Motive XY feedback + ORCA + attitude',flush=True)
                        phase='HOLD' if hold else 'SWAP'
                        errs=[distance(p,g) for p,g in zip(pos,target)]
                        if not hold and all(e<=args.goal_tolerance and norm(v)<=args.arrival_speed for e,v in zip(errs,vel)):
                            if arrival is None: arrival=t
                            if t-arrival>=args.arrival_hold: status='GOALS_REACHED'; break
                        else: arrival=None
                        pd=[toward_goal(p,g,s,v,args.kp,args.kd) for p,g,s,v in zip(pos,target,args.speeds,vel)]
                        bias=not hold and args.strategy=='deadlock-right-bias' and detector.update(t-swap_start,pos,goals,starts_xy)
                        preferred=[turn_right(v,args.bias_angle) for v in pd] if bias else pd[:]
                        safe=[]
                        for i in range(2):
                            j=1-i
                            point,direction,_=compute_orca_constraint(pos[i],vel[i],pos[j],vel[j],args.radius,args.horizon,DT)
                            safe.append(solve_orca(preferred[i],[(point,direction)],args.max_speed))
                        if not all(math.isfinite(x) for v in safe for x in v): raise RuntimeError('Invalid ORCA velocity')
                        check=tracker.get_tracking_snapshot(args.ids)
                        health,reason=tracking_health(check,args.ids,time.monotonic(),args.mocap_age)
                        if health!='OK': raise RuntimeError('Tracking before command: '+reason)
                        guard.check(check)
                        # Compute BOTH before sending either. Limit tilt and slew, not physical speed.
                        result=[]
                        for i in range(2):
                            desired,acc=attitude_command(safe[i],vel[i],yaw[i],args.velocity_gain,args.max_tilt)
                            delta=limit_vector(tuple(a-b for a,b in zip(desired,angles[i])),args.tilt_rate*DT)
                            new=tuple(a+b for a,b in zip(angles[i],delta))
                            result.append((new,acc))
                        for i,cf in enumerate(cfs):
                            angles[i],acc=result[i]; low[i]=True
                            send_attitude(cf,angles[i],args.height)
                            label=source_label(pd[i],preferred[i],safe[i])
                            goal_cos=direction_cos(safe[i],tuple(g-p for g,p in zip(target[i],pos[i])))
                            writer.writerow(dict(t=round(t,4),phase=phase,drone=f'CF{i+1}',frame=snap['frame'],x=pos[i][0],y=pos[i][1],z=ps[i][2],onboard_z=onboard_z[i],height_reference=args.height,goal_x=target[i][0],goal_y=target[i][1],goal_distance=errs[i],separation=sep,yaw_motive_deg=yaw[i],source=label,pref_vx=preferred[i][0],pref_vy=preferred[i][1],safe_vx=safe[i][0],safe_vy=safe[i][1],observed_vx=vel[i][0],observed_vy=vel[i][1],acc_x=acc[0],acc_y=acc[1],roll_deg=angles[i][0],pitch_deg=angles[i][1],goal_cos=goal_cos))
                            if now>=next_print:
                                print(f't={t:5.1f} CF{i+1} {label:14s} | safe={safe[i][0]:+.3f},{safe[i][1]:+.3f} | roll={angles[i][0]:+.2f} pitch={angles[i][1]:+.2f} | err={errs[i]:.3f}m',flush=True)
                        fp.flush()
                        if now>=next_print: next_print=now+.5
                        last_frame=snap['frame']; next_command=now+DT
                except KeyboardInterrupt: status='INTERRUPTED'
                except Exception as exc:
                    status='ABORT: '+str(exc); print(status,flush=True)
                finally:
                    if attempted and not land_pair(cfs,low): status+='; LAND_REQUEST_FAILED'
    except KeyboardInterrupt: status='INTERRUPTED'
    except Exception as exc: status='ABORT: '+str(exc); print(status,flush=True)
    finally:
        (out/'status.txt').write_text(status+'\n',encoding='utf-8')
        tracker.close(); print('Final status:',status,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host',default='127.0.0.1'); p.add_argument('--local-ip',default='127.0.0.1')
    p.add_argument('--uris',nargs=2,default=['radio://0/80/2M/E7E7E7E7E9','radio://0/80/2M/E7E7E7E7E7'])
    p.add_argument('--ids',nargs=2,type=int,default=[2,3]); p.add_argument('--multicast',action='store_true')
    p.add_argument('--frame',choices=['z-up'],default='z-up'); p.add_argument('--floor',type=float,default=0.)
    p.add_argument('--hover-only',action='store_true'); p.add_argument('--fly',action='store_true')
    p.add_argument('--strategy',choices=['orca','deadlock-right-bias'],default='deadlock-right-bias')
    for k,v in {'height':.8,'speed1':.05,'speed2':.05,'max-speed':.08,'radius':.3,'emergency-distance':.55,'initial-min-separation':.85,'geofence':2.,'horizon':3.,'kp':.8,'kd':1.2,'goal-tolerance':.04,'arrival-speed':.02,'arrival-hold':1.,'duration':120.,'stall-window':4.,'stall-progress':.02,'stall-distance':.90,'stall-min-goal-distance':.25,'bias-angle':45.,'bias-timeout':15.,'acquire-timeout':10.,'mocap-age':.40,'measured-speed-limit':.25,'velocity-gain':2.,'max-tilt':3.,'tilt-rate':10.}.items():
        p.add_argument('--'+k,type=positive,default=v)
    p.add_argument('--output',default='test_external_orca')
    a=p.parse_args(); a.speeds=[a.speed1,a.speed2]; a.forward_axes=None
    if len(set(a.ids))!=2 or len(set(a.uris))!=2: p.error('Distinct IDs and URIs required')
    if not math.isfinite(a.floor): p.error('Invalid floor')
    if max(a.speeds)>a.max_speed or a.max_speed>.15: p.error('Preferred speeds <= max speed <= .15 for this prototype')
    if not a.emergency_distance<2*a.radius<a.initial_min_separation: p.error('Require emergency distance < 2*radius < initial separation')
    if a.max_tilt>3 or a.tilt_rate>10 or a.velocity_gain>3: p.error('Conservative prototype limits: tilt <=3 deg, slew <=10 deg/s, velocity gain <=3')
    if a.bias_angle>90: p.error('Bias angle <=90')
    run(a)

if __name__=='__main__': main()
