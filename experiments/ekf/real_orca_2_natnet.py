#!/usr/bin/env python3
"""Two real Crazyflie swap using Motive/NatNet, PD and ORCA.
No explicit estimator configuration, reset, or external position injection.
Requires the lab's natnet_tracker.py (get_tracking_snapshot) and orca_lib.py.
HLC takeoff/land; continuous world-velocity setpoints during navigation.
No external pose fusion. Low-level priority must be released before HLC LAND.
Automatic airborne face-to-face yaw alignment; operator confirms physical nose directions.
No requirement for rigid-body local +X to be the physical nose.
Validate onboard positioning, axes/yaw, initial spacing and landing area before flight.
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

DT = 0.05
VELOCITY_WINDOW = 0.20
VERTICAL_KP = 0.8
VERTICAL_MAX_SPEED = 0.08
TAKEOFF_TIME = 3.0
LANDING_TIME = 3.0
TRACKING_CHECK_PERIOD = 0.01
TRACKING_TIMEOUT = 0.40
INITIAL_ACQUISITION_TIMEOUT = 10.0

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


def to_cf_frame(v, yaw_offset_deg):
    # yaw_offset = angle of the CF world +X measured CCW from Motive +X.
    # Convert Motive vector into that CF's world axes: R(-theta).
    a=math.radians(yaw_offset_deg)
    c,s=math.cos(a),math.sin(a)
    return (c*v[0]+s*v[1], -s*v[0]+c*v[1])


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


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


def circular_mean(values):
    c = sum(math.cos(math.radians(a)) for a in values)
    s = sum(math.sin(math.radians(a)) for a in values)
    if math.hypot(c,s) < 1e-8:
        raise ValueError('Undefined mean heading')
    return wrap_deg(math.degrees(math.atan2(s,c)))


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


class YawLog:
    def __init__(self, cf, i):
        self.lock = threading.Lock()
        self.sample = None
        self.key = 'stateEstimate.yaw'
        self.cfg = LogConfig(name=f'AutoYaw{i}', period_in_ms=50)
        self.cfg.add_variable(self.key, 'float')
        cf.log.add_config(self.cfg)
        if not self.cfg.valid:
            raise RuntimeError(f'CF{i}: onboard yaw telemetry unavailable')
        self.cfg.data_received_cb.add_callback(self.on_data)
        self.cfg.start()

    def on_data(self, timestamp, data, logconf):
        with self.lock:
            self.sample = (float(data[self.key]), time.monotonic())

    def read(self):
        with self.lock:
            return self.sample

    def close(self):
        self.cfg.stop()


def heading_sample(snap, logs, args):
    now = time.monotonic()
    stamp = snap['received_at']
    samples = [log.read() for log in logs]
    if stamp is None or any(s is None or now-s[1] > .35 or
                            abs(s[1]-stamp) > .15 or not math.isfinite(s[0])
                            for s in samples):
        return None
    try:
        yaws = [motive_yaw(snap['bodies'][rb]['orientation'], forward)
                for rb,forward in zip(args.ids,args.forward_axes)]
    except (ValueError, TypeError, KeyError):
        return None
    return [(m,s[0],wrap_deg(m-s[0]),s[1]) for m,s in zip(yaws,samples)]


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


def calibrate_yaw(tracker, logs, args, first_frame, guard, out):
    # Five distinct, closely timed heading pairs; no position matching,
    # no motion excitation, no estimator reset, no new flight command.
    deadline = time.monotonic()+args.acquire_timeout
    rows = deque(maxlen=5)
    baseline = first_frame
    last_log = None
    last_reason = 'waiting for fresh heading pairs'
    with (out/'calibration.csv').open('w', newline='', encoding='utf-8') as fp:
        writer=csv.writer(fp)
        writer.writerow(['frame','drone','motive_yaw_deg','onboard_yaw_deg','offset_deg','accepted','local_forward_x','local_forward_y','local_forward_z'])
        while time.monotonic()<deadline:
            snap=tracker.get_tracking_snapshot(args.ids)
            health,reason=tracking_health(snap,args.ids,time.monotonic(),args.mocap_age)
            if health=='LOST':
                raise RuntimeError('CALIBRATION: '+reason)
            if health!='OK':
                rows.clear(); last_log=None
                time.sleep(.05); continue
            guard.check(snap)
            if snap['frame']<=baseline:
                time.sleep(.05); continue
            baseline=snap['frame']
            sample=heading_sample(snap,logs,args)
            if sample is None:
                rows.clear(); last_log=None
                last_reason='missing/stale yaw or invalid Motive quaternion'
                time.sleep(.05); continue
            stamps=tuple(r[3] for r in sample)
            if last_log is not None and any(a<=b for a,b in zip(stamps,last_log)):
                time.sleep(.05); continue
            last_log=stamps
            rows.append((baseline,snap['received_at'],sample))
            for i,r in enumerate(sample,1):
                writer.writerow([baseline,f'CF{i}',*r[:3],0,*args.forward_axes[i-1]])
            fp.flush()
            if len(rows)==5 and rows[-1][1]-rows[0][1]>=.15:
                means=[circular_mean([r[2][i][2] for r in rows]) for i in range(2)]
                spreads=[max(abs(wrap_deg(r[2][i][2]-means[i])) for r in rows) for i in range(2)]
                if max(spreads)<=5.:
                    for i,theta in enumerate(means,1):
                        writer.writerow([baseline,f'CF{i}',*sample[i-1][:2],theta,1,*args.forward_axes[i-1]])
                        print(f'CF{i}: calibrated RB-local forward = {args.forward_axes[i-1]}',flush=True)
                        print(f'CF{i}: automatic frame offset {theta:+.2f} deg (spread {spreads[i-1]:.2f} deg)',flush=True)
                    return means,snap
                last_reason=f'yaw spread CF1={spreads[0]:.1f}, CF2={spreads[1]:.1f} deg (limit 5)'
            time.sleep(.05)
    raise RuntimeError('CALIBRATION: '+last_reason)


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


def vertical_velocity(height_reference, motive_z):
    return clamp(VERTICAL_KP*(height_reference-motive_z),
                 -VERTICAL_MAX_SPEED, VERTICAL_MAX_SPEED)


def send_cmd(cf, v, vz):
    # v is already expressed in this Crazyflie's world frame. z-up for both.
    # Last argument is yaw RATE in deg/s, not absolute yaw.
    cf.commander.send_velocity_world_setpoint(v[0], v[1], vz, 0.0)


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


COMMAND_FIELDS = (
    't',
    'drone',
    'rb_id',
    'source',
    'bias',
    'frame',
    'x',
    'y',
    'goal_x',
    'goal_y',
    'goal_distance',
    'separation',
    'pd_vx',
    'pd_vy',
    'pref_vx',
    'pref_vy',
    'safe_vx',
    'safe_vy',
    'cmd_cf_vx',
    'cmd_cf_vy',
    'yaw_offset_deg',
    'cmd_cf_vz',
    'motive_z',
    'height_reference',
    'control_mode',
    'goal_cos',
    'observed_vx',
    'observed_vy',
    'prev_cmd_cos',
)


def run(args):
    if not args.fly:
        print('No flight. Use --fly to start the experiment.',flush=True)
        return
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    # Start a fresh log even if takeoff fails or no navigation commands are sent.
    with (out / 'commands.csv').open('w', newline='', encoding='utf-8') as fp:
        writer = csv.DictWriter(fp, fieldnames=COMMAND_FIELDS)
        writer.writeheader()
        fp.flush()
        (out / 'status.txt').write_text('RUNNING\n', encoding='utf-8')
        (out / 'calibration.csv').write_text('frame,drone,motive_yaw_deg,onboard_yaw_deg,offset_deg,accepted,local_forward_x,local_forward_y,local_forward_z\n',encoding='utf-8')
        print('CSV:', (out / 'commands.csv').resolve(), flush=True)
        try:
            run_experiment(args, writer, fp, out)
        except BaseException as exc:
            # Preserve an already recorded final status if cleanup alone fails.
            status_path = out / 'status.txt'
            if status_path.read_text(encoding='utf-8').strip() == 'RUNNING':
                status_path.write_text('ABORT: ' + str(exc) + '\n', encoding='utf-8')
            raise


def run_experiment(args, writer, fp, out):
    status='NOT_STARTED'
    tracker=HeadingTracker(server_ip=args.host,local_ip=args.local_ip,
                          use_multicast=args.multicast)
    try:
        # Open NatNet before flight, but NEVER require valid rigid bodies on ground.
        tracker.connect()
        tracker.start_async()
        print('NatNet connected; no ground tracking required',flush=True)
        for i,(uri,rb) in enumerate(zip(args.uris,args.ids),1):
            print(f'CF{i}: URI={uri} | Motive RB={rb} | automatic yaw after takeoff',flush=True)
        cflib.crtp.init_drivers(enable_debug_driver=False)
        with contextlib.ExitStack() as stack:
            scfs=[stack.enter_context(SyncCrazyflie(uri,cf=Crazyflie(rw_cache='./cache'))) for uri in args.uris]
            cfs=[s.cf for s in scfs]
            attempted=False
            low_level=[False]*len(cfs)
            try:
                logs=[]
                for i,cf in enumerate(cfs,1):
                    log=YawLog(cf,i)
                    stack.callback(log.close)
                    logs.append(log)
                for i,cf in enumerate(cfs,1):
                    if not args.hover_only and not all(callable(getattr(cf.commander,k,None)) for k in
                            ('send_velocity_world_setpoint','send_notify_setpoint_stop')):
                        raise RuntimeError(f'CF{i}: required commander API unavailable')
                    cf.supervisor.send_arming_request(True)
                time.sleep(1.0)
                attempted=True
                print('TAKEOFF',flush=True)
                for cf in cfs:
                    cf.high_level_commander.takeoff(absolute_height_m=args.height,
                                                    duration_s=TAKEOFF_TIME,yaw=None)
                time.sleep(TAKEOFF_TIME+0.5)
                print('WAIT_MOTIVE_AFTER_TAKEOFF',flush=True)
                pair,first_frame=first_valid_pair_after_takeoff(tracker,args.ids,args.acquire_timeout)
                guard=MotionGuard(args)
                first_frame=confirm_facing(tracker,args,guard)
                print('CALIBRATING_FRAMES',flush=True)
                args.yaw_offsets,aligned=calibrate_yaw(tracker,logs,args,first_frame,guard,out)
                print('FRAMES_ALIGNED (no external pose fusion)',flush=True)
                first_frame=aligned['frame']
                pair=pair_from_snapshot(aligned,args.ids)
                starts=[transform(p,args) for p in pair]
                if not all(math.isfinite(x) for p in starts for x in p):
                    raise RuntimeError('Invalid initial Motive position')
                if distance(*starts)<args.initial_min_separation:
                    raise RuntimeError('Initial separation too small')
                if any(abs(p[2]-args.height)>0.20 for p in starts):
                    raise RuntimeError('Unexpected Motive altitude: check floor and tracking')
                if args.hover_only:
                    status='HOVER_ONLY_FRAMES_ALIGNED'
                    return
                starts_xy=[p[:2] for p in starts]
                goals=list(starts_xy) if args.velocity_hold_only else starts_xy[::-1]
                # A goal outside the existing radial fence is unreachable.
                # Keep the fence unchanged rather than allowing a doomed flight.
                if not args.velocity_hold_only and distance(*starts_xy)+args.goal_tolerance >= args.geofence:
                    raise RuntimeError('Swap goals too close to/outside geofence: place drones closer before takeoff')
                height_refs=[p[2] for p in starts]
                print('Starts:',starts,'Goals:',goals,flush=True)
                detector=PairDeadlockDetector((0,1),args)
                last_frame=first_frame
                estimators=[VelocityEstimator(p,aligned['received_at']) for p in starts_xy]
                arrival=None
                t0=time.monotonic()
                next_command=t0
                previous=[None,None]
                next_print=t0
                print(('VELOCITY_HOLD' if args.velocity_hold_only else 'SWAP_STARTED')+': continuous world velocity (20 Hz nominal)',flush=True)
                status='VELOCITY_HOLD_COMPLETE' if args.velocity_hold_only else 'TIMEOUT'
                while True:
                    now=time.monotonic(); t=now-t0
                    if t>=(3.0 if args.velocity_hold_only else args.duration): break
                    snap=tracker.get_tracking_snapshot(args.ids)
                    health,reason=tracking_health(snap,args.ids,now,timeout=args.mocap_age)
                    if health=='LOST':
                        status='TRACKING_LOST: '+reason; break
                    if health=='OK':
                        guard.check(snap)
                        headings=heading_sample(snap,logs,args)
                        if headings is None:
                            raise RuntimeError('NAVIGATION: missing/stale heading telemetry')
                        for i,r in enumerate(headings):
                            drift=abs(wrap_deg(r[2]-args.yaw_offsets[i]))
                            if drift>15.:
                                raise RuntimeError(f'CF{i+1}: yaw offset changed by {drift:.1f} deg (limit 15)')
                    if health!='OK' or snap['frame']<=last_frame:
                        # Never keep issuing the last moving command on a
                        # missing tracking frame. Hold zero velocity until
                        # fresh data returns or the existing timeout lands.
                        if now>=next_command and (health!='OK' or now-snap['received_at']>.10):
                            for i,cf in enumerate(cfs):
                                if low_level[i]: send_cmd(cf,(0.,0.),0.)
                            next_command=now+DT
                            previous=[None,None]
                        time.sleep(TRACKING_CHECK_PERIOD); continue
                    if now<next_command:
                        time.sleep(min(TRACKING_CHECK_PERIOD,next_command-now)); continue
                    pair=pair_from_snapshot(snap,args.ids)
                    ps=[transform(p,args) for p in pair]
                    if not all(math.isfinite(x) for p in ps for x in p):
                        raise RuntimeError('Invalid Motive position')
                    positions=[p[:2] for p in ps]
                    sep=distance(*positions)
                    if sep<args.emergency_distance:
                        status='EMERGENCY_SEPARATION'; break
                    if any(distance(p,s)>args.geofence for p,s in zip(positions,starts_xy)):
                        status='GEOFENCE'; break
                    if any(abs(p[2]-s[2])>.20 for p,s in zip(ps,starts)):
                        status='VERTICAL_CHANGE'; break
                    stamp=snap['received_at']
                    velocities=[est.update(p,stamp) for est,p in zip(estimators,positions)]
                    errors=[distance(p,g) for p,g in zip(positions,goals)]
                    # Compare actual displacement with the PREVIOUS command, not
                    # with the command that has not yet been sent.
                    observed=[]
                    for i,prev in enumerate(previous):
                        if prev is None:
                            observed.append((None,None,None)); continue
                        old_pos,old_cmd,old_stamp=prev
                        delta=tuple(a-b for a,b in zip(positions[i],old_pos))
                        dt=stamp-old_stamp
                        actual=tuple(x/dt for x in delta) if dt>0 else (0.,0.)
                        cos=direction_cos(delta,old_cmd)
                        observed.append((actual[0],actual[1],cos))
                    arrived=all(e<=args.goal_tolerance and norm(v)<=args.arrival_speed
                                for e,v in zip(errors,velocities))
                    if arrived and not args.velocity_hold_only:
                        if arrival is None: arrival=t
                        if t-arrival>=args.arrival_hold:
                            status='GOALS_REACHED'; break
                    else: arrival=None
                    pd=[toward_goal(p,g,speed,v,args.kp,args.kd)
                        for p,g,v,speed in zip(positions,goals,velocities,args.speeds)]
                    preferred=list(pd)
                    bias=args.strategy=='deadlock-right-bias' and detector.update(t,positions,goals,starts_xy)
                    if bias: preferred=[turn_right(v,args.bias_angle) for v in preferred]
                    safe=[]
                    for i in range(2):
                        j=1-i
                        point,direction,_=compute_orca_constraint(positions[i],velocities[i],positions[j],velocities[j],args.radius,args.horizon,DT)
                        safe.append(solve_orca(preferred[i],[(point,direction)],args.max_speed))
                    if any(not all(math.isfinite(x) for x in v) or norm(v)>args.max_speed+1e-9 for v in preferred+safe):
                        raise RuntimeError('Invalid or over-limit horizontal velocity')
                    # Recheck latest tracking immediately before sending commands.
                    check=tracker.get_tracking_snapshot(args.ids)
                    health,reason=tracking_health(check,args.ids,time.monotonic(),timeout=args.mocap_age)
                    if health=='LOST':
                        status='TRACKING_LOST: '+reason; break
                    if health!='OK':
                        for i,cf in enumerate(cfs):
                            if low_level[i]: send_cmd(cf,(0.,0.),0.)
                        next_command=time.monotonic()+DT
                        previous=[None,None]
                        time.sleep(TRACKING_CHECK_PERIOD); continue
                    guard.check(check)
                    for i,cf in enumerate(cfs):
                        v=safe[i]
                        cmd=to_cf_frame(v,args.yaw_offsets[i])
                        label=source_label(pd[i],preferred[i],v)
                        goal_vector=tuple(g-p for g,p in zip(goals[i],positions[i]))
                        goal_cos=direction_cos(v,goal_vector)
                        vx,vy,prev_cos=observed[i]
                        def f(x): return '-' if x is None else f'{x:+.2f}'
                        # Log only after the host API call returns successfully.
                        # This is not confirmation that the aircraft executed it.
                        vz=vertical_velocity(height_refs[i],ps[i][2])
                        # Mark before calling: a failed host call might still
                        # have transmitted a low-level packet.
                        low_level[i]=True
                        send_cmd(cf,cmd,vz)
                        writer.writerow(dict(t=round(time.monotonic()-t0,4),drone=f'CF{i+1}',
                            rb_id=args.ids[i],source=label,bias=int(bias),frame=snap['frame'],
                            x=positions[i][0],y=positions[i][1],goal_x=goals[i][0],goal_y=goals[i][1],
                            goal_distance=errors[i],separation=sep,
                            pd_vx=pd[i][0],pd_vy=pd[i][1],
                            pref_vx=preferred[i][0],pref_vy=preferred[i][1],
                            safe_vx=v[0],safe_vy=v[1],cmd_cf_vx=cmd[0],cmd_cf_vy=cmd[1],
                            yaw_offset_deg=args.yaw_offsets[i],cmd_cf_vz=vz,motive_z=ps[i][2],
                            height_reference=height_refs[i],control_mode='VELOCITY_WORLD',
                            goal_cos=goal_cos,observed_vx=vx,observed_vy=vy,prev_cmd_cos=prev_cos))
                        fp.flush()
                        if now>=next_print:
                            print(f't={t:5.1f} CF{i+1} {label:14s} | '
                                  f'pref=({preferred[i][0]:+.3f},{preferred[i][1]:+.3f}) '
                                  f'safe=({v[0]:+.3f},{v[1]:+.3f}) '
                                  f'CF=({cmd[0]:+.3f},{cmd[1]:+.3f}) | '
                                  f'goal_cos={f(goal_cos)} prev_cos={f(prev_cos)} '
                                  f'err={errors[i]:.3f}m',flush=True)
                        previous[i]=(positions[i],v,stamp)
                    if now>=next_print: next_print=now+.5
                    last_frame=snap['frame']
                    # Deadline scheduling avoids accumulating an extra sleep
                    # after each cycle; do not catch up with command bursts.
                    next_command=max(next_command+DT,now+DT)
                    time.sleep(min(TRACKING_CHECK_PERIOD,max(0.,next_command-time.monotonic())))
            except KeyboardInterrupt:
                status='INTERRUPTED'
            except Exception as exc:
                status='ABORT: '+str(exc)
                print(status,file=sys.stderr,flush=True)
            finally:
                if attempted:
                    if not land_pair(cfs,low_level): status+='; LAND_REQUEST_FAILED'
    except KeyboardInterrupt:
        status='INTERRUPTED'
    except Exception as exc:
        status='ABORT: '+str(exc)
        print(status,file=sys.stderr,flush=True)
    finally:
        try:
            (out / 'status.txt').write_text(status + '\n', encoding='utf-8')
            print('Final status:', status, flush=True)
        finally:
            tracker.close()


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
    p.add_argument('--frame',choices=['old-y-up','z-up'],default='z-up')
    p.add_argument('--floor',type=float,default=0.)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--hover-only',action='store_true',help='Take off, calibrate, and land without swap')
    modes.add_argument('--velocity-hold-only',action='store_true',help='Exercise velocity control for 3s at initial goals, then request HLC landing')
    p.add_argument('--measured-speed-limit',type=positive,default=.25,help='Measured speed threshold (m/s): horizontal sustained 0.25s or immediate above 1.5x; vertical immediate')
    p.add_argument('--fly',action='store_true')
    p.add_argument('--strategy',choices=['orca','deadlock-right-bias'],default='orca')
    for k,v in {'height':.80,'speed1':.05,'speed2':.05,'max-speed':.08,'radius':.30,'emergency-distance':.55,'initial-min-separation':.85,'geofence':2.,'horizon':3.,'kp':.8,'kd':1.2,'goal-tolerance':.04,'arrival-speed':.02,'arrival-hold':1.,'duration':120.,'stall-window':4.,'stall-progress':.02,'stall-distance':.90,'stall-min-goal-distance':.25,'bias-angle':45.,'bias-timeout':15.,'acquire-timeout':10.,'mocap-age':.40}.items():
        p.add_argument('--'+k,type=positive,default=v)
    p.add_argument('--output',default='real_orca_2_results')
    a=p.parse_args()
    a.speeds=[a.speed1,a.speed2]
    a.forward_axes=None
    if a.frame!='z-up': p.error('Automatic heading requires Motive Streaming Up Axis Z')
    if not math.isfinite(a.floor): p.error('Invalid floor')
    if len(set(a.uris))!=2 or len(set(a.ids))!=2 or any(not u.startswith('radio://') for u in a.uris): p.error('Distinct radio URIs and rigid body IDs required')
    if max(a.speeds)>a.max_speed: p.error('Preferred speeds must be <= --max-speed')
    if not a.emergency_distance<2*a.radius<a.initial_min_separation: p.error('Require emergency distance < 2*radius < initial separation')
    if a.bias_angle>90: p.error('Right-bias angle must be <= 90 degrees')
    run(a)

if __name__=='__main__': main()
