#!/usr/bin/env python3
"""Two real Crazyflie swap using Motive/NatNet, PD and ORCA.
Full-pose EKF fusion after takeoff, with automatic per-session local-frame alignment.
Requires verified onboard localization and calibrated rigid-body axes/origins.
No in-flight estimator reset or change of world origin.
Requires the lab's natnet_tracker.py (get_tracking_snapshot) and orca_lib.py.
HLC takeoff/go_to/land, as in the previously working real experiment.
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
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from natnet_tracker import NatNetTracker
from orca_lib import compute_orca_constraint

DT = 0.30
COMMAND_DURATION = 0.25
TAKEOFF_TIME = 3.0
LANDING_TIME = 3.0
TRACKING_CHECK_PERIOD = 0.05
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
    def __init__(self, position, stamp):
        self.position = position
        self.stamp = stamp
        self.velocity = (0., 0.)

    def update(self, position, stamp):
        dt = stamp - self.stamp
        if dt <= 0:
            return self.velocity
        raw = tuple((a-b)/dt for a,b in zip(position,self.position))
        if not all(math.isfinite(x) for x in raw) or norm(raw) > 2.0:
            raise RuntimeError('Invalid Motive velocity')
        alpha = 0.25
        self.velocity = tuple(alpha*a+(1-alpha)*b for a,b in zip(raw,self.velocity))
        self.position, self.stamp = position, stamp
        return self.velocity


def to_cf_frame(v, yaw_offset_deg):
    # yaw_offset = angle of the CF world +X measured CCW from Motive +X.
    # Convert Motive vector into that CF's world axes: R(-theta).
    a=math.radians(yaw_offset_deg)
    c,s=math.cos(a),math.sin(a)
    return (c*v[0]+s*v[1], -s*v[0]+c*v[1])


# Pose and estimator integration. Quaternions use (x,y,z,w).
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
    x,y,z,w=qnorm(q)
    return math.degrees(math.atan2(2*(w*z+x*y),1-2*(y*y+z*z)))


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
    print('EKF selected (no reset)',flush=True)


class FrameAlignment:
    # Keep the existing local EKF frame; anchor at hover to avoid pose jumps.
    # ORCA remains in the common Motive world; each CF receives transformed poses.
    def __init__(self, p,q,state):
        self.theta=wrap_deg(yaw_deg(q)-state[3])
        self.m0=p[:2]; self.c0=state[:2]
        self.anchor_m=tuple(p); self.anchor_ekf=tuple(state[:3])
        if abs(p[2]-state[2])>.12:
            raise RuntimeError('Motive/EKF altitude mismatch; check floor')

    def pose(self,p,q):
        d=to_cf_frame((p[0]-self.m0[0],p[1]-self.m0[1]),self.theta)
        xyz=(self.c0[0]+d[0],self.c0[1]+d[1],p[2])
        return xyz,qnorm(qmul(qyaw(-self.theta),q))


class PoseStream:
    # Poll snapshots at 30 Hz, independent of HLC navigation (3.3 Hz).
    def __init__(self,tracker,cfs,args,alignments,estimates,pose_log):
        self.tracker=tracker; self.cfs=cfs; self.args=args
        self.alignments=alignments; self.estimates=estimates
        self.pose_log=pose_log; self.sent_pairs=0; self.t0=time.monotonic()
        self.stop_event=threading.Event(); self.lock=threading.Lock()
        self.last=None; self.fault=None; self.frame=-1
        self.thread=threading.Thread(target=self.loop,daemon=True)

    def start(self): self.thread.start()

    def loop(self):
        try:
            while not self.stop_event.is_set():
                snap=self.tracker.get_tracking_snapshot(self.args.ids)
                health,reason=tracking_health(snap,self.args.ids,time.monotonic(),self.args.mocap_age)
                if health=='LOST': raise RuntimeError(reason)
                if health=='OK' and snap['frame']!=self.frame:
                    poses=pose_pair(snap,self.args)
                    targets=[a.pose(p,q) for a,(p,q) in zip(self.alignments,poses)]
                    # Reject grossly inconsistent measurements rather than abruptly relocating the EKF.
                    records=[]
                    faults=[]
                    sample_rows=[]
                    for i,((p,q),(xyz,ql),tel,a) in enumerate(zip(poses,targets,self.estimates,self.alignments)):
                        state,stamp=tel.read()
                        ep=math.dist(xyz,state[:3]); ey=abs(wrap_deg(yaw_deg(ql)-state[3]))
                        delta_m=math.dist(p,a.anchor_m)
                        delta_ekf=math.dist(state[:3],a.anchor_ekf)
                        bad=ep>.30 or ey>35
                        if bad:
                            faults.append(f'CF{i+1}: pose mismatch {ep:.3f}m/{ey:.1f}deg')
                        records.append(dict(motive_yaw=yaw_deg(q),ekf_yaw=state[3],frame_offset=a.theta,ekf_position_error=ep,ekf_yaw_error=ey))
                        sample_rows.append(dict(t=time.monotonic()-self.t0,frame=snap['frame'],drone=f'CF{i+1}',rb_id=self.args.ids[i],sent_pairs_before=self.sent_pairs,
                            motive_x=p[0],motive_y=p[1],motive_z=p[2],target_x=xyz[0],target_y=xyz[1],target_z=xyz[2],ekf_x=state[0],ekf_y=state[1],ekf_z=state[2],
                            anchor_m_x=a.anchor_m[0],anchor_m_y=a.anchor_m[1],anchor_m_z=a.anchor_m[2],anchor_ekf_x=a.anchor_ekf[0],anchor_ekf_y=a.anchor_ekf[1],anchor_ekf_z=a.anchor_ekf[2],
                            motive_delta=delta_m,ekf_delta=delta_ekf,position_error=ep,yaw_error=ey,motive_yaw=yaw_deg(q),target_yaw=yaw_deg(ql),ekf_yaw=state[3],frame_offset=a.theta,
                            qx=ql[0],qy=ql[1],qz=ql[2],qw=ql[3],sample_skew=stamp-snap['received_at'],decision='REJECT' if bad else 'CHECK_OK'))
                    # Record both drones BEFORE transmission, including the rejected pair.
                    for row in sample_rows:
                        if faults and row['decision']=='CHECK_OK': row['decision']='PAIR_REJECT'
                        self.pose_log.writerow(row)
                    if faults:
                        for row in sample_rows:
                            print('POSE_CHECK',row['drone'], 'sent_pairs_before=',row['sent_pairs_before'],
                                  'Motive=',tuple(round(row['motive_'+k],3) for k in 'xyz'),
                                  'Target=',tuple(round(row['target_'+k],3) for k in 'xyz'),
                                  'EKF=',tuple(round(row['ekf_'+k],3) for k in 'xyz'),
                                  f"delta_m={row['motive_delta']:.3f} delta_ekf={row['ekf_delta']:.3f}",flush=True)
                        raise RuntimeError('; '.join(faults))
                    for cf,(xyz,q) in zip(self.cfs,targets):
                        cf.extpos.send_extpose(*xyz,*q)
                    self.sent_pairs+=1
                    with self.lock:
                        self.last=(time.monotonic(),records)
                    self.frame=snap['frame']
                self.stop_event.wait(1/30)
        except Exception as exc:
            with self.lock: self.fault=str(exc)
            print('POSE_STREAM_ABORT:',exc,file=sys.stderr,flush=True)

    def read(self):
        with self.lock: last,fault=self.last,self.fault
        if fault: raise RuntimeError('Pose stream: '+fault)
        if last is None or time.monotonic()-last[0]>self.args.mocap_age:
            raise RuntimeError('External pose stream missing/stale')
        return last[1]

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=1.)


def acquire_alignment(tracker,args,estimates):
    # At hover, estimate local yaw offset from simultaneous (host-received) samples.
    # A few consistent frames, not a new ground-convergence criterion.
    deadline=time.monotonic()+args.acquire_timeout
    history=deque(maxlen=6); frame=-1; last_reason="No fresh pose"
    while time.monotonic()<deadline:
        snap=tracker.get_tracking_snapshot(args.ids)
        if snap['frame']!=frame:
            frame=snap['frame']
            try:
                poses=pose_pair(snap,args)
                timed=[e.read() for e in estimates]
                if any(abs(t-snap['received_at'])>.15 for _,t in timed):
                    raise RuntimeError('Unsynchronized host samples')
                states=[s for s,_ in timed]
                aa=[FrameAlignment(p,q,s) for (p,q),s in zip(poses,states)]
                if not args.bench_pose and any(abs(p[2]-args.height)>.20 for p,_ in poses):
                    raise RuntimeError('Unexpected hover altitude')
                if distance(poses[0][0],poses[1][0])<args.initial_min_separation:
                    raise RuntimeError('Initial separation too small')
                history.append((aa,poses))
                if len(history)==history.maxlen:
                    if all(abs(wrap_deg(h[0][i].theta-aa[i].theta))<8 and math.dist(h[1][i][0],poses[i][0])<.06 for h in history for i in range(2)):
                        for i,a in enumerate(aa,1):
                            print(f'CF{i}: automatic frame offset {a.theta:+.2f} deg | anchor Motive={a.anchor_m} EKF={a.anchor_ekf}',flush=True)
                        return aa
            except (RuntimeError,ValueError) as exc:
                last_reason=str(exc)
                history.clear()
        time.sleep(.06)
    raise RuntimeError('Motive/EKF alignment timeout in hover: '+last_reason)


def verify_fusion(stream,timeout=4.):
    deadline=time.monotonic()+timeout; good_since=None
    while time.monotonic()<deadline:
        try: data=stream.read()
        except RuntimeError:
            if stream.fault: raise
            good_since=None; time.sleep(.05); continue
        if all(d['ekf_position_error']<.12 and d['ekf_yaw_error']<12 for d in data):
            if good_since is None: good_since=time.monotonic()
            if time.monotonic()-good_since>.6:
                print('MOTIVE_EKF_READY',flush=True); return
        else: good_since=None
        time.sleep(.05)
    raise RuntimeError('Motive/EKF fusion agreement timeout')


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


def send_cmd(cf, v):
    # v is already expressed in this Crazyflie's world frame.
    cf.high_level_commander.go_to(
        x=v[0]*COMMAND_DURATION, y=v[1]*COMMAND_DURATION,
        z=0.0, yaw=0.0, duration_s=COMMAND_DURATION, relative=True)


def land_pair(cfs):
    # Same timed HLC sequence as the user's previously working experiment.
    # This is a best-effort request, NOT a physical touchdown confirmation.
    print('LANDING: requesting LAND for both Crazyflie', flush=True)
    requested=[]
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
    return len(requested)==len(cfs)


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
    'cmd_dx',
    'cmd_dy',
    'goal_cos',
    'observed_vx',
    'observed_vy',
    'prev_cmd_cos',
    'motive_yaw', 'ekf_yaw', 'frame_offset', 'ekf_position_error', 'ekf_yaw_error',
)


POSE_FIELDS = ('t', 'frame', 'drone', 'rb_id', 'sent_pairs_before', 'motive_x', 'motive_y', 'motive_z', 'target_x', 'target_y', 'target_z', 'ekf_x', 'ekf_y', 'ekf_z', 'anchor_m_x', 'anchor_m_y', 'anchor_m_z', 'anchor_ekf_x', 'anchor_ekf_y', 'anchor_ekf_z', 'motive_delta', 'ekf_delta', 'position_error', 'yaw_error', 'motive_yaw', 'target_yaw', 'ekf_yaw', 'frame_offset', 'qx', 'qy', 'qz', 'qw', 'sample_skew', 'decision')

class PoseLog:
    def __init__(self, path):
        self.fp=path.open('w',newline='',encoding='utf-8')
        self.writer=csv.DictWriter(self.fp,fieldnames=POSE_FIELDS)
        self.writer.writeheader(); self.fp.flush()
    def writerow(self,row):
        self.writer.writerow(row); self.fp.flush()
    def close(self): self.fp.close()


def run(args):
    if not args.fly and not args.bench_pose:
        print('No flight. Use --fly to start the experiment.',flush=True)
        return
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    # Start a fresh log even if takeoff fails or no navigation commands are sent.
    pose_log=PoseLog(out / 'poses.csv')
    with contextlib.ExitStack() as stack:
        stack.callback(pose_log.close)
        fp=stack.enter_context((out / 'commands.csv').open('w', newline='', encoding='utf-8'))
        writer = csv.DictWriter(fp, fieldnames=COMMAND_FIELDS)
        writer.writeheader()
        fp.flush()
        (out / 'status.txt').write_text('RUNNING\n', encoding='utf-8')
        print('CSV:', (out / 'commands.csv').resolve(), flush=True)
        try:
            run_experiment(args, writer, fp, out, pose_log)
        except BaseException as exc:
            # Preserve an already recorded final status if cleanup alone fails.
            status_path = out / 'status.txt'
            if status_path.read_text(encoding='utf-8').strip() == 'RUNNING':
                status_path.write_text('ABORT: ' + str(exc) + '\n', encoding='utf-8')
            raise


def run_experiment(args, writer, fp, out, pose_log):
    status='NOT_STARTED'
    tracker=PoseTracker(server_ip=args.host,local_ip=args.local_ip,
                          use_multicast=args.multicast)
    try:
        # Open NatNet before flight, but NEVER require valid rigid bodies on ground.
        tracker.connect()
        tracker.start_async()
        print('NatNet connected; no ground tracking required',flush=True)
        for i,(uri,rb) in enumerate(zip(args.uris,args.ids),1):
            print(f'CF{i}: URI={uri} | Motive RB={rb}',flush=True)
        cflib.crtp.init_drivers(enable_debug_driver=False)
        with contextlib.ExitStack() as stack:
            scfs=[stack.enter_context(SyncCrazyflie(uri,cf=Crazyflie(rw_cache='./cache'))) for uri in args.uris]
            cfs=[s.cf for s in scfs]
            attempted=False
            estimates=[]; stream=None
            try:
                for scf in scfs: setup_estimator(scf)
                for i,cf in enumerate(cfs,1):
                    estimates.append(Estimate(cf,i))
                deadline=time.monotonic()+6.
                while True:
                    try:
                        for e in estimates: e.read()
                        break
                    except RuntimeError:
                        if time.monotonic()>=deadline: raise
                        time.sleep(.05)
                if args.bench_pose:
                    print('BENCH: keep both drones disarmed, stationary, tracked, on a stable support. No flight commands.',flush=True)
                else:
                    for cf in cfs:
                        cf.supervisor.send_arming_request(True)
                    time.sleep(1.0)
                    attempted=True
                    print('TAKEOFF',flush=True)
                    for cf in cfs:
                        cf.high_level_commander.takeoff(absolute_height_m=args.height,
                                                        duration_s=TAKEOFF_TIME,yaw=None)
                    time.sleep(TAKEOFF_TIME+0.5)
                    print('WAIT_MOTIVE_AFTER_TAKEOFF',flush=True)
                alignments=acquire_alignment(tracker,args,estimates)
                stream=PoseStream(tracker,cfs,args,alignments,estimates,pose_log)
                stream.start()
                verify_fusion(stream)
                if args.bench_pose:
                    end=time.monotonic()+5.
                    while time.monotonic()<end:
                        stream.read(); time.sleep(.05)
                    status='BENCH_POSE_OK'; return
                if args.hover_only:
                    status='HOVER_ONLY_EKF_READY'
                    return
                pair,first_frame=first_valid_pair_after_takeoff(tracker,args.ids,args.acquire_timeout)
                starts=[transform(p,args) for p in pair]
                if not all(math.isfinite(x) for p in starts for x in p):
                    raise RuntimeError('Invalid initial Motive position')
                if distance(*starts)<args.initial_min_separation:
                    raise RuntimeError('Initial separation too small')
                if any(abs(p[2]-args.height)>0.20 for p in starts):
                    raise RuntimeError('Unexpected Motive altitude: check floor and tracking')
                starts_xy=[p[:2] for p in starts]
                goals=starts_xy[::-1]
                if distance(*starts_xy)+args.goal_tolerance>=args.geofence:
                    raise RuntimeError('Goal outside/too close to radial geofence; reposition drones')
                print('Starts:',starts,'Goals:',goals,flush=True)
                detector=PairDeadlockDetector((0,1),args)
                last_frame=first_frame
                estimators=None
                arrival=None
                t0=time.monotonic()
                next_command=t0
                previous=[None,None]
                status='TIMEOUT'
                while True:
                    now=time.monotonic(); t=now-t0
                    if t>=args.duration: break
                    fusion=stream.read()
                    snap=tracker.get_tracking_snapshot(args.ids)
                    health,reason=tracking_health(snap,args.ids,now,timeout=args.mocap_age)
                    if health=='LOST':
                        status='TRACKING_LOST: '+reason; break
                    if health!='OK' or snap['frame']<=last_frame or now<next_command:
                        time.sleep(TRACKING_CHECK_PERIOD); continue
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
                    if estimators is None:
                        estimators=[VelocityEstimator(p,stamp) for p in positions]
                        last_frame=snap['frame']
                        time.sleep(TRACKING_CHECK_PERIOD); continue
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
                    if arrived:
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
                        time.sleep(TRACKING_CHECK_PERIOD); continue
                    fusion=stream.read()
                    for i,cf in enumerate(cfs):
                        v=safe[i]
                        cmd=to_cf_frame(v,alignments[i].theta)
                        label=source_label(pd[i],preferred[i],v)
                        goal_vector=tuple(g-p for g,p in zip(goals[i],positions[i]))
                        goal_cos=direction_cos(v,goal_vector)
                        vx,vy,prev_cos=observed[i]
                        def f(x): return '-' if x is None else f'{x:+.2f}'
                        # Log only after the host API call returns successfully.
                        # This is not confirmation that the aircraft executed it.
                        send_cmd(cf,cmd)
                        writer.writerow(dict(t=round(time.monotonic()-t0,4),drone=f'CF{i+1}',
                            rb_id=args.ids[i],source=label,bias=int(bias),frame=snap['frame'],
                            x=positions[i][0],y=positions[i][1],goal_x=goals[i][0],goal_y=goals[i][1],
                            goal_distance=errors[i],separation=sep,
                            pd_vx=pd[i][0],pd_vy=pd[i][1],
                            pref_vx=preferred[i][0],pref_vy=preferred[i][1],
                            safe_vx=v[0],safe_vy=v[1],cmd_cf_vx=cmd[0],cmd_cf_vy=cmd[1],
                            cmd_dx=cmd[0]*COMMAND_DURATION,cmd_dy=cmd[1]*COMMAND_DURATION,
                            goal_cos=goal_cos,observed_vx=vx,observed_vy=vy,prev_cmd_cos=prev_cos,**fusion[i]))
                        fp.flush()
                        print(f't={t:5.1f} CF{i+1} {label:14s} | '
                              f'pref=({preferred[i][0]:+.3f},{preferred[i][1]:+.3f}) '
                              f'safe=({v[0]:+.3f},{v[1]:+.3f}) '
                              f'CF=({cmd[0]:+.3f},{cmd[1]:+.3f}) | '
                              f'goal_cos={f(goal_cos)} prev_cos={f(prev_cos)} '
                              f'err={errors[i]:.3f}m',flush=True)
                        previous[i]=(positions[i],v,stamp)
                    last_frame=snap['frame']; next_command=time.monotonic()+DT
                    time.sleep(TRACKING_CHECK_PERIOD)
            except KeyboardInterrupt:
                status='INTERRUPTED'
            except Exception as exc:
                status='ABORT: '+str(exc)
                print(status,file=sys.stderr,flush=True)
            finally:
                try:
                    if attempted:
                        if not land_pair(cfs): status+='; LAND_REQUEST_FAILED'
                finally:
                    if stream is not None: stream.close()
                    for e in estimates:
                        try: e.close()
                        except Exception as exc: print('Log stop:',exc,file=sys.stderr)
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
    p.add_argument('--frame',choices=['z-up'],default='z-up')
    p.add_argument('--floor',type=float,default=0.)
    p.add_argument('--rb-yaw1',type=float,default=0.,help='Fixed CF1 physical +X angle in rigid-body axes, CCW degrees')
    p.add_argument('--rb-yaw2',type=float,default=0.,help='Fixed CF2 physical +X angle in rigid-body axes, CCW degrees')
    p.add_argument('--fly',action='store_true')
    p.add_argument('--bench-pose',action='store_true',help='Disarmed pose-fusion check; both rigid bodies must be tracked on a stable support')
    p.add_argument('--hover-only',action='store_true',help='Takeoff, align and check pose fusion, then LAND without ORCA motion')
    p.add_argument('--strategy',choices=['orca','deadlock-right-bias'],default='orca')
    for k,v in {'height':.50,'speed1':.10,'speed2':.10,'max-speed':.15,'radius':.30,'emergency-distance':.55,'initial-min-separation':.85,'geofence':2.,'horizon':3.,'kp':.8,'kd':1.2,'goal-tolerance':.04,'arrival-speed':.02,'arrival-hold':1.,'duration':120.,'stall-window':4.,'stall-progress':.02,'stall-distance':.90,'stall-min-goal-distance':.25,'bias-angle':45.,'bias-timeout':15.,'acquire-timeout':10.,'mocap-age':.40}.items():
        p.add_argument('--'+k,type=positive,default=v)
    p.add_argument('--output',default='real_orca_2_results')
    a=p.parse_args()
    if a.bench_pose and (a.fly or a.hover_only): p.error('--bench-pose cannot be combined with flight flags')
    a.speeds=[a.speed1,a.speed2]
    a.mount_yaws=[a.rb_yaw1,a.rb_yaw2]
    if not all(math.isfinite(x) for x in a.mount_yaws): p.error('Invalid rigid-body mounting angles')
    if not math.isfinite(a.floor): p.error('Invalid floor')
    if len(set(a.uris))!=2 or len(set(a.ids))!=2 or any(not u.startswith('radio://') for u in a.uris): p.error('Distinct radio URIs and rigid body IDs required')
    if max(a.speeds)>a.max_speed: p.error('Preferred speeds must be <= --max-speed')
    if not a.emergency_distance<2*a.radius<a.initial_min_separation: p.error('Require emergency distance < 2*radius < initial separation')
    if a.bias_angle>90: p.error('Right-bias angle must be <= 90 degrees')
    run(a)

if __name__=='__main__': main()
