"""ORCA 2D per lo scambio di posizioni tra Crazyflie.

Contiene in un unico modulo:
  - compute_orca_constraint(...): costruzione del semipiano ORCA per una coppia;
  - solve_orca(...): solver geometrico per tutti i vincoli di un drone.

Input di posizione e velocita' devono usare lo stesso sistema di riferimento.
``radius`` e' il raggio di un singolo drone; ``max_speed`` limita il modulo
 della velocita' calcolata.

Questo e' il solver geometrico originale dello script a quattro droni,
NON il solver incrementale RVO2. Non include pareti, fallback o vincoli
di accelerazione. Se non esiste una soluzione, solleva ORCA_INFEASIBLE.
"""

import math
from itertools import combinations

_EPS = 1e-12
_TOL = 1e-9


class OrcaInfeasibleError(ValueError):
    """Nessuna velocità soddisfa tutti i vincoli ORCA."""
    pass


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1])

def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1])

def _scale(v, k):
    return (v[0] * k, v[1] * k)

def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1]

def _det(a, b):
    return a[0] * b[1] - a[1] * b[0]

def _norm(v):
    return math.hypot(v[0], v[1])


def compute_orca_constraint(p_a, v_a, p_b, v_b, radius, time_horizon, dt):
    """Calcola la retta ORCA causata da B nei confronti di A.

    ``radius`` e' il raggio di CIASCUN drone, non il raggio combinato.
    Restituisce (line_point, line_direction, u), ognuno una coppia (x, y).
    Il vettore u e' la correzione minima della velocita' relativa; A assume
    il 50% della correzione, supponendo che anche B esegua ORCA.

    Regione ammissibile: det(line_direction, v - line_point) >= 0.
    """
    if radius <= 0.0 or time_horizon <= 0.0 or dt <= 0.0:
        raise ValueError("radius, time_horizon e dt devono essere positivi")

    relative_position = _sub(p_b, p_a)  # B - A
    relative_velocity = _sub(v_a, v_b)  # A - B
    dist_sq = _dot(relative_position, relative_position)
    combined_radius = 2.0 * radius
    combined_radius_sq = combined_radius * combined_radius

    if dist_sq > combined_radius_sq:
        # Non sono attualmente sovrapposti: costruisci il velocity obstacle
        # con orizzonte temporale tau.
        inv_tau = 1.0 / time_horizon
        w = _sub(relative_velocity, _scale(relative_position, inv_tau))
        w_sq = _dot(w, w)
        projection = _dot(w, relative_position)

        if projection < 0.0 and projection * projection > combined_radius_sq * w_sq:
            # Proiezione sul semicerchio di cutoff del velocity obstacle.
            w_len = _norm(w)
            if w_len < _EPS:
                # Normalmente irraggiungibile in questo ramo per la condizione
                # stretta, ma evitiamo la divisione per zero.
                unit_w = (-relative_position[0] / math.sqrt(dist_sq),
                          -relative_position[1] / math.sqrt(dist_sq))
            else:
                unit_w = _scale(w, 1.0 / w_len)
            line_direction = (unit_w[1], -unit_w[0])
            u = _scale(unit_w, combined_radius * inv_tau - w_len)
        else:
            # Proiezione su una delle due tangenti del cono VO.
            leg = math.sqrt(max(0.0, dist_sq - combined_radius_sq))
            if _det(relative_position, w) > 0.0:
                line_direction = (
                    (relative_position[0] * leg - relative_position[1] * combined_radius) / dist_sq,
                    (relative_position[0] * combined_radius + relative_position[1] * leg) / dist_sq,
                )
            else:
                line_direction = (
                    -(relative_position[0] * leg + relative_position[1] * combined_radius) / dist_sq,
                    -(-relative_position[0] * combined_radius + relative_position[1] * leg) / dist_sq,
                )
            projection_on_line = _dot(relative_velocity, line_direction)
            u = _sub(_scale(line_direction, projection_on_line), relative_velocity)
    else:
        # Collisione/sovrapposizione gia' presente: il time step definisce
        # la velocita' relativa necessaria per separarsi.
        inv_dt = 1.0 / dt
        w = _sub(relative_velocity, _scale(relative_position, inv_dt))
        w_len = _norm(w)
        if w_len < _EPS:
            if dist_sq > _EPS:
                rlen = math.sqrt(dist_sq)
                unit_w = (-relative_position[0] / rlen,
                          -relative_position[1] / rlen)
            else:
                # Agenti nella stessa identica posizione: direzione arbitraria;
                # situazione da evitare gia' a monte con un safety stop.
                unit_w = (1.0, 0.0)
        else:
            unit_w = _scale(w, 1.0 / w_len)
        line_direction = (unit_w[1], -unit_w[0])
        u = _scale(unit_w, combined_radius * inv_dt - w_len)

    line_point = _add(v_a, _scale(u, 0.5))
    return line_point, line_direction, u


def norm(v):
    return math.hypot(*v)

def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def solve_orca(preferred, constraints, max_speed):
    """
    Find the velocity closest to preferred subject to:
    - all ORCA half-plane constraints
    - maximum speed

    Simplified 2D multi-constraint solver.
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
        lines.append((point, d, normal, dot(normal, point)))

    def feasible(v):
        return norm(v) <= max_speed + tol and all(
            dot(n, v) >= c - tol for _, _, n, c in lines
        )

    pref_length = norm(preferred)

    if pref_length <= max_speed:
        initial = preferred
    else:
        initial = (
            preferred[0] * max_speed / pref_length,
            preferred[1] * max_speed / pref_length
        )

    candidates = [initial, (0.0, 0.0)]

    for point, direction, _, _ in lines:
        b = dot(point, direction)
        discriminant = b * b + max_speed ** 2 - dot(point, point)

        if discriminant < -tol:
            continue

        root = math.sqrt(max(0.0, discriminant))
        low, high = -b - root, -b + root

        target_t = dot(
            (preferred[0] - point[0], preferred[1] - point[1]),
            direction
        )

        for t in (clamp(target_t, low, high), low, high):
            candidates.append((
                point[0] + t * direction[0],
                point[1] + t * direction[1]
            ))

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

    return min(
        valid,
        key=lambda v: (
            (v[0] - preferred[0]) ** 2 +
            (v[1] - preferred[1]) ** 2
        )
    )
    

def solve_swarm_orca_adaptive(
    positions,
    velocities,
    preferred_velocities,
    radius,
    time_horizon,
    dt,
    max_speeds,
    min_time_horizon=0.5,
    reduction_factor=0.8
):
    """
    Calcola le velocità ORCA per tutti i droni.

    Se anche un solo drone risulta infeasible,
    riduce il time horizon e ricalcola TUTTI i vincoli.

    Tutti i droni utilizzano lo stesso time horizon,
    mantenendo la reciprocità delle manovre.
    """

    n = len(positions)

    if not (
        len(velocities) == n
        and len(preferred_velocities) == n
        and len(max_speeds) == n
    ):
        raise ValueError("Mismatch nel numero di droni")

    if not 0 < reduction_factor < 1:
        raise ValueError("reduction_factor deve essere tra 0 e 1")

    if min_time_horizon <= 0 or time_horizon < min_time_horizon:
        raise ValueError("Time horizon non valido")

    tau = time_horizon

    while True:

        try:
            new_velocities = []

            # Calcolo ORCA per ogni drone
            for i in range(n):

                constraints = []

                # Vincoli rispetto a tutti gli altri droni
                for j in range(n):

                    if i == j:
                        continue

                    line_point, line_direction, u = (
                        compute_orca_constraint(
                            positions[i],
                            velocities[i],
                            positions[j],
                            velocities[j],
                            radius,
                            tau,
                            dt
                        )
                    )

                    constraints.append(
                        (line_point, line_direction)
                    )

                # Risoluzione dei vincoli
                velocity = solve_orca(
                    preferred_velocities[i],
                    constraints,
                    max_speeds[i]
                )

                new_velocities.append(velocity)

            # Tutti i droni hanno una soluzione
            return new_velocities, tau

        except OrcaInfeasibleError:

            new_tau = max(
                min_time_horizon,
                tau * reduction_factor
            )

            # Non è possibile ridurre ulteriormente
            if new_tau >= tau:
                raise OrcaInfeasibleError(
                    "ORCA_INFEASIBLE anche con tau minimo"
                )

            print(
                f"ORCA infeasible: tau={tau:.3f}s "
                f"-> retry tau={new_tau:.3f}s"
            )

            tau = new_tau
