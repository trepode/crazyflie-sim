"""
Rilevamento euristico di stalli e right-bias nel piano XY.

Indipendente da ORCA, Crazyflie, simulatore, tipo di navigazione e numero di
agenti. Le coppie da monitorare, i goal e i parametri vengono forniti da main.py.

Nota: uno scarso progresso verso il goal NON dimostra un deadlock matematico.
"""

from collections import deque
from dataclasses import dataclass
import math


def distance(a, b):
    """Euclidean distance 2D"""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def turn_right(velocity, degrees):
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    return (c * velocity[0] + s * velocity[1],
            -s * velocity[0] + c * velocity[1])


@dataclass(frozen=True)
class DeadlockConfig:
    """General parameters defined in main.py"""
    stall_window: float = 4.0
    stall_distance: float = 0.90
    stall_min_goal_distance: float = 0.25
    stall_progress: float = 0.02
    release_distance: float = 0.90
    recovery_window: float = 1.0
    recovery_progress: float = 0.04
    bias_timeout: float = 15.0
    cooldown: float = 2.0
    window_tolerance: float = 0.10

    def __post_init__(self):
        if self.stall_window <= 0 or self.recovery_window <= 0:
            raise ValueError('Le finestre temporali devono essere positive')
        if self.bias_timeout <= 0 or self.cooldown < 0:
            raise ValueError('Timeout e cooldown non validi')
        if self.window_tolerance < 0 or self.window_tolerance >= self.stall_window:
            raise ValueError('window_tolerance non valido')
        for name in ('stall_distance', 'stall_min_goal_distance',
                     'stall_progress', 'release_distance', 'recovery_progress'):
            if getattr(self, name) < 0:
                raise ValueError(f'{name} non puo\' essere negativo')
        if self.recovery_progress <= self.stall_progress:
            raise ValueError('recovery_progress deve superare stall_progress (isteresi)')


class PairDeadlockDetector:
    """
    Detects a deadlock for any pair and for variable goals as well.

    update() returns True as long as the right-bias is requested.
    """

    def __init__(self, pair, config=None):
        i, j = pair
        if i == j or min(i, j) < 0:
            raise ValueError('La coppia deve contenere due indici distinti >= 0')
        self.pair = (i, j)
        self.config = config if config is not None else DeadlockConfig()
        self.history = deque()
        self.recovery_history = deque()
        self.active = False
        self.activated_at = None
        self.activations = 0
        self.cooldown_until = float('-inf')
        self.last_event = None
        self._goal_signature = None
        self._last_t = None

    def reset(self):
        self.history.clear()
        self.recovery_history.clear()
        self.active = False
        self.activated_at = None
        self.cooldown_until = float('-inf')
        self.last_event = None
        self._goal_signature = None
        self._last_t = None

    def _deactivate(self, t, reason):
        self.active = False
        self.activated_at = None
        self.history.clear()
        self.recovery_history.clear()
        self.cooldown_until = t + self.config.cooldown
        self.last_event = reason

    @staticmethod
    def _keep_recent(history, t, window):
        while len(history) > 1 and t - history[0][0] > window:
            history.popleft()

    def update(self, t, positions, goals):
        """Aggiorna lo stato usando tempo (s), posizioni XY e goal XY correnti."""
        self.last_event = None
        if self._last_t is not None and t < self._last_t:
            raise ValueError('Il tempo deve essere monotono crescente')
        self._last_t = t

        i, j = self.pair
        signature = (tuple(goals[i][:2]), tuple(goals[j][:2]))
        if signature != self._goal_signature:
            was_active = self.active
            self.history.clear()
            self.recovery_history.clear()
            self.active = False
            self.activated_at = None
            self._goal_signature = signature
            if was_active:
                self.cooldown_until = t + self.config.cooldown
                self.last_event = 'goal_changed'

        errors = (distance(positions[i], goals[i]),
                  distance(positions[j], goals[j]))
        separation = distance(positions[i], positions[j])
        total_error = errors[0] + errors[1]
        cfg = self.config

        self.history.append((t, total_error))
        self._keep_recent(self.history, t, cfg.stall_window)

        if self.active:
            self.recovery_history.append((t, total_error))
            self._keep_recent(self.recovery_history, t, cfg.recovery_window)
            resumed = (
                len(self.recovery_history) >= 2
                and t - self.recovery_history[0][0]
                    >= cfg.recovery_window - min(cfg.window_tolerance, cfg.recovery_window * 0.5)
                and self.recovery_history[0][1] - total_error >= cfg.recovery_progress
            )
            if min(errors) <= cfg.stall_min_goal_distance:
                self._deactivate(t, 'released')
            elif separation > cfg.release_distance or resumed:
                self._deactivate(t, 'released')
            elif t - self.activated_at >= cfg.bias_timeout:
                self._deactivate(t, 'timeout')
            return self.active

        if t < self.cooldown_until:
            return False

        window_ready = (
            len(self.history) >= 2
            and t - self.history[0][0] >= cfg.stall_window - cfg.window_tolerance
        )
        if (
            window_ready
            and separation <= cfg.stall_distance
            and all(error > cfg.stall_min_goal_distance for error in errors)
            and self.history[0][1] - total_error < cfg.stall_progress
        ):
            self.active = True
            self.activated_at = t
            self.activations += 1
            self.recovery_history.clear()
            self.last_event = 'activated'

        return self.active
