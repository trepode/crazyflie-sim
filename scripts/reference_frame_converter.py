"""Z-up NatNet -> shared Crazyflie navigation frame. No motor commands.
All quaternions are active body-to-world rotations, xyzw. Positions in metres.
Calibrate on the ground using a known physical heading. Never recalibrate in flight.
"""
import numpy as np
from scipy.spatial.transform import Rotation

import warnings

warnings.filterwarnings(
    "ignore",
    message=r"Using legacy TYPE_.*",
    category=DeprecationWarning
)


def vector(x):
    a = np.asarray(x, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError('Invalid 3-vector')
    return a


def rotation(q):
    a = np.asarray(q, dtype=float)
    if a.shape != (4,) or not np.isfinite(a).all() or not .9 <= np.linalg.norm(a) <= 1.1:
        raise ValueError('Invalid xyzw quaternion')
    return Rotation.from_quat(a)


class ReferenceFrameConverter:
    def __init__(self, yaw_deg=0., motive_origin=(0,0,0), cf_origin=(0,0,0)):
        # Both global frames must already be Z-up, right-handed and metric.
        self.world = Rotation.from_euler('z', yaw_deg, degrees=True)
        self.motive_origin = vector(motive_origin)
        self.cf_origin = vector(cf_origin)
        self.body = {}

    def position(self, p):
        return self.world.apply(vector(p)-self.motive_origin)+self.cf_origin

    def velocity(self, v):
        return self.world.apply(vector(v))

    def inverse_velocity(self, v):
        return self.world.inv().apply(vector(v))

    def calibrate_body(self, rb_id, quaternions, expected_yaw_deg=0., max_spread_deg=2.):
        """Drone stationary, level, pointing along known heading in shared world."""
        samples = [self.world*rotation(q) for q in quaternions]
        if len(samples) < 20:
            raise ValueError('Need at least 20 distinct tracked frames')
        rs = Rotation.concatenate(samples)
        mean = rs.mean()
        spread = float(np.degrees((mean.inv()*rs).magnitude()).max())
        if spread > max_spread_deg:
            raise ValueError(f'Unstable orientation: {spread:.2f} deg')
        expected = Rotation.from_euler('z', expected_yaw_deg, degrees=True)
        self.body[rb_id] = mean.inv()*expected
        return spread

    def pose(self, rb_id, p, q):
        if rb_id not in self.body:
            raise RuntimeError(f'Rigid body {rb_id} not calibrated')
        return self.position(p), (self.world*rotation(q)*self.body[rb_id]).as_quat()

    def snapshot(self, tracker, ids, max_age=.2):
        """Requires orientation field in the atomic tracker snapshot (see instructions)."""
        import time
        s = tracker.get_tracking_snapshot(ids)
        now = time.monotonic()
        if s['received_at'] is None or now-s['received_at'] > max_age:
            raise RuntimeError('Stale NatNet frame')
        output = {}
        for i in ids:
            b = s['bodies'].get(i)
            if not b or b['tracked'] is not True or b['position'] is None:
                raise RuntimeError(f'Invalid tracking for {i}')
            last = s['last_valid_at'].get(i)
            if last is None or now-last > max_age:
                raise RuntimeError(f'Stale rigid body {i}')
            output[i] = self.pose(i, b['position'], b['orientation'])
        return s['frame'], s['received_at'], output


def fit_horizontal_rotation(motive_deltas, reference_deltas, max_error_deg=15.):
    """Estimate yaw from paired planar displacement directions.
    Reference directions must be independently known. Command directions alone
    are only a diagnostic if localization and attitude are already validated.
    Reject weak, vertical, collinear or inconsistent samples.
    """
    a, b = np.asarray(motive_deltas,float), np.asarray(reference_deltas,float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or len(a)<2 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('Need paired finite 3D deltas')
    for x in (a,b):
        horizontal = np.linalg.norm(x[:,:2],axis=1)
        if np.any(horizontal < .04) or np.any(np.abs(x[:,2]) > .3*horizontal):
            raise ValueError('Insufficient horizontal motion or excessive vertical drift')
    a = a[:,:2]/np.linalg.norm(a[:,:2],axis=1)[:,None]
    b = b[:,:2]/np.linalg.norm(b[:,:2],axis=1)[:,None]
    if min(np.linalg.svd(a,compute_uv=False)[-1],np.linalg.svd(b,compute_uv=False)[-1]) < .5:
        raise ValueError('Need two independent horizontal axes')
    angles = np.arctan2(a[:,0]*b[:,1]-a[:,1]*b[:,0], np.sum(a*b,axis=1))
    yaw = np.arctan2(np.sin(angles).sum(),np.cos(angles).sum())
    errors = np.degrees(np.abs(np.arctan2(np.sin(angles-yaw),np.cos(angles-yaw))))
    if errors.max() > max_error_deg:
        raise ValueError(f'Inconsistent axis mapping: max residual {errors.max():.1f} deg')
    return float(np.degrees(yaw)), float(errors.max())


def self_test():
    c=ReferenceFrameConverter(37, (1,2,0), (0,0,0))
    correction=Rotation.from_matrix([[-1,0,0],[0,0,1],[0,1,0]])
    for i,body in [(1,correction),(2,Rotation.from_euler('x',90,degrees=True))]:
        expected=Rotation.from_euler('z',20,degrees=True)
        raw=(c.world.inv()*expected*body.inv()).as_quat()
        c.calibrate_body(i,[raw,-raw]*10,20)
        for target in [expected,Rotation.from_euler('xyz',[10,20,-30],degrees=True)]:
            q=(c.world.inv()*target*body.inv()).as_quat()
            p, q2=c.pose(i,(1,2,0),q)
            assert np.allclose(p,0)
            assert (target.inv()*rotation(q2)).magnitude()<1e-10
    ref=np.array([[.12,0,0],[-.12,0,0],[0,.12,0],[0,-.12,0]])
    yaw,err=fit_horizontal_rotation(c.world.inv().apply(ref),ref)
    assert abs(yaw-37)<1e-9 and err<1e-9
    assert np.allclose(c.inverse_velocity(c.velocity([1,2,3])),[1,2,3])
    try:
        fit_horizontal_rotation(ref,ref*np.array([1,-1,1]))
    except ValueError:
        pass
    else:
        raise AssertionError('Reflection accepted')
    print('Synthetic tests passed: two body frames, world rotation, translation, inverse velocity, reflection rejection')

if __name__=='__main__':
    self_test()
