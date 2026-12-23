import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import es_ekf
from data.utils import from_mat, to_mat, to_own_frame
from rotations import Quaternion, rpy_jacobian


def small_rotation(phi):
    return Quaternion(axis_angle=np.asarray(phi, dtype=float))


def rotation_vector(q):
    """Rotation vector of a quaternion close to the identity."""
    q = q.to_numpy()
    return 2 * q[1:] * np.sign(q[0])


def test_motion_jacobian_matches_numerical_derivative():
    delta_t = 0.005
    p, v = np.array([10.0, -4.0, 1.0]), np.array([8.0, 3.0, -0.2])
    q = Quaternion(euler=[0.08, -0.05, 1.7])
    specific_force, turn_rate = np.array([-0.5, 3.4, 9.5]), np.array([0.2, -0.3, 0.9])

    def step(error):
        """Propagate the state after injecting an error the way measurement_update does."""
        q_0 = q.quat_mult_right(small_rotation(error[6:]), out="Quaternion")
        acc = q_0.to_mat() @ specific_force + es_ekf.G
        q_1 = q_0.quat_mult_left(small_rotation(turn_rate * delta_t), out="Quaternion")
        v_0 = v + error[3:6]
        return p + error[:3] + delta_t * v_0, v_0 + delta_t * acc, q_1

    p_ref, v_ref, q_ref = step(np.zeros(9))
    q_ref_inv = Quaternion(q_ref.w, -q_ref.x, -q_ref.y, -q_ref.z)

    eps = 1e-6
    numerical = np.zeros((9, 9))
    for i in range(9):
        p_i, v_i, q_i = step(eps * np.eye(9)[i])
        attitude = rotation_vector(q_i.quat_mult_left(q_ref_inv, out="Quaternion"))
        numerical[:, i] = np.concatenate([p_i - p_ref, v_i - v_ref, attitude]) / eps

    F = es_ekf.motion_jacobian(q.to_mat() @ specific_force, delta_t)
    np.testing.assert_allclose(F, numerical, atol=1e-5)


def test_reading_between_imu_steps_does_not_block_later_ones(monkeypatch):
    load_data = es_ekf.load_data

    def load_with_one_late_fix(path):
        data = load_data(path)
        data["gnss"].t = np.array(data["gnss"].t, dtype=float)
        data["gnss"].t[5] += 0.0025  # half an IMU step
        return data

    path = ROOT / "data" / "pt1_data.pkl"
    normal = es_ekf.position_errors(es_ekf.run_filter(path))
    monkeypatch.setattr(es_ekf, "load_data", load_with_one_late_fix)
    late = es_ekf.position_errors(es_ekf.run_filter(path))

    rmse_normal, rmse_late = np.sqrt((normal ** 2).mean()), np.sqrt((late ** 2).mean())
    assert rmse_late == pytest.approx(rmse_normal, rel=0.05)


@pytest.mark.parametrize("data_file, options, expected_rmse", [
    ("pt1_data.pkl", {}, 0.177),
    ("pt1_data.pkl", {"use_incorrect_lidar_calibration": True,
                      "var_lidar": es_ekf.PART2_VAR_LIDAR}, 0.194),
    ("pt3_data.pkl", {}, 0.658),
])
def test_position_rmse(data_file, options, expected_rmse):
    errors = es_ekf.position_errors(es_ekf.run_filter(ROOT / "data" / data_file, **options))
    assert np.sqrt(np.mean(errors ** 2)) == pytest.approx(expected_rmse, abs=0.001)


def test_rpy_jacobian_matches_numerical_derivative():
    rpy = np.array([0.1, -0.2, 2.3])
    q = Quaternion(euler=rpy)
    eps = 1e-6
    numerical = np.column_stack([
        (q.quat_mult_right(small_rotation(eps * axis), out="Quaternion").to_euler() - rpy) / eps
        for axis in np.eye(3)
    ])
    np.testing.assert_allclose(rpy_jacobian(rpy), numerical, atol=1e-5)


def test_frame_helpers():
    position, rpy = np.array([1.0, 2.0, 3.0]), np.array([0.1, -0.2, 2.3])
    T = to_mat(position, rpy)
    np.testing.assert_allclose(T[:3, :3], Quaternion(euler=rpy).to_mat())
    np.testing.assert_allclose(np.concatenate(from_mat(T)), np.concatenate([position, rpy]))
    np.testing.assert_allclose(to_own_frame([rpy], position[None])[0], T[:3, :3].T @ position)
