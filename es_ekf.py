# Error-state extended Kalman filter vehicle localization project.
#
# Starter code for the Coursera SDC Course 2 final project.
#
# Author: Trevor Ablett and Jonathan Kelly
# University of Toronto Institute for Aerospace Studies
#
# Modified from the starter: the prediction step, motion Jacobian and measurement update are
# filled in, and the script is reorganised into functions with a command line.
import argparse
import copy
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from rotations import angle_normalize, rpy_jacobian_axis_angle, skew_symmetric, Quaternion

#### 1. Data ###################################################################################

CORRECT_C_LI = np.array([
    [0.99376, -0.09722, 0.05466],
    [0.09971, 0.99401, -0.04475],
    [-0.04998, 0.04992, 0.9975],
])

INCORRECT_C_LI = np.array([
    [0.9975, -0.04742, 0.05235],
    [0.04992, 0.99763, -0.04742],
    [-0.04998, 0.04992, 0.9975],
])

T_I_LI = np.array([0.5, 0.1, 0.5])

# Part 2 keeps the wrong calibration and compensates by retuning only, as the assignment asks.
# At this variance, (20 m)^2, the LIDAR is effectively ignored and the filter runs on IMU + GNSS.
PART2_VAR_LIDAR = 400.0

PT1_INDICES = [9000, 9400, 9800, 10200, 10600]
PT3_INDICES = [6800, 7600, 8400, 9200, 10000]


def load_data(data_path):
    with open(data_path, "rb") as file:
        data = pickle.load(file)
    return data


def prepare_data(data_path, use_incorrect_lidar_calibration=False):
    data = load_data(data_path)

    # Deep copy so repeated runs for different parts do not mutate the shared inputs.
    gt = copy.deepcopy(data["gt"])
    imu_f = copy.deepcopy(data["imu_f"])
    imu_w = copy.deepcopy(data["imu_w"])
    gnss = copy.deepcopy(data["gnss"])
    lidar = copy.deepcopy(data["lidar"])

    C_li = INCORRECT_C_LI if use_incorrect_lidar_calibration else CORRECT_C_LI
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        lidar.data = (C_li @ lidar.data.T).T + T_I_LI

    return gt, imu_f, imu_w, gnss, lidar


#### 2. Constants ##############################################################################

# Per-sample variances, measured by comparing each sensor with the ground truth. The course's
# defaults were 0.10, 0.25, 0.01 and 1.00.
VAR_IMU_F = 0.001  # (0.032 m/s^2)^2
VAR_IMU_W = 0.01   # (0.1 rad/s)^2
VAR_GNSS = 0.01    # (0.1 m)^2
VAR_LIDAR = 0.25   # (0.5 m)^2

TIME_TOLERANCE = 1e-6  # rounding allowance when comparing sensor timestamps [s]

G = np.array([0.0, 0.0, -9.81])
L_JAC = np.zeros([9, 6])
L_JAC[3:, :] = np.eye(6)
H_JAC = np.zeros([3, 9])
H_JAC[:, :3] = np.eye(3)


#### 3. Measurement Update #####################################################################

def measurement_update(sensor_var, p_cov_check, y_k, p_check, v_check, q_check):
    # 3.1 Compute Kalman Gain
    R = sensor_var * np.eye(3)
    S = H_JAC @ p_cov_check @ H_JAC.T + R
    K = p_cov_check @ H_JAC.T @ np.linalg.inv(S)

    # 3.2 Compute error state
    delta_x = K @ (y_k - p_check)

    # 3.3 Correct predicted state
    p_hat = p_check + delta_x[:3]
    v_hat = v_check + delta_x[3:6]
    delta_q = Quaternion(axis_angle=delta_x[6:])
    q_hat = Quaternion(*q_check).quat_mult_right(delta_q, out="Quaternion").normalize().to_numpy()

    # 3.4 Compute corrected covariance
    I = np.eye(9)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        p_cov_hat = (I - K @ H_JAC) @ p_cov_check @ (I - K @ H_JAC).T + K @ R @ K.T

    return p_hat, v_hat, q_hat, p_cov_hat


#### 4. Main Filter Loop #######################################################################

def motion_jacobian(specific_force_nav, delta_t):
    """
    Jacobian of the error state (position, velocity, attitude) over one IMU step.

    The attitude error is a small rotation in the navigation frame, C_true = exp(phi) C_est, which
    is how measurement_update applies it. In that convention the error carries over a step
    unchanged, so the attitude block is the identity.
    """
    F = np.eye(9)
    F[:3, 3:6] = np.eye(3) * delta_t
    F[3:6, 6:9] = -skew_symmetric(specific_force_nav) * delta_t
    return F


def run_filter(data_path, *, use_incorrect_lidar_calibration=False, var_lidar=VAR_LIDAR):
    gt, imu_f, imu_w, gnss, lidar = prepare_data(
        data_path,
        use_incorrect_lidar_calibration=use_incorrect_lidar_calibration,
    )

    imu_count = imu_f.data.shape[0]

    p_est = np.zeros([imu_count, 3])
    v_est = np.zeros([imu_count, 3])
    q_est = np.zeros([imu_count, 4])
    p_cov = np.zeros([imu_count, 9, 9])

    p_est[0] = gt.p[0]
    v_est[0] = gt.v[0]
    q_est[0] = Quaternion(euler=gt.r[0]).to_numpy()
    p_cov[0] = np.zeros((9, 9))

    # Skip initial measurements that occur at the same time as the seeded initial state.
    gnss_i = int(np.searchsorted(gnss.t, imu_f.t[0], side="right"))
    lidar_i = int(np.searchsorted(lidar.t, imu_f.t[0], side="right"))

    for k in range(1, imu_count):  # start at 1 because we seed the initial estimate above
        delta_t = imu_f.t[k] - imu_f.t[k - 1]

        # 1. Update state with IMU inputs
        q_prev = Quaternion(*q_est[k - 1])
        C_ns = q_prev.to_mat()
        acc_nav = C_ns @ imu_f.data[k - 1] + G

        p_check = p_est[k - 1] + delta_t * v_est[k - 1] + 0.5 * (delta_t ** 2) * acc_nav
        v_check = v_est[k - 1] + delta_t * acc_nav
        delta_q = Quaternion(axis_angle=imu_w.data[k - 1] * delta_t)
        q_check = q_prev.quat_mult_left(delta_q, out="Quaternion").normalize().to_numpy()

        # 1.1 Linearize the motion model
        F = motion_jacobian(C_ns @ imu_f.data[k - 1], delta_t)

        # 2. Propagate uncertainty
        Q = np.diag([VAR_IMU_F] * 3 + [VAR_IMU_W] * 3) * (delta_t ** 2)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            p_cov_check = F @ p_cov[k - 1] @ F.T + L_JAC @ Q @ L_JAC.T

        # 3. Use every GNSS and LIDAR measurement that is due. A reading that falls between two
        #    IMU steps is used at the next step.
        time_now = imu_f.t[k] + TIME_TOLERANCE
        while gnss_i < gnss.t.shape[0] and gnss.t[gnss_i] <= time_now:
            p_check, v_check, q_check, p_cov_check = measurement_update(
                VAR_GNSS, p_cov_check, gnss.data[gnss_i], p_check, v_check, q_check
            )
            gnss_i += 1

        while lidar_i < lidar.t.shape[0] and lidar.t[lidar_i] <= time_now:
            p_check, v_check, q_check, p_cov_check = measurement_update(
                var_lidar, p_cov_check, lidar.data[lidar_i], p_check, v_check, q_check
            )
            lidar_i += 1

        # Update states (save)
        p_est[k] = p_check
        v_est[k] = v_check
        q_est[k] = q_check
        p_cov[k] = p_cov_check

    return {
        "gt": gt,
        "imu_f": imu_f,
        "imu_w": imu_w,
        "gnss": gnss,
        "lidar": lidar,
        "p_est": p_est,
        "v_est": v_est,
        "q_est": q_est,
        "p_cov": p_cov,
    }


#### 5. Results and Analysis ###################################################################

def plot_results(results):
    gt = results["gt"]
    p_est = results["p_est"]
    q_est = results["q_est"]
    p_cov = results["p_cov"]

    gt_fig = plt.figure()
    ax = gt_fig.add_subplot(111, projection="3d")
    ax.plot(gt.p[:, 0], gt.p[:, 1], gt.p[:, 2])
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title("Ground Truth trajectory")
    ax.set_zlim(-1, 5)

    est_traj_fig = plt.figure()
    ax = est_traj_fig.add_subplot(111, projection="3d")
    ax.plot(p_est[:, 0], p_est[:, 1], p_est[:, 2], label="Estimated")
    ax.plot(gt.p[:, 0], gt.p[:, 1], gt.p[:, 2], label="Ground Truth")
    ax.set_xlabel("Easting [m]")
    ax.set_ylabel("Northing [m]")
    ax.set_zlabel("Up [m]")
    ax.set_title("Ground Truth and Estimated Trajectory")
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 200)
    ax.set_zlim(-2, 2)
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.set_yticks([0, 50, 100, 150, 200])
    ax.set_zticks([-2, -1, 0, 1, 2])
    ax.legend(loc=(0.62, 0.77))
    ax.view_init(elev=45, azim=-50)

    error_fig, ax = plt.subplots(2, 3)
    error_fig.suptitle("Error Plots")
    num_gt = gt.p.shape[0]
    p_est_euler = []
    p_cov_euler_std = []

    for i in range(len(q_est)):
        qc = Quaternion(*q_est[i, :])
        p_est_euler.append(qc.to_euler())

        J = rpy_jacobian_axis_angle(qc.to_axis_angle())
        p_cov_euler_std.append(np.sqrt(np.diagonal(J @ p_cov[i, 6:, 6:] @ J.T)))

    p_est_euler = np.array(p_est_euler)
    p_cov_euler_std = np.array(p_cov_euler_std)
    p_cov_std = np.sqrt(np.diagonal(p_cov[:, :6, :6], axis1=1, axis2=2))

    titles = ["Easting", "Northing", "Up", "Roll", "Pitch", "Yaw"]
    for i in range(3):
        ax[0, i].plot(range(num_gt), gt.p[:, i] - p_est[:num_gt, i])
        ax[0, i].plot(range(num_gt), 3 * p_cov_std[:num_gt, i], "r--")
        ax[0, i].plot(range(num_gt), -3 * p_cov_std[:num_gt, i], "r--")
        ax[0, i].set_title(titles[i])
    ax[0, 0].set_ylabel("Meters")

    for i in range(3):
        ax[1, i].plot(range(num_gt), angle_normalize(gt.r[:, i] - p_est_euler[:num_gt, i]))
        ax[1, i].plot(range(num_gt), 3 * p_cov_euler_std[:num_gt, i], "r--")
        ax[1, i].plot(range(num_gt), -3 * p_cov_euler_std[:num_gt, i], "r--")
        ax[1, i].set_title(titles[i + 3])
    ax[1, 0].set_ylabel("Radians")
    plt.show()


def position_errors(results):
    """Distance from the ground truth [m]. The truth covers only the first 80% of the drive."""
    truth = results["gt"].p
    return np.linalg.norm(results["p_est"][:len(truth)] - truth, axis=1)


#### 6. Submission #############################################################################

def write_submission(output_path, p_est, indices):
    submission = ""
    for val in indices:
        for i in range(3):
            submission += "%.3f " % (p_est[val, i])

    with open(output_path, "w") as file:
        file.write(submission)


def run_part(part, *, plot=False):
    base_dir = Path(__file__).resolve().parent

    if part == 1:
        results = run_filter(base_dir / "data" / "pt1_data.pkl")
        write_submission(base_dir / "pt1_submission.txt", results["p_est"], PT1_INDICES)
    elif part == 2:
        results = run_filter(
            base_dir / "data" / "pt1_data.pkl",
            use_incorrect_lidar_calibration=True,
            var_lidar=PART2_VAR_LIDAR,
        )
        write_submission(base_dir / "pt2_submission.txt", results["p_est"], PT1_INDICES)
    elif part == 3:
        results = run_filter(base_dir / "data" / "pt3_data.pkl")
        write_submission(base_dir / "pt3_submission.txt", results["p_est"], PT3_INDICES)
    else:
        raise ValueError(f"Unsupported part: {part}")

    if plot:
        plot_results(results)

    return results


def main():
    parser = argparse.ArgumentParser(description="Run the ES-EKF vehicle localization project.")
    parser.add_argument(
        "--part",
        choices=["1", "2", "3", "all"],
        default="all",
        help="Which project part to run. Defaults to all.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Show diagnostic plots for the selected part(s).",
    )
    args = parser.parse_args()

    parts = [1, 2, 3] if args.part == "all" else [int(args.part)]
    for part in parts:
        results = run_part(part, plot=args.plot)
        errors = position_errors(results)
        print(
            f"Part {part} complete. Final estimated position: "
            f"{np.array2string(results['p_est'][-1], precision=3)}. "
            f"Position RMSE: {np.sqrt(np.mean(errors ** 2)):.3f} m, max: {errors.max():.3f} m"
        )


if __name__ == "__main__":
    main()
