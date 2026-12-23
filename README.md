# ES-EKF Vehicle Localization

Error-state extended Kalman filter implementation for estimating a vehicle trajectory from IMU propagation and GNSS/LIDAR position updates.

## Background

This project started from the final assignment of [State Estimation and Localization for Self-Driving Cars](https://www.coursera.org/learn/state-estimation-localization-self-driving-cars), a University of Toronto course on Coursera. The data is simulated with CARLA.

- **Supplied by the course:** the datasets, `rotations.py`, `data/`, the plotting code, the two LIDAR calibration matrices, the outline of `es_ekf.py` (including the shared `measurement_update` function and the ground-truth start) and the default noise values.
- **Left to the learner:** the prediction step, the motion Jacobian, the covariance propagation, the body of the measurement update, and the retuning for Part 2.

## Project Contents

- `es_ekf.py` - filter prediction, correction, plotting, and CLI entry point.
- `rotations.py` - quaternion, Euler angle, and axis-angle helpers.
- `data/` - sensor and ground-truth datasets plus utility classes.
- `pt1_submission.txt`, `pt2_submission.txt`, `pt3_submission.txt` - generated position estimate outputs.

## Usage

Run all localization scenarios:

```bash
python3 es_ekf.py
```

Run one scenario:

```bash
python3 es_ekf.py --part 1
```

Show diagnostic plots:

```bash
python3 es_ekf.py --part all --plot
```

The filter seeds the initial state from ground truth, propagates position, velocity, and attitude with IMU readings, and corrects the estimate when GNSS or LIDAR measurements are available.
