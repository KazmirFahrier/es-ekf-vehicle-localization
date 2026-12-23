# ES-EKF Vehicle Localization

Error-state extended Kalman filter implementation for estimating a vehicle trajectory from IMU propagation and GNSS/LIDAR position updates.

## Background

This project started from the final assignment of [State Estimation and Localization for Self-Driving Cars](https://www.coursera.org/learn/state-estimation-localization-self-driving-cars), a University of Toronto course on Coursera. The data is simulated with CARLA.

- **Supplied by the course:** the datasets, `rotations.py` and `data/` (with small corrections since), the plotting code, the two LIDAR calibration matrices, the outline of `es_ekf.py` (including the shared `measurement_update` function and the ground-truth start) and the default noise values.
- **Left to the learner:** the prediction step, the motion Jacobian, the covariance propagation, the body of the measurement update, and the retuning for Part 2.

## Project Contents

- `es_ekf.py` - filter prediction, correction, plotting, and CLI entry point.
- `rotations.py` - quaternion, Euler angle, and axis-angle helpers.
- `data/` - sensor and ground-truth datasets plus utility classes.
- `tests/` - numerical checks of both Jacobians, the timestamp handling, the frame helpers, and the accuracy of all three parts.
- `pt1_submission.txt`, `pt2_submission.txt`, `pt3_submission.txt` - generated position estimate outputs.

## Usage

Install the dependencies and run the tests:

```bash
pip install -r requirements.txt
python3 -m pytest
```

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

## Results

Position error against the ground truth, which covers the first 80% of the drive (43.7 s, 441 m):

| Part | Situation | RMSE | Maximum |
|---|---|---:|---:|
| 1 | All sensors, correct LIDAR calibration | 0.177 m | 0.542 m |
| 2 | LIDAR calibration wrong by 2.9° in yaw | 0.194 m | 0.657 m |
| 3 | No GNSS or LIDAR for 5.6 s | 0.658 m | 3.832 m |

- The noise variances were set by comparing each sensor with the ground truth. With them, the normalised innovation squared in Part 1 averages 2.9 for GNSS and 3.0 for LIDAR (ideal: 3).
- Part 2 compensates by retuning only, as the assignment asks. Its LIDAR variance of 400 m² effectively switches the LIDAR off, so the result is that of IMU and GNSS alone. It does not correct the calibration.
- The `ptN_submission.txt` files hold the output of the current code. The first version of this repository used the course's default noise values and gave 0.225 m, 0.259 m and 0.835 m. Its output files are in commit `772ccb0`.

## Limitations

- The data is simulated: white noise, no IMU bias, synchronised clocks.
- The filter starts from the true state with zero covariance. A real vehicle would have to initialise itself.
- There are no IMU bias states and no outlier rejection.
- The LIDAR offset is applied in the map frame, which matches how the dataset was made. On a vehicle it would have to turn with the attitude.
