import time
import numpy as np
import scipy.linalg
import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("two_wheel_bot.xml")
data = mujoco.MjData(model)

# --- 1. Linearize upright equilibrium using MuJoCo finite differences ---
mujoco.mj_resetData(model, data)
mujoco.mj_forward(model, data)

nx = 2 * model.nv  # tangent state size (16)
nu = model.nu      # control inputs (2: left_motor, right_motor)
A_full = np.zeros((nx, nx))
B_full = np.zeros((nx, nu))

# Compute discrete-time Jacobians x_{t+1} = A_full @ x_t + B_full @ u_t
mujoco.mjd_transitionFD(model, data, 1e-6, True, A_full, B_full, None, None)

# Extract the 4 sagittal balancing states from tangent space:
# Indices in tangent state [dq (0..7), dv (8..15)]:
#   4: chassis pitch angle (theta)
#  12: chassis pitch rate (theta_dot)
#   8: chassis forward velocity (vx)
#  14: left wheel angular velocity (used with right wheel for symmetric drive)
idx = [4, 12, 8]
# Build a 3-state [theta, theta_dot, vx] subsystem with symmetric torque u_sym (left = right = u)
A = A_full[np.ix_(idx, idx)]
B = (B_full[idx, 0:1] + B_full[idx, 1:2])

# Solve discrete LQR: penalize pitch angle, pitch rate, and forward velocity error
Q = np.diag([150.0, 15.0, 20.0])
R = np.array([[0.5]])
P = scipy.linalg.solve_discrete_are(A, B, Q, R)
K = np.linalg.inv(R + B.T @ P @ B) @ (B.T @ P @ A)
print("Computed LQR gains K [theta, theta_dot, vx]:", K.ravel())

# --- 2. Interactive keyboard targets ---
target_vx = 0.0
target_yaw_rate = 0.0

def key_callback(keycode):
    global target_vx, target_yaw_rate
    key = chr(keycode).upper() if 32 <= keycode <= 126 else ""
    if key == "I":      # Forward speed +
        target_vx = np.clip(target_vx + 0.2, -1.5, 1.5)
    elif key == "K":    # Backward speed -
        target_vx = np.clip(target_vx - 0.2, -1.5, 1.5)
    elif key == "J":    # Turn left (CCW)
        target_yaw_rate = np.clip(target_yaw_rate + 0.5, -2.5, 2.5)
    elif key == "L":    # Turn right (CW)
        target_yaw_rate = np.clip(target_yaw_rate - 0.5, -2.5, 2.5)
    elif key == "U":    # Stop movement (hold upright in place)
        target_vx = 0.0
        target_yaw_rate = 0.0
    print(f"Target vx: {target_vx:+.2f} m/s | Target yaw rate: {target_yaw_rate:+.2f} rad/s")

# --- 3. Initialize with a small tilt to test recovery ---
mujoco.mj_resetData(model, data)
mujoco.mju_axisAngle2Quat(data.qpos[3:7], [0, 1, 0], 0.08)  # ~4.6 deg initial tilt

def quat_to_pitch_and_yaw(q):
    w, x, y, z = q
    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sinp)
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return pitch, yaw

with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
    while viewer.is_running():
        step_start = time.time()

        # Current state measurements
        pitch, yaw = quat_to_pitch_and_yaw(data.qpos[3:7])
        pitch_rate = data.qvel[4]
        yaw_rate = data.qvel[5]

        # Project world-frame XY velocity onto chassis forward heading
        vx_body = data.qvel[0] * np.cos(yaw) + data.qvel[1] * np.sin(yaw)

        # LQR balancing + velocity tracking torque
        state_err = np.array([pitch, pitch_rate, vx_body - target_vx])
        u_balance = (-K @ state_err).item()
        
        # Differential steering torque for yaw rate tracking
        u_yaw = 0.4 * (target_yaw_rate - yaw_rate)

        # Note: positive wheel joint rotation around +Y drives the robot in +X
        data.ctrl[0] = np.clip(u_balance - u_yaw, -5.0, 5.0)
        data.ctrl[1] = np.clip(u_balance + u_yaw, -5.0, 5.0)

        mujoco.mj_step(model, data)
        viewer.sync()

        sleep_time = model.opt.timestep - (time.time() - step_start)
        if sleep_time > 0:
            time.sleep(sleep_time)