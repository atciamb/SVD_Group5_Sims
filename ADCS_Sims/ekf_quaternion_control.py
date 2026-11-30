#%% -*- coding: utf-8 -*-
"""
Created on Mon Jun 29 11:33:38 2026

@author: Tevin

closed loop EKF that uses PID control

State: x = [q, omega]

Measurement: z = noisy quaternion measurements
predicted state: x_hat
predicted measurement: z_hat derived from h(x_hat)
"""

import numpy as np
import matplotlib.pyplot as plt

from integrator2 import sol_q, t_f, rate_truth, omega_i, I, n_steps_truth, W_body 



#%% 
# initialize
dt = 1 / rate_truth
N = n_steps_truth
t = np.arange(N) * dt

sol_q = sol_q.T   # shape (N, 4)  ground truth, validation only



dim_x = 7 # 4 q + 3 omega components
dim_z = 4 # 4 q components



# set up sampling rate ratios
rate_measure = 10 # Hz, from SR-41
n_steps_measure = int(t_f*rate_measure)
M = n_steps_measure

rate_ratio = int(rate_truth / rate_measure)
sol_q_sample = sol_q[::rate_ratio] # creates sample array of sol_q based on rate of measurements





#%% 
# measurement function
def h(x_hat):
    """
    Returns z_hat, size 4
    """
    
    q = x_hat[:4]
    return q



#%% 
# measurement matrix Jacobian function
def H_jac(x_hat):
    """
    Jacobian of h(x_hat) wrt full augmented state
    Only first 4 columns (quaternion) are nonzero
    Returns H shape 4 x 9
    """
    
    H = np.zeros((dim_z, dim_x))
    H[0:4,0:4] = np.eye(4)
    
    return H


#%% 
# state matrix Jacobian

def F_jac(x_hat_old):
    
    q = x_hat_old[:4]
    omega = x_hat_old[4:7]
    
    F = np.eye(dim_x) # derivatives of q and omega wrt themselves
    
    # q block
    q_omega = np.concatenate(([0], omega))
    q_dot_wrt_q = 0.5 * Q_matrix(q_omega) * dt
    F[0:4, 0:4] += q_dot_wrt_q

    q_dot_wrt_omega = 0.5 * W_body(q).T * dt  
    F[0:4, 4:7] = q_dot_wrt_omega

    
    # omega block
    omega_dot_wrt_omega = np.linalg.inv(I) @ (skew_symmetric(I @ omega) - skew_symmetric(omega) @ I)
    F[4:7, 4:7] += dt * omega_dot_wrt_omega
    
    return F

def f(x, u):
    """
    Nonlinear state propagation, one dt step
    """
    q = x[:4]
    omega = x[4:7]
    

    # quaternion kinematics
    q_dot = calc_q_dot(q, omega)
    q_new = q + dt * q_dot
    q_new /= np.linalg.norm(q_new)

    
    # solve general Euler rotation equation: I*omega_dot + omega x (I*omega) = u
    # u is input torque

    omega_dot = calc_omega_dot(omega, u)
    omega_new = omega + dt * omega_dot


    x_new = np.empty_like(x)
    x_new[:4]  = q_new
    x_new[4:7] = omega_new
    return x_new
    

def calc_q_dot(q, omega):
    """
    returns q_dot based using quaternion rate matrix in body frame
    eq from [6]
    """
    return 0.5 * W_body(q).T @ omega


def calc_omega_dot(omega, M):
    """
    solve general Euler rotation equation: I*omega_dot + omega x (I*omega) = M
    """
    
    
    b = M - np.cross(omega, I @ omega)
    return np.linalg.solve(I, b)

def skew_symmetric(vector_3d):
    v = vector_3d
    return np.array([
                     [0, -v[2], v[1],],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]
                     ])


def Q_matrix(q): 
    """
    quaternion matrix for quaternion multiplication, eq from [6]
    """
    q0, q1, q2, q3 = q
    
    return np.array([
        [q0, -q1, -q2, -q3],
        [q1, q0, q3, -q2],
        [q2, -q3, q0, q1],
        [q3, q2, -q1, q0]
        ])

def q_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])

def q_from_axis_angle(axis, angle_deg):
    """eq 175 in [6]"""
    n = np.asarray(axis, dtype=float); n /= np.linalg.norm(n)
    a = np.deg2rad(angle_deg)
    return np.concatenate(([np.cos(a/2)], n*np.sin(a/2)))

def measure(q_true):
    """
    measurements are generated on the fly by adding noise to the ground truth attitude 
    """

    z = q_true + np.random.normal(0, sigma_R, 4)
    return z / np.linalg.norm(z)




#%% 
# noise matrices


# process noise matrix Q, values from [14]
"""mag = np.linalg.norm(omega_i)
factor = mag/.074833 # omega mag used in literature
sigma_Q_rot = 0.005 * np.sqrt(factor) # literature suggests 0.005
"""
sigma_Q_rot = 1e-6

Q = np.eye(dim_x)
Q[:7,:7] *= sigma_Q_rot**2




# measurement noise matrix R
sigma_R = 12e-6 # use noise based on typical star tracker accuracy
R = np.eye(dim_z) * sigma_R**2


q0_meas = sol_q_sample[:,0] + np.random.normal(0, sigma_R, M)
q1_meas = sol_q_sample[:,1] + np.random.normal(0, sigma_R, M)
q2_meas = sol_q_sample[:,2] + np.random.normal(0, sigma_R, M)
q3_meas = sol_q_sample[:,3] + np.random.normal(0, sigma_R, M)


q_meas = np.column_stack([q0_meas, q1_meas, q2_meas, q3_meas])
q_meas = q_meas / np.linalg.norm(q_meas, axis=1, keepdims=True)


# increasing sigma_Q/sigma_R: more responsive but sensitive to measurement noise
# decreasing sigma_Q/sigma_R: more smooth

#%%
# controller

q_desired = q_from_axis_angle([0, 0, 1], 0.0)   # target attitude; change angle to test a slew
omega_desired = np.zeros(3)

wn, zeta = 0.5, 0.9                 # closed-loop natural freq (rad/s), damping
Kp = wn**2 * I
Kd = 2 * zeta * wn * I

tau_max = 0.006                     # N*m per axis, pick based on chosen reaction wheel specs

def pd_torque(x_est):
    q_err = Q_matrix(x_est[:4]) @ q_conj(q_desired) # multiply q_est by conjugate of desired q to get error quaternion 
    if q_err[0] < 0:
        q_err = -q_err
    theta_err = 2 * q_err[1:] # small angle error in rad
    u = -Kp @ theta_err - Kd @ x_est[4:7]
    return np.clip(u, -tau_max, tau_max)

#%% 
# initial state x and covariance P

# true state
x_true = np.empty((N, dim_x))
x_true[0, :4] = sol_q[0]
x_true[0, 4:7] = omega_i

x0 = np.zeros(dim_x)
x0[:4] = measure(x_true[0, 0:4])
x0[4:7] = np.zeros((3,)) # assumed zero if no rate measurements available

u_hist = np.zeros((N,3))

# inertia parameters initialization
Ixx, Iyy, Izz = np.diag(I)
Ixy, Ixz, Iyz = -I[0,1], -I[0,2], -I[1,2]



# initial covariance
P = np.empty((N, dim_x, dim_x))
P0 = np.eye(dim_x)

P0[:4,:4] *= sigma_R**2 # for initial q components
P0[4:,4:] *= 1
P[0] = P0


#%% 
# initialize arrays

# predict arrays, use index k, N steps
x_hat = np.empty((N, dim_x))
x_hat[0] = x0
F = np.empty((N, dim_x, dim_x))


# measurement arrays, use index k_meas, M steps
z = np.empty((M, dim_z))
z_hat = np.empty_like(z)
y_tilde = np.empty_like(z)

H = np.empty((M, dim_z, dim_x)) 
S = np.empty((M, dim_z, dim_z)) 
K = np.empty((M, dim_x, dim_z))


#%% 
# EKF predict/update loop

for k in range(1,N):

    # Step 0: propagate truth
    x_true[k] = f(x_true[k-1], u_hist[k-1])

    
    # Step 1: predict
    
    F[k] = F_jac(x_hat[k-1])
    
    # predicted state estimate
    x_hat[k] = f(x_hat[k-1], u_hist[k-1])
    
    # normalize q
    x_hat[k,:4] /= np.linalg.norm(x_hat[k,:4])
    
    
    # predicted covariance of state estimate
    
    P[k] = F[k] @ P[k-1] @ F[k].T + Q
    
    
    # Step 2: update
    
    if k % rate_ratio == 0 and k//rate_ratio < M: # only runs when new measurement "arrives" based on rate_measure; inequality makes sure k_meas doesn't exceed M
    
        k_meas = k // rate_ratio # index used for the measurement arrays

        # "measure" the truth
        z[k_meas] = measure(x_true[k, :4])
        if np.dot(z[k_meas], x_hat[k, :4]) < 0:   # since q and -q are the same attitude
            z[k_meas] = -z[k_meas]

        
        # innovation/measurement residual (difference between actual sensor measurements and predicted sensor measurements)
        z_hat[k_meas] = h(x_hat[k])
        y_tilde[k_meas] = z[k_meas] - z_hat[k_meas]
        
        # measurement matrix
        H[k_meas] = H_jac(x_hat[k])
        
        # innovation/residual covariance
        S[k_meas] = H[k_meas] @ P[k] @ H[k_meas].T + R
        
        # near-optimal Kalman gain
        K[k_meas] = P[k] @ H[k_meas].T @ np.linalg.inv(S[k_meas])
        
        # updated state estimate
        x_hat[k] += K[k_meas] @ y_tilde[k_meas]
        
        # renormalize q
        x_hat[k,:4] /= np.linalg.norm(x_hat[k,:4])
                
        # updated covariance of state estimate
        P[k] = (np.eye(dim_x) - K[k_meas] @ H[k_meas]) @ P[k]

    # compute necessary control torque based on state estimate
    u_hist[k] = pd_torque(x_hat[k])

q_estimates = x_hat[:, :4]
q_true = x_true[:, :4]

#%% 
# angle error



q_est_unit = q_estimates / np.linalg.norm(q_estimates, axis=1, keepdims=True)
q_true_unit = q_true / np.linalg.norm(q_true, axis=1, keepdims=True)

dots = np.abs(np.sum(q_true_unit * q_est_unit, axis=1))       
angle_errors = np.rad2deg(2 * np.arccos(dots)) # converts q scalar to degrees

knowledge_error = np.rad2deg(2*np.arccos(np.clip(np.abs(np.sum(q_true_unit*q_est_unit, axis=1)), 0, 1)))
pointing_error  = np.rad2deg(2*np.arccos(np.clip(np.abs(q_true_unit @ q_desired), 0, 1)))


"""# error of each q component
q_errors = q_estimates - q_true
RMSE_q = np.empty(4)
print()
for i in range(4):
    RMSE_q[i] = np.sqrt(np.sum(q_errors[:,i]**2)/N)
    print(f'RMSE q{i}: {RMSE_q[i]:.4f}')

RMSE_deg = np.sqrt(np.sum(angle_errors**2)/N)

print(f'\nRMSE δq: {RMSE_deg:.2f} deg')
print(f'Max angle error: {np.max(angle_errors):.2f} deg')
print(f'Final angle error: {angle_errors[-1]:.2f} deg')"""


print(f'Final knowledge error: {knowledge_error[-1]:.2g} deg')
print(f'RMS knowledge error:   {np.sqrt(np.mean(knowledge_error**2)):.2g} deg')


print(f'\nFinal pointing error:  {pointing_error[-1]:.2g} deg')
print(f'RMS pointing error:   {np.sqrt(np.mean(pointing_error**2)):.2g} deg')
#%% 
# plotting

#%%
# plotting

fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
colors = ["c", "m", "g"]

# knowledge error (EKF)
knowledge_error_req = np.rad2deg(50e-6) # 50 urad requirement

axes[0].plot(t, knowledge_error, "b-", lw=1)
axes[0].set_ylim(0, 1.5*knowledge_error_req)
axes[0].axhline(knowledge_error_req, color="k", ls="--", lw=1, label="SR-31 knowledge req")

axes[0].set_ylabel("Knowledge error (deg)")
axes[0].set_title("True vs. estimated attitude")
axes[0].legend()
axes[0].grid(True)

# pointing error (control)
pointing_error_req = np.rad2deg(0.5e-3) # 0.5 mrad requirement

axes[1].plot(t, pointing_error, "r-", lw=1)
axes[1].set_ylim(0, 1.5*pointing_error_req)
axes[1].axhline(pointing_error_req, color="k", ls="--", lw=1, label="SR-32 pointing req")

axes[1].set_ylabel("Pointing error (deg)")
axes[1].set_title("True vs. desired attitude")
axes[1].legend()
axes[1].grid(True)

# torques
for i in range(3):
    axes[2].plot(t, u_hist[:, i], colors[i], lw=1, label=rf"$u_{i+1}$")
axes[2].axhline( tau_max, color="k", ls="--", lw=1, label=r"$\pm\tau_{max}$")
axes[2].axhline(-tau_max, color="k", ls="--", lw=1)
axes[2].set_ylabel("Torque (N m)")
axes[2].set_title("Commanded control torque")
axes[2].legend()
axes[2].grid(True)


fig.supxlabel("Time (s)")
fig.suptitle("Detumbling attitude control: EKF + PD", fontsize=13)
plt.tight_layout()
plt.show()

#%%
