"""Step 01 — WBC concept: what Whole-Body Control does.

THE CORE PROBLEM:
  MPC gives us a desired CoM acceleration c_ddot_des and contact force f_ref.
  But we need *joint torques* to send to the motors.

  Naive approach: compute torques from inverse dynamics assuming no contact.
    → Missing the ground reaction force → robot floats or collapses.

  WBC approach: jointly optimise (v_dot, f) to:
    1. Track c_ddot_des    (CoM task)
    2. Track L_dot_des     (angular momentum task)
    3. Keep foot in contact (no-slip constraint)
    4. Satisfy friction cone (foot can't slide)
    5. Respect torque limits

  Output: tau = (M @ v_dot + C - J_c^T @ f)[6:]

This step covers:
  1. The two-level control hierarchy (MPC → WBC)
  2. Why naive inverse dynamics fails for a floating-base robot
  3. What WBC optimises and why it needs a QP
  4. Key input/output summary

Run from single_leg_stand/:
    uv run python hands_on_wbc/step01_wbc_concept.py
"""

import numpy as np
from _wbc_utils import (
    NV, N_DOF, NF, NZ, MASS, GRAVITY,
    make_standing_robot, extract_tau,
    W1, W2, W3, W4, SLIP_WEIGHT,
    Kp_c, Kd_c, Kp_L, Kd_L,
)

robot = make_standing_robot()
M, C, J_com, J_L, J_c = robot["M"], robot["C"], robot["J_com"], robot["J_L"], robot["J_c"]
f_ref = robot["f_ref"]

print("=" * 60)
print("STEP 01 — WBC concept: mapping MPC output to joint torques")
print("=" * 60)

# ── 1. Two-level control hierarchy ──────────────────────────────────────────
print("""
[Two-level hierarchy]

  Level 1: Centroidal MPC  (runs at ~20 Hz)
    Input:  current state x0 = [c, v, L]
    Decision var: z = (x_{0:N}, u_{0:N-1})
                  state x = [c, v, L],  control u = [f_1, f_2, ...]
    Output passed to WBC (read off the optimal z*):
      c_ddot_des  ← from state trajectory x*  (desired CoM motion)
      f_ref       ← from control u*           (desired GRF)

  Level 2: Whole-Body Control WBC  (runs at ~250 Hz)
    Input:  c_ddot_des, f_ref, M, C, J_com, J_L, J_c from MuJoCo
    Output: joint torques tau  (sent to motors)

  Why two levels?
    MPC works on a simplified centroidal model (9D state).
    WBC maps centroidal objectives back to the full 29-DOF robot.
""")

# ── 2. Why naive inverse dynamics fails ──────────────────────────────────────
print("[Naive approach: inverse dynamics without contact]")
print("  Equation of Motion (EOM) for a floating-base robot:")
print("      M(q) * v_dot + C(q,v) = S^T * tau + J_c^T * f")
print("    M     : NV x NV  inertia matrix")
print("    C     : NV       Coriolis + centrifugal + gravity (bias)")
print("    v_dot : NV       generalized acceleration")
print("    S^T   : NV x n_j selector (zeros on the 6 floating-base DoFs)")
print("    tau   : n_j      joint torques (motor commands)")
print("    J_c^T*f: NV      contact wrench mapped into generalized coords")
print()
print("  Naive shortcut: pretend there is no contact (drop J_c^T * f) and lump")
print("  S^T*tau into a full-size 'tau_full' that includes the unactuated base:")
print("      M * v_dot + C = tau_full        # WRONG when feet are loaded")
print("  If we want c_ddot = c_ddot_des, find v_dot that achieves it...")
print("  Then peel off the joint rows:  tau = (M @ v_dot + C)[6:]")
print()

# Suppose we want zero acceleration (stay still): c_ddot_des = 0
# A naive approach: set v_dot = 0 (no acceleration at all)
v_dot_naive = np.zeros(NV)
tau_naive = (M @ v_dot_naive + C)[6:]

print(f"  v_dot = 0 (naive: don't move anything)")
print(f"  tau_naive = M[6:]*0 + C[6:] = C[6:] = {C[6:].round(3)}")
print()
print("  But this ignores the ground reaction force!")
print("  Reality: the foot pushes back with f_ref, reducing the needed torque.")
print()

# With contact force
tau_correct = extract_tau(M, C, J_c, v_dot_naive, f_ref)
print(f"  tau_correct = M[6:]*0 + C[6:] - J_c_a^T * f_ref = {tau_correct.round(3)}")
print(f"  Naive overestimates: {C[6:].round(3)}")
print(f"  Correct:             {tau_correct.round(3)}")
print(f"  Difference:          {(C[6:] - tau_correct).round(3)}")
print()
print("  → Without contact force, torques are WRONG.")
print("    The robot would generate extra torque fighting itself.")

# ── 3. What WBC optimises ─────────────────────────────────────────────────────
print("""
[What WBC optimises: z = [v_dot, f]]

  Decision variable:  z = [v_dot (NV), f (NF)] = [v_dot (9), f (3)]
                      NZ = NV + NF = 12 total unknowns

  Objective (minimise):
    ||J_com @ v_dot - c_ddot_des||²_W1     ← CoM task
    ||J_L   @ v_dot - L_dot_des ||²_W2     ← angular momentum task
    SLIP_WEIGHT * ||J_c @ v_dot + bias||²  ← no-slip (soft)
    ||f - f_ref||²_W3                      ← force tracking
    W4 * ||v_dot||²                        ← regularisation

  Subject to:
    A_fcon @ f ≤ 0                         ← friction cone
    tau_min ≤ tau(v_dot, f) ≤ tau_max      ← torque limits

  Output:
    tau = (M @ v_dot_opt + C - J_c^T @ f_opt)[6:]
""")

print(f"  NV={NV}, N_DOF={N_DOF}, NF={NF}, NZ={NZ}")
print()
print("  Real G1 robot: NV=29, N_DOF=23, NF=3 (one foot), NZ=32")

# ── 4. Input/output table ─────────────────────────────────────────────────────
print("""
[Input / output summary]

  FROM MPC:
    c_ddot_des  (3,) desired CoM acceleration     ← MPC feedforward + PD
    L_dot_des   (3,) desired angular momentum rate ← MPC feedforward + PD
    f_ref       (3,) desired ground reaction force ← direct from MPC u*

    Note: the MPC state x = [c, v, L] has no acceleration slot.
      Feedforward is recovered from the centroidal dynamics constraint
      evaluated at the optimal contact forces u* = {f_i*}:
          c_ddot_ref = (Σ f_i* − m g) / m
          L_dot_ref  = Σ (p_i − c) × f_i*
      (equivalently, finite-differencing v* and L* from x*.)
      A PD on (c, v) and on L is added to track the reference between
      MPC re-plans:
          c_ddot_des = c_ddot_ref + Kp_c (c_ref − c) + Kd_c (v_ref − v)
          L_dot_des  = L_dot_ref  + Kd_L (L_ref − L)

  FROM MuJoCo:
    M   (nv,nv) mass matrix          ← mj_fullM
    C   (nv,)   bias forces          ← data.qfrc_bias
    J_com (3,nv) CoM Jacobian        ← mj_jacSubtreeCom
    J_L   (3,nv) ang. mom. Jacobian  ← finite difference
    J_c   (3,nv) contact Jacobian    ← mj_jac at foot
    v   (nv,)   generalized velocity ← data.qvel

  FROM CONFIG:
    W1, W2, W3, W4, SLIP_WEIGHT      ← task weights
    Kp_c, Kd_c, Kp_L, Kd_L          ← PD gains
    tau_min, tau_max                 ← torque limits

  OUTPUT:
    tau (n_dof,) joint torques → data.ctrl[:] → mj_step()
""")

# ── 5. Control loop context ───────────────────────────────────────────────────
print("[Control loop in stand_unified.py]")
print("""
  Every DT_SIM=0.001s (1kHz):
    mj_step()   ← physics advances

  Every 1/WBC_FREQ = 0.004s (250Hz):
    1. state_estimator.update()   ← read M, C, J_com, J_L, J_c from MuJoCo
    2. c_ddot_des = PD(c_ref, c_est, c_dot_ref, c_dot_est) + MPC ref
    3. wbc.solve(...)             ← solve the QP (this step!)
    4. data.ctrl[:] = tau         ← apply torques

  Every T_S=0.05s (20Hz):
    mpc.solve(x_current)          ← re-plan contact force
""")

# ── 💡 WHY THIS MATTERS ───────────────────────────────────────────────────────
print("💡 Why this matters for single-leg balance:")
print("   WBC is the bridge between high-level MPC planning and low-level motor")
print("   commands. Getting any of its inputs wrong (wrong Jacobian, missing C,")
print("   incorrect torque limits) will cause the robot to fall even if the MPC")
print("   plan is perfect.")

# ── 🔬 EXPERIMENTS ────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("🔬 EXPERIMENTS")
print("─" * 60)
print("""
# 1. What is the torque error from ignoring contact force?
# tau_error = tau_naive - tau_correct
# print("Torque error:", tau_error)
# Expected: non-zero, especially for hip and knee

# 2. Try different f_ref magnitudes:
# f_light = np.array([0.0, 0.0, 0.5 * MASS * GRAVITY])  # half weight
# tau_light = extract_tau(M, C, J_c, np.zeros(NV), f_light)
# print("tau with half weight support:", tau_light)
# Expected: hip/knee torques roughly double compared to full support

# 3. Inspect what J_c^T @ f looks like (the torque contribution from contact):
# contact_contribution = (J_c.T @ f_ref)[6:]
# print("Contact force torque contribution:", contact_contribution)
# Expected: large values that cancel most of C[6:] at equilibrium
""")
