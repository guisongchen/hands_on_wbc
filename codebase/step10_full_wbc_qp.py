"""Step 10 — Full WBC QP: assemble, solve, and extract torques.

This step assembles ALL pieces into one complete WBC solve cycle:
  1. Robot state → Jacobians, M, C
  2. PD controller → task reference accelerations
  3. Build P, q (cost)
  4. Build A, l, u (constraints)
  5. Call OSQP solver
  6. Extract z = [v_dot, f] from solution
  7. Compute torques tau from EOM

This is the complete pipeline that wbc_v2.py runs at 250 Hz.

This step covers:
  1. Full pipeline walkthrough
  2. Diagnosing common failure modes
  3. Iterating the controller in a simulated loop
  4. Verifying that torques are within limits and consistent with EOM

Run from single_leg_stand/:
    uv run python hands_on_wbc/step10_full_wbc_qp.py
"""

import numpy as np
from _wbc_utils import (
    NV, NF, NZ, N_DOF, MASS, COM_H, GRAVITY,
    IDX_V, IDX_F,
    Kp_c, Kd_c, Kp_L, Kd_L,
    W1, W2, W3, W4, SLIP_WEIGHT, MU,
    make_standing_robot,
    build_wbc_cost, build_wbc_constraints, solve_wbc,
    extract_tau, compute_desired_accel, compute_desired_L_dot,
)

print("=" * 60)
print("STEP 10 — Full WBC QP: complete pipeline walkthrough")
print("=" * 60)

# ══════════════════════════════════════════════════════════════
# Part A: Single-step walkthrough
# ══════════════════════════════════════════════════════════════
print("\n" + "─" * 50)
print("PART A: Single step — perfect state, CoM 3cm low")
print("─" * 50)

# ── Step 1: Robot state ───────────────────────────────────────
robot = make_standing_robot()
robot["c"]     = np.array([0.0, 0.0, COM_H - 0.03])   # 3 cm low
robot["c_dot"] = np.zeros(3)
robot["L"]     = np.zeros(3)
robot["L_dot"] = np.zeros(3)

M, C   = robot["M"], robot["C"]
J_com  = robot["J_com"]
J_L    = robot["J_L"]
J_c    = robot["J_c"]
f_ref  = robot["f_ref"]
tau_min = robot["tau_min"]
tau_max = robot["tau_max"]

print(f"[1] State: c[2] = {robot['c'][2]:.4f} m  (target {COM_H:.4f} m)")

# ── Step 2: PD reference accelerations ───────────────────────
c_des     = np.array([0.0, 0.0, COM_H])
c_ddot_des = compute_desired_accel(c_des, robot["c"], np.zeros(3), robot["c_dot"])
L_dot_des  = compute_desired_L_dot(np.zeros(3), robot["L"], robot["L_dot"])

print(f"[2] c_ddot_des = {c_ddot_des.round(4)}")
print(f"    L_dot_des  = {L_dot_des.round(4)}")

# ── Step 3: Build cost ────────────────────────────────────────
P, q = build_wbc_cost(robot)
print(f"[3] P shape={P.shape}, q shape={q.shape}")
print(f"    P is PD: {np.all(np.linalg.eigvalsh(P) > 0)}")

# ── Step 4: Build constraints ─────────────────────────────────
A, l, u = build_wbc_constraints(robot)
print(f"[4] A shape={A.shape}, n_constraints={A.shape[0]}")
n_fric = 4; n_tau = N_DOF
print(f"    {n_fric} friction + {n_tau} torque limits")

# ── Step 5: Solve QP ──────────────────────────────────────────
result = solve_wbc(robot)
status = result["status"]
print(f"[5] OSQP status: '{status}'")

# ── Step 6: Extract solution ──────────────────────────────────
if status == "optimal":
    z_sol     = result["z"]
    v_dot_sol = z_sol[IDX_V]
    f_sol     = z_sol[IDX_F]
    print(f"[6] v_dot = {v_dot_sol.round(4)}")
    print(f"    f     = {f_sol.round(4)}")

    # ── Step 7: Torque extraction ─────────────────────────────
    tau = extract_tau(M, C, J_c, v_dot_sol, f_sol)
    print(f"[7] tau = {tau.round(4)} Nm")
    print(f"    tau_min = {tau_min}")
    print(f"    tau_max = {tau_max}")
    in_limits = np.all(tau >= tau_min - 1e-3) and np.all(tau <= tau_max + 1e-3)
    print(f"    Torques within limits: {in_limits}")

    # Verify EOM consistency
    J_c_a_T = J_c[:, 6:].T
    tau_alt  = M[6:, :] @ v_dot_sol + C[6:] - J_c_a_T @ f_sol
    print(f"    EOM consistency check: {np.allclose(tau, tau_alt, atol=1e-6)}")

    # Task tracking quality
    com_accel_achieved  = J_com @ v_dot_sol
    mom_rate_achieved   = J_L   @ v_dot_sol
    foot_accel_achieved = J_c   @ v_dot_sol
    print(f"\n    Achieved CoM accel:  {com_accel_achieved.round(4)}")
    print(f"    Desired CoM accel:   {c_ddot_des.round(4)}")
    print(f"    Achieved foot accel: {foot_accel_achieved.round(4)}  (ideal: 0)")
else:
    print(f"    QP failed — cannot extract solution")

# ══════════════════════════════════════════════════════════════
# Part B: Simulated control loop (simplified — no actual sim)
# ══════════════════════════════════════════════════════════════
print("\n" + "─" * 50)
print("PART B: Simulated control loop (1 second, 250 Hz)")
print("─" * 50)
print("  (Simplified: we just update c[2] using v_dot[2], no full dynamics)")

DT       = 1.0 / 250.0
N_STEPS  = 250
c_pos    = np.array([0.0, 0.0, COM_H - 0.08])   # start 8 cm low
c_vel    = np.zeros(3)
L_state  = np.zeros(3)

# Track history for analysis
history  = []

for step in range(N_STEPS):
    robot_loop = make_standing_robot()
    robot_loop["c"]     = c_pos.copy()
    robot_loop["c_dot"] = c_vel.copy()
    robot_loop["L"]     = L_state.copy()
    robot_loop["L_dot"] = np.zeros(3)

    res = solve_wbc(robot_loop)
    if res["status"] != "optimal":
        print(f"  Step {step}: QP failed with status '{res['status']}'")
        break

    v_dot_s = res["z"][IDX_V]
    f_s     = res["z"][IDX_F]
    tau_s   = extract_tau(robot_loop["M"], robot_loop["C"],
                          robot_loop["J_c"], v_dot_s, f_s)

    # Simplified integration: update c using J_com @ v_dot (no full sim)
    c_ddot = robot_loop["J_com"] @ v_dot_s
    c_vel  = c_vel + c_ddot * DT
    c_pos  = c_pos + c_vel * DT

    if step % 50 == 0:
        err = COM_H - c_pos[2]
        print(f"  t={step*DT:.2f}s: c[2]={c_pos[2]:.4f}, err={err:.4f}, tau={tau_s.round(2)}")

    history.append({"step": step, "c_z": c_pos[2], "tau": tau_s.copy()})

final_err = COM_H - c_pos[2]
print(f"\n  Final c[2] = {c_pos[2]:.4f} m  (target {COM_H})")
print(f"  Final error = {final_err*100:.2f} cm")
converged = abs(final_err) < 0.005
print(f"  Converged (< 5mm): {converged}")

# ══════════════════════════════════════════════════════════════
# Part C: Failure mode diagnosis
# ══════════════════════════════════════════════════════════════
print("\n" + "─" * 50)
print("PART C: Failure mode diagnosis")
print("─" * 50)

print("\n[Failure mode 1: QP infeasible]")
print("  Cause: constraints too tight (e.g. tiny mu + large tau limits)")
print("  Fix:   increase mu, loosen tau limits, or use soft constraints")
# Try with impossible configuration (CoM 1m off target → huge accel)
robot_bad = make_standing_robot()
robot_bad["c"] = np.array([0.0, 0.0, COM_H + 2.0])   # 2m above target
res_bad = solve_wbc(robot_bad)
print(f"  CoM 2m above: QP status = '{res_bad['status']}'")

print("\n[Failure mode 2: Torques saturated]")
print("  Cause: desired acceleration too large for available torque")
print("  Symptom: tau hits tau_min or tau_max exactly")
robot_fast = make_standing_robot()
robot_fast["c"] = np.array([0.0, 0.0, COM_H - 0.3])   # 30 cm low
res_fast = solve_wbc(robot_fast)
if res_fast["status"] == "optimal":
    tau_fast = extract_tau(robot_fast["M"], robot_fast["C"],
                           robot_fast["J_c"],
                           res_fast["z"][IDX_V], res_fast["z"][IDX_F])
    saturated = (np.abs(tau_fast - tau_min) < 0.5) | (np.abs(tau_fast - tau_max) < 0.5)
    print(f"  tau = {tau_fast.round(2)}")
    print(f"  Saturated joints: {np.where(saturated)[0].tolist()}")

print("\n[Failure mode 3: Foot slip despite W_slip]")
print("  Cause: W_slip too low OR configuration singular (J_c near rank-drop)")
print("  Symptom: J_c @ v_dot >> 0")
robot_slip = make_standing_robot()
result_slip = solve_wbc(robot_slip)
if result_slip["status"] == "optimal":
    v_dot_slip = result_slip["z"][IDX_V]
    slip = robot_slip["J_c"] @ v_dot_slip
    print(f"  Foot acceleration: {slip.round(6)}")
    print(f"  ||slip|| = {np.linalg.norm(slip):.2e}")
    if np.linalg.norm(slip) > 1e-4:
        print("  ⚠️ Significant slip detected")
    else:
        print("  ✓ Slip within tolerance")

# ── 💡 WHY THIS MATTERS ───────────────────────────────────────────────────────
print("\n💡 Why this matters:")
print("   This entire pipeline (steps 1-7) runs at 250 Hz in wbc_v2.py")
print("   The key diagnostic checklist:")
print("   1. Check OSQP status — 'optimal' or 'solved_inaccurate' are OK")
print("   2. Check tau within [tau_min, tau_max]")
print("   3. Check ||J_c @ v_dot|| < 1e-4  (no slip)")
print("   4. Check that achieved task accel ≈ desired task accel")

# ── 🔬 EXPERIMENTS ────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("🔬 EXPERIMENTS")
print("─" * 60)
print("""
# 1. Run the loop with Kp_c = 600 (double) — does it converge faster?
#    Modify the compute_desired_accel call to use different Kp
#    Is there overshoot?

# 2. Add a lateral CoM perturbation: c_pos[1] = 0.05 (5 cm to the side)
#    Does the controller bring it back to zero?
#    Is there coupling between y and z recovery?

# 3. Log tau for all 250 steps and plot the torque trace
#    import matplotlib.pyplot as plt
#    taus = np.array([h['tau'] for h in history])
#    plt.plot(taus)
#    plt.xlabel('step'); plt.ylabel('Nm'); plt.legend(['hip','knee','ankle'])
#    plt.show()
""")
