"""Step 06 — Task references and PD feedback.

WBC needs desired task accelerations to track:
    c_ddot_des  (3,)  — desired CoM linear acceleration
    L_dot_des   (3,)  — desired rate of change of angular momentum

These come from a simple PD law on CoM position and angular momentum:
    c_ddot_des = Kp_c*(c_des - c) + Kd_c*(c_dot_des - c_dot)
    L_dot_des  = Kp_L*(L_des - L) + Kd_L*(L_dot_des_ff - L_dot)

Relation to QP cost:
    min ||J_com @ v_dot - (c_ddot_des - J_com_dot@v)||^2
    min ||J_L   @ v_dot - (L_dot_des  - J_L_dot @v)||^2

The bias terms (J_dot @ v) are subtracted to get 'task-space target accelerations'.

This step covers:
  1. PD feedback law for CoM position
  2. PD feedback law for angular momentum
  3. How to encode desire into q_v (cost linear term)
  4. Effect of Kp/Kd gains on convergence
  5. Feed-forward vs feedback terms

Run from single_leg_stand/:
    uv run python hands_on_wbc/step06_task_references.py
"""

import numpy as np
from _wbc_utils import (
    NV, NF, NZ, N_DOF, MASS, COM_H, GRAVITY,
    Kp_c, Kd_c, Kp_L, Kd_L,
    IDX_V, IDX_F,
    make_standing_robot, compute_desired_accel, compute_desired_L_dot,
    solve_wbc,
)

robot = make_standing_robot()
J_com = robot["J_com"]
J_L   = robot["J_L"]
J_c   = robot["J_c"]
f_ref = robot["f_ref"]

print("=" * 60)
print("STEP 06 — Task references and PD feedback")
print("=" * 60)

# ── 1. What is a 'task reference'? ───────────────────────────────────────────
print("\n[What is a task reference?]")
print("  WBC takes HIGH-LEVEL goals (e.g. 'hold CoM at height 0.7 m')")
print("  and converts them to LOW-LEVEL joint commands.")
print()
print("  Intermediate layer: task reference = desired ACCELERATION in task space")
print("    c_ddot_des  (3,): desired CoM linear acceleration [m/s²]")
print("    L_dot_des   (3,): desired angular momentum rate   [kg⋅m²/s²]")
print()
print("  These are fed into the QP as 'targets' via the cost function.")
print("  The QP then finds z = [v_dot, f] that best achieves them.")

# ── 2. PD law for CoM position ────────────────────────────────────────────────
print(f"\n[PD feedback law — CoM]")
print(f"  c_ddot_des = Kp_c*(c_des - c) + Kd_c*(c_dot_des - c_dot)")
print(f"  Kp_c = {Kp_c}, Kd_c = {Kd_c}")
print()
# Example: perfect tracking
c_des  = np.array([0.0, 0.0, COM_H])
c      = np.array([0.0, 0.0, COM_H])   # at target
c_dot_des = np.zeros(3)
c_dot     = np.zeros(3)
c_ddot_des_perfect = compute_desired_accel(c_des, c, c_dot_des, c_dot)
print(f"  Perfect tracking (c==c_des, c_dot==c_dot_des):")
print(f"    c_ddot_des = {c_ddot_des_perfect}  (zero accel = hold still)")
print()

# Example: CoM 5 cm too low
c_low = np.array([0.0, 0.0, COM_H - 0.05])
c_ddot_des_low = compute_desired_accel(c_des, c_low, c_dot_des, c_dot)
print(f"  CoM 5 cm too low (c[2] = {COM_H-0.05}):")
print(f"    c_ddot_des = {c_ddot_des_low}  → positive z accel to rise up")
print()

# Example: CoM moving down at 0.1 m/s
c_dot_down = np.array([0.0, 0.0, -0.1])
c_ddot_des_moving = compute_desired_accel(c_des, c, c_dot_des, c_dot_down)
print(f"  CoM moving down at 0.1 m/s:")
print(f"    c_ddot_des = {c_ddot_des_moving}  → positive z accel to decelerate")

# ── 3. PD law for angular momentum ────────────────────────────────────────────
print(f"\n[PD feedback law — Angular Momentum]")
print(f"  L_dot_des = Kp_L*(L_des - L) + Kd_L*(0 - L_dot)")
print(f"  Kp_L = {Kp_L}, Kd_L = {Kd_L}")
print()
L_des  = np.zeros(3)
L      = np.zeros(3)    # at target
L_dot  = np.zeros(3)
L_dot_des_perfect = compute_desired_L_dot(L_des, L, L_dot)
print(f"  Perfect tracking: L_dot_des = {L_dot_des_perfect}")
print()
L_tilted = np.array([0.5, 0.0, 0.0])   # leaning forward (angular momentum in x)
L_dot_des_tilted = compute_desired_L_dot(L_des, L_tilted, L_dot)
print(f"  Body tilted (L=[0.5, 0, 0]): L_dot_des = {L_dot_des_tilted.round(4)}")
print(f"  → negative x momentum-rate to upright the robot")

# ── 4. Encoding desire into q_v ──────────────────────────────────────────────
print("\n[Encoding task references into q_v]")
print("  QP cost: min 0.5 * v_dot^T P_vv v_dot + q_v^T v_dot")
print()
print("  For task: min W * ||J @ v_dot - target||^2")
print("    expand: min W * (v_dot^T J^T J v_dot - 2 target^T J v_dot + const)")
print("    → adds to P_vv: W * J^T J")
print("    → adds to q_v:  -W * J^T target")
print()
print("  'target' = c_ddot_des - J_com_dot @ v  (bias-corrected)")
print("  (J_com_dot @ v = 0 at v=0, so target ≈ c_ddot_des at rest)")
print()

# Show how q_v encodes the CoM task
W1 = robot.get("W1", 500 * np.eye(3))
if not isinstance(W1, np.ndarray):
    W1 = 500 * np.eye(3)

c_ddot_des = compute_desired_accel(c_des, c_low, c_dot_des, c_dot)  # 5cm low
target_com = c_ddot_des  # bias=0 at rest
q_com_contribution = -J_com.T @ W1 @ target_com
print(f"  c_ddot_des = {c_ddot_des} (CoM 5cm low)")
print(f"  q_v contribution from CoM task (J_com^T @ W1 @ c_ddot_des):")
print(f"    {q_com_contribution.round(4)}")
print(f"  (These are the NV terms — last {N_DOF} are actuated joints)")
print(f"  Actuated joint q_v: {q_com_contribution[6:].round(4)}")

# ── 5. Feed-forward terms ─────────────────────────────────────────────────────
print("\n[Feed-forward vs feedback]")
print("  Pure PD (feedback only):")
print("    c_ddot_des = Kp*(c_des - c) + Kd*(c_dot_des - c_dot)")
print()
print("  With feed-forward:")
print("    c_ddot_des = c_ddot_ff + Kp*(c_des - c) + Kd*(c_dot_des - c_dot)")
print("  where c_ddot_ff is a pre-computed reference trajectory acceleration.")
print()
print("  Our toy robot and wbc_v2.py use PURE PD (no feed-forward).")
print("  Feed-forward improves tracking for fast motions but is optional for")
print("  slow/standing tasks.")

# ── 6. Gain tuning intuition ─────────────────────────────────────────────────
print("\n[Gain tuning intuition]")
print(f"  Kp_c = {Kp_c}: high → stiff position control (fast rise time, risk of overshoot)")
print(f"  Kd_c = {Kd_c}:  high → heavy damping (slow, overdamped)")
print()
print("  Critical damping: Kd ≈ 2*sqrt(Kp*mass)")
crit_damp = 2 * np.sqrt(Kp_c * MASS)
print(f"    For Kp_c={Kp_c}, m={MASS}: Kd_crit ≈ {crit_damp:.1f}")
print(f"    Actual Kd_c = {Kd_c} (underdamped — will oscillate slightly)")
print()
print(f"  Kp_L = {Kp_L}: low → gentle orientation restore (prevent over-correction)")
print(f"  Kd_L = {Kd_L}:  low → minimal angular damping")

# ── 7. Full loop demo ─────────────────────────────────────────────────────────
print("\n[Full task-reference → WBC → torque loop]")
c_ddot_des = compute_desired_accel(c_des, c_low, c_dot_des, c_dot)
L_dot_des  = compute_desired_L_dot(L_des, np.zeros(3), np.zeros(3))
print(f"  c_ddot_des = {c_ddot_des}")
print(f"  L_dot_des  = {L_dot_des}")
print()
# Solve WBC (it uses internally computed c_ddot_des, L_dot_des)
result = solve_wbc(robot)
if result["status"] == "optimal":
    z = result["z"]
    v_dot_sol = z[IDX_V]
    f_sol = z[IDX_F]
    J_c_a_T = robot["J_c"][:, 6:].T
    tau = robot["M"][6:, :] @ v_dot_sol + robot["C"][6:] - J_c_a_T @ f_sol
    print(f"  QP solution v_dot = {v_dot_sol.round(4)}")
    print(f"  Contact force f = {f_sol.round(4)}")
    print(f"  Joint torques τ = {tau.round(4)}")
    achieved_acc = J_com @ v_dot_sol
    print(f"  Achieved CoM accel (J_com @ v_dot) = {achieved_acc.round(4)}")
else:
    print(f"  Solver: {result['status']}")

# ── 💡 WHY THIS MATTERS ───────────────────────────────────────────────────────
print("\n💡 Why this matters:")
print("   In wbc_v2.py, c_ddot_des and L_dot_des are computed EVERY step")
print("   from the current robot state via the same PD law shown here.")
print("   The Kp/Kd gains in config.py directly determine how aggressively")
print("   the robot corrects errors — too high → oscillation, too low → slow.")

# ── 🔬 EXPERIMENTS ────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("🔬 EXPERIMENTS")
print("─" * 60)
print(f"""
# 1. What happens with Kp_c = 10 (very soft)?
#    Edit Kp_c in _wbc_utils.py to 10, re-run, observe q_v change
#    Expected: smaller q_v → weaker CoM tracking

# 2. Simulate 0.5s of PD convergence (1D, z-axis only):
#    z_pos = COM_H - 0.1  # 10 cm below target
#    z_vel = 0.0
#    dt = 0.004  # 250 Hz
#    for i in range(125):
#        z_acc = Kp_c*(COM_H - z_pos) + Kd_c*(0 - z_vel)
#        z_vel += z_acc * dt
#        z_pos += z_vel * dt
#    print(f"After 0.5s: z_pos={{z_pos:.4f}} (target {{COM_H}})")

# 3. What if Kd_c = 0 (no damping)?
#    Will the CoM oscillate around the target?
""")
