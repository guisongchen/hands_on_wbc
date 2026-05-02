"""Step 12 — Tuning and debugging.

A well-structured WBC can still perform badly if gains/weights are wrong.
This step teaches systematic tuning and a debugging checklist.

Tuning knobs:
  TASK TRACKING GAINS (PD on task error):
    Kp_c, Kd_c  — CoM position
    Kp_L, Kd_L  — angular momentum (orientation)
    Rule: Kd ≈ 2*sqrt(Kp*effective_mass) for critical damping

  COST WEIGHTS (priority between tasks):
    W1 (CoM), W2 (ang.mom), W3 (force reg.), W4 (v_dot reg.), W_slip (no-slip)
    Priority order: W_slip >> W1 >> W2 >> W3 ≈ W4

  CONSTRAINTS:
    mu (friction), tau_min/tau_max

Debugging checklist:
  1. OSQP status: 'optimal' or 'solved_inaccurate' (usually OK)
  2. Torque within limits
  3. Slip norm < 1e-3
  4. Achieved task accel ≈ desired task accel
  5. Contact force Fz > 0 (no pull)
  6. Constraint margins (how close to limits)

Run from single_leg_stand/:
    uv run python hands_on_wbc/step12_tuning.py
"""

import numpy as np
from _wbc_utils import (
    NV, NF, NZ, N_DOF, MASS, COM_H,
    IDX_V, IDX_F,
    Kp_c, Kd_c, Kp_L, Kd_L,
    W1, W2, W3, W4, SLIP_WEIGHT, MU,
    make_standing_robot,
    build_wbc_cost, build_wbc_constraints, solve_wbc,
    extract_tau, compute_desired_accel, compute_desired_L_dot,
)
import osqp
import scipy.sparse as sp

print("=" * 60)
print("STEP 12 — Tuning and debugging")
print("=" * 60)

# ══════════════════════════════════════════════════════════════
# PART A: Debugging checklist
# ══════════════════════════════════════════════════════════════
print("\n" + "─" * 50)
print("PART A: Debugging checklist on nominal case")
print("─" * 50)

def run_debug_checklist(robot, label=""):
    """Run the standard WBC debugging checklist."""
    result = solve_wbc(robot)
    M, C, J_c = robot["M"], robot["C"], robot["J_c"]
    tau_min = robot["tau_min"]
    tau_max = robot["tau_max"]

    print(f"\n  === {label} ===")

    # Check 1: OSQP status
    status = result["status"]
    ok1 = "optimal" in status.lower() or "inaccurate" in status.lower()
    print(f"  [1] OSQP status: '{status}' → {'✓' if ok1 else '✗'}")

    if not ok1:
        print("      → QP infeasible: tighten constraints or reduce task demands")
        return False

    z = result["z"]
    v_dot = z[IDX_V]
    f     = z[IDX_F]

    # Check 2: Torques within limits
    tau = extract_tau(M, C, J_c, v_dot, f)
    tau_ok = np.all(tau >= tau_min - 1e-3) and np.all(tau <= tau_max + 1e-3)
    saturated = np.where((tau <= tau_min + 0.5) | (tau >= tau_max - 0.5))[0]
    print(f"  [2] Torques within limits: {'✓' if tau_ok else '✗'}   tau={tau.round(2)}")
    if len(saturated) > 0:
        print(f"      Saturated joints: {saturated.tolist()} — reduce gains or task demands")

    # Check 3: Slip
    slip = J_c @ v_dot
    slip_ok = np.linalg.norm(slip) < 1e-3
    print(f"  [3] Slip norm: {np.linalg.norm(slip):.2e} → {'✓' if slip_ok else '✗ (increase W_slip)'}")

    # Check 4: Task tracking
    J_com, J_L = robot["J_com"], robot["J_L"]
    c_ddot_achieved = J_com @ v_dot
    print(f"  [4] CoM accel achieved:  {c_ddot_achieved.round(4)}")

    # Check 5: Contact force
    fz_ok = f[2] > 0
    print(f"  [5] Contact Fz={f[2]:.3f} > 0: {'✓' if fz_ok else '✗ (robot lifting off?)'}")

    # Check 6: Friction margin
    fx, fy, fz = f
    margin_x = MU * fz - abs(fx)
    margin_y = MU * fz - abs(fy)
    print(f"  [6] Friction margins: x={margin_x:.3f}, y={margin_y:.3f}  {'✓' if margin_x > 0 and margin_y > 0 else '✗'}")

    return True

robot_nominal = make_standing_robot()
robot_nominal["c"] = np.array([0.0, 0.0, COM_H - 0.03])
run_debug_checklist(robot_nominal, "Nominal (CoM 3cm low)")

robot_large = make_standing_robot()
robot_large["c"] = np.array([0.0, 0.0, COM_H - 0.25])
run_debug_checklist(robot_large, "Large error (CoM 25cm low)")

# ══════════════════════════════════════════════════════════════
# PART B: Gain tuning — Kp_c, Kd_c
# ══════════════════════════════════════════════════════════════
print("\n" + "─" * 50)
print("PART B: CoM gain tuning — convergence speed vs stability")
print("─" * 50)

print(f"\n  Current gains: Kp_c={Kp_c}, Kd_c={Kd_c}")
crit_damp = 2 * np.sqrt(Kp_c * MASS)
print(f"  Critical damping Kd = 2*sqrt(Kp*m) = 2*sqrt({Kp_c}*{MASS}) = {crit_damp:.1f}")
print(f"  Current Kd_c={Kd_c} < {crit_damp:.1f} → underdamped (may oscillate)")
print()

def convergence_sim(kp, kd, n_steps=500):
    """Simulate height convergence with given gains."""
    DT = 1/250
    c_z = COM_H - 0.1
    c_zdot = 0.0
    errors = []
    for _ in range(n_steps):
        err = COM_H - c_z
        acc = kp * err - kd * c_zdot
        c_zdot += acc * DT
        c_z    += c_zdot * DT
        errors.append(abs(err))
    return errors

print(f"  {'Kp':>8} {'Kd':>8} {'err@0.1s':>12} {'err@0.5s':>12} {'err@1s':>12} {'Converged?':>12}")
for kp, kd in [(100, 20), (300, 50), (300, 10), (600, 80), (1000, 100)]:
    errors = convergence_sim(kp, kd)
    n25  = int(0.1 / (1/250))
    n125 = int(0.5 / (1/250))
    n250 = int(1.0 / (1/250))
    converged = max(errors[n250:]) < 0.005
    print(f"  {kp:>8} {kd:>8} {errors[n25]:>12.4f} {errors[n125]:>12.4f} {errors[n250]:>12.4f} {'✓' if converged else '✗':>12}")

# ══════════════════════════════════════════════════════════════
# PART C: Weight tuning — priority sensitivity
# ══════════════════════════════════════════════════════════════
print("\n" + "─" * 50)
print("PART C: Weight tuning — W1, W_slip sensitivity")
print("─" * 50)

robot_test = make_standing_robot()
robot_test["c"] = np.array([0.0, 0.0, COM_H - 0.05])

print(f"\n  {'W1':>8} {'W_slip':>10} {'slip_norm':>12} {'tau_norm':>12} {'com_accel_z':>14}")

for w1_scale, wslip_scale in [
    (0.1, 1.0), (1.0, 0.1), (1.0, 1.0),
    (1.0, 10.0), (5.0, 1.0), (10.0, 10.0),
]:
    W1_new = w1_scale * 500 * np.eye(3)
    wslip_new = wslip_scale * SLIP_WEIGHT
    P_w, q_w = build_wbc_cost(robot_test, W1=W1_new, slip_weight=wslip_new)
    A_w, l_w, u_w = build_wbc_constraints(robot_test)
    solver = osqp.OSQP()
    solver.setup(P=sp.csc_matrix(P_w), q=q_w, A=sp.csc_matrix(A_w),
                 l=l_w, u=u_w, verbose=False, eps_abs=1e-5, eps_rel=1e-5)
    res = solver.solve()
    if "solved" in res.info.status.lower() and res.x is not None:
        v_dot = res.x[IDX_V]
        f_s   = res.x[IDX_F]
        slip  = robot_test["J_c"] @ v_dot
        tau   = extract_tau(robot_test["M"], robot_test["C"], robot_test["J_c"], v_dot, f_s)
        com_z = (robot_test["J_com"] @ v_dot)[2]
        print(f"  {int(w1_scale*500):>8} {int(wslip_new):>10} {np.linalg.norm(slip):>12.2e} "
              f"{np.linalg.norm(tau):>12.2f} {com_z:>14.4f}")
    else:
        print(f"  {int(w1_scale*500):>8} {int(wslip_new):>10} {'INFEASIBLE':>38}")

# ══════════════════════════════════════════════════════════════
# PART D: Solver robustness
# ══════════════════════════════════════════════════════════════
print("\n" + "─" * 50)
print("PART D: OSQP status interpretation")
print("─" * 50)
print("""
  OSQP status codes and what to do:

  'optimal'           ✓ Perfect — use solution
  'solved_inaccurate' ✓ Usually OK — check feasibility manually
                        (often due to tight tolerances at limits)
  'primal_infeasible' ✗ Constraints impossible — relax constraints:
                        - Increase MU (friction)
                        - Widen tau_min/tau_max
                        - Reduce demanded acceleration
  'dual_infeasible'   ✗ Cost unbounded — check P is PD:
                        - Add W4 regularisation (W4 > 0)
                        - Verify W1, W2 > 0
  'time_limit_reached'⚠ Too slow — reduce tolerance or problem size
  'non_convex'        ✗ P not PSD — check weight matrices are ≥ 0

  Rule: if 'inaccurate', always verify l ≤ A@z ≤ u and tau bounds manually.
""")

# ══════════════════════════════════════════════════════════════
# PART E: Summary tuning guide
# ══════════════════════════════════════════════════════════════
print("─" * 50)
print("PART E: Practical tuning guide")
print("─" * 50)
print(f"""
  STARTING VALUES (from config.py):
    Kp_c={Kp_c}, Kd_c={Kd_c}  (CoM PD)
    Kp_L={Kp_L}, Kd_L={Kd_L}  (angular momentum PD)
    W1={W1[0,0]:.0f}*I3, W2={W2[0,0]:.0f}*I3, W3={W3[0,0]:.2f}*I{NF}
    W4={W4}, W_slip={SLIP_WEIGHT}

  TUNING SEQUENCE (always tune one thing at a time):
    1. Start with Kp_c, Kd_c: increase Kp_c for faster rise,
       increase Kd_c to reduce overshoot.
    2. If unstable: reduce Kp_c or increase Kd_c.
    3. If foot slides: increase W_slip (or MU if floor is slippery).
    4. If torques saturate: reduce Kp_c or increase tau_max.
    5. If orientation drifts: increase W2, Kp_L.
    6. If QP slow/fails: add W4 regularisation, loosen eps_abs/eps_rel.

  RED FLAGS (things that cause mysterious failures):
    - Kd = 0 (no damping) → robot always oscillates
    - W4 = 0 → P_vv may be singular → QP may fail or give NaN
    - Very high Kp with low tau_max → always saturated → no control
    - W_slip too low (<1000) → foot slides → robot falls
""")

# ── 💡 WHY THIS MATTERS ───────────────────────────────────────────────────────
print("💡 Why this matters:")
print("   Tuning is where most time is spent in real robot projects.")
print("   The systematic approach here — one gain at a time, with clear metrics —")
print("   prevents guessing and makes debugging reproducible.")
print("   The debug checklist (6 checks) works for both toy robot and G1.")

# ── 🔬 EXPERIMENTS ────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("🔬 EXPERIMENTS")
print("─" * 60)
print("""
# 1. Set Kd_c = 0 in the convergence_sim and observe oscillation:
#    errors = convergence_sim(kp=300, kd=0)
#    print("Final 50 errors:", errors[-50:])
#    → never converges, oscillates indefinitely

# 2. Find the minimum W_slip that keeps slip < 1e-4:
#    Binary search: w = 1; while True: w *= 2; ...
#    This tells you the minimum penalty needed for your robot geometry.

# 3. Run the real simulation with halved W1 (W1 = 250*I):
#    Edit config.py: W1 = 250 * np.eye(3)
#    uv run python stand_unified.py
#    Does the robot stand? Is it more wobbly?

# 4. Add a new regularisation task: penalise joint acceleration
#    P_vv_joint = np.zeros((NV, NV))
#    P_vv_joint[6:, 6:] = W_joint * np.eye(N_DOF)
#    P_vv += P_vv_joint
#    Does this help with smooth torques?
""")
