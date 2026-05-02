"""Step 07 — No-slip contact constraint: hard vs soft.

The contact constraint says: foot does NOT move (no-slip).
In velocity:       J_c @ v = 0
In acceleration:   J_c @ v_dot = -J_c_dot @ v   (time-differentiated)

HARD constraint: add as equality in QP
    J_c @ v_dot = -J_c_dot @ v  (bias)

Problem: this is often INFEASIBLE when other constraints conflict,
e.g. friction cone or torque limits prevent the exact required v_dot.

SOFT constraint: add as weighted cost term
    W_slip * || J_c @ v_dot + bias ||^2

This tolerates small foot slip (treated as disturbance) while allowing
other constraints to be satisfied. wbc_v2.py uses SLIP_WEIGHT = 50000.

This step covers:
  1. Hard equality constraint derivation
  2. Why hard constraints fail
  3. Soft slip penalty and its effect on P_vv
  4. Trade-off: slip weight vs task tracking
  5. Checking contact force feasibility

Run from single_leg_stand/:
    uv run python hands_on_wbc/step07_slip_constraint.py
"""

import numpy as np
import osqp
import scipy.sparse as sp
from _wbc_utils import (
    NV, NF, NZ, N_DOF,
    IDX_V, IDX_F,
    SLIP_WEIGHT, MU,
    make_standing_robot, build_wbc_cost, build_wbc_constraints, solve_wbc,
    extract_tau,
)

robot = make_standing_robot()
M     = robot["M"]
C     = robot["C"]
J_c   = robot["J_c"]
f_ref = robot["f_ref"]

print("=" * 60)
print("STEP 07 — No-slip contact constraint: hard vs soft")
print("=" * 60)

# ── 1. Hard constraint derivation ────────────────────────────────────────────
print("\n[Hard equality: J_c @ v_dot = -J_c_dot @ v]")
print("  Differentiate J_c @ v = 0 w.r.t. time:")
print("    d/dt (J_c @ v) = J_c_dot @ v + J_c @ v_dot = 0")
print("    → J_c @ v_dot = -J_c_dot @ v  ← this is the BIAS term")
print()
print("  At rest (v=0): J_c @ v_dot = 0   (foot accel = 0)")
print()
bias = np.zeros(NF)   # v_ref = 0, so J_c_dot @ v = 0
print(f"  bias = J_c_dot @ v = {bias}  (zero at rest)")
print()
print("  Hard constraint in OSQP:")
print("    l = u = -bias   →  J_c @ v_dot must equal -bias exactly")

# ── 2. Why hard constraints fail ─────────────────────────────────────────────
print("\n[Why hard constraints often FAIL]")
print("  The QP has:")
print("    - Friction cone: f must stay inside cone")
print("    - Torque limits: tau within motor bounds")
print("    - Hard no-slip: J_c @ v_dot = -bias")
print()
print("  These three constraints can be mutually INFEASIBLE:")
print("  e.g. to hold foot still, robot needs very large torque,")
print("  but motor is saturated → can't hold foot → slip is unavoidable.")
print()
print("  In that case, the QP has NO SOLUTION (infeasible).")
print("  Hard constraint forces a binary: perfect OR crash.")

# ── 3. Soft constraint as cost term ──────────────────────────────────────────
print(f"\n[Soft slip penalty: W_slip * || J_c @ v_dot + bias ||^2]")
print(f"  W_slip = {SLIP_WEIGHT}")
print()
print("  This adds to the QP cost, not to the constraints:")
print("    P_vv += W_slip * J_c^T @ J_c")
print("    q_v  += W_slip * J_c^T @ bias")
print()
print("  Effect: v_dot that moves foot costs a LOT, so QP avoids it.")
print("  But if truly impossible (friction/torque limited), it pays the cost")
print("  and accepts small slip rather than declaring infeasible.")

W_slip_contrib = SLIP_WEIGHT * J_c.T @ J_c
print()
print(f"  J_c^T @ J_c shape: {(J_c.T @ J_c).shape}")
print(f"  W_slip * J_c^T @ J_c norm: {np.linalg.norm(W_slip_contrib):.2f}")
print()
# Compare to task cost magnitude
W1 = 500 * np.eye(3)
P_com = J_c.T @ W1 @ J_c    # CoM cost contribution (approximate)
print(f"  For comparison, J_c^T @ W1(500) @ J_c norm: {np.linalg.norm(P_com):.2f}")
print(f"  Slip weight dominates by factor: {np.linalg.norm(W_slip_contrib)/np.linalg.norm(P_com):.1f}×")
print(f"  → Slip penalty is MUCH stronger than CoM task")

# ── 4. Comparing hard vs soft ─────────────────────────────────────────────────
print("\n[Comparison: hard equality vs soft penalty]")

def solve_hard_noslip(robot):
    """Try to solve WBC with HARD no-slip equality constraint added."""
    M, C, J_c = robot["M"], robot["C"], robot["J_c"]
    f_ref = robot["f_ref"]
    bias = np.zeros(NF)

    P, q = build_wbc_cost(robot, slip_weight=0)   # no soft slip
    A_ineq, l_ineq, u_ineq = build_wbc_constraints(robot)

    # Add hard equality: J_c @ v_dot = -bias
    n_hard = NF
    A_hard_v = J_c
    A_hard_f = np.zeros((NF, NF))
    A_hard = np.hstack([A_hard_v, A_hard_f])    # (NF, NZ)
    l_hard = -bias
    u_hard = -bias

    A_full = np.vstack([A_ineq, A_hard])
    l_full = np.concatenate([l_ineq, l_hard])
    u_full = np.concatenate([u_ineq, u_hard])

    solver = osqp.OSQP()
    solver.setup(
        P=sp.csc_matrix(P), q=q,
        A=sp.csc_matrix(A_full), l=l_full, u=u_full,
        warm_starting=True,
        verbose=False,
        eps_abs=1e-5, eps_rel=1e-5,
    )
    res = solver.solve()
    return res.info.status, res.x if "solved" in res.info.status.lower() else None

status_hard, z_hard = solve_hard_noslip(robot)
print(f"  Hard no-slip QP status: '{status_hard}'")
if z_hard is not None:
    print(f"  v_dot (hard): {z_hard[IDX_V].round(4)}")
    print(f"  J_c @ v_dot (should be 0): {(J_c @ z_hard[IDX_V]).round(6)}")
else:
    print("  Hard constraint QP infeasible or failed — this is expected!")
print()

result_soft = solve_wbc(robot)   # uses SLIP_WEIGHT internally
print(f"  Soft slip QP status: '{result_soft['status']}'")
if result_soft["status"] == "optimal":
    v_dot_soft = result_soft["z"][IDX_V]
    slip = J_c @ v_dot_soft + bias
    print(f"  v_dot (soft): {v_dot_soft.round(4)}")
    print(f"  J_c @ v_dot (residual slip): {slip.round(6)}")
    print(f"  Slip norm: {np.linalg.norm(slip):.2e}")

# ── 5. Slip weight sensitivity ────────────────────────────────────────────────
print("\n[Slip weight sensitivity]")
print("  What happens as we increase/decrease W_slip?")
for w in [100, 1000, 10000, 50000, 200000]:
    P_w, q_w = build_wbc_cost(robot, slip_weight=w)
    A_w, l_w, u_w = build_wbc_constraints(robot)
    solver = osqp.OSQP()
    solver.setup(
        P=sp.csc_matrix(P_w), q=q_w,
        A=sp.csc_matrix(A_w), l=l_w, u=u_w,
        verbose=False, eps_abs=1e-5, eps_rel=1e-5,
    )
    res = solver.solve()
    if "solved" in res.info.status.lower() and res.x is not None:
        v_dot_w = res.x[IDX_V]
        slip_w = J_c @ v_dot_w
        tau_w = extract_tau(M, C, J_c, v_dot_w, res.x[IDX_F])
        print(f"  W_slip={w:7d}: slip_norm={np.linalg.norm(slip_w):.2e}, "
              f"tau={tau_w.round(2)}")
    else:
        print(f"  W_slip={w:7d}: {res.info.status}")

# ── 6. Contact force feasibility check ───────────────────────────────────────
print("\n[Contact force feasibility: must stay in friction cone]")
result = solve_wbc(robot)
if result["status"] == "optimal":
    f_sol = result["z"][IDX_F]
    fx, fy, fz = f_sol
    print(f"  f = [{fx:.3f}, {fy:.3f}, {fz:.3f}]")
    print(f"  Fz > 0: {fz > 0}  (must push, not pull)")
    print(f"  |Fx| ≤ μ*Fz: |{fx:.3f}| ≤ {MU}*{fz:.3f} = {MU*fz:.3f} → {abs(fx) <= MU*fz}")
    print(f"  |Fy| ≤ μ*Fz: |{fy:.3f}| ≤ {MU}*{fz:.3f} = {MU*fz:.3f} → {abs(fy) <= MU*fz}")
    if fz > 0 and abs(fx) <= MU*fz and abs(fy) <= MU*fz:
        print("  ✓ Contact force is feasible (inside friction cone)")
    else:
        print("  ✗ Contact force violates friction cone!")

# ── 💡 WHY THIS MATTERS ───────────────────────────────────────────────────────
print("\n💡 Why this matters:")
print("   wbc_v2.py uses soft no-slip (SLIP_WEIGHT=50000) precisely because")
print("   hard equality is too brittle for a real biped with limited torque.")
print("   If robot stumbles or hits a limit, soft constraint gracefully degrades.")
print("   Too low SLIP_WEIGHT → robot foot slides; too high → same as hard (may fail).")

# ── 🔬 EXPERIMENTS ────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("🔬 EXPERIMENTS")
print("─" * 60)
print(f"""
# 1. Try W_slip = 1 (almost no slip penalty)
#    P, q = build_wbc_cost(robot, slip_weight=1)
#    What is the residual foot velocity?
#    Is the torque smaller (less force needed to hold task)?

# 2. Simulate disturbance: add external horizontal force to base
#    (modify C[0] += 50)  — horizontal push
#    How does slip_norm change with W_slip?
#    When does the friction cone constraint activate?

# 3. What if μ = 0.1 (very slippery floor)?
#    Decrease MU in _wbc_utils.py, re-run
#    Expected: friction cone becomes very tight → slip increases or QP is tighter
""")
