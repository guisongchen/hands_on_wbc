"""Step 04 — Decision variable z = [v_dot, f] and index slices.

In WBC we solve a single QP for ALL unknowns simultaneously:
    z = [v_dot (NV×1), f (NF×1)]   → total NZ = NV + NF dimensions

Why a single vector?
  - v_dot and f are coupled through the EOM and contact constraints
  - Solving separately (e.g. first f then v_dot) is suboptimal
  - One QP → globally consistent solution respecting all constraints

Index slices:
    IDX_V  = slice(0, NV)       v_dot part of z
    IDX_F  = slice(NV, NZ)      f part of z

So  z[IDX_V] == v_dot,   z[IDX_F] == f

This step covers:
  1. Motivation and layout of z
  2. Index slices and reconstruction
  3. How P and q are blocked to match z
  4. How A (constraints) is blocked too

Run from single_leg_stand/:
    uv run python hands_on_wbc/step04_decision_variable.py
"""

import numpy as np
from _wbc_utils import (
    NV, NF, NZ, N_DOF,
    IDX_V, IDX_F,
    make_standing_robot, solve_wbc,
)

robot = make_standing_robot()

print("=" * 60)
print("STEP 04 — Decision variable z = [v_dot, f] and index slices")
print("=" * 60)

# ── 1. Layout ─────────────────────────────────────────────────────────────────
print(f"\n[Decision variable layout]")
print(f"  NV  = {NV}  → v_dot dimensions")
print(f"  NF  = {NF}  → f dimensions  (3D contact force)")
print(f"  NZ  = NV + NF = {NZ}")
print()
print(f"  z = [v_dot[0..{NV-1}],  f[0..{NF-1}]]")
print(f"       ↑ indices 0..{NV-1}      ↑ indices {NV}..{NZ-1}")
print()
print(f"  IDX_V = slice(0, {NV})    → z[IDX_V] == v_dot")
print(f"  IDX_F = slice({NV}, {NZ})   → z[IDX_F] == f")

# ── 2. Constructing and unpacking z ───────────────────────────────────────────
print("\n[Constructing and unpacking z]")
v_dot_eg = np.zeros(NV); v_dot_eg[6:] = [0.1, -0.2, 0.3]   # some accel
f_eg     = np.array([2.0, -1.0, 50.0])                       # some force

z_eg = np.zeros(NZ)
z_eg[IDX_V] = v_dot_eg
z_eg[IDX_F] = f_eg

print(f"  v_dot example: {v_dot_eg}")
print(f"  f example:     {f_eg}")
print(f"  z assembled:   {z_eg}")
print()
print(f"  Recover v_dot: z[IDX_V] = {z_eg[IDX_V]}")
print(f"  Recover f:     z[IDX_F] = {z_eg[IDX_F]}")
print(f"  Round-trip ok: {np.allclose(z_eg[IDX_V], v_dot_eg) and np.allclose(z_eg[IDX_F], f_eg)}")

# ── 3. Block structure of P (cost Hessian) ────────────────────────────────────
print("\n[Block structure of cost Hessian P  (NZ × NZ)]")
print("  P is block-diagonal:")
print("  ┌                 ┐")
print("  │  P_vv (NV×NV)   0      │  ← v_dot cost")
print("  │  0        P_ff (NF×NF) │  ← force cost")
print("  └                 ┘")
print()
print("  P_vv: task acceleration objectives (CoM, angular momentum, slip)")
print("  P_ff: force regularisation (keep f near reference)")
print()
print("  Construction:")
print("    P = np.zeros((NZ, NZ))")
print("    P[IDX_V, IDX_V] = P_vv")
print("    P[IDX_F, IDX_F] = P_ff")
print()
# Demo
P_vv_demo = 10 * np.eye(NV)   # simplified
P_ff_demo =  1 * np.eye(NF)
P_demo = np.zeros((NZ, NZ))
P_demo[np.ix_(np.arange(*IDX_V.indices(NZ)), np.arange(*IDX_V.indices(NZ)))] = P_vv_demo
P_demo[np.ix_(np.arange(*IDX_F.indices(NZ)), np.arange(*IDX_F.indices(NZ)))] = P_ff_demo
print(f"  P is block-diagonal: {np.allclose(P_demo[:NV, NV:], 0) and np.allclose(P_demo[NV:, :NV], 0)}")
print(f"  P top-left  (P_vv) norm: {np.linalg.norm(P_demo[:NV, :NV]):.2f}")
print(f"  P bot-right (P_ff) norm: {np.linalg.norm(P_demo[NV:, NV:]):.2f}")
print(f"  P off-diag norms: {np.linalg.norm(P_demo[:NV, NV:]):.2f}, {np.linalg.norm(P_demo[NV:, :NV]):.2f}")

# ── 4. Block structure of q (cost gradient) ───────────────────────────────────
print("\n[Block structure of cost gradient q  (NZ×1)]")
print("  q = [q_v (NV×1), q_f (NF×1)]")
print("  q_v: linear terms for v_dot  (desired task accelerations)")
print("  q_f: linear terms for f      (force tracking reference)")
print()
print("  Construction:")
print("    q = np.zeros(NZ)")
print("    q[IDX_V] = q_v")
print("    q[IDX_F] = q_f")

# ── 5. Constraints ────────────────────────────────────────────────────────────
print("\n[Constraint matrix A and vectors l, u  (for l ≤ A z ≤ u)]")
print("  A has columns partitioned by z:")
print("  A = [A_v (n_con × NV) | A_f (n_con × NF)]")
print()
print("  Example: friction cone on f only → A_v columns are zero")
print("    A_fric z ≤ u  →  [0 | A_fric_f] @ [v_dot; f] ≤ u")
print()
print("  Example: torque limit on both v_dot and f")
print("    M_a @ v_dot - J_c_a^T @ f ≤ tau_max - C_a")
print("    → A = [M_a | -J_c_a^T], l = tau_min - C_a, u = tau_max - C_a")
print()
print("  Insight: cross-terms in A are what couple v_dot and f in constraints.")
print("  This coupling is why we MUST solve them together in one QP.")

# ── 6. Actual solve and verify ────────────────────────────────────────────────
print("\n[Solve full WBC QP and inspect z]")
result = solve_wbc(robot)
if result["status"] == "optimal":
    z_sol    = result["z"]
    v_dot_sol = z_sol[IDX_V]
    f_sol    = z_sol[IDX_F]
    print(f"  Solver status: {result['status']}")
    print(f"  z length: {len(z_sol)} (expected {NZ})")
    print()
    print(f"  v_dot = z[IDX_V] = {v_dot_sol.round(4)}")
    print(f"  f     = z[IDX_F] = {f_sol.round(4)}")
    print()
    # Torque from solution
    M, C, J_c = robot["M"], robot["C"], robot["J_c"]
    J_c_a_T = J_c[:, 6:].T
    tau = M[6:, :] @ v_dot_sol + C[6:] - J_c_a_T @ f_sol
    print(f"  tau (from z):  {tau.round(4)} Nm")
    print(f"  tau_min:       {robot['tau_min']}")
    print(f"  tau_max:       {robot['tau_max']}")
    in_limits = np.all(tau >= robot['tau_min'] - 1e-3) and np.all(tau <= robot['tau_max'] + 1e-3)
    print(f"  Torque within limits: {in_limits}")
else:
    print(f"  Solver status: {result['status']}")

# ── 💡 WHY THIS MATTERS ───────────────────────────────────────────────────────
print("\n💡 Why this matters:")
print("   wbc_v2.py assembles z, P, q, A, l, u with exactly these index conventions.")
print("   When debugging, checking the shapes is step 1:")
print(f"     z:   ({NZ},)")
print(f"     P:   ({NZ}, {NZ})")
print(f"     q:   ({NZ},)")
print("     A:   (n_constraints, NZ)")
print("   Wrong shapes → osqp complains or silently gives garbage results.")

# ── 🔬 EXPERIMENTS ────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("🔬 EXPERIMENTS")
print("─" * 60)
print("""
# 1. Verify index slice arithmetic
# IDX_V = slice(0, NV)
# IDX_F = slice(NV, NZ)
# list(range(NZ))[IDX_V]   → [0, 1, ..., NV-1]
# list(range(NZ))[IDX_F]   → [NV, ..., NZ-1]

# 2. Check that P is symmetric positive semi-definite
# result = solve_wbc(robot)
# P = result["P"]   # if solve_wbc returns it
# eigvals = np.linalg.eigvalsh(P)
# print("P eigenvalues (should be >= 0):", eigvals.round(4))

# 3. Try adding extra contact forces (e.g. NF=6 for two contacts)
# NV=9, NF=6, NZ=15 → re-check all index slices
""")
