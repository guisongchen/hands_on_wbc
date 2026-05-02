"""Step 09 — Inequality constraints: friction cone and torque limits.

The WBC QP has two sets of inequality constraints:

1. FRICTION CONE (on f only):
   Contact force must stay inside the friction pyramid:
     |fx| ≤ μ fz   →  fx - μ fz ≤ 0  and  -fx - μ fz ≤ 0
     |fy| ≤ μ fz   →  fy - μ fz ≤ 0  and  -fy - μ fz ≤ 0
   Combined as A_fric @ f ≤ 0  (4 rows)

2. TORQUE LIMITS (on both v_dot and f):
   From EOM: tau = M_a @ v_dot + C_a - J_c_a^T @ f
   Limits:   tau_min ≤ tau ≤ tau_max
   Rewritten:
     tau_min - C_a ≤ M_a @ v_dot - J_c_a^T @ f ≤ tau_max - C_a

In OSQP format: l ≤ A @ z ≤ u
   - All constraints are expressed as l ≤ A z ≤ u (box format)
   - ≤ 0 becomes: l = -∞, u = 0
   - tau limits: l = tau_min - C_a, u = tau_max - C_a

This step covers:
  1. Friction cone geometry and pyramid approximation
  2. Friction cone as linear inequalities
  3. Torque-limit constraint derivation
  4. OSQP l ≤ A z ≤ u format
  5. Checking constraint activity at solution

Run from single_leg_stand/:
    uv run python hands_on_wbc/step09_constraints.py
"""

import numpy as np
import scipy.sparse as sp
from _wbc_utils import (
    NV, NF, NZ, N_DOF, COM_H,
    IDX_V, IDX_F,
    MU,
    make_standing_robot,
    build_friction_cone, build_wbc_constraints, solve_wbc,
    extract_tau,
)

robot = make_standing_robot()
M     = robot["M"]
C     = robot["C"]
J_c   = robot["J_c"]
f_ref = robot["f_ref"]
tau_min = robot["tau_min"]
tau_max = robot["tau_max"]

print("=" * 60)
print("STEP 09 — Inequality constraints: friction cone + torque limits")
print("=" * 60)

# ── 1. Friction cone geometry ─────────────────────────────────────────────────
print(f"\n[Friction cone geometry (μ = {MU})]")
print("  A contact force f = [fx, fy, fz] must satisfy:")
print(f"    fz > 0           (push, not pull)")
print(f"    |fx| ≤ μ * fz    (lateral friction ≤ {MU} × normal)")
print(f"    |fy| ≤ μ * fz")
print()
print("  This is a CONE in 3D force space.")
print("  Linearised as a pyramid (4-sided) — 4 half-plane inequalities:")
print("    fx - μ fz ≤ 0")
print("    -fx - μ fz ≤ 0")
print("    fy - μ fz ≤ 0")
print("    -fy - μ fz ≤ 0")

# ── 2. Friction cone as linear matrix ─────────────────────────────────────────
print("\n[Friction cone as matrix A_fric @ f ≤ 0]")
A_fric = build_friction_cone()
print(f"  A_fric shape: {A_fric.shape}  (4 constraints, 3 force components)")
print()
print("  A_fric =")
for row in A_fric:
    print(f"    {row}")
print()
print("  A_fric @ f ≤ 0  ↔  4 simultaneous constraints")

# Test some forces
test_forces = {
    "f_ref (feasible)": f_ref,
    "too much x":       np.array([80.0, 0.0, 60.0]),
    "negative z":       np.array([0.0,  0.0, -10.0]),
    "near edge":        np.array([MU * 60.0 * 0.99, 0.0, 60.0]),
}
print()
for name, f_test in test_forces.items():
    violations = A_fric @ f_test
    feasible = np.all(violations <= 1e-6)
    print(f"  {name}: f={f_test}, A@f={violations.round(3)}, feasible={feasible}")

# ── 3. Torque limit derivation ────────────────────────────────────────────────
print("\n[Torque limit constraint derivation]")
print("  From joint-row EOM:")
print("    tau = M_a @ v_dot + C_a - J_c_a^T @ f")
print()
print("  Constraints: tau_min ≤ tau ≤ tau_max")
print("  Substituting:")
print("    tau_min ≤ M_a @ v_dot + C_a - J_c_a^T @ f ≤ tau_max")
print("  Rearranging:")
print("    tau_min - C_a ≤ M_a @ v_dot - J_c_a^T @ f ≤ tau_max - C_a")
print()
M_a     = M[6:, :]
C_a     = C[6:]
J_c_a_T = J_c[:, 6:].T

print(f"  tau_min = {tau_min}")
print(f"  tau_max = {tau_max}")
print(f"  C_a     = {C_a.round(4)}")
print(f"  l_tau   = tau_min - C_a = {(tau_min - C_a).round(4)}")
print(f"  u_tau   = tau_max - C_a = {(tau_max - C_a).round(4)}")

# ── 4. OSQP box format ────────────────────────────────────────────────────────
print("\n[OSQP constraint format: l ≤ A @ z ≤ u]")
print("  OSQP requires ALL constraints in box format.")
print()
print("  Friction cone (A_fric @ f ≤ 0):")
print("    A_z = [zeros(4, NV) | A_fric]   (friction only touches f)")
print("    l   = -inf * ones(4)")
print("    u   = zeros(4)")
print()
print("  Torque limits:")
print("    A_z = [M_a | -J_c_a^T]          (both v_dot and f)")
print("    l   = tau_min - C_a")
print("    u   = tau_max - C_a")

A_full, l_full, u_full = build_wbc_constraints(robot)
print()
print(f"  A_full shape: {A_full.shape}  ({A_full.shape[0]} constraints, {NZ} variables)")
print(f"  l_full = {l_full.round(4)}")
print(f"  u_full = {u_full.round(4)}")
print()
n_fric = 4
n_tau  = N_DOF
print(f"  Rows 0..{n_fric-1}: friction cone (l=-inf, u=0)")
print(f"  Rows {n_fric}..{n_fric+n_tau-1}: torque limits (l=tau_min-C_a, u=tau_max-C_a)")

# ── 5. Constraint activity at solution ────────────────────────────────────────
print("\n[Constraint activity at optimal solution]")
result = solve_wbc(robot)
if result["status"] == "optimal":
    z_sol = result["z"]
    v_dot_sol = z_sol[IDX_V]
    f_sol     = z_sol[IDX_F]

    # Friction cone check
    fric_vals = A_fric @ f_sol
    print(f"  Contact force f = {f_sol.round(4)}")
    print(f"  Friction residuals A_fric @ f = {fric_vals.round(4)}")
    print(f"  Active friction constraints: {np.where(np.abs(fric_vals) < 1e-3)[0].tolist()} (near zero)")
    print()

    # Torque check
    tau_sol = extract_tau(M, C, J_c, v_dot_sol, f_sol)
    A_tau   = np.hstack([M_a, -J_c_a_T])
    tau_residual = A_tau @ z_sol
    l_tau = tau_min - C_a
    u_tau = tau_max - C_a
    print(f"  Torques: {tau_sol.round(4)}")
    print(f"  tau_min: {tau_min}")
    print(f"  tau_max: {tau_max}")
    active_lo = np.where(np.abs(tau_sol - tau_min) < 1e-2)[0]
    active_hi = np.where(np.abs(tau_sol - tau_max) < 1e-2)[0]
    print(f"  Active lower limits: {active_lo.tolist()}")
    print(f"  Active upper limits: {active_hi.tolist()}")
    in_bounds = np.all(tau_sol >= tau_min - 1e-3) and np.all(tau_sol <= tau_max + 1e-3)
    print(f"  Torques within limits: {in_bounds}")
else:
    print(f"  Solver status: {result['status']}")

# ── 6. Force the torque limit to activate ─────────────────────────────────────
print("\n[Stress-test: push CoM down 50 cm — expect large torques]")
robot_stressed = make_standing_robot()
robot_stressed["c"] = np.array([0.0, 0.0, COM_H - 0.5])
result2 = solve_wbc(robot_stressed)
if result2["status"] == "optimal":
    z2 = result2["z"]
    tau2 = extract_tau(M, C, J_c, z2[IDX_V], z2[IDX_F])
    print(f"  Torques (stressed): {tau2.round(4)}")
    for i, (t, tmin, tmax) in enumerate(zip(tau2, tau_min, tau_max)):
        saturated = t <= tmin + 0.1 or t >= tmax - 0.1
        status = "⚠️ SATURATED" if saturated else "OK"
        print(f"    joint {i}: tau={t:.2f}, [{tmin}, {tmax}]  {status}")
else:
    print(f"  Solver: {result2['status']}")

# ── 💡 WHY THIS MATTERS ───────────────────────────────────────────────────────
print("\n💡 Why this matters:")
print("   wbc_v2.py builds these constraints in the same way.")
print("   Common bugs:")
print("   1. Forgetting to subtract C_a from tau limits → wrong feasible region")
print("   2. Wrong sign on J_c_a^T → torque constraint is backwards")
print("   3. Not using -inf for friction lower bound → over-constrains solver")

# ── 🔬 EXPERIMENTS ────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("🔬 EXPERIMENTS")
print("─" * 60)
print(f"""
# 1. What if μ = 0.3 (rubber on ice)?
#    MU = 0.3, rebuild friction cone, check f_ref feasibility
#    Expected: reference force may violate cone → QP needs to compromise

# 2. Tighten torque limits to [−20, 20] Nm:
#    Change tau_min/tau_max in robot dict and re-solve
#    Does QP still find a solution? How does foot slip change?

# 3. Verify OSQP format by manual check:
#    z_sol = solve_wbc(robot)["z"]
#    violations = A_full @ z_sol
#    all_feasible = np.all(l_full - 1e-3 <= violations) and np.all(violations <= u_full + 1e-3)
#    print("All constraints satisfied:", all_feasible)
""")
