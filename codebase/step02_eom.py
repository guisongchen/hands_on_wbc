"""Step 02 — Floating-base equations of motion.

The EOM for a floating-base robot:

    M(q) @ v_dot + C(q,v) = S^T @ tau + J_c^T @ f

Where:
    M      : (nv, nv)   generalised mass matrix  (SPD)
    v_dot  : (nv,)      generalised acceleration
    C      : (nv,)      bias forces (gravity + Coriolis + centrifugal)
    S      : (n_dof, nv) selection matrix: S^T picks actuated DOF rows
    tau    : (n_dof,)   actuated-joint torques
    J_c    : (nf, nv)   contact Jacobian (linear velocity at foot)
    f      : (nf,)      contact force (GRF)

Floating-base structure:
    - Base DOFs 0..5 have NO actuator → S^T tau has zeros there
    - Joint DOFs 6..nv-1 are actuated

This step covers:
  1. Shape and meaning of M, C, S, J_c, tau, f
  2. Why M is block-structured (base/joints/coupling)
  3. EOM balance check at standing equilibrium
  4. Gravity lives in C; what happens when v=0

Run from single_leg_stand/:
    uv run python hands_on_wbc/step02_eom.py
"""

import numpy as np
from _wbc_utils import (
    NV, N_DOF, NF, MASS, GRAVITY,
    make_standing_robot, extract_tau,
)

robot = make_standing_robot()
M  = robot["M"]
C  = robot["C"]
J_c = robot["J_c"]
f_ref = robot["f_ref"]

print("=" * 60)
print("STEP 02 — Floating-base equations of motion")
print("=" * 60)

# ── 1. EOM structure ──────────────────────────────────────────────────────────
print("""
[Full EOM]

  M(q) @ v_dot + C(q,v) = S^T @ tau + J_c^T @ f

  Left side  = inertial forces (acceleration) + bias forces
  Right side = control input (torques) + contact forces

  Each term explained:
    M      : mass matrix  — how much force is needed per unit acceleration
    v_dot  : what we're solving for in WBC
    C      : gravity, Coriolis, centrifugal — always present
    S^T    : routes actuated torques to actuated DOF rows
    tau    : what we ultimately send to motors
    J_c^T  : maps contact force to generalised coordinates
    f      : ground reaction force (from MPC)
""")

# ── 2. Dimensions ─────────────────────────────────────────────────────────────
print("[Dimensions for toy robot (nv=9)]")
print(f"  M    : ({NV}, {NV})")
print(f"  v_dot: ({NV},)")
print(f"  C    : ({NV},)")
print(f"  S^T  : ({NV}, {N_DOF})   ← zeros for base rows, I for joint rows")
print(f"  tau  : ({N_DOF},)")
print(f"  J_c^T: ({NV}, {NF})")
print(f"  f    : ({NF},)")
print()
print("[Dimensions for real G1 robot (nv=29)]")
print("  M    : (29, 29)")
print("  v_dot: (29,)")
print("  C    : (29,)")
print("  S^T  : (29, 23)   ← 6 zeros rows (base) + 23×23 I (joints)")
print("  tau  : (23,)")
print("  J_c^T: (29, 3)")
print("  f    : (3,)")

# ── 3. Selection matrix S ─────────────────────────────────────────────────────
print("\n[Selection matrix S^T]")
S_T = np.zeros((NV, N_DOF))
S_T[6:, :] = np.eye(N_DOF)   # joints start at row 6
print(f"  S^T shape: {S_T.shape}")
print("  S^T:")
for row_i, row in enumerate(S_T):
    label = ["base_x","base_y","base_z","base_rx","base_ry","base_rz",
             "hip_p","knee_p","ankle_p"][row_i]
    print(f"    row {row_i} ({label:10s}): {row.astype(int)}")
print()
print("  → Base rows 0-5 are all zeros: no torque on floating base DOFs")
print("  → Joint rows 6-8 are identity: torque maps directly to joint DOF")

# ── 4. Mass matrix M ──────────────────────────────────────────────────────────
print("\n[Mass matrix M]")
print(f"  M shape: {M.shape}")
print(f"  M is symmetric: {np.allclose(M, M.T)}")
eigvals = np.linalg.eigvalsh(M)
print(f"  M is SPD (all eigenvalues > 0): {np.all(eigvals > 0)}")
print(f"  Smallest eigenvalue: {eigvals.min():.4f}")
print(f"  Largest  eigenvalue: {eigvals.max():.4f}")
print()
print("  Block structure (each block represents a sub-matrix):")
blocks = {
    "M_tt (base trans×trans)": M[0:3, 0:3],
    "M_rr (base rot×rot)":     M[3:6, 3:6],
    "M_jj (joints×joints)":    M[6:9, 6:9],
    "M_rj (base rot×joints)":  M[3:6, 6:9],
}
for name, blk in blocks.items():
    print(f"  {name}: diag ≈ {np.diag(blk).round(3)}")
print()
print("  M_tt = mass * I: translating the whole robot requires force = mass*accel")
print("  M_jj: joint inertia (includes distal link contributions)")
print("  M_rj: coupling — rotating base creates joint inertia coupling")

# ── 5. Bias forces C ──────────────────────────────────────────────────────────
print("\n[Bias forces C (at v=0, gravity only)]")
print("  C = gravity_forces + Coriolis + centrifugal")
print("  At v=0: Coriolis=0, centrifugal=0 → C = gravity_forces only")
print()
labels = ["base_x","base_y","base_z","base_rx","base_ry","base_rz",
          "hip_p","knee_p","ankle_p"]
for i, (lbl, ci) in enumerate(zip(labels, C)):
    print(f"  C[{i}] ({lbl:10s}): {ci:8.4f} N or Nm")
print()
print("  C[2] = -m*g: gravity resists upward base acceleration")
print("  C[6,7] = small gravity projections through leg joints")

# ── 6. EOM balance at equilibrium ────────────────────────────────────────────
print("\n[EOM balance check at standing equilibrium]")
print("  At equilibrium: v=0, v_dot=0")
print("  EOM: M*0 + C = S^T * tau_eq + J_c^T * f_ref")
print("  → tau_eq = (C - J_c^T * f_ref)[6:]   (gravity/contact balance)")
print()

tau_eq = extract_tau(M, C, J_c, np.zeros(NV), f_ref)

# Verify EOM residual
lhs = M @ np.zeros(NV) + C
rhs = S_T @ tau_eq + J_c.T @ f_ref
residual = lhs - rhs

print(f"  tau_eq = {tau_eq.round(4)} Nm")
print()
print("  EOM residual |lhs - rhs|:")
for i, (lbl, r) in enumerate(zip(labels, residual)):
    flag = "←" if abs(r) > 1e-3 else ""
    print(f"    [{i}] {lbl:10s}: {r:10.4f}  {flag}")

print()
note = "✓ EOM balanced" if np.max(np.abs(residual)) < 1e-2 else "✗ Check C/f_ref"
print(f"  Max residual: {np.max(np.abs(residual)):.4f}   {note}")
print()
print("  The base residual (rows 0-5) represents the constraint force required")
print("  to keep the base in equilibrium — satisfied by the contact force J_c^T*f.")

# ── 7. What happens without contact ──────────────────────────────────────────
print("\n[EOM without contact force (f=0)]")
tau_no_contact = extract_tau(M, C, J_c, np.zeros(NV), np.zeros(NF))
print(f"  tau needed if f=0: {tau_no_contact.round(4)} Nm")
print(f"  tau with f=f_ref:  {tau_eq.round(4)} Nm")
print()
print("  The contact force provides a 'free' reaction force —")
print("  joints need LESS torque when the foot is on the ground.")

# ── 💡 WHY THIS MATTERS ───────────────────────────────────────────────────────
print("\n💡 Why this matters:")
print("   robot_model.py.compute_mass_matrix() returns M.")
print("   robot_model.py.compute_coriolis_gravity() returns C.")
print("   These are the fundamental inputs to WBC. If M or C are stale")
print("   (not updated after mj_step), WBC computes wrong torques.")

# ── 🔬 EXPERIMENTS ────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("🔬 EXPERIMENTS")
print("─" * 60)
print("""
# 1. Verify M is SPD by trying to Cholesky-decompose it:
# L = np.linalg.cholesky(M)
# print("Cholesky succeeded:", L is not None)
# Expected: success (M SPD)

# 2. What is the condition number of M?
# cond = np.linalg.cond(M)
# print("Condition number:", cond)
# Expected: moderate (~10-100); very large means ill-conditioned

# 3. What does C look like when v is non-zero?
# (Coriolis and centrifugal terms appear)
# v_moving = np.zeros(NV); v_moving[0] = 0.5  # base moving in x
# C_moving = M @ ... (need actual robot to compute; see step11)

# 4. Verify the EOM manually for tau_eq:
# lhs = C  (since M@0 = 0)
# rhs = S_T @ tau_eq + J_c.T @ f_ref
# print("EOM residual:", np.linalg.norm(lhs - rhs))
# Expected: ~0
""")
