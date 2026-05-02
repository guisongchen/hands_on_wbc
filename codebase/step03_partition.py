"""Step 03 — Actuated vs unactuated partition and torque formula.

The EOM  M @ v_dot + C = S^T @ tau + J_c^T @ f  has nv rows.
Rows 0-5  → floating base (NO motor): S^T has zeros here
Rows 6-nv → actuated joints:          S^T = I here

PARTITIONED EOM:
    Base rows  (0:6):   M_b  @ v_dot + C_b  = (J_c^T)[0:6] @ f
    Joint rows (6:nv):  M_a  @ v_dot + C_a  = tau + (J_c^T)[6:] @ f

Rearranging joint rows:
    tau = M_a @ v_dot + C_a - J_c_a^T @ f

Where:
    M_a     = M[6:, :]          (n_dof, nv)  actuated rows of M
    C_a     = C[6:]             (n_dof,)
    J_c_a^T = (J_c.T)[6:, :]   (n_dof, nf)  = (J_c[:, 6:]).T

This step covers:
  1. The partition and why base rows have no torque
  2. Physical meaning of M_a, C_a, J_c_a^T
  3. Deriving and verifying the torque formula
  4. Why C_a matters (gravity/Coriolis compensation)

Run from single_leg_stand/:
    uv run python hands_on_wbc/step03_partition.py
"""

import numpy as np
from _wbc_utils import (
    NV, N_DOF, NF, MASS, GRAVITY,
    make_standing_robot, extract_tau,
    DOF_LABELS,
)

robot = make_standing_robot()
M, C, J_c = robot["M"], robot["C"], robot["J_c"]
f_ref     = robot["f_ref"]
tau_min   = robot["tau_min"]
tau_max   = robot["tau_max"]

print("=" * 60)
print("STEP 03 — Actuated / unactuated partition and torque formula")
print("=" * 60)

# ── 1. The partition ──────────────────────────────────────────────────────────
print("\n[DOF partition]")
print(f"  Total DOFs:     nv    = {NV}")
print(f"  Unactuated:     0..5  = floating base  (x, y, z, rx, ry, rz)")
print(f"  Actuated:       6..{NV-1}  = leg joints     ({N_DOF} joints: hip, knee, ankle)")
print()
print("  Selection matrix S^T conveys this: it has zeros for rows 0-5,")
print("  so base rows carry NO torque. Only contact force + inertia balance them.")

# ── 2. Submatrices ───────────────────────────────────────────────────────────
print("\n[Submatrices from the partition]")

M_a     = M[6:, :]           # actuated rows of full M
C_a     = C[6:]              # actuated rows of C
J_c_a_T = J_c[:, 6:].T      # (J_c[:, 6:]).T = (n_dof, nf)

M_b     = M[:6, :]           # base rows of M
C_b     = C[:6]              # base rows of C
J_c_b_T = J_c[:, :6].T      # base columns of J_c transposed

print(f"  M_a     = M[6:, :]    shape {M_a.shape}     actuated-row inertia")
print(f"  C_a     = C[6:]       shape {C_a.shape}     actuated-row bias (gravity)")
print(f"  J_c_a^T = (J_c[:,6:]).T  shape {J_c_a_T.shape}  contact force → joint torques")
print()
print(f"  M_b     = M[:6, :]    shape {M_b.shape}     base-row inertia")
print(f"  C_b     = C[:6]       shape {C_b.shape}     base-row bias")
print(f"  J_c_b^T = (J_c[:,:6]).T  shape {J_c_b_T.shape}  contact force → base forces")

# ── 3. Torque formula ────────────────────────────────────────────────────────
print("\n[Torque formula: derived from actuated-row EOM]")
print("  Joint rows of EOM:")
print("    M_a @ v_dot + C_a = tau + J_c_a^T @ f")
print("  Solve for tau:")
print("    tau = M_a @ v_dot + C_a - J_c_a^T @ f")
print()
print("  Equivalently (full-matrix form):")
print("    tau = (M @ v_dot + C - J_c^T @ f)[6:]")
print("    (same result — taking rows 6: of the full EOM residual)")

# Verify both forms match
v_dot_test = np.zeros(NV)
f_test     = f_ref
tau_full   = extract_tau(M, C, J_c, v_dot_test, f_test)          # full form
tau_part   = M_a @ v_dot_test + C_a - J_c_a_T @ f_test           # partitioned form
print()
print(f"  v_dot = 0, f = f_ref = {f_ref}")
print(f"  tau (full form):        {tau_full.round(4)}")
print(f"  tau (partition form):   {tau_part.round(4)}")
print(f"  Agree: {np.allclose(tau_full, tau_part)}")

# ── 4. Physical meaning of each term ─────────────────────────────────────────
print("\n[Physical meaning of each torque term]")
print("  tau = M_a @ v_dot  +  C_a  -  J_c_a^T @ f")
print("         ↑                ↑         ↑")
print("  inertia term     gravity/Coriolis   contact reaction")
print()
v_dot_test2 = np.zeros(NV); v_dot_test2[6] = 1.0   # 1 rad/s² hip accel
term_inertia  = M_a @ v_dot_test2
term_gravity  = C_a
term_contact  = -J_c_a_T @ f_ref
print(f"  Example: hip accelerating at 1 rad/s² (v_dot[6]=1), f=f_ref")
print(f"  Inertia  M_a @ v_dot:  {term_inertia.round(4)} Nm")
print(f"  Gravity  C_a:          {term_gravity.round(4)} Nm")
print(f"  Contact -J_c_a^T @ f:  {term_contact.round(4)} Nm")
print(f"  Total tau:             {(term_inertia + term_gravity + term_contact).round(4)} Nm")

# ── 5. C_a matters: gravity compensation ─────────────────────────────────────
print("\n[Why C_a matters: gravity compensation]")
print("  If we ignore C_a (set it to zero), the torque misses gravity compensation.")
print()
tau_no_C = M_a @ v_dot_test + -J_c_a_T @ f_test  # missing C_a
tau_with_C = tau_full
print(f"  tau WITH C_a:    {tau_with_C.round(4)}")
print(f"  tau WITHOUT C_a: {tau_no_C.round(4)}")
print(f"  Difference (C_a): {C_a.round(4)}")
print()
print("  Even at rest (v_dot=0), C_a provides gravity compensation torques.")
print("  Missing C_a → robot's joints don't support gravity → it sags/falls.")

# ── 6. Base-row constraint ────────────────────────────────────────────────────
print("\n[Base-row EOM: contact force must balance gravity on base]")
print("  Base rows: M_b @ v_dot + C_b = J_c_b^T @ f")
print("  This is NOT a control equation — it's automatically satisfied")
print("  by the contact force f through the constraint Jacobian J_c_b^T.")
print()
base_lhs = M_b @ v_dot_test + C_b
base_rhs = J_c_b_T @ f_test
print(f"  M_b @ 0 + C_b (base forces):      {base_lhs.round(4)}")
print(f"  J_c_b^T @ f_ref (contact map):    {base_rhs.round(4)}")
print(f"  Residual (should be small at eq.): {(base_lhs - base_rhs).round(4)}")

# ── 7. J_c_a^T breakdown ─────────────────────────────────────────────────────
print("\n[J_c_a^T: how contact force enters joint torques]")
print("  J_c_a^T = (J_c[:, 6:]).T  — actuated-DOF columns of J_c, transposed")
print(f"  J_c[:, 6:]  shape: {J_c[:, 6:].shape}  (nf=3 rows, n_dof=3 cols)")
print(f"  J_c_a^T     shape: {J_c_a_T.shape}    (n_dof=3 rows, nf=3 cols)")
print()
print("  J_c_a^T @ f = torque due to contact force on each joint")
print("  This is the virtual work principle: f through lever arm of Jacobian")
print()
contact_torque = J_c_a_T @ f_ref
joint_names = ["hip_p", "knee_p", "ankle_p"]
for name, ct in zip(joint_names, contact_torque):
    print(f"  contact torque on {name}: {ct:.4f} Nm")
print()
print("  → These torques REDUCE what the motors need to produce.")

# ── 💡 WHY THIS MATTERS ───────────────────────────────────────────────────────
print("\n💡 Why this matters:")
print("   wbc_v2.py builds the torque-limit constraint using EXACTLY these submatrices:")
print("   M_a = M[6:, :],  C_a = C[6:],  J_c_a_T = J_c[:, 6:].T")
print("   If indices are off (e.g. wrong row slice), torque limits are wrong.")
print("   Wrong torque limits → solver may allow impossible torques → robot breaks.")

# ── 🔬 EXPERIMENTS ────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("🔬 EXPERIMENTS")
print("─" * 60)
print("""
# 1. What if a joint accelerates at 10 rad/s²?
# v_dot_fast = np.zeros(NV); v_dot_fast[6] = 10.0
# tau_fast = extract_tau(M, C, J_c, v_dot_fast, f_ref)
# print("Tau for fast hip accel:", tau_fast)
# Expected: hip torque >> tau_max[0]=100 Nm → torque saturation

# 2. Verify: (J_c.T)[6:, :] == (J_c[:, 6:]).T
# form1 = (J_c.T)[6:, :]
# form2 = (J_c[:, 6:]).T
# print("Two forms equal:", np.allclose(form1, form2))
# Expected: True

# 3. What do base residuals look like?
# (The base rows should be roughly balanced at equilibrium)
# base_residual = M[:6, :] @ np.zeros(NV) + C[:6] - J_c[:, :6].T @ f_ref
# print("Base EOM residual:", base_residual)
# Note: non-zero residual = unbalanced base force (robot accelerating)
""")
