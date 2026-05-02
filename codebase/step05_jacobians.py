"""Step 05 — Jacobians and frame conventions.

In WBC we use three Jacobians, each mapping joint velocities (v) to some
task-space velocity:

    J_com  (3 × NV)  — CoM linear velocity: p_com_dot = J_com @ v
    J_L    (3 × NV)  — angular momentum:    L          = J_L  @ v   (centroidal)
    J_c    (3 × NV)  — contact point vel:   v_contact  = J_c  @ v

Accelerations (what the QP needs):
    p_com_ddot = J_com @ v_dot + J_com_dot @ v
    L_dot      = J_L  @ v_dot + J_L_dot  @ v
    v_c_dot    = J_c  @ v_dot + J_c_dot  @ v     (= 0 for no-slip)

This step covers:
  1. Shape and meaning of each Jacobian
  2. World vs body frame — all Jacobians here are in world frame
  3. Jacobian-transpose: mapping forces back to joint torques
  4. Null space: motions that J can't measure
  5. Jacobian time-derivative (J_dot @ v) bias terms

Run from single_leg_stand/:
    uv run python hands_on_wbc/step05_jacobians.py
"""

import numpy as np
from _wbc_utils import (
    NV, NF, N_DOF, MASS, COM_H,
    make_standing_robot, extract_tau,
    DOF_LABELS,
)

robot = make_standing_robot()
M     = robot["M"]
C     = robot["C"]
J_com = robot["J_com"]
J_L   = robot["J_L"]
J_c   = robot["J_c"]
v_ref = robot["v"]
f_ref = robot["f_ref"]

print("=" * 60)
print("STEP 05 — Jacobians and frame conventions")
print("=" * 60)

# ── 1. Shapes ─────────────────────────────────────────────────────────────────
print("\n[Jacobian shapes]")
print(f"  J_com  shape: {J_com.shape}   (3 DoF → CoM {3}D linear velocity)")
print(f"  J_L    shape: {J_L.shape}   (3 DoF → angular momentum {3}D)")
print(f"  J_c    shape: {J_c.shape}    (3 DoF → contact point {3}D velocity)")
print()
print("  Each row corresponds to one task-space direction: x, y, z")
print("  Each column corresponds to one generalized velocity")
print()
for i, label in enumerate(DOF_LABELS):
    print(f"  col {i}: {label}")

# ── 2. Frame convention ───────────────────────────────────────────────────────
print("\n[Frame convention: WORLD frame]")
print("  All Jacobians are expressed in the WORLD (inertial) frame.")
print("  This means rows correspond to world x, y, z axes.")
print()
print("  World frame: z = up, x = forward, y = lateral")
print()
print("  J_com rows:")
print(f"    row 0 (x): {J_com[0].round(4)}")
print(f"    row 1 (y): {J_com[1].round(4)}")
print(f"    row 2 (z): {J_com[2].round(4)}")
print()
print("  J_c rows (contact point = foot):")
print(f"    row 0 (x): {J_c[0].round(4)}")
print(f"    row 1 (y): {J_c[1].round(4)}")
print(f"    row 2 (z): {J_c[2].round(4)}")
print()
print("  Insight: J_c row 2 maps v → foot z-velocity.")
print("  No-slip means J_c @ v = 0 in all 3 directions (world frame).")

# ── 3. Velocity mapping demo ──────────────────────────────────────────────────
print("\n[Velocity mapping: v → task velocities]")
print("  At equilibrium v=0, everything is zero.")
print("  Let's perturb: base rises at 0.1 m/s (v[2]=0.1)")
v_perturb = np.zeros(NV)
v_perturb[2] = 0.1   # base z velocity
com_vel  = J_com @ v_perturb
L_rate   = J_L  @ v_perturb
foot_vel = J_c  @ v_perturb
print(f"  v = e_z*0.1 (base rises)")
print(f"  J_com @ v (CoM velocity):       {com_vel.round(4)}")
print(f"  J_L   @ v (angular momentum):   {L_rate.round(4)}")
print(f"  J_c   @ v (foot velocity):      {foot_vel.round(4)}")
print()
print("  CoM moves with base, foot stays (foot is in contact → pinned).")

# ── 4. Jacobian transpose: force → torque ─────────────────────────────────────
print("\n[Jacobian transpose: J^T maps forces to joint torques]")
print("  Virtual work principle:")
print("    δW = force · δr = force · (J δq) = (J^T force) · δq")
print("  So  J^T @ F  = generalised torque vector (length NV)")
print()
# CoM force → generalised
F_gravity = np.array([0, 0, -MASS * 9.81])
tau_grav  = J_com.T @ F_gravity
print(f"  Gravity on CoM ({F_gravity}) mapped to generalised forces:")
print(f"  J_com^T @ F_grav = {tau_grav.round(4)}")
print(f"  (First 6: base forces/torques, last {N_DOF}: joint torques)")
print()
# Contact force → generalised
tau_contact = J_c.T @ f_ref
print(f"  Contact force f_ref={f_ref} mapped to generalised forces:")
print(f"  J_c^T @ f_ref = {tau_contact.round(4)}")
print(f"  Actuated joint portion (last {N_DOF}): {tau_contact[6:].round(4)}")

# ── 5. Null space ─────────────────────────────────────────────────────────────
print("\n[Null space of a Jacobian]")
print("  v is in null(J) ⟺ J @ v = 0 — the task cannot 'see' this motion.")
print()
# Null space of J_c (3×NV): NV-3 = 6 dimensional null space
_, s, Vt = np.linalg.svd(J_c)
null_basis = Vt[NF:].T          # columns = null space basis vectors
print(f"  J_c: {J_c.shape},  rank = {np.sum(s > 1e-9)},  null dim = {NV - np.sum(s > 1e-9)}")
print()
n0 = null_basis[:, 0]
print(f"  First null vector: {n0.round(4)}")
print(f"  J_c @ null_vec = {(J_c @ n0).round(6)}  (should be ≈ 0)")

# ── 6. Jacobian derivative bias ───────────────────────────────────────────────
print("\n[Jacobian time-derivative bias: J_dot @ v]")
print("  Acceleration = J @ v_dot + J_dot @ v")
print("  The J_dot @ v term is the bias/Coriolis in task space.")
print()
print("  In wbc_v2.py, J_dot @ v is approximated by finite difference:")
print("    bias = (J_c(t) - J_c(t-dt)) / dt @ v")
print()
print("  For our analytical toy robot at rest, v=0 → bias=0.")
J_c_dot_bias = np.zeros(NF)   # v_ref = 0
foot_accel_at_rest = J_c @ np.zeros(NV) + J_c_dot_bias
print(f"  J_c @ v_dot + J_c_dot @ v  (v=0) = {foot_accel_at_rest}")
print()
print("  During motion, bias is non-zero and must be subtracted from")
print("  the constraint: J_c @ v_dot = -J_c_dot @ v  (no-slip condition).")

# ── 7. Jacobian quality check ─────────────────────────────────────────────────
print("\n[Jacobian quality checks]")
for name, J in [("J_com", J_com), ("J_L", J_L), ("J_c", J_c)]:
    rank = np.linalg.matrix_rank(J)
    cond = np.linalg.cond(J)
    print(f"  {name}: rank={rank}/{J.shape[0]}, cond={cond:.2f}")
    if rank < J.shape[0]:
        print(f"    ⚠️  Rank-deficient: robot may be in a singular configuration!")
    if cond > 1000:
        print(f"    ⚠️  High condition number: numerically ill-conditioned!")

# ── 💡 WHY THIS MATTERS ───────────────────────────────────────────────────────
print("\n💡 Why this matters:")
print("   wbc_v2.py calls mj_jacSubtreeCom, mj_jacBody, mj_jac* to get Jacobians")
print("   — all in world frame by default in MuJoCo.")
print("   Mixing world/body frame Jacobians → incorrect task-space forces")
print("   → robot drifts or oscillates even with correct gains.")
print()
print("   The bias term J_dot @ v is small but important at high speed.")
print("   wbc_v2.py estimates it with finite differences on J_c.")

# ── 🔬 EXPERIMENTS ────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("🔬 EXPERIMENTS")
print("─" * 60)
print(f"""
# 1. What is rank of J_c at a singular configuration?
#    (e.g. knee fully extended — leg is straight, no vertical contact force)
#    Inspect singular values: _, s, _ = np.linalg.svd(J_c)
#    print("J_c singular values:", s)
#    Small singular values → near singularity → QP may be badly conditioned

# 2. Verify null space
#    null_basis has {NV - NF} columns.  Pick one and check:
#    J_c @ null_basis[:, i] ≈ 0 for all i

# 3. Perturbation: hip flexion at 1 rad/s (v[6]=1)
#    What is the resulting CoM velocity?
#    v = np.zeros(NV); v[6] = 1.0
#    print("CoM vel:", J_com @ v)
#    print("Foot vel:", J_c @ v)  — should the foot move?
""")
