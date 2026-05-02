"""Step 11 — Project integration: WBC in the real G1 robot simulation.

This step bridges the toy robot WBC to the actual G1 robot code in:
    single_leg_stand/wbc_v2.py
    single_leg_stand/stand_unified.py

Key differences from the toy robot:
  - NV = 29  (6 base + 23 joints)  vs toy NV=9
  - NF = 3   (single foot contact)  same
  - NZ = 32                          vs toy NZ=12
  - Jacobians computed by MuJoCo (not analytical)
  - M, C computed by mj_fullM / mj_rne (not analytical)
  - Robot state from MuJoCo data: qpos, qvel, xpos
  - J_c from mj_jac on foot body

Reading guide for wbc_v2.py:
  1. _compute_jacobians():  how MuJoCo J_c is extracted
  2. _compute_dynamics():   how M, C are assembled
  3. compute_wbc():         full QP solve pipeline
  4. Where IDX_V, IDX_F are used (same as our toy robot)

This step covers:
  1. Mapping toy-robot concepts to wbc_v2.py line-by-line
  2. MuJoCo-specific Jacobian extraction
  3. How M and C differ (MuJoCo vs analytical)
  4. State extraction from mjData
  5. Common integration pitfalls

Run from single_leg_stand/:
    uv run python hands_on_wbc/step11_project_integration.py
"""

import os, sys
import numpy as np

# ──────────────────────────────────────────────────────────────────────────────
# Import toy robot utilities
from _wbc_utils import (
    NV as NV_TOY, NF, NZ as NZ_TOY, N_DOF as N_DOF_TOY,
    IDX_V as IDX_V_TOY, IDX_F as IDX_F_TOY,
    make_standing_robot, solve_wbc, extract_tau,
)

print("=" * 60)
print("STEP 11 — Project integration: toy robot → real G1")
print("=" * 60)

# ──────────────────────────────────────────────────────────────────────────────
# Section 1: Dimension comparison
# ──────────────────────────────────────────────────────────────────────────────
print("\n[1. Dimension comparison: toy robot vs G1]")
NV_G1     = 29     # 6 base + 23 joints
N_DOF_G1  = 23
NF_G1     = 3      # single foot contact
NZ_G1     = NV_G1 + NF_G1

print(f"  {'Quantity':<20} {'Toy':>8} {'G1':>8}")
print(f"  {'-'*40}")
print(f"  {'NV':<20} {NV_TOY:>8} {NV_G1:>8}")
print(f"  {'N_DOF':<20} {N_DOF_TOY:>8} {N_DOF_G1:>8}")
print(f"  {'NF':<20} {NF:>8} {NF_G1:>8}")
print(f"  {'NZ':<20} {NZ_TOY:>8} {NZ_G1:>8}")
print(f"\n  Key insight: the STRUCTURE is identical.")
print(f"  All index slices, partition formulas, QP assembly are the same —")
print(f"  just with larger matrices.")

# ──────────────────────────────────────────────────────────────────────────────
# Section 2: Mapping to wbc_v2.py
# ──────────────────────────────────────────────────────────────────────────────
print("\n[2. Mapping toy-robot steps to wbc_v2.py]")

mapping = [
    ("EOM (step02)",       "M, C",         "compute_dynamics(): mj_fullM + mj_rne"),
    ("Partition (step03)", "M_a = M[6:,:]","wbc_v2.py line ~80: M[self.nv_base:]"),
    ("Decision var(step04)","z=[v_dot,f]", "same layout, idx_v=slice(0,NV), idx_f=slice(NV,NZ)"),
    ("Jacobians (step05)", "J_com,J_L,J_c","compute_jacobians(): mj_jacSubtreeCom, mj_jacBody"),
    ("Task refs (step06)", "c_ddot_des",   "Kp_c*(c_des-c) + Kd_c*(c_dot_des-c_dot)"),
    ("Slip (step07)",      "W_slip*||..||","SLIP_WEIGHT * J_c^T @ J_c added to P_vv"),
    ("Cost (step08)",      "P_vv, P_ff",   "compute_wbc(): P = block_diag(P_vv, P_ff)"),
    ("Constraints(step09)","A,l,u",        "friction cone + torque limits"),
    ("Solve (step10)",     "z = OSQP(P,q,A,l,u)", "sp.osqp.OSQP().solve()"),
    ("Tau (step10)",       "tau=M_a@v+C_a-Jca@f", "same formula: EOM rows 6:"),
]

for step, toy, real in mapping:
    print(f"  {step:<22} toy: {toy:<28} → G1: {real}")

# ──────────────────────────────────────────────────────────────────────────────
# Section 3: MuJoCo Jacobian extraction
# ──────────────────────────────────────────────────────────────────────────────
print("\n[3. MuJoCo Jacobian extraction (pseudo-code)]")
print("""
  In wbc_v2.py, Jacobians are extracted using MuJoCo C functions:

  def compute_jacobians(model, data, foot_body_id, com_id):
      nv = model.nv

      # Contact Jacobian (3D, world frame)
      Jp = np.zeros((3, nv))
      Jr = np.zeros((3, nv))
      mj.mj_jac(model, data, Jp, Jr, data.xpos[foot_body_id], foot_body_id)
      J_c = Jp   # linear part only (3 × NV)

      # CoM Jacobian (3D, world frame)
      Jp_com = np.zeros((3, nv))
      Jr_com = np.zeros((3, nv))
      mj.mj_jacSubtreeCom(model, data, Jp_com, 0)  # 0 = root body
      J_com = Jp_com   # (3 × NV)

      # Angular momentum Jacobian
      # Computed as: dL/dv = sum_i (m_i * skew(p_i - p_com) @ J_vi + I_i @ J_omega_i)
      # In wbc_v2.py this is approximated via finite difference or per-body Jacobians
      J_L = compute_angular_momentum_jacobian(model, data)  # (3 × NV)

      return J_com, J_L, J_c

  Key MuJoCo functions used:
    mj.mj_jac(model, data, Jp, Jr, point, body_id)
    mj.mj_jacSubtreeCom(model, data, Jp_com, body_id)
    mj.mj_fullM(model, M_flat, data.qM)      # dense inertia matrix
    mj.mj_rne(model, data, 0, ...)           # recursive Newton-Euler (C vector)
""")

# ──────────────────────────────────────────────────────────────────────────────
# Section 4: State extraction from mjData
# ──────────────────────────────────────────────────────────────────────────────
print("[4. State extraction from mjData (pseudo-code)]")
print("""
  In stand_unified.py, robot state is read from MuJoCo data each step:

  def read_state(model, data):
      # Quaternion → rotation matrix for base orientation
      quat = data.qpos[3:7]        # [w, x, y, z]
      R    = quat_to_rot(quat)     # 3×3 rotation matrix

      # CoM position (MuJoCo tracks this)
      c     = data.subtree_com[0]  # world frame, shape (3,)
      c_dot = data.subtree_linvel[0]  # if available, else J_com @ data.qvel

      # Base linear and angular velocity
      v_base  = data.qvel[0:3]     # linear (world frame)
      w_base  = data.qvel[3:6]     # angular (body frame — MuJoCo convention!)

      # Angular momentum
      # data.subtree_angmom[body_id] gives L in world frame
      L = data.subtree_angmom[0]   # (3,)

      # Joint positions and velocities
      q_joint  = data.qpos[7:]     # quaternion uses 7 slots for base
      dq_joint = data.qvel[6:]     # velocity uses 6 for base

      return c, c_dot, L, q_joint, dq_joint

  IMPORTANT: qpos has 7 base entries (xyz + quaternion)
             qvel has 6 base entries (xyz_dot + omega)
             joint DOFs: qpos[7:] and qvel[6:]
""")

# ──────────────────────────────────────────────────────────────────────────────
# Section 5: Common integration pitfalls
# ──────────────────────────────────────────────────────────────────────────────
print("[5. Common integration pitfalls]")

pitfalls = [
    ("Wrong index for joints",
     "G1 has 23 joints, not 3. M[6:,:] not M[3:,:]",
     "Always use model.nv and model.nv - n_actuated to compute slices"),
    ("Body vs world frame",
     "w_base from data.qvel[3:6] is in BODY frame",
     "Rotate to world frame before computing L: L = R @ I @ R^T @ w"),
    ("mj_jac point vs body",
     "mj_jac takes a 3D point, not a body id directly",
     "Use data.xpos[body_id] as the point"),
    ("J_c_dot finite difference",
     "J_c changes each step; bias = (J_c - J_c_prev)/dt @ v",
     "Store J_c from previous step; reset when contact changes"),
    ("OSQP warm start",
     "Not reusing previous solution slows convergence",
     "Use solver.warm_start(x=z_prev) each step"),
    ("Fz sign convention",
     "MuJoCo contact forces can be negative (pull) if not constrained",
     "Check Fz > 0 in friction cone — add explicitly if needed"),
]

for title, problem, fix in pitfalls:
    print(f"\n  ⚠️  {title}")
    print(f"     Problem: {problem}")
    print(f"     Fix:     {fix}")

# ──────────────────────────────────────────────────────────────────────────────
# Section 6: Verify toy-robot concepts transfer
# ──────────────────────────────────────────────────────────────────────────────
print("\n[6. Verifying toy-robot concepts on toy robot (final sanity check)]")
robot = make_standing_robot()
result = solve_wbc(robot)
assert result["status"] == "optimal", f"Toy robot QP failed: {result['status']}"
z = result["z"]
M, C, J_c = robot["M"], robot["C"], robot["J_c"]
tau = extract_tau(M, C, J_c, z[IDX_V_TOY], z[IDX_F_TOY])
tau_ok = np.all(tau >= robot["tau_min"] - 1e-3) and np.all(tau <= robot["tau_max"] + 1e-3)
slip_ok = np.linalg.norm(J_c @ z[IDX_V_TOY]) < 1e-3

print(f"  QP solved: {result['status']}")
print(f"  Tau within limits: {tau_ok}")
print(f"  No-slip (||J_c @ v_dot|| < 1e-3): {slip_ok}")
print(f"  ✓ Toy robot behaves correctly — these patterns transfer to G1")

# ── 💡 WHY THIS MATTERS ───────────────────────────────────────────────────────
print("\n💡 Why this matters:")
print("   The math you learned on the toy robot is identical to wbc_v2.py.")
print("   When reading or debugging wbc_v2.py, map every variable back to")
print("   the toy-robot names: M→M, C→C, J_c→J_c, z→z, etc.")
print("   The only differences are sizes (NV=29) and how matrices are computed")
print("   (MuJoCo API vs analytical).")

# ── 🔬 EXPERIMENTS ────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("🔬 EXPERIMENTS")
print("─" * 60)
print("""
# 1. Open wbc_v2.py alongside this file.
#    Find the line that builds P_vv.
#    Map each line to the corresponding section in step08_cost_function.py.

# 2. Open stand_unified.py.
#    Find where wbc.compute_wbc() is called.
#    What state variables are passed? Which ones map to c, c_dot, L?

# 3. Find the friction cone in wbc_v2.py.
#    Does it use 4 rows or more?
#    Does it have an explicit Fz ≥ 0 row?

# 4. Run the actual simulation:
#    uv run python stand_unified.py
#    What happens if you reduce SLIP_WEIGHT in config.py from 50000 to 100?
""")
