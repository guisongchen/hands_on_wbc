"""Step 08 — Cost function: P and q construction.

The WBC QP minimises:
    min  0.5 * z^T P z + q^T z

where z = [v_dot (NV), f (NF)].

P is block-diagonal:
    P = diag(P_vv, P_ff)

P_vv accumulates contributions from each task:
    P_vv  = J_com^T W1 J_com     (CoM linear accel tracking)
           + J_L^T  W2 J_L       (angular momentum tracking)
           + W_slip * J_c^T J_c  (soft no-slip penalty)
           + W4 * I_NV           (v_dot regularisation)

P_ff  = W3                       (force regularisation / tracking)

q_v (gradient for v_dot):
    q_v = -J_com^T W1 c_ddot_des
         - J_L^T  W2 L_dot_des
         + W_slip * J_c^T bias

q_f (gradient for f):
    q_f = -W3 @ f_ref

This step covers:
  1. Role of each term in P_vv and q_v
  2. Weight matrices W1, W2, W3, W4 and their effect
  3. How to assemble P and q into NZ-dimensional vectors
  4. Interpreting the cost landscape

Run from single_leg_stand/:
    uv run python hands_on_wbc/step08_cost_function.py
"""

import numpy as np
from _wbc_utils import (
    NV, NF, NZ, N_DOF,
    IDX_V, IDX_F,
    W1, W2, W3, W4, SLIP_WEIGHT,
    Kp_c, Kd_c, Kp_L, Kd_L, COM_H,
    make_standing_robot,
    compute_desired_accel, compute_desired_L_dot,
    build_wbc_cost, solve_wbc,
)

robot = make_standing_robot()
J_com = robot["J_com"]
J_L   = robot["J_L"]
J_c   = robot["J_c"]
f_ref = robot["f_ref"]

print("=" * 60)
print("STEP 08 — Cost function: P and q construction")
print("=" * 60)

# ── 1. Weight matrices ────────────────────────────────────────────────────────
print("\n[Weight matrices]")
print(f"  W1 (CoM linear):          diag({np.diag(W1)})   shape {W1.shape}")
print(f"  W2 (angular momentum):    diag({np.diag(W2)})   shape {W2.shape}")
print(f"  W3 (force regularisation): diag({np.diag(W3)})   shape {W3.shape}")
print(f"  W4 (v_dot regularisation): scalar {W4}")
print(f"  W_slip (no-slip penalty):  scalar {SLIP_WEIGHT}")
print()
print("  Rule of thumb:")
print("    W1 >> W2  → CoM position is more important than orientation")
print("    W_slip >> W1 >> W2 >> W3 ≈ W4  → typical priority ordering")

# ── 2. P_vv assembly ─────────────────────────────────────────────────────────
print("\n[P_vv assembly — contribution from each task]")

P_com  = J_com.T @ W1 @ J_com            # CoM task
P_L    = J_L.T  @ W2 @ J_L              # angular momentum task
P_slip = SLIP_WEIGHT * J_c.T @ J_c      # soft no-slip
P_reg  = W4 * np.eye(NV)                # v_dot regularisation
P_vv   = P_com + P_L + P_slip + P_reg

print(f"  P_com  = J_com^T @ W1 @ J_com:   norm = {np.linalg.norm(P_com):.2f}")
print(f"  P_L    = J_L^T  @ W2 @ J_L:      norm = {np.linalg.norm(P_L):.2f}")
print(f"  P_slip = W_slip * J_c^T @ J_c:   norm = {np.linalg.norm(P_slip):.2f}")
print(f"  P_reg  = W4 * I:                  norm = {np.linalg.norm(P_reg):.2f}")
print()
print(f"  P_vv (total):  shape {P_vv.shape}, norm = {np.linalg.norm(P_vv):.2f}")
print()
print("  Dominant contribution: P_slip — foot no-slip is highest priority.")
print(f"  Ratio slip/com: {np.linalg.norm(P_slip)/np.linalg.norm(P_com):.1f}×")

# ── 3. P_ff assembly ─────────────────────────────────────────────────────────
print("\n[P_ff assembly — force cost]")
P_ff = W3
print(f"  P_ff = W3: shape {P_ff.shape}, diag = {np.diag(P_ff)}")
print("  This keeps contact force near f_ref (reference ground reaction force).")
print("  Low W3 → force can vary freely; High W3 → force closely tracks f_ref.")

# ── 4. Full P matrix ─────────────────────────────────────────────────────────
print("\n[Full P matrix — NZ × NZ]")
P_full = np.zeros((NZ, NZ))
P_full[:NV, :NV] = P_vv
P_full[NV:, NV:] = P_ff
print(f"  P shape: {P_full.shape}")
print(f"  P top-left  (P_vv) norm: {np.linalg.norm(P_full[:NV, :NV]):.2f}")
print(f"  P bot-right (P_ff) norm: {np.linalg.norm(P_full[NV:, NV:]):.2f}")
print(f"  P off-diag zero: {np.allclose(P_full[:NV, NV:], 0)}")

# Check symmetric positive definite
eigvals = np.linalg.eigvalsh(P_full)
print(f"  P eigenvalues min={eigvals.min():.4f}, max={eigvals.max():.2f}")
print(f"  P is symmetric PD (all eigvals > 0): {eigvals.min() > 0}")

# ── 5. q_v and q_f assembly ──────────────────────────────────────────────────
print("\n[q_v and q_f assembly]")
c_des     = np.array([0.0, 0.0, COM_H])
c         = np.array([0.0, 0.0, COM_H - 0.05])   # 5cm low
c_dot     = np.zeros(3)
L_des     = np.zeros(3)
L         = np.zeros(3)
L_dot     = np.zeros(3)
bias      = np.zeros(NF)   # J_c_dot @ v = 0 at rest

c_ddot_des = compute_desired_accel(c_des, c, np.zeros(3), c_dot)
L_dot_des  = compute_desired_L_dot(L_des, L, L_dot)

q_com  = -J_com.T @ W1 @ c_ddot_des
q_L    = -J_L.T  @ W2 @ L_dot_des
q_slip = SLIP_WEIGHT * J_c.T @ bias   # 0 at rest
q_v    = q_com + q_L + q_slip

q_f    = -W3 @ f_ref

q_full = np.zeros(NZ)
q_full[:NV] = q_v
q_full[NV:] = q_f

print(f"  c_ddot_des = {c_ddot_des}")
print(f"  L_dot_des  = {L_dot_des}")
print()
print(f"  q_com  contribution norm: {np.linalg.norm(q_com):.4f}")
print(f"  q_L    contribution norm: {np.linalg.norm(q_L):.4f}")
print(f"  q_slip contribution norm: {np.linalg.norm(q_slip):.4f}  (zero at rest)")
print(f"  q_v total norm: {np.linalg.norm(q_v):.4f}")
print()
print(f"  q_f = -W3 @ f_ref = {q_f.round(4)}")

# ── 6. Cost landscape ────────────────────────────────────────────────────────
print("\n[Cost landscape: evaluating cost at different v_dot]")
def eval_cost(z, P, q):
    return 0.5 * z @ P @ z + q @ z

z_zero = np.zeros(NZ)
result = solve_wbc(robot)
z_opt  = result["z"] if result["status"] == "optimal" else z_zero

P_actual, q_actual = build_wbc_cost(robot)
cost_zero = eval_cost(z_zero, P_actual, q_actual)
cost_opt  = eval_cost(z_opt,  P_actual, q_actual)
print(f"  Cost at z=0:          {cost_zero:.4f}")
print(f"  Cost at optimal z:    {cost_opt:.4f}")
print(f"  Reduction:            {cost_zero - cost_opt:.4f}")
print()
# How sensitive is cost to changes in v_dot?
z_perturb = z_opt.copy()
if result["status"] == "optimal":
    z_perturb[6] += 0.1   # perturb hip accel by 0.1 rad/s²
    cost_perturb = eval_cost(z_perturb, P_actual, q_actual)
    print(f"  Cost with hip_accel +0.1:  {cost_perturb:.4f}")
    print(f"  Cost increase:             {cost_perturb - cost_opt:.4f}")

# ── 7. Weight ratio effect ────────────────────────────────────────────────────
print("\n[Effect of weight ratios]")
print("  High W1/W2 ratio → CoM tracking dominates angular momentum")
print("  High W_slip/W1 ratio → robot will sacrifice CoM task to keep foot still")
print()
print(f"  Current W_slip/W1[0,0] = {SLIP_WEIGHT}/{W1[0,0]} = {SLIP_WEIGHT/W1[0,0]:.0f}")
print(f"  Current W1/W2[0,0]     = {W1[0,0]}/{W2[0,0]} = {W1[0,0]/W2[0,0]:.0f}")
print(f"  Current W1/W3[0,0]     = {W1[0,0]}/{W3[0,0]} = {W1[0,0]/W3[0,0]:.0f}")

# ── 💡 WHY THIS MATTERS ───────────────────────────────────────────────────────
print("\n💡 Why this matters:")
print("   wbc_v2.py builds P and q EXACTLY as shown here.")
print("   If you want to add a new task (e.g. foot orientation), you:")
print("     1. Get task Jacobian J_task")
print("     2. Add J_task^T @ W_task @ J_task to P_vv")
print("     3. Add -J_task^T @ W_task @ a_des to q_v")
print("   That's it — the QP automatically balances all tasks.")

# ── 🔬 EXPERIMENTS ────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("🔬 EXPERIMENTS")
print("─" * 60)
print("""
# 1. What if W4 = 0 (no v_dot regularisation)?
#    Remove W4*I from P_vv, rebuild and solve.
#    Expected: P_vv may become singular (rank < NV), QP may fail.
#    Check eigenvalues: np.linalg.eigvalsh(P_vv)

# 2. Swap priority: make angular momentum task heavier than CoM
#    W1_new = 1 * np.eye(3), W2_new = 500 * np.eye(3)
#    Rebuild cost and solve — how does the optimal v_dot change?

# 3. Inspect q_v for base DOFs (indices 0-5) vs joint DOFs (6-8)
#    print("Base q_v:", q_v[:6])
#    print("Joint q_v:", q_v[6:])
#    What does the sign of q_v[8] (ankle) mean?
""")
