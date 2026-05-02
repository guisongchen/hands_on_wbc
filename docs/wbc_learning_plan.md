# WBC Learning Plan — Whole-Body Control for Legged Robots

**Target codebase:** `single_leg_stand/wbc_v2.py`, `stand_unified.py`
**Practice code:** `hands_on_wbc/`
**Prerequisite:** complete `mujoco_learning_plan.md` and `mpc_learning_plan.md` first

---

## Overview

Whole-Body Control (WBC) is the **low-level layer** in the two-level control hierarchy:

```
Centroidal MPC (20 Hz)          → c_ddot_des, f_ref
       ↓
Whole-Body Control (250 Hz)      → joint torques τ
       ↓
Motors
```

WBC solves a **Quadratic Program (QP)** every 4 ms to find the joint accelerations and contact forces that best achieve the MPC's objectives while respecting physics (EOM) and hardware constraints (friction, torque limits).

---

## The 12-Step Plan

### Step 01 — WBC Concept (`step01_wbc_concept.py`)

**What:** Understand _why_ WBC exists and what it optimises.

**Key ideas:**
- Two-level hierarchy: MPC → WBC
- Naive inverse dynamics ignores contact forces → robot collapses
- WBC simultaneously optimises `v_dot` (acceleration) and `f` (contact force)
- Output is `τ = (M v̈ + C − J_c^T f)[6:]`

**Experiment:** Compare tau from naive ID vs WBC; observe the role of `f`.

---

### Step 02 — Floating-Base Equations of Motion (`step02_eom.py`)

**What:** Understand the full floating-base EOM and the matrices involved.

**Equation:**
```
M(q) @ v_dot + C(q,v) = S^T @ tau + J_c^T @ f
```

**Key ideas:**
- `M` (NV×NV): symmetric positive-definite mass matrix
- `C` (NV,): bias forces — gravity + Coriolis at current state
- `S^T`: selection matrix; base rows have no tau → base DOFs are unactuated
- `J_c^T`: contact Jacobian transpose — maps contact force to generalised forces

**Experiment:** Verify EOM balance at equilibrium; check SPD property of M.

---

### Step 03 — Actuated/Unactuated Partition (`step03_partition.py`)

**What:** Learn the crucial partition that separates floating base from actuated joints.

**Equations:**
```
M_a     = M[6:, :]        # actuated rows of M
C_a     = C[6:]           # actuated rows of C
J_c_a^T = (J_c[:, 6:]).T  # contact force → joint torques

tau = M_a @ v_dot + C_a − J_c_a^T @ f
```

**Key ideas:**
- Base rows (0–5) carry no motor torque — balanced by contact + inertia only
- Joint rows (6–NV-1) give the torque formula
- `C_a` provides gravity compensation — missing it → robot sags

**Experiment:** Compute torque with and without C_a; observe gravity compensation.

---

### Step 04 — Decision Variable z = [v̈, f] (`step04_decision_variable.py`)

**What:** Understand the stacked decision variable and index slices.

**Layout:**
```
z = [v_dot(0..NV-1), f(NV..NZ-1)]
IDX_V = slice(0, NV)
IDX_F = slice(NV, NZ)
```

**Key ideas:**
- Single vector couples v_dot and f — solving jointly gives globally consistent solution
- P is block-diagonal: `diag(P_vv, P_ff)`
- A (constraint matrix) has cross-terms that couple v_dot and f

**Experiment:** Build P, q, A manually and verify shapes; unpack z into v_dot and f.

---

### Step 05 — Jacobians and Frame Conventions (`step05_jacobians.py`)

**What:** Understand the three Jacobians used in WBC and their world-frame convention.

**Jacobians:**
```
J_com  (3×NV): p_com_dot = J_com @ v
J_L    (3×NV): L          = J_L  @ v
J_c    (3×NV): v_foot     = J_c  @ v
```

**Key ideas:**
- All Jacobians are in **world (inertial) frame** — mixing frames causes drift
- `J^T @ F` maps forces to generalised torques (virtual work)
- Null space: motions that the Jacobian cannot "see"
- Bias term: `J_dot @ v` must be subtracted for acceleration-level constraints

**Experiment:** Check rank/condition of each Jacobian; verify null-space property.

---

### Step 06 — Task References and PD Feedback (`step06_task_references.py`)

**What:** Learn how high-level goals become desired accelerations via PD control.

**Laws:**
```
c_ddot_des = Kp_c*(c_des - c) + Kd_c*(c_dot_des - c_dot)
L_dot_des  = Kp_L*(L_des - L) + Kd_L*(0 - L_dot)
```

**Key ideas:**
- PD converts position/velocity error into acceleration command
- Kp controls rise time; Kd controls damping (critical: `Kd ≈ 2*sqrt(Kp*m)`)
- Desired accel enters q_v as `-J^T @ W @ a_des`

**Experiment:** Simulate 1D PD convergence; observe overshoot with Kd = 0.

---

### Step 07 — No-Slip Contact Constraint (`step07_slip_constraint.py`)

**What:** Understand hard vs soft contact constraints and why soft is preferred.

**Hard (equality):**
```
J_c @ v_dot = -J_c_dot @ v   (bias)
```

**Soft (penalty term added to cost):**
```
W_slip * ||J_c @ v_dot + bias||^2   added to P_vv, q_v
```

**Key ideas:**
- Hard constraint is often infeasible when friction/torque limits are tight
- Soft constraint tolerates small slip rather than crashing the solver
- `W_slip = 50000` in wbc_v2.py — dominates all task weights

**Experiment:** Compare slip norm vs W_slip; observe at which weight hard≈soft.

---

### Step 08 — Cost Function P and q (`step08_cost_function.py`)

**What:** Build the full WBC cost function from individual task contributions.

**Cost:**
```
P_vv = J_com^T W1 J_com + J_L^T W2 J_L + W_slip J_c^T J_c + W4 I
P_ff = W3
q_v  = -J_com^T W1 c_ddot_des - J_L^T W2 L_dot_des + W_slip J_c^T bias
q_f  = -W3 @ f_ref
```

**Key ideas:**
- P must be symmetric positive definite — W4 regularisation ensures this
- Priority ordering: `W_slip >> W1 >> W2 >> W3 ≈ W4`
- Adding a new task: add `J_task^T W_task J_task` to P_vv and `-J_task^T W_task a_des` to q_v

**Experiment:** Remove W4 and check if P becomes singular; swap W1 and W2.

---

### Step 09 — Inequality Constraints (`step09_constraints.py`)

**What:** Build friction cone and torque-limit constraints in OSQP's box format.

**Friction cone (4 rows):**
```
A_fric @ f ≤ 0   where A_fric = [[1,0,-μ],[-1,0,-μ],[0,1,-μ],[0,-1,-μ]]
```

**Torque limits:**
```
tau_min - C_a ≤ M_a @ v_dot - J_c_a^T @ f ≤ tau_max - C_a
```

**OSQP format:** `l ≤ A @ z ≤ u` (friction: `l=-∞, u=0`; torque: `l=τ_min-C_a, u=τ_max-C_a`)

**Key ideas:**
- Forgetting to subtract `C_a` from torque limits is a common bug
- Wrong sign on `J_c_a^T` makes torque constraints backwards
- Friction lower bound must be `-∞` (not 0) to avoid over-constraining

**Experiment:** Force torque saturation by commanding large acceleration; verify limits activate.

---

### Step 10 — Full WBC QP (`step10_full_wbc_qp.py`)

**What:** Assemble and run the complete WBC pipeline end-to-end.

**Pipeline:**
1. Robot state → M, C, Jacobians
2. PD controller → `c_ddot_des`, `L_dot_des`
3. Build P, q (cost)
4. Build A, l, u (constraints)
5. OSQP solve → z = [v_dot, f]
6. Extract τ from EOM

**Key ideas:**
- This entire pipeline runs at 250 Hz in `wbc_v2.py`
- Debug checklist: status, tau limits, slip norm, achieved task accel, Fz > 0
- Control loop simulation shows CoM converging from 8 cm below target

**Experiment:** Log τ over 250 steps; observe torque transients at startup.

---

### Step 11 — Project Integration (`step11_project_integration.py`)

**What:** Map toy-robot WBC concepts to the real G1 robot in `wbc_v2.py`.

**Key differences:**
- NV = 29 (6 base + 23 joints), NZ = 32
- Jacobians computed by MuJoCo (`mj_jac`, `mj_jacSubtreeCom`)
- M, C from `mj_fullM` / `mj_rne`
- State from `mjData.qpos`, `qvel`, `subtree_com`

**Common pitfalls:**
- `qvel[3:6]` is angular velocity in **body** frame (not world)
- `mj_jac` takes a 3D point, not just body ID
- Finite-difference bias `(J_c - J_c_prev)/dt @ v` must reset on contact changes

**Experiment:** Read `wbc_v2.py` and annotate each section with the corresponding step.

---

### Step 12 — Tuning and Debugging (`step12_tuning.py`)

**What:** Systematically tune gains/weights and diagnose common failure modes.

**Tuning knobs:**
- `Kp_c, Kd_c`: CoM tracking speed and damping
- `Kp_L, Kd_L`: orientation restoration
- `W1` (CoM), `W2` (ang.mom), `W3` (force reg.), `W4` (reg.), `W_slip` (no-slip)
- `mu`, `tau_min`, `tau_max`

**Debug checklist:**
1. OSQP status: 'optimal' or 'solved_inaccurate'
2. Torques within `[tau_min, tau_max]`
3. Slip norm `||J_c @ v_dot|| < 1e-3`
4. Achieved task accel ≈ desired task accel
5. Contact force `Fz > 0`
6. Constraint margins (distance from active limits)

**Tuning sequence:** `Kp_c/Kd_c` → `W_slip` → `W1/W2` → `W3/W4` (one at a time)

**Experiment:** Tune Kp_c from 100 to 1000; observe convergence speed vs oscillation.

---

## Reference: Key Variables

| Symbol | Shape | Meaning |
|--------|-------|---------|
| `z` | (NZ,) | Decision variable `[v_dot, f]` |
| `v_dot` | (NV,) | Generalised acceleration |
| `f` | (NF,) | Contact force `[Fx, Fy, Fz]` |
| `M` | (NV,NV) | Mass matrix (SPD) |
| `C` | (NV,) | Bias forces (gravity + Coriolis) |
| `J_com` | (3,NV) | CoM Jacobian (world frame) |
| `J_L` | (3,NV) | Angular momentum Jacobian |
| `J_c` | (NF,NV) | Contact Jacobian |
| `tau` | (N_DOF,) | Actuated-joint torques |
| `W1–W4` | matrices | Task weight matrices |
| `W_slip` | scalar | No-slip penalty weight |

## Reference: Config Values (from `config.py`)

```python
Kp_c = 300,  Kd_c = 50        # CoM PD gains
Kp_L = 25,   Kd_L = 5         # angular momentum PD gains
W1   = 500 * I3               # CoM task weight
W2   = 30  * I3               # angular momentum weight
W3   = 0.5 * I4               # force regularisation weight
W4   = 0.05                   # v_dot regularisation scalar
SLIP_WEIGHT = 50000           # soft no-slip penalty
MU   = 1.0                    # friction coefficient
WBC_FREQ = 250                # Hz
```
