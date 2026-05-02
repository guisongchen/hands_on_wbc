# WBC / MPC Q&A Notes

Companion to the 12-step tutorial. Each section answers a specific concept question that came up while reading the code, with the precise formulation.

---

## 1. What does the centroidal MPC actually optimise?

The MPC decision variable is

$$z \;=\; (x_{0},\,x_{1},\,\dots,\,x_{N},\;\; u_{0},\,u_{1},\,\dots,\,u_{N-1})$$

with

| symbol | meaning |
|---|---|
| `x_k = [c, v, L]` | centroidal **state** at time `k` (CoM position, linear velocity, angular momentum) |
| `u_k = [f_1, f_2, …]` | **control** at time `k` — contact forces at every active contact |

The signals passed down to WBC are slices of the **same** optimal `z*`:

- `c_ddot_des` ← from the state trajectory `x*` (desired CoM motion)
- `f_ref` ← from the control `u*` (desired GRF)

Common confusion: thinking `c_ddot_des` and `f_ref` are two independent MPC outputs. They are not — both come from one optimisation over `z`.

---

## 2. The Equation of Motion (EOM) for a floating-base robot

$$M(q)\,\dot v + C(q,v) \;=\; S^\top \tau + J_c^\top f$$

| symbol | size | meaning |
|---|---|---|
| `q` | NQ | generalized configuration (base pose + joint angles) |
| `v`, `v̇` | NV | generalized velocity / acceleration |
| `M(q)` | NV × NV | mass-inertia matrix (symmetric positive definite) |
| `C(q,v)` | NV | nonlinear bias = Coriolis + centrifugal + gravity |
| `S` | n_j × NV | selector picking the actuated rows (zeros on the 6 floating-base DoFs) |
| `τ` | n_j | joint torques (motor commands) |
| `J_c` | 3·n_c × NV | contact Jacobian |
| `f` | 3·n_c | ground reaction forces |

**The "naive inverse dynamics" line `M v̇ + C = τ_full`** lumps `Sᵀτ` into a NV-vector that includes the (zero) base wrench and *drops* `J_cᵀ f`. That's why it's wrong whenever feet are loaded — the contact term is exactly what the WBC adds back.

---

## 3. How are `c_ddot_des` and `L_dot_des` recovered from the MPC?

The MPC state `x = [c, v, L]` has **no acceleration slot**. Two equivalent ways to extract the feedforward:

### A. From the centroidal dynamics constraint (analytic)

The MPC enforces

$$
m\,\ddot c \;=\; \sum_i f_i^* - m g \qquad
\dot L \;=\; \sum_i (p_i - c)\times f_i^*
$$

So evaluate the right-hand side at the optimal forces:

```python
c_ddot_ref = (sum(f_i_star) - m*g) / m
L_dot_ref  = sum( np.cross(p_i - c, f_i_star) for i in contacts )
```

This is the value the MPC *believed* would happen given its own model.

### B. Finite-difference the optimal state trajectory

```python
c_ddot_ref = (v_star[1] - v_star[0]) / dt
L_dot_ref  = (L_star[1] - L_star[0]) / dt
```

Equivalent to A up to the integration scheme used inside the MPC.

### Then add a PD on the reference

The WBC runs at 250 Hz; the MPC re-plans at 20 Hz. Between re-plans the real state drifts away from `x_ref`, so a feedback term is layered on:

$$
\ddot c_\text{des} \;=\; \ddot c_\text{ref} + K_p^c (c_\text{ref} - c) + K_d^c (v_\text{ref} - v)
$$

$$
\dot L_\text{des} \;=\; \dot L_\text{ref} + K_d^L (L_\text{ref} - L)
$$

(no `K_p` on `L_dot` because there's no integrated angular position to track.)

---

## 4. WBC vs MPC — same `(P, q, A, l, u)` skeleton, opposite specialisations

Both are QPs; what differs is what's in `z`, what `P` and `A` look like, and how often you solve.

### Decision variable `z`

|   | WBC | Centroidal MPC |
|---|---|---|
| size | `[v̇ (NV), f (NF)]` ≈ 32 dim | `[x_{0:N}, u_{0:N-1}]` — `(N+1)·9 + N·3 n_c`, often 200–800 dim |
| time | **one instant** (now) | **N stages** (~1 s horizon) |
| variables | full-body acceleration + contact force | centroidal state (9-D) + contact force per stage |

### Cost Hessian `P`

WBC — block-diagonal **by variable type**:

```
P = diag(P_vv, P_ff)
P_vv = Σ_k w_k Jᵀ_k J_k       # task tracking (CoM, L, slip)
P_ff = w_f I                   # force regulariser
```

Rebuilt every WBC tick because `J_com, J_L, J_c` depend on `q`.

MPC — block-diagonal **by time step**:

```
P = diag( Q, Q, …, Q,  Q_N,   R, R, …, R )
        \____ states ____/  \__ controls __/
```

Stage cost `‖x_k − x_ref_k‖²_Q + ‖u_k − u_ref_k‖²_R` summed over the horizon, plus terminal cost `Q_N`.

### Cost gradient `q`

- WBC: encodes the **current** desired task acceleration (`q_v ∝ −Jᵀ c_ddot_des`, `q_f ∝ −f_ref`).
- MPC: built from the **whole reference trajectory** `{x_ref_k, u_ref_k}_{k=0..N}`.

### Constraints `A z ∈ [l, u]`

WBC:
- Equality: `M v̇ + C − J_cᵀ f = Sᵀ τ` at the current instant. The unactuated rows (top 6) are a hard equality (zero floating-base torque); the actuated rows define `τ` for the torque-limit inequality.
- Inequality: friction cone on `f`, torque limits on `τ(v̇, f)`, joint-accel limits, no-slip `J_c v̇ + J̇_c v = 0`.
- All at the **current state only** — no time coupling.

MPC:
- Equality (N blocks): dynamics rollout `x_{k+1} = A_k x_k + B_k u_k + d_k`, plus initial-condition pin `x_0 = x_meas`. Couples adjacent stages → block-bidiagonal sparsity.
- Inequality: friction cone per `u_k`, contact schedule (zero `f_i` in swing), kinematic reachability of footsteps, optional state bounds.

### What flows between them

```
            ┌────────────────── MPC (20 Hz) ──────────────────┐
state ───►  │ z = (x*_{0:N}, u*_{0:N-1})                      │
            │   x* — desired CoM/momentum trajectory          │
            │   u* — desired contact force schedule           │
            └─────────┬───────────────────────────────────────┘
                      │   c_ddot_ref ← centroidal dyn @ u*
                      │   L_dot_ref  ← centroidal dyn @ u*
                      │   f_ref      ← u*[0]
                      ▼
            ┌──────────────── WBC (250 Hz) ────────────────────┐
state ───►  │ z = (v_dot, f)                                   │
            │   minimises task tracking + force tracking       │
            │   subject to full-body dynamics + friction +     │
            │   torque limits at the current instant           │
            └─────────┬───────────────────────────────────────┘
                      ▼
                     τ → motors
```

Both layers receive the live state (the left arrows). The MPC's optimal `z*` is sliced into reference signals (`c_ddot_ref`, `L_dot_ref`, `f_ref`) that enter the WBC's cost as setpoints — see §3 for how `c_ddot_ref` and `L_dot_ref` are recovered from `z*`. The WBC then maps those references plus the full-body model into joint torques.

### One-line summary

- **MPC** = small physics model (centroidal, 9-D), big QP **across time**, slow rate, *what to do next second*.
- **WBC** = big physics model (full body, NV=29), small QP **at one instant**, fast rate, *which torques realise the MPC plan right now*.

---

## 5. The no-slip bias term `J_c_dot · v`

Differentiating `v_c = J_c v` gives the contact-point acceleration

$$a_c \;=\; J_c\,\dot v \;+\; \dot J_c\,v$$

For no-slip, `a_c = 0`, hence

$$J_c\,\dot v \;=\; -\dot J_c\,v$$

The right-hand side — the "drift" the contact point would have **even if** `v̇ = 0` — is the bias. Three practical ways to compute it.

### Method 1 — Finite-difference the Jacobian (simplest)

```python
if J_c_prev is None or contact_changed:
    bias = np.zeros(NF)
else:
    Jc_dot = (J_c - J_c_prev) / dt
    bias   = Jc_dot @ v
J_c_prev = J_c.copy()
```

- Cheap, but noisy at high WBC rates.
- **Reset `J_c_prev` whenever the contact set changes**, otherwise you feed garbage into the QP.

### Method 2 — Finite-difference the contact-point velocity directly

```python
v_c = J_c @ v

q_save = data.qpos.copy()
mujoco.mj_integratePos(model, data.qpos, v, dt_fd)   # q' = q ⊕ v·dt_fd
mujoco.mj_kinematics(model, data); mujoco.mj_comPos(model, data)
mujoco.mj_jac(model, data, J_c_new[:3], None, contact_pos, body_id)
v_c_new = J_c_new @ v

bias = (v_c_new - v_c) / dt_fd

data.qpos[:] = q_save
mujoco.mj_kinematics(model, data); mujoco.mj_comPos(model, data)
```

More numerically stable than Method 1 — differencing a smooth 3-vector instead of a Jacobian.

### Method 3 — Read it from MuJoCo with `qacc = 0` (recommended)

```python
qacc_save = data.qacc.copy()
data.qacc[:] = 0.0
mujoco.mj_rnePostConstraint(model, data)

acc6 = np.zeros(6)
mujoco.mj_objectAcceleration(model, data,
                             mujoco.mjtObj.mjOBJ_BODY,
                             contact_body_id, acc6, 0)   # 0 = world frame
bias = acc6[3:]                                          # linear part

data.qacc[:] = qacc_save
```

Exact, no finite-difference error, single API call. This is what production WBCs use.

### Crucially: you want the *product*, not the matrix

`J_c_dot · v` is a 3-vector (per contact). `J_c_dot` itself is `3 × NV`. Methods 2 and 3 produce the 3-vector directly without ever materialising `J_c_dot` — same pattern as the EOM bias `C(q, v)`, where you call `qfrc_bias` instead of forming `\dot M − \tfrac{1}{2}\partial(v^\top M v)/\partial q`.

---

## 6. Two distinct "don't slip" constraints

A common confusion: thinking the no-slip kinematic constraint and the friction cone are two formulations of the same idea, with the choice depending on what's in `z`. They are **not**.

|   | name | what it forbids | physics |
|---|---|---|---|
| **A** | kinematic no-slip | the contact point moves | $\dot p_c = 0,\; \ddot p_c = 0$ |
| **B** | friction cone | the demanded force exceeds Coulomb's law | $\lVert f_{xy}\rVert \le \mu f_z$ |

You can fail either independently:

- Pass A but fail B → solver wants `f_xy = 100 N, f_z = 50 N, μ = 0.5`. Foot is geometrically pinned in the QP, but the ground physically can't deliver that horizontal force, so it slips when applied.
- Pass B but fail A → solver respects friction, but commands `v̇` that *kinematically tries to translate the foot*. Joint torques fight the contact, energy goes into chatter.

You need **both** for actual no-slip behaviour.

### Where each appears

**WBC (decision var z = (v̇, f)):**
- A: hard equality `J_c v̇ + J_c_dot v = 0` — needed because `v̇` could try to move the foot.
- B: friction-cone inequality on `f`.

**Centroidal MPC (decision var z = (x_{0:N}, u_{0:N-1})):**
- A: **not present as a constraint**. There's no joint kinematics in `z`; the foothold position `p_i` enters as a parameter set by the gait planner during stance. Nothing in `z` could move the foot, so nothing has to be forbidden.
- B: friction-cone inequality on each `u_k` — same constraint, replicated across the horizon.

### The right mental model

What changes between WBC and MPC isn't the *formulation* of no-slip. It's whether a kinematic no-slip constraint is needed at all:

> **The kinematic no-slip A appears only in WBC, because only WBC has joint accelerations in `z` that could violate it. The friction cone B appears in both — it's about force physics, independent of the decision variable.**

The general principle "what's in `z` dictates what you must constrain" is correct. The specific instantiation here is "MPC has no joint kinematics in `z`, so kinematic no-slip drops out — friction cone stays."

---

## 7. Critical damping `K_d = 2√(K_p · m)`

The CoM PD term in WBC is

$$\ddot c_\text{des} = K_p (c_\text{ref} - c) + K_d (\dot c_\text{ref} - \dot c)$$

Closed-loop tracking error `e = c_ref − c` obeys the standard 2nd-order ODE

$$m\,\ddot e + K_d\,\dot e + K_p\,e = 0 \quad\Longleftrightarrow\quad \ddot e + 2\zeta\omega_n\,\dot e + \omega_n^2\,e = 0$$

with

- natural frequency `ω_n = √(K_p / m)`
- damping ratio `ζ = K_d / (2 √(K_p · m))`

**Critical damping** = `ζ = 1`, i.e. `K_d = 2√(K_p · m)`. It's the smallest `K_d` that yields no overshoot — the boundary between oscillation and over-damped sluggishness.

### Four regimes (same `K_p`, different `K_d`)

| ζ | K_d | response | feel |
|---|---|---|---|
| 0   | 0                | undeamped, oscillates forever | nothing absorbs energy |
| 0.3 | < 2√(K_p·m)      | underdamped, overshoots, rings down | bouncy |
| **1.0** | **= 2√(K_p·m)** | **critically damped, fastest non-oscillatory** | **safe default** |
| 2.0 | > 2√(K_p·m)      | overdamped, slow exponential return | sluggish |

### Practical tuning choices

| ζ | what you get | when to pick it |
|---|---|---|
| 0.7 | ~5% overshoot, fastest in *amplitude* sense | aggressive tracking, can tolerate small bounce |
| **1.0** | 0% overshoot, fastest non-oscillatory | safe default for legged robots |
| 1.2–1.5 | smooth, slow, very tolerant of noise | bad sensors or large modelling error |

### Mental shortcut

`K_d = 2√(K_p · m)` is the value where ringing stops. Below it, things bounce; above it, things sag. Same formula for joint PD, Cartesian PD, angular-momentum PD — substitute the relevant inertia for `m` and the relevant `K_p`.

When `step12_tuning.py` line 125 says

```
Current Kd_c=… < {crit_damp:.1f} → underdamped (may oscillate)
```

it's flagging that the configured gain sits in the second column above — the closed-loop CoM error will ring rather than settle cleanly.
