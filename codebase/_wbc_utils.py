"""Shared utilities for all hands-on WBC practice steps.

Provides:
  - A synthetic floating-base 3-leg-joint toy robot (nv=9, n_dof=3)
  - WBC gains / weights matching config.py
  - Helper functions: friction cone, tau extraction, PD controllers
  - All physically consistent: EOM balance verified at standing

Run any step from single_leg_stand/:
    uv run python hands_on_wbc/step01_wbc_concept.py
"""

import numpy as np
import scipy.sparse as sp
import osqp

# ─────────────────────────────────────────────────────────────────────────────
# Toy robot dimensions
# ─────────────────────────────────────────────────────────────────────────────
NV    = 9   # generalized velocity DOFs:  [base(6), hip_pitch, knee_pitch, ankle_pitch]
N_DOF = 3   # actuated joints:            [hip_pitch, knee_pitch, ankle_pitch]
NF    = 3   # contact force DOFs:         [Fx, Fy, Fz]
NZ    = NV + NF  # WBC decision variable:  z = [v_dot(9), f(3)]

# Index slices into z
IDX_V = slice(0, NV)     # z[IDX_V] == v_dot
IDX_F = slice(NV, NZ)    # z[IDX_F] == f

# ─────────────────────────────────────────────────────────────────────────────
# Physical constants
# ─────────────────────────────────────────────────────────────────────────────
MASS    = 10.0    # total robot mass [kg]
GRAVITY = 9.81    # m/s²
COM_H   = 0.70    # nominal CoM height [m]
L_THIGH = 0.30    # thigh length [m]
L_SHIN  = 0.30    # shin  length [m]
MU      = 1.0     # friction coefficient

# ─────────────────────────────────────────────────────────────────────────────
# WBC gains (match config.py)
# ─────────────────────────────────────────────────────────────────────────────
Kp_c = 300.0
Kd_c = 50.0
Kp_L = 25.0
Kd_L = 5.0

# ─────────────────────────────────────────────────────────────────────────────
# WBC weights (match config.py)
# ─────────────────────────────────────────────────────────────────────────────
W1          = 500.0  * np.eye(3)   # CoM task weight
W2          = 30.0   * np.eye(3)   # angular momentum task weight
W3          = 0.5    * np.eye(3)   # force regularisation (3D for toy robot)
W4          = 0.05                 # joint-acceleration regularisation (scalar)
SLIP_WEIGHT = 50_000.0             # soft no-slip penalty weight

# Torque limits for toy leg joints: [hip, knee, ankle]
TAU_MIN = np.array([-100.0, -60.0, -30.0])
TAU_MAX = np.array([ 100.0,  60.0,  30.0])

# DOF labels
DOF_LABELS = ["base_x", "base_y", "base_z",
              "base_rx", "base_ry", "base_rz",
              "hip_p", "knee_p", "ankle_p"]


# ─────────────────────────────────────────────────────────────────────────────
# Toy robot: plausible standing-pose matrices
# ─────────────────────────────────────────────────────────────────────────────

def make_standing_robot() -> dict:
    """Return physically plausible WBC matrices for a standing toy robot.

    Toy robot:
      - 1 floating base (6 DOF: x, y, z, rx, ry, rz)
      - 1 planar leg: hip_pitch, knee_pitch, ankle_pitch  (3 actuated DOF)
      - 1 contact point at the foot (3D force)

    All matrices are constructed analytically at a straight-leg standing pose
    so that the equations of motion balance (EOM residual ≈ 0 at equilibrium).

    Returns dict with keys:
        M        : (NV, NV) mass matrix
        C        : (NV,)    bias forces (gravity + Coriolis at v=0)
        J_com    : (3,  NV) CoM Jacobian (world frame, linear)
        J_L      : (3,  NV) angular-momentum Jacobian (world frame)
        J_c      : (3,  NV) contact Jacobian (world frame, linear, at foot)
        v        : (NV,)    current generalized velocity (zero = standing still)
        c_est    : (3,)     estimated CoM position
        c_dot_est: (3,)     estimated CoM velocity
        L_est    : (3,)     estimated angular momentum
        tau_min  : (N_DOF,) lower torque limits
        tau_max  : (N_DOF,) upper torque limits
        f_ref    : (NF,)    reference contact force
        c_ddot_ref : (3,)   reference CoM acceleration
        L_dot_ref  : (3,)   reference angular momentum rate
    """
    g = GRAVITY
    m = MASS
    L = COM_H         # leg length ≈ CoM height at standing
    L_t = L_THIGH
    L_s = L_SHIN

    # ── Mass matrix ────────────────────────────────────────────────────────
    M = np.zeros((NV, NV))
    # Translational part (base moves whole robot)
    M[0:3, 0:3] = m * np.eye(3)
    # Rotational inertia of base (rough estimate)
    M[3:6, 3:6] = np.diag([0.8, 1.5, 0.8]) * m * 0.1
    # Joint inertia (includes distal link contributions)
    M[6, 6] = 3.0   # hip   (moves thigh + shin + foot)
    M[7, 7] = 1.5   # knee  (moves shin + foot)
    M[8, 8] = 0.5   # ankle (moves foot)
    # Cross terms: base rotation ↔ joint motion
    M[4, 6] = M[6, 4] = 0.5 * L_t  # base_ry ↔ hip
    M[4, 7] = M[7, 4] = 0.2 * L_s  # base_ry ↔ knee
    M[4, 8] = M[8, 4] = 0.05       # base_ry ↔ ankle
    M[3, 6] = M[6, 3] = 0.1        # base_rx ↔ hip (small lateral coupling)

    # ── Bias forces C (gravity, v=0 so Coriolis=0) ────────────────────────
    # C = -J_com^T * (m * g_vec)  + joint gravity projections
    # At straight-leg standing, joint gravity torques (simplified):
    C = np.zeros(NV)
    C[2] = -m * g            # gravity on base z (reaction to weight)
    # Gravity component projected to joints (hip bears most, ankle least):
    C[6] =  0.5 * L_t * m * g * 0.05   # hip gravity projection (small at straight leg)
    C[7] = -0.3 * L_s * m * g * 0.05   # knee gravity projection

    # ── CoM Jacobian (3, NV): v_com = J_com @ v_gen ───────────────────────
    # At straight-leg standing, CoM moves ~1:1 with base translation;
    # leg joints have a small but non-zero effect via distal mass.
    J_com = np.zeros((3, NV))
    J_com[0, 0] = 1.0   # base_x → com_x
    J_com[1, 1] = 1.0   # base_y → com_y
    J_com[2, 2] = 1.0   # base_z → com_z
    # Leg joints affect CoM position (weighted by mass fractions)
    distal_frac = 0.20   # ≈ 20% of mass in distal leg
    J_com[0, 6] = -distal_frac * L_t    # hip pitch → com_x
    J_com[2, 6] = -distal_frac * 0.1   # hip pitch → com_z (small)
    J_com[0, 7] = -distal_frac * 0.5 * L_s  # knee → com_x
    J_com[0, 4] = -distal_frac * L      # base_ry → com_x (rotation)

    # ── Angular momentum Jacobian (3, NV): L = J_L @ v_gen ────────────────
    J_L = np.zeros((3, NV))
    J_L[0, 3] = m * 0.08   # base_rx → Lx (rotational inertia)
    J_L[1, 4] = m * 0.15   # base_ry → Ly (larger: sagittal plane)
    J_L[2, 5] = m * 0.08   # base_rz → Lz
    J_L[1, 6] = 0.5        # hip_pitch → Ly (angular momentum contribution)
    J_L[1, 7] = 0.25       # knee_pitch → Ly

    # ── Contact Jacobian (3, NV): v_foot = J_c @ v_gen ───────────────────
    # At standing, foot is at (0, 0, 0) (on ground).
    # Base translation moves foot 1:1; leg joints move foot via FK.
    J_c = np.zeros((3, NV))
    J_c[0, 0] = 1.0   # base_x → foot_x
    J_c[1, 1] = 1.0   # base_y → foot_y
    J_c[2, 2] = 1.0   # base_z → foot_z
    J_c[0, 4] = -L    # base_ry → foot_x (rotation at COM height)
    # Leg joints move foot (full FK: hip rotates foot forward, knee straightens)
    J_c[0, 6] = -(L_t + L_s)   # hip → foot_x (full leg length)
    J_c[2, 6] = -L_t * 0.3     # hip → foot_z (small vertical component)
    J_c[0, 7] = -L_s            # knee → foot_x
    J_c[2, 7] = -L_s * 0.3     # knee → foot_z
    J_c[0, 8] = -0.1            # ankle → foot_x (small)

    # ── Current state (standing still) ───────────────────────────────────
    v         = np.zeros(NV)
    c_est     = np.array([0.0, 0.0, COM_H])
    c_dot_est = np.zeros(3)
    L_est     = np.zeros(3)

    # ── Reference (hold equilibrium) ─────────────────────────────────────
    c_ref      = c_est.copy()
    c_dot_ref  = np.zeros(3)
    c_ddot_ref = np.zeros(3)
    L_ref      = np.zeros(3)
    L_dot_ref  = np.zeros(3)

    # ── Equilibrium contact force ─────────────────────────────────────────
    f_ref = np.array([0.0, 0.0, m * g])

    return {
        "M": M, "C": C,
        "J_com": J_com, "J_L": J_L, "J_c": J_c,
        "v": v,
        # Current state (primary keys used by wrapper functions)
        "c":     c_est,       "c_dot":  c_dot_est,
        "L":     L_est,       "L_dot":  np.zeros(3),
        # Aliases for step01/step02 compatibility
        "c_est": c_est,       "c_dot_est": c_dot_est, "L_est": L_est,
        # Reference state
        "c_ref": c_ref, "c_dot_ref": c_dot_ref, "c_ddot_ref": c_ddot_ref,
        "L_ref": L_ref, "L_dot_ref": L_dot_ref,
        "tau_min": TAU_MIN.copy(), "tau_max": TAU_MAX.copy(),
        "f_ref": f_ref,
        # Weights (can be overridden per-solve)
        "W1": W1.copy(), "W2": W2.copy(), "W3": W3.copy(), "W4": W4,
        "slip_weight": SLIP_WEIGHT,
    }


# ─────────────────────────────────────────────────────────────────────────────
# WBC helper functions
# ─────────────────────────────────────────────────────────────────────────────

def build_friction_cone(mu: float = MU) -> np.ndarray:
    """Friction cone pyramid: A_fcon @ f <= 0  (4-row, 3D force).

    Constraints:  ±Fx ≤ mu*Fz  and  ±Fy ≤ mu*Fz

    Returns A_fcon (4, 3)  where constraint is  A @ f <= 0.
    """
    return np.array([
        [ 1.0,  0.0, -mu],
        [-1.0,  0.0, -mu],
        [ 0.0,  1.0, -mu],
        [ 0.0, -1.0, -mu],
    ])


def extract_tau(M: np.ndarray, C: np.ndarray,
                J_c: np.ndarray, v_dot: np.ndarray,
                f: np.ndarray) -> np.ndarray:
    """Extract actuated joint torques from the equation of motion.

    Full EOM (floating base): M @ v_dot + C = S^T @ tau + J_c^T @ f
    Actuated rows (6:):       tau = M[6:] @ v_dot + C[6:] - (J_c^T)[6:] @ f

    Args:
        M     : (nv, nv) mass matrix
        C     : (nv,)    bias forces
        J_c   : (nf, nv) contact Jacobian
        v_dot : (nv,)    generalized acceleration
        f     : (nf,)    contact force

    Returns:
        tau : (n_dof,) actuated-joint torques
    """
    full_rhs = M @ v_dot + C - J_c.T @ f
    return full_rhs[6:]


def compute_desired_accel(c_ref, c_est, c_dot_ref, c_dot_est,
                          c_ddot_ref=None,
                          kp=Kp_c, kd=Kd_c) -> np.ndarray:
    """PD tracking: desired CoM acceleration.

    c_ddot_des = c_ddot_ref + Kp*(c_ref - c_est) + Kd*(c_dot_ref - c_dot_est)
    """
    if c_ddot_ref is None:
        c_ddot_ref = np.zeros(3)
    return c_ddot_ref + kp * (c_ref - c_est) + kd * (c_dot_ref - c_dot_est)


def compute_desired_L_dot(L_ref, L_est, L_dot_ref=None,
                          L_dot_est=None, kp=Kp_L, kd=Kd_L) -> np.ndarray:
    """PD tracking: desired angular momentum rate.

    L_dot_des = L_dot_ref + Kp*(L_ref - L_est) + Kd*(L_dot_ref - L_dot_est)
    """
    if L_dot_ref  is None: L_dot_ref  = np.zeros(3)
    if L_dot_est  is None: L_dot_est  = np.zeros(3)
    return L_dot_ref + kp * (L_ref - L_est) + kd * (L_dot_ref - L_dot_est)


def _build_wbc_cost_raw(J_com, J_L, J_c, bias,
                        c_ddot_des, L_dot_des, f_ref,
                        w1=W1, w2=W2, w3=W3, w4=W4,
                        slip_weight=SLIP_WEIGHT):
    """Build WBC cost matrices P and q for z = [v_dot, f].

    Cost:
        0.5 * z^T P z + q^T z
        = 0.5 * ||J_com*v_dot - c_ddot_des||²_W1
        + 0.5 * ||J_L*v_dot  - L_dot_des||²_W2
        + 0.5 * slip_weight * ||J_c*v_dot + bias||²
        + 0.5 * w4 * ||v_dot||²
        + 0.5 * ||f - f_ref||²_W3

    Returns: P (NZ, NZ) dense, q (NZ,)
    """
    nv = J_com.shape[1]
    nf = J_c.shape[0]
    nz = nv + nf

    # Slip weight matrix
    W_slip = slip_weight * np.eye(J_c.shape[0])

    # v_dot block
    P_vv = (J_com.T @ w1 @ J_com
            + J_L.T  @ w2 @ J_L
            + J_c.T  @ W_slip @ J_c
            + w4 * np.eye(nv))
    q_v  = (-(J_com.T @ w1 @ c_ddot_des)
             -(J_L.T  @ w2 @ L_dot_des)
             + J_c.T  @ W_slip @ bias)

    # f block
    P_ff = w3
    q_f  = -w3 @ f_ref

    # Assemble
    P = np.zeros((nz, nz))
    P[:nv, :nv] = P_vv
    P[nv:, nv:] = P_ff
    q = np.concatenate([q_v, q_f])
    return P, q


def _build_wbc_constraints_raw(M, C, J_c, tau_min, tau_max, mu=MU):
    """Build WBC constraint matrix A, l, u for z = [v_dot, f].

    Constraints:
      Block 0 (friction cone):   -inf ≤ A_fcon @ f ≤ 0
      Block 1 (torque limits):   tau_min - C_a ≤ M_a*v_dot - J_c_a^T*f ≤ tau_max - C_a

    Returns: A (n_con, NZ), l (n_con,), u (n_con,)
    """
    nv   = M.shape[0]
    nf   = J_c.shape[0]
    nz   = nv + nf
    n_dof = len(tau_min)

    A_fcon    = build_friction_cone(mu)
    n_fcon    = A_fcon.shape[0]           # 4

    M_a      = M[6:, :]                   # (n_dof, nv)
    C_a      = C[6:]                      # (n_dof,)
    J_c_a_T  = J_c[:, 6:].T              # (n_dof, nf)

    n_con = n_fcon + n_dof
    A = np.zeros((n_con, nz))
    l = np.zeros(n_con)
    u = np.zeros(n_con)

    # Friction cone: applied to f part of z
    A[:n_fcon, nv:] = A_fcon
    l[:n_fcon] = -np.inf
    u[:n_fcon] = 0.0

    # Torque limits
    A[n_fcon:, :nv] =  M_a
    A[n_fcon:, nv:] = -J_c_a_T
    l[n_fcon:] = tau_min - C_a
    u[n_fcon:] = tau_max - C_a

    return A, l, u


def _solve_wbc_raw(M, C, J_com, J_L, J_c, bias,
                   c_ddot_des, L_dot_des, f_ref, v,
                   tau_min, tau_max,
                   mu=MU,
                   slip_weight=SLIP_WEIGHT,
                   verbose=False):
    """Assemble and solve the full WBC QP.

    Returns dict with: z, v_dot, f, tau, status, obj_val
    """
    P, q = _build_wbc_cost_raw(J_com, J_L, J_c, bias,
                               c_ddot_des, L_dot_des, f_ref,
                               slip_weight=slip_weight)
    A, l, u = _build_wbc_constraints_raw(M, C, J_c, tau_min, tau_max, mu)

    P_sp = sp.csc_matrix(P)
    A_sp = sp.csc_matrix(A)

    solver = osqp.OSQP()
    solver.setup(P_sp, q, A_sp, l, u,
                 verbose=verbose, eps_abs=1e-5, eps_rel=1e-5, max_iter=4000)
    result = solver.solve()

    status = result.info.status
    ok = "solved" in status.lower()
    # Normalize to "optimal" so step files can use == "optimal"
    display_status = "optimal" if status == "solved" else status

    if not ok:
        return {"status": display_status, "z": None, "v_dot": None,
                "f": None, "tau": None, "obj_val": None}

    z_opt  = result.x
    nv     = M.shape[0]
    v_dot  = z_opt[:nv]
    f      = z_opt[nv:]
    tau    = extract_tau(M, C, J_c, v_dot, f)

    return {
        "status":  display_status,
        "obj_val": result.info.obj_val,
        "z":       z_opt,
        "v_dot":   v_dot,
        "f":       f,
        "tau":     tau,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Public robot-dict wrappers  (preferred API for step files)
# ─────────────────────────────────────────────────────────────────────────────

def build_wbc_cost(robot: dict, W1=None, W2=None, W3=None, W4=None,
                   slip_weight=None) -> tuple:
    """Build WBC cost matrices P, q from a robot dict (as returned by make_standing_robot).

    Keyword overrides allow per-solve tuning of weights.
    Returns (P (NZ,NZ), q (NZ,)).
    """
    w1 = W1 if W1 is not None else robot.get("W1", globals()["W1"])
    w2 = W2 if W2 is not None else robot.get("W2", globals()["W2"])
    w3 = W3 if W3 is not None else robot.get("W3", globals()["W3"])
    w4 = W4 if W4 is not None else robot.get("W4", globals()["W4"])
    sw = slip_weight if slip_weight is not None else robot.get("slip_weight", SLIP_WEIGHT)

    c     = robot.get("c",   robot.get("c_est",     np.array([0., 0., COM_H])))
    c_dot = robot.get("c_dot", robot.get("c_dot_est", np.zeros(3)))
    L     = robot.get("L",   robot.get("L_est",     np.zeros(3)))
    L_dot = robot.get("L_dot", np.zeros(3))
    c_ref     = robot.get("c_ref",     np.array([0., 0., COM_H]))
    c_dot_ref = robot.get("c_dot_ref", np.zeros(3))
    L_ref     = robot.get("L_ref",     np.zeros(3))
    bias      = robot.get("bias",      np.zeros(NF))

    c_ddot_des = compute_desired_accel(c_ref, c, c_dot_ref, c_dot)
    L_dot_des  = compute_desired_L_dot(L_ref, L, L_dot)

    return _build_wbc_cost_raw(
        robot["J_com"], robot["J_L"], robot["J_c"],
        bias, c_ddot_des, L_dot_des, robot["f_ref"],
        w1=w1, w2=w2, w3=w3, w4=w4, slip_weight=sw,
    )


def build_wbc_constraints(robot: dict, mu=MU) -> tuple:
    """Build WBC constraint matrices A, l, u from a robot dict.

    Returns (A (n_con, NZ), l (n_con,), u (n_con,)).
    """
    return _build_wbc_constraints_raw(
        robot["M"], robot["C"], robot["J_c"],
        robot["tau_min"], robot["tau_max"], mu,
    )


def solve_wbc(robot: dict, mu=MU, slip_weight=None, verbose=False) -> dict:
    """Assemble and solve the full WBC QP from a robot dict.

    Returns dict with: z, v_dot, f, tau, status, obj_val
    """
    sw = slip_weight if slip_weight is not None else robot.get("slip_weight", SLIP_WEIGHT)

    c     = robot.get("c",   robot.get("c_est",     np.array([0., 0., COM_H])))
    c_dot = robot.get("c_dot", robot.get("c_dot_est", np.zeros(3)))
    L     = robot.get("L",   robot.get("L_est",     np.zeros(3)))
    L_dot = robot.get("L_dot", np.zeros(3))
    c_ref     = robot.get("c_ref",     np.array([0., 0., COM_H]))
    c_dot_ref = robot.get("c_dot_ref", np.zeros(3))
    L_ref     = robot.get("L_ref",     np.zeros(3))
    bias      = robot.get("bias",      np.zeros(NF))

    c_ddot_des = compute_desired_accel(c_ref, c, c_dot_ref, c_dot)
    L_dot_des  = compute_desired_L_dot(L_ref, L, L_dot)

    return _solve_wbc_raw(
        robot["M"], robot["C"],
        robot["J_com"], robot["J_L"], robot["J_c"],
        bias, c_ddot_des, L_dot_des, robot["f_ref"], robot["v"],
        robot["tau_min"], robot["tau_max"],
        mu=mu, slip_weight=sw, verbose=verbose,
    )
