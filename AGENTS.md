# AGENTS.md

## What this is

12-step hands-on tutorial for Whole-Body Control (WBC). Toy floating-base robot with 3 leg joints (NV=9, N_DOF=3, NF=3, NZ=12). Educational code — not the actual robot controller.

## Running steps

This repo is a self-contained `uv` project. From the repo root:

```bash
uv run python codebase/step01_wbc_concept.py
```

Swap `step01` for any step number (01–12). `uv run` syncs the venv from `uv.lock` automatically.

## Dependencies

numpy, scipy, osqp — declared in `pyproject.toml`, pinned in `uv.lock`. Add more with `uv add <pkg>`.

## Architecture

- `_wbc_utils.py` — shared toy robot model, gains, weights, solver helpers
- `step01_*.py` through `step12_*.py` — self-contained, each builds on prior
- `docs/wbc_learning_plan.md` — full concept guide with equations
- Target codebase (not in this repo): `single_leg_stand/wbc_v2.py` / `stand_unified.py`
- Prereqs (not in this repo): `mujoco_learning_plan.md`, `mpc_learning_plan.md`

## Key conventions

- Decision variable `z = [v_dot(0:NV), f(NV:NZ)]` — index slices `IDX_V`, `IDX_F` in `_wbc_utils.py`
- All Jacobians in **world (inertial) frame**
- Torque extraction: `tau = (M @ v_dot + C - J_c^T @ f)[6:]`
- Priority: `SLIP_WEIGHT >> W1 >> W2 >> W3 ≈ W4`
- Common bug: forgetting to subtract `C_a` from torque limits in inequality constraints

## No build/test/lint/CI

Pure Python scripts, no testing framework, no CI, no formatter config. Edit freely.
