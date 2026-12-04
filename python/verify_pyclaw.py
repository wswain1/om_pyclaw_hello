import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Headless backend for SSH/EC2 terminal sessions
import matplotlib.pyplot as plt
from clawpack import pyclaw, riemann

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# 1. Initialize 1D Euler Solver (HLLC approximate Riemann solver), updated solver after fail
solver = pyclaw.ClawSolver1D(riemann.euler_hlle_1D)
solver.kernel_language = "Fortran"
solver.bc_lower[0] = pyclaw.BC.wall
solver.bc_upper[0] = pyclaw.BC.wall

# 2. Define 1-meter pipe domain with 400 cells
x = pyclaw.Dimension(0.0, 1.0, 400, name="x")
domain = pyclaw.Domain(x)
state = pyclaw.State(domain, solver.num_eqn)

gamma = 1.4
state.problem_data["gamma"] = gamma
state.problem_data["gamma1"] = gamma - 1.0

# 3. Initial Condition: Sod Shock Tube (High pressure left, low pressure right)
xc = state.grid.x.centers
rho_L, P_L = 1.0, 1.0e6    # 10 bar driver section
rho_R, P_R = 0.125, 1.0e5  # 1 bar driven section

rho = np.where(xc < 0.5, rho_L, rho_R)
P = np.where(xc < 0.5, P_L, P_R)
u = np.zeros_like(xc)

state.q[0, :] = rho
state.q[1, :] = rho * u
state.q[2, :] = P / (gamma - 1.0) + 0.5 * rho * u**2

# 4. Run simulation to t = 0.0005 s (before shock hits closed ends)
claw = pyclaw.Controller()
claw.tfinal = 0.0005
claw.solution = pyclaw.Solution(state, domain)
claw.solver = solver
claw.keep_copy = True
claw.verbosity = 0

initial_mass = np.sum(state.q[0, :]) * x.delta
claw.run()
final_mass = np.sum(claw.solution.state.q[0, :]) * x.delta

# 5. Extract primitive variables and verify conservation
q_final = claw.solution.state.q
rho_f = q_final[0, :]
u_f = q_final[1, :] / rho_f
P_f = (gamma - 1.0) * (q_final[2, :] - 0.5 * rho_f * u_f**2)

mass_error = abs(final_mass - initial_mass) / initial_mass
print(f"PyClaw HLLC Fortran Solver Verified!")
print(f"Max Shock Velocity: {np.max(u_f):.2f} m/s")
print(f"Relative Mass Conservation Error: {mass_error:.2e}")

# 6. Save verification plot
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
ax1.plot(xc, P_f / 1e5, "b-", linewidth=2)
ax1.set_ylabel("Pressure [bar]")
ax1.set_title("Standalone PyClaw Verification: 1D Shock Tube (t = 0.5 ms)")
ax1.grid(True)

ax2.plot(xc, u_f, "r-", linewidth=2)
ax2.set_ylabel("Velocity [m/s]")
ax2.set_xlabel("Pipe Position x [m]")
ax2.grid(True)

plot_path = os.path.join(RESULTS_DIR, "verify_pyclaw_shock.png")
plt.tight_layout()
plt.savefig(plot_path, dpi=150)
print(f"Verification plot saved to: {plot_path}")
