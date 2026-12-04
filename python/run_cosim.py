import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from clawpack import pyclaw, riemann
from fmpy import read_model_description, extract
from fmpy.fmi2 import FMU2Slave

# 1. Paths & Setup
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FMU_PATH = os.path.join(PROJECT_ROOT, "fmu", "PlenumPiston.fmu")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Physical constants (must match PlenumPiston.mo)
gamma = 1.4
R = 287.05
D_pipe = 0.05  # 50 mm pipe diameter
A_pipe = np.pi * (D_pipe / 2.0) ** 2

# Shared boundary dictionary updated at each macro communication step
plenum_bc = {"P": 101325.0, "T": 300.0}

# 2. Custom PyClaw Upper Boundary Condition (Coupled to FMU Plenum State)
def plenum_upper_bc(state, dim, t, qbc, auxbc, num_ghost):
    P_p = plenum_bc["P"]
    T_p = plenum_bc["T"]
    rho_p = P_p / (R * T_p)

    # Set ghost cells to plenum stagnation state (zero-gradient velocity)
    u_exit = qbc[1, -num_ghost - 1] / qbc[0, -num_ghost - 1]
    u_ghost = max(0.0, u_exit)  # Allow outflow into plenum

    for i in range(1, num_ghost + 1):
        idx = -num_ghost - 1 + i
        qbc[0, idx] = rho_p
        qbc[1, idx] = rho_p * u_ghost
        qbc[2, idx] = P_p / (gamma - 1.0) + 0.5 * rho_p * u_ghost**2

# 3. Initialize PyClaw 1D Euler Solver (Fortran HLLE)
solver = pyclaw.ClawSolver1D(riemann.euler_hlle_1D)
solver.kernel_language = "Fortran"
solver.bc_lower[0] = pyclaw.BC.wall
solver.bc_upper[0] = pyclaw.BC.custom
solver.user_bc_upper = plenum_upper_bc

x = pyclaw.Dimension(0.0, 1.0, 300, name="x")
domain = pyclaw.Domain(x)
state = pyclaw.State(domain, solver.num_eqn)
state.problem_data["gamma"] = gamma
state.problem_data["gamma1"] = gamma - 1.0

# Sod Shock Tube Initial Condition (10 bar left, 1 bar right)
xc = state.grid.x.centers
rho_0 = np.where(xc < 0.5, 10.0e5 / (R * 300.0), 101325.0 / (R * 300.0))
P_0 = np.where(xc < 0.5, 10.0e5, 101325.0)
u_0 = np.zeros_like(xc)

state.q[0, :] = rho_0
state.q[1, :] = rho_0 * u_0
state.q[2, :] = P_0 / (gamma - 1.0) + 0.5 * rho_0 * u_0**2

solution = pyclaw.Solution(state, domain)
solver.setup(solution)

# 4. Initialize OpenModelica Co-Simulation FMU via FMPy
model_description = read_model_description(FMU_PATH)
vrs = {var.name: var.valueReference for var in model_description.modelVariables}

unzipdir = extract(FMU_PATH)
fmu = FMU2Slave(
    guid=model_description.guid,
    unzipDirectory=unzipdir,
    modelIdentifier=model_description.coSimulation.modelIdentifier,
    instanceName="plenum_piston_1"
)

fmu.instantiate()
fmu.setupExperiment(startTime=0.0)
fmu.enterInitializationMode()
fmu.exitInitializationMode()

# 5. Master Co-Simulation Loop
t = 0.0
t_end = 0.025       # 25 ms transient
dt_comm = 5.0e-5    # 50 microsecond macro step

history = {"t": [], "P_plenum": [], "T_plenum": [], "x_piston": [], "m_flow": [], "P_pipe_exit": []}

print(f"Running coupled co-simulation for {t_end*1000:.1f} ms (dt_comm = {dt_comm*1e6:.0f} us)...")

while t < t_end - 1e-12:
    # A. Read current FMU plenum state -> update PyClaw boundary
    P_p, T_p, x_pis = fmu.getReal([vrs["P_plenum"], vrs["T_plenum"], vrs["x_piston"]])
    plenum_bc["P"] = P_p
    plenum_bc["T"] = T_p

    # B. Sub-cycle PyClaw forward by dt_comm
    solver.evolve_to_time(solution, t + dt_comm)

    # C. Extract mass & total enthalpy flux at pipe exit cell
    rho_exit = solution.state.q[0, -1]
    u_exit = solution.state.q[1, -1] / rho_exit
    E_exit = solution.state.q[2, -1]
    P_exit = (gamma - 1.0) * (E_exit - 0.5 * rho_exit * u_exit**2)

    m_flow = rho_exit * u_exit * A_pipe
    H_flow = u_exit * (E_exit + P_exit) * A_pipe

    # D. Feed fluxes into FMU and step forward by dt_comm
    fmu.setReal([vrs["m_flow_in"], vrs["H_flow_in"]], [m_flow, H_flow])
    fmu.doStep(currentCommunicationPoint=t, communicationStepSize=dt_comm)

    t += dt_comm

    # Log state
    history["t"].append(t * 1000.0)  # ms
    history["P_plenum"].append(P_p / 1e5)  # bar
    history["T_plenum"].append(T_p)
    history["x_piston"].append(x_pis * 1000.0)  # mm
    history["m_flow"].append(m_flow)
    history["P_pipe_exit"].append(P_exit / 1e5)  # bar

fmu.terminate()
fmu.freeInstance()
shutil.rmtree(unzipdir, ignore_errors=True)

print(f"Done! Peak Plenum Pressure: {max(history['P_plenum']):.2f} bar | Final Piston Travel: {history['x_piston'][-1]:.2f} mm")

# 6. Plot Coupled Transient Results
fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)

axes[0].plot(history["t"], history["P_pipe_exit"], "b--", alpha=0.7, label="Pipe Exit (PyClaw)")
axes[0].plot(history["t"], history["P_plenum"], "b-", linewidth=2, label="Plenum (OpenModelica)")
axes[0].set_ylabel("Pressure [bar]")
axes[0].set_title("PyClaw + OpenModelica Co-Simulation: Shock Blowdown into Stiction Piston")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(history["t"], history["m_flow"], "g-", linewidth=2)
axes[1].set_ylabel("Mass Flow [kg/s]")
axes[1].grid(True)

axes[2].plot(history["t"], history["x_piston"], "r-", linewidth=2)
axes[2].set_ylabel("Piston Travel [mm]")
axes[2].set_xlabel("Time [ms]")
axes[2].grid(True)

out_plot = os.path.join(RESULTS_DIR, "cosim_results.png")
plt.tight_layout()
plt.savefig(out_plot, dpi=150)
print(f"Co-simulation plot saved to: {out_plot}")
