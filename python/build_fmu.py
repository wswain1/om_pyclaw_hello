import os
import shutil
from OMPython import OMCSessionZMQ
from fmpy import dump

# Ensure paths resolve cleanly from project root
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MO_FILE = os.path.join(PROJECT_ROOT, "modelica", "PlenumPiston.mo")
BUILD_DIR = os.path.join(PROJECT_ROOT, "build")
FMU_DIR = os.path.join(PROJECT_ROOT, "fmu")
TARGET_FMU = os.path.join(FMU_DIR, "PlenumPiston.fmu")

os.makedirs(BUILD_DIR, exist_ok=True)
os.makedirs(FMU_DIR, exist_ok=True)

print("Starting OpenModelica compiler session...")
omc = OMCSessionZMQ()
omc.sendExpression(f'cd("{BUILD_DIR}")')
omc.sendExpression("loadModel(Modelica)")

if not omc.sendExpression(f'loadFile("{MO_FILE}")'):
    raise RuntimeError(f"Failed to load {MO_FILE}: {omc.sendExpression('getErrorString()')}")

print("Building Co-Simulation FMU (FMI 2.0)...")
fmu_path = omc.sendExpression(
    'buildModelFMU(PlenumPiston, version="2.0", fmuType="cs", fileNamePrefix="PlenumPiston")'
)

if not fmu_path or not os.path.exists(fmu_path):
    raise RuntimeError(f"FMU build failed: {omc.sendExpression('getErrorString()')}")

shutil.move(fmu_path, TARGET_FMU)
print(f"\nSuccess! FMU exported to: {TARGET_FMU}\n")

# Inspect exposed FMU variables using FMPy
dump(TARGET_FMU)
