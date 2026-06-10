import os
import mediapipe
# Get the absolute root installation path of mediapipe on this machine
mp_path = os.path.dirname(mediapipe.__file__)
# Forcefully add the ENTIRE mediapipe library folder to the PyInstaller payload
cmd = f'python -m PyInstaller -y --noconsole --onefile --add-data "hand_landmarker.task;." --add-data "{mp_path};mediapipe" main.py'
print("Executing PyInstaller Build Command:")
print(cmd)
os.system(cmd)
