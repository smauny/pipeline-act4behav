"""List of the runs to execute: one dict of parameters per run.

For each run, this script launches scripts_pipeline_chain.py (which runs the five steps of the pipeline).
"""
import os.path
import subprocess
import sys

# Arguments definition: one line per run
pipeline_runs = [
    {"id_expe": "adapt", "filter": "no", "reference_vector_computation": "mean", "cutoff_hz": "", "freq_measure": "5", "time_windows": "600", "euler_angles": "yes", "features_selection": "", "behaviors": "ruminating,feeder,standing,lying", "processes": "", "split": "window"},
    {"id_expe": "adapt", "filter": "no", "reference_vector_computation": "median", "cutoff_hz": "", "freq_measure": "5", "time_windows": "600", "euler_angles": "yes", "features_selection": "", "behaviors": "ruminating,feeder,standing,lying", "processes": "", "split": "window"},
]

# Path to the script that runs all the steps of the pipeline
pipeline_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts_pipeline_chain.py")

for run in pipeline_runs:
    # sys.executable: same Python (and virtual environment) as the one running this script
    command = [sys.executable, pipeline_script]
    for arg, value in run.items():
        if value != "":  # blank parameters are not passed (the default is used)
            command.extend([f"--{arg}", value])
    subprocess.run(command, check=True)
