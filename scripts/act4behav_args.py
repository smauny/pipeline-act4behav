"""Command-line arguments shared by all the ACT4Behav scripts.

Every step of the pipeline receives the same arguments, so they are defined once here.
"""
import argparse
import os
import re

# The pipeline folder: the folder that contains scripts/ (data, outputs and models are created there)
HOME_DIRECTORY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Name of the animal identifier column used inside the pipeline.
# In the input files, 'id_goat' and 'idgoat' (previous versions) are also accepted.
ANIMAL_ID = 'animal_id'
ANIMAL_ID_ALIASES = {'id_goat': ANIMAL_ID, 'idgoat': ANIMAL_ID}


# The pipeline steps, in execution order
PIPELINE_SCRIPTS = [
    "application_filter_pipeline.py",
    "window_tache_prediction_pipeline.py",
    "euler_angles_pipeline.py",
    "timseries_features_engineering_pipeline.py",
    "references_scores_pipeline.py",
]

# The parameters of a run, with the question asked by scripts_pipeline.py
PIPELINE_QUESTIONS = [
    {"name": "id_expe", "question": "What is the name of the data folder? "},
    {"name": "filter", "question": "Do you want to filter the data? (yes/no) "},
    {"name": "reference_vector_computation", "question": "What type of reference vector computation do you want? (median/mean/blank) "},
    {"name": "cutoff_hz", "question": "What is the cutoff frequency (X.x Hz/blank)? "},
    {"name": "freq_measure", "question": "What is the frequency measurement (X.x Hz)? "},
    {"name": "time_windows", "question": "What is the size of the time windows (s)? "},
    {"name": "euler_angles", "question": "Do you want to include Euler angles? (yes/no) "},
    {"name": "features_selection", "question": "How many of the best features do you want to select (x/blank)? "},
    {"name": "behaviors", "question": "Which behaviours do you want to predict? (separated by commas) "},
    {"name": "processes", "question": "For parallelization, how many processes do you want to use? (x/blank for all) "},
    {"name": "split", "question": "Split train/test sets by window or by animal? (window/animal, blank for window) "},
]


def run_pipeline(values):
    """Run the five steps with the given parameters (dict name -> value). Blank values are skipped."""
    import subprocess
    import sys
    for script in PIPELINE_SCRIPTS:
        # sys.executable: same Python (and virtual environment) as the one running this script
        command = [sys.executable, os.path.join(HOME_DIRECTORY, "scripts", script)]
        for name, value in values.items():
            if value not in (None, ""):
                command.extend([f"--{name}", str(value)])
        subprocess.run(command, check=True)


def filtered_file_prefix(id_expe, reference_vector_computation, filter, cutoff_hz, behaviours_names):
    """Start of the name of the files written by step 1 in <id_expe>/filtered/.

    The full name is <prefix><animal_id>.csv. The animal id is placed last, after '__',
    so it can be any text: step 2 finds the files of a run with <prefix>*.csv.
    """
    reference = "_" + reference_vector_computation if reference_vector_computation else ""
    if filter == "yes":
        filter_name = "filter_" + re.sub(r'[^\w]', '', str(cutoff_hz)) + "hz"
    else:
        filter_name = "no_filter"
    return f"{id_expe}{reference}_{filter_name}_{behaviours_names}__"


def parse_pipeline_args():
    """Parse the pipeline arguments.

    Returns (args, behaviours, behaviours_names):
      behaviours: list of the behaviours to predict, without duplicates, in the given order
      behaviours_names: the behaviours sorted and joined with '_', used in the output file names
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--id_expe", help="Name of the data folder (contains raw/)")
    parser.add_argument("--filter", help="High-pass filter on the raw data (yes/no)")
    parser.add_argument("--reference_vector_computation", help="Reference vector for the rotation of the axes (mean/median/blank)")
    parser.add_argument("--cutoff_hz", help="Cutoff frequency of the high-pass filter (Hz)")
    parser.add_argument("--freq_measure", type=float, help="Sampling rate of the accelerometer (Hz)")
    parser.add_argument("--time_windows", type=int, help="Size of the time windows (s)")
    parser.add_argument("--euler_angles", help="Add pitch and roll time series (yes/no)")
    parser.add_argument("--features_selection", help="Number of best features to keep (blank: all)")
    parser.add_argument("--behaviors", help="Behaviours to predict, separated by commas (e.g. standing,walking,lying)")
    # Previous versions: exactly four behaviours, one argument each (still accepted)
    for i in range(1, 5):
        parser.add_argument(f"--behavior{i}", help=argparse.SUPPRESS, default=None)
    parser.add_argument("--processes", type=int, default=None, help="Number of parallel processes for the windows (blank: all processors)")
    parser.add_argument("--split", choices=["window", "animal"], default="window",
                        help="Train/validation/test split: by window (default) or by animal")
    args = parser.parse_args()

    if args.behaviors:
        given = args.behaviors.split(",")
    else:
        given = [args.behavior1, args.behavior2, args.behavior3, args.behavior4]
    behaviours = []
    for behaviour in given:
        behaviour = (behaviour or "").strip()
        if behaviour and behaviour not in behaviours:
            behaviours.append(behaviour)
    if not behaviours:
        parser.error("give at least one behaviour with --behaviors (e.g. --behaviors standing,walking)")

    behaviours_names = '_'.join(sorted(behaviours))
    return args, behaviours, behaviours_names
