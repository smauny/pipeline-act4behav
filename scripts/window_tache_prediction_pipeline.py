import numpy as np
import pandas as pd
import scipy as signal
import matplotlib.pyplot as plt
import plotly.express as px
from plotly.subplots import make_subplots
from scipy import signal
import plotly.graph_objects as go
import glob
import os.path
import datetime
from datetime import datetime
from datetime import timedelta
from pathlib import Path
from math import*
import re
import argparse
from multiprocessing import Pool


from act4behav_args import parse_pipeline_args, filtered_file_prefix, ANIMAL_ID

args, behaviours, behaviours_names = parse_pipeline_args()

# Accédez aux arguments avec les attributs correspondants
id_expe = args.id_expe
euler_angles = args.euler_angles 
filter = args.filter
time_windows = args.time_windows
reference_vector_computation = args.reference_vector_computation if args.reference_vector_computation else ""
cutoff_hz = args.cutoff_hz if args.cutoff_hz else ""
freq_measure = args.freq_measure
features_selection = args.features_selection
processes=args.processes

cutoff_hz = re.sub(r'[^\w\s]', '', str(cutoff_hz))

# Pipeline folder = the folder that contains scripts/
home_directory = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

path = os.path.join(home_directory, id_expe)
all_files=[]

if reference_vector_computation=='' :
    reference_vector_computation2=reference_vector_computation
if reference_vector_computation!='' : 
    reference_vector_computation2="_"+reference_vector_computation

if filter=='yes' :
    filter='filter'
if filter=='no' :
    filter='no_filter'

# Files written by step 1 for these parameters: <prefix><animal_id>.csv (any animal id)
all_files = sorted(glob.glob(path + '/filtered/' + glob.escape(filtered_file_prefix(id_expe, reference_vector_computation, args.filter, args.cutoff_hz, behaviours_names)) + "*.csv"))

print('Windows tache de prediction script')
print('Nombre de fichiers sélectionnés =', len(all_files) )
print('Files =', all_files)

file_exists = False

cutoff_hz_str = re.sub(r'[^\w\s]', '', str(cutoff_hz))
cutoff_hz_str = cutoff_hz_str+'hz_'

if filter == 'no_filter' :
    cutoff_hz_str=''
if reference_vector_computation!='' :
    reference_vector_computation=reference_vector_computation+'_'


# Check if the file already exists
filtered_file_path = Path(path + '/' + str(time_windows) + 's_window/'  + id_expe + '_' + reference_vector_computation + filter + '_' + cutoff_hz_str + behaviours_names + '_' + str(time_windows) + 's.csv')
print(filtered_file_path)
if filtered_file_path.exists():
    print(f"The filtered file {filtered_file_path} already exists. Skipping window creation.")
    file_exists = True


# Check if the timeseries file already exists
timeseries_file_path = Path(path + '/' + str(time_windows) + 's_window/timeseries_' + id_expe + '_' + reference_vector_computation + filter + '_' + cutoff_hz_str + behaviours_names + '_' + str(time_windows) + 's.csv')
if timeseries_file_path.exists():
    print(f"The timeseries file {timeseries_file_path} already exists. Skipping window creation.")
    file_exists = True


# Check if the output folder already exists
path_folder=path+ '/' + str(time_windows) + 's_window'
if not os.path.exists(path_folder):
    os.makedirs(path_folder, exist_ok=True)

# If the file(s) already exist, no need to create the windows, so just exit the script
if file_exists:
    exit()

# Functions
def count_behavior(behavior, category, window, row):
    """Add 'yes_no_<behavior>' (yes if the behaviour covers at least half the window)
    and 'proportion_<behavior>' (% of the window) to the row dict of this window."""
    count = int((window[category] == behavior).sum())
    proportion = (count*100)/window.shape[0]

    if count < (window.shape[0]/2) :
        row['yes_no_'+behavior] = 'no'
    else :
        row['yes_no_'+behavior] = 'yes'
    row['proportion_'+behavior] = proportion
            

def find_behavior_categories(raw_data, specified_behaviors, behavior_columns):
    behavior_categories = {}
    for behavior in specified_behaviors:
        for column in behavior_columns:
            # A column named after the behaviour also counts (behaviour absent from the first file)
            if column == behavior or behavior in raw_data[column].unique():
                behavior_categories[behavior] = column
                break
    return behavior_categories


df = pd.DataFrame()
df1 = pd.DataFrame()

if not all_files:
    raise SystemExit(f"No file found in {path}/filtered/ for these parameters: run step 1 (application_filter_pipeline.py) first.")

# Find the label column of each behaviour (in the first file)
filtered_data = pd.read_csv(all_files[0],sep=",")
behavior_columns = filtered_data.columns.tolist()
behavior_categories = find_behavior_categories(filtered_data, behaviours, behavior_columns)
category_columns = list(behavior_categories.values())
# Labelled (training) data only if a label column was found for every behaviour
has_labels = all(behavior in behavior_categories for behavior in behaviours)

nb_lines=int(time_windows*freq_measure)

def process_file(file):
    filtered_data = pd.read_csv(file, sep=",")
    filtered_data['TIME'] = pd.to_datetime(filtered_data['TIME'], format='mixed')
    for column in ['ACCxf', 'ACCyf', 'ACCzf']:
        filtered_data[column] = pd.to_numeric(filtered_data[column], errors='coerce')
    filtered_data = filtered_data.dropna().reset_index(drop=True)

    t = 0
    animal_id = str(filtered_data[ANIMAL_ID].iloc[0])
    filtered_data['norm'] = np.sqrt(filtered_data['ACCxf']**2 + filtered_data['ACCyf']**2 + filtered_data['ACCzf']**2)

    window_rows = []  # one dict per window: labels + start time, so labels stay aligned with their window
    local_df1 = pd.DataFrame()

    while t < filtered_data.shape[0]:
        window = filtered_data.iloc[t:(t + nb_lines), :]
        df1_window = pd.DataFrame()
        mycolumns = []
        columns_to_check = ['TIME', 'ACCxf', 'ACCyf', 'ACCzf', 'norm', 'ACCxf_r', 'ACCyf_r', 'ACCzf_r']

        for col in columns_to_check:
            try:
                col_loc = filtered_data.columns.get_loc(col)
                mycolumns.append(col_loc)
            except KeyError:
                pass

        df1_window = filtered_data.iloc[t:(t + nb_lines), mycolumns]

        start_window_id = str(str(filtered_data.iloc[t]['TIME']) + '_' + animal_id).replace(" ", "_")

        row = {}
        if has_labels and all(category in filtered_data.columns for category in category_columns):
            for behaviour in behaviours:
                count_behavior(behaviour, behavior_categories[behaviour], window, row)

        row['start_window'] = filtered_data.iloc[t]['TIME']
        row['start_window_id'] = start_window_id
        row[ANIMAL_ID] = animal_id  # kept until the scores, for the split by animal
        window_rows.append(row)

        df1_window.loc[:, 'start_window'] = filtered_data.iloc[t]['TIME']
        df1_window.loc[:, 'start_window_id'] = start_window_id
        df1_window.loc[:, ANIMAL_ID] = animal_id

        local_df1 = pd.concat([local_df1, df1_window]).reset_index(drop=True)
        t = t + nb_lines

    return pd.DataFrame(window_rows), local_df1

# The guard is required on Windows: each worker process re-imports this script
if __name__ == "__main__":
    with Pool(processes=processes) as pool:
        results = pool.map(process_file, all_files)

    # Concatenate results from all processes
    df = pd.concat([result[0] for result in results]).reset_index(drop=True)
    df1 = pd.concat([result[1] for result in results]).reset_index(drop=True)

    # Write csv. Output names use behaviours_names (sorted), as the next scripts expect
    if has_labels :
        filepath = Path(path +'/'+str(time_windows)+'s_window/'+id_expe+'_'+reference_vector_computation+filter+'_'+cutoff_hz_str+behaviours_names+'_'+str(time_windows)+'s.csv')
        filepath.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(filepath)

    filepath = Path(path +'/'+str(time_windows)+'s_window/'+'timeseries_'+id_expe+'_'+reference_vector_computation+filter+'_'+cutoff_hz_str+behaviours_names+'_'+str(time_windows)+'s.csv')
    filepath.parent.mkdir(parents=True, exist_ok=True)
    df1.to_csv(filepath)
