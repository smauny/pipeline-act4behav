"""Step 5: train one CatBoost model per behaviour, then save the models, feature importances and scores."""
import csv
import os.path
import re
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from act4behav_args import parse_pipeline_args, ANIMAL_ID

args, behaviours, behaviours_names = parse_pipeline_args()

id_expe = args.id_expe
euler_angles = args.euler_angles
filter = args.filter
time_windows = args.time_windows
reference_vector_computation = args.reference_vector_computation if args.reference_vector_computation else ""
cutoff_hz = args.cutoff_hz
features_selection = args.features_selection if args.features_selection else ""
split = args.split

# Pipeline folder = the folder that contains scripts/
home_directory = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

features_parameters = "EfficientFCParameters"
reference_vector_computation2 = "_" + reference_vector_computation if reference_vector_computation else ""

if filter == 'yes':
    filter = 'filter'
    cut_off_freq_str = (re.sub(r'[^\w\s]', '', str(cutoff_hz))) + "hz_"
if filter == 'no':
    filter = 'no_filter'
    cut_off_freq_str = ""

if euler_angles == 'yes':
    euler_angles = '_euler_angles'
if euler_angles == 'no':
    euler_angles = ''

path = home_directory+'/preprocessed_data/'+id_expe+reference_vector_computation2+'_'+filter+'_'+cut_off_freq_str+str(time_windows)+'s'+'_'+behaviours_names+'_'+features_parameters+euler_angles+'.csv'

print('References scores script')
print('File =', path)
dataset = pd.read_csv(path, sep=",")
dataset = dataset.drop(dataset.filter(like='Unnamed:', axis=1).columns, axis=1)
dataset = dataset.drop_duplicates(subset=['start_window_id'])

# Features: every column except the identifiers and the labels.
# Feature columns with missing values are removed.
META_COLUMNS = {'start_window_id', 'start_window', ANIMAL_ID, 'id_goat', 'idgoat'}
label_like = [c for c in dataset.columns if c.startswith('yes_no_') or c.startswith('proportion_')]
feature_columns = [c for c in dataset.columns if c not in META_COLUMNS and c not in label_like]
features_list = dataset[feature_columns].dropna(axis=1, how='any').columns.tolist()
print('Number of features =', len(features_list))

labels = [f'yes_no_{behaviour}' for behaviour in behaviours if f'yes_no_{behaviour}' in dataset.columns]
missing_labels = [behaviour for behaviour in behaviours if f'yes_no_{behaviour}' not in dataset.columns]
if missing_labels:
    print('No labels found for:', ', '.join(missing_labels))
if not labels:
    raise SystemExit('No labelled data: models cannot be trained (the pre-processed data is in preprocessed_data/).')

# Train / validation / test split (60 % / 20 % / 20 %), the same for every behaviour
if split == 'animal':
    if ANIMAL_ID not in dataset.columns:
        raise SystemExit(f"Split by animal: the column '{ANIMAL_ID}' is missing from the pre-processed data. "
                         "Run the pipeline again from step 2.")
    groups = dataset[ANIMAL_ID].astype(str)
    n_animals = groups.nunique()
    if n_animals < 3:
        raise SystemExit(f'Split by animal needs at least 3 animals (found {n_animals}). Use --split window.')
    rest_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(dataset, groups=groups))
    rest = dataset.iloc[rest_idx]
    train_idx, val_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42).split(rest, groups=groups.iloc[rest_idx]))
    index_train, index_val, index_test = rest.index[train_idx], rest.index[val_idx], dataset.index[test_idx]
    split_description = {name: sorted(groups.loc[index].unique()) for name, index in
                         [('train', index_train), ('validation', index_val), ('test', index_test)]}
    for name, animals in split_description.items():
        print(f'Animals in the {name} set:', ', '.join(animals))
else:
    index_rest, index_test = train_test_split(dataset.index, test_size=0.2, random_state=42)
    index_train, index_val = train_test_split(index_rest, test_size=0.25, random_state=42)
    split_description = None

# Output files
output_file_name_parts = [id_expe, reference_vector_computation, filter, cut_off_freq_str.rstrip('_'), str(time_windows) + 's',
                          behaviours_names, euler_angles.strip('_'), features_selection, split + '_split']
output_file_name = '_'.join(part for part in output_file_name_parts if part)
path_folder = home_directory + '/scores_features_models/'
os.makedirs(path_folder, exist_ok=True)
scores_csv_path = Path(path_folder + output_file_name + '_scores.csv')
scores_txt_path = Path(path_folder + output_file_name + '_scores.txt')

# If the output files already exist, the step is skipped
if scores_csv_path.exists():
    print(f"The output file {scores_csv_path} already exists. Skipping scores calculation.")
    raise SystemExit()


def train_model(X_train, y_train, X_val, y_val, n_estimators, learning_rate, depth):
    """CatBoost classifier, on the GPU if there is one, otherwise on the CPU."""
    params = dict(learning_rate=learning_rate, od_type='Iter', n_estimators=n_estimators, verbose=False,
                  class_weights={0: 1, 1: 2}, random_strength=0, depth=depth, l2_leaf_reg=2)
    try:
        clf = CatBoostClassifier(task_type="GPU", gpu_ram_part=0.9, **params)
        clf.fit(X_train, y_train, eval_set=(X_val, y_val), use_best_model=True)
    except Exception:
        clf = CatBoostClassifier(task_type="CPU", **params)
        clf.fit(X_train, y_train, eval_set=(X_val, y_val), use_best_model=True)
    return clf


SCORE_NAMES = ['AUC', 'Accuracy', 'Best accuracy', 'Best threshold', 'Balanced accuracy', 'F1-score', 'Sensitivity', 'Precision']
scores = []

with open(scores_txt_path, "w") as report:
    report.write(f"Split: {split}\n")
    if split_description:
        for name, animals in split_description.items():
            report.write(f"Animals in the {name} set: {', '.join(animals)}\n")
    report.write("\n")

    for label in labels:
        y = dataset[label].astype('int')
        sets = {'train': y.loc[index_train], 'validation': y.loc[index_val], 'test': y.loc[index_test]}
        one_class = [name for name, values in sets.items() if values.nunique() < 2]
        if one_class:
            message = (f"{label}: not enough examples (only one class in the {', '.join(one_class)} set). "
                       f"No model trained. Number of 'yes' windows: {int(y.sum())}")
            print(message)
            report.write(message + "\n\n")
            scores.append([label] + [np.nan] * len(SCORE_NAMES))
            continue

        selected_features = features_list
        clf = train_model(dataset.loc[index_train, selected_features], sets['train'],
                          dataset.loc[index_val, selected_features], sets['validation'],
                          n_estimators=4000, learning_rate=.003, depth=8)
        fi = pd.DataFrame({'name': selected_features, 'w': clf.feature_importances_}).sort_values('w')

        if features_selection != '':
            # Keep the N most important features and train again
            selected_features = fi['name'].iloc[-int(features_selection):].tolist()
            print('Number of selected features =', len(selected_features))
            clf = train_model(dataset.loc[index_train, selected_features], sets['train'],
                              dataset.loc[index_val, selected_features], sets['validation'],
                              n_estimators=64000, learning_rate=.001, depth=9)

        # Save the model and the feature importances
        behaviour = label[len('yes_no_'):]
        model_path = path_folder + output_file_name + '_model_' + behaviour + '.cbm'
        clf.save_model(model_path)
        print(f"Model saved to {model_path}")
        fi.to_csv(path_folder + output_file_name + '_feature_importance_' + behaviour + '.csv', index=False)

        # Scores on the test set
        y_test = sets['test']
        y_pred = clf.predict_proba(dataset.loc[index_test, selected_features])[:, 1]
        chosen_predictions = y_pred >= 0.5
        thresholds = np.arange(0.00, 1.00, 0.01)
        threshold_accuracies = np.array([accuracy_score(y_test, y_pred > threshold) for threshold in thresholds])
        best_index = int(np.argmax(threshold_accuracies))

        values = [roc_auc_score(y_test, y_pred),
                  accuracy_score(y_test, chosen_predictions),
                  threshold_accuracies[best_index],
                  thresholds[best_index],
                  balanced_accuracy_score(y_test, chosen_predictions),
                  f1_score(y_test, chosen_predictions, zero_division=0),
                  recall_score(y_test, chosen_predictions, zero_division=0),
                  precision_score(y_test, chosen_predictions, zero_division=0)]
        scores.append([label] + values)

        report.write(f"{label}\n")
        for name, value in zip(SCORE_NAMES, values):
            print(f"{label} - {name} = {value:.4f}")
            report.write(f"{name}: {value}\n")
        report.write("\n")

with open(scores_csv_path, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['Label'] + SCORE_NAMES)
    writer.writerows(scores)
print('Scores saved to', scores_csv_path)
