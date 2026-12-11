<a id="readme-top"></a>

<!-- PROJECT LOGO -->
<br />
<div align="center">
  <a href="https://github.com/smauny/pipeline-act4behav/tree/main/images">
    <img src="images/Act4behavlogo.png" alt="Logo" width="400">
  </a>

<h3 align="center">ACT4Behav (Accelerometer-based Classification Tool for identifying Behaviours): a Machine Learning pipeline with extensive pre-processing and feature creation options</h3>

  <p align="center">
    <a href="https://doi.org/10.5281/zenodo.12624785"><img src="https://zenodo.org/badge/787314370.svg" alt="DOI"></a>
    <a href="https://github.com/smauny/pipeline-act4behav/releases/latest"><img src="https://img.shields.io/github/v/release/smauny/pipeline-act4behav?label=version&color=0d88ff" alt="Latest release"></a>
    <a href="https://doi.org/10.24072/pcjournal.545"><img src="https://img.shields.io/badge/article-Peer%20Community%20Journal-00a4a6" alt="Article"></a>
    <a href="https://doi.org/10.1016/j.anopes.2025.100095"><img src="https://img.shields.io/badge/data%20paper-Animal%20Open%20Space-00a4a6" alt="Data paper"></a>
    <a href="https://doi.org/10.1016/j.compag.2026.112196"><img src="https://img.shields.io/badge/application-Comput.%20Electron.%20Agric.-00a4a6" alt="Application"></a>
  </p>

  <p align="center">
    Python scripts pipeline to detect animal behaviours from accelerometer data, for any species
    <br />
    <a href="https://github.com/smauny/pipeline-act4behav/"><strong>Explore the docs »</strong></a>
    <br />
    <br />
    <a href="https://github.com/smauny/pipeline-act4behav/issues">Report Bug</a>
  </p>
</div>



<!-- TABLE OF CONTENTS -->
<details>
  <summary>Table of Contents</summary>
  <ol>
    <li><a href="#about-the-project">About The Project</a></li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
        <li><a href="#which-version-to-use">Which version to use</a></li>
      </ul>
    </li>
    <li>
      <a href="#preparing-your-data">Preparing your data</a>
      <ul>
        <li><a href="#folder-structure">Folder structure</a></li>
        <li><a href="#input-file-format">Input file format</a></li>
        <li><a href="#behaviour-labels">Behaviour labels</a></li>
        <li><a href="#example-data">Example data</a></li>
      </ul>
    </li>
    <li>
      <a href="#usage">Usage</a>
      <ul>
        <li><a href="#basic-run">Basic run</a></li>
        <li><a href="#parameters">Parameters</a></li>
        <li><a href="#multiple-runs">Multiple runs</a></li>
        <li><a href="#choosing-the-parameters">Choosing the parameters</a></li>
      </ul>
    </li>
    <li><a href="#output">Output</a></li>
    <li><a href="#more">More</a></li>
    <li><a href="#contact">Contact</a></li>
  </ol>
</details>



<!-- ABOUT THE PROJECT -->
## About The Project

This GitHub repository contains a set of Python scripts to automatically pre-process accelerometer data and train classification models (CatBoost) to detect animal behaviours. The pipeline is presented in [Mauny et al. (2025), Peer Community Journal](https://doi.org/10.24072/pcjournal.545). It was first developed on dairy goats, but it is designed to be used on any species and any set of behaviours.

The pipeline runs five steps, one script each:

| Step | Script | What it does |
|---|---|---|
| 1 | `application_filter_pipeline.py` | Optional high-pass filter and rotation of the axes (reference vector) |
| 2 | `window_tache_prediction_pipeline.py` | Cuts the data into time windows and labels each window |
| 3 | `euler_angles_pipeline.py` | Optional pitch and roll time series |
| 4 | `timseries_features_engineering_pipeline.py` | Computes features for each window ([tsfresh](https://tsfresh.readthedocs.io/)) |
| 5 | `references_scores_pipeline.py` | Trains one model per behaviour, saves models and scores |

This README provides a step by step guide on how to use this pipeline.

### References

If you use this pipeline, please cite the article that presents it:

* Mauny, S., Kwon, J., Friggens, N. C., Duvaux-Ponter, C., & Taghipoor, M. (2025). A pipeline with pre-processing options to detect behaviour from accelerometer data using Machine Learning tested on dairy goats. *Peer Community Journal*, 5, e41. https://doi.org/10.24072/pcjournal.545

Code archive (Zenodo): <a href="https://zenodo.org/doi/10.5281/zenodo.12624785"><img src="https://zenodo.org/badge/787314370.svg" alt="DOI"></a>

Related publications:

* **Data paper** (example dataset): Mauny, S., Kwon, J., Friggens, N. C., Duvaux-Ponter, C., & Taghipoor, M. (2025). Data paper: A goat behaviour dataset combining labelled behaviours and accelerometer data for training Machine Learning detection models. *Animal - Open Space*, 4, 100095. https://doi.org/10.1016/j.anopes.2025.100095
* **Application**: the pipeline was used to characterise the behaviour of dairy goats during 19 days of a nutritional challenge. Mauny, S., Kwon, J., Friggens, N. C., Duvaux-Ponter, C., & Taghipoor, M. (2026). Quantification of group and individual behavioural responses to a nutritional challenge in dairy goats. *Computers and Electronics in Agriculture*, 253, 112196. https://doi.org/10.1016/j.compag.2026.112196

### Built With
* [![Python][Python.js]][Python-url]

<p align="right">(<a href="#readme-top">back to top</a>)</p>



<!-- GETTING STARTED -->
## Getting Started

### Prerequisites

* Python 3.10 or more recent
* Python packages
  ```sh
  pip install numpy pandas scipy plotly glob2 scikit-learn catboost seaborn matplotlib tsfresh
  ```

### Installation

Clone the repository in your working folder
   ```sh
   git clone https://github.com/smauny/pipeline-act4behav.git
   ```

### Which version to use

Always use the latest version of the `main` branch (the one you get with `git clone`) or the latest [release](https://github.com/smauny/pipeline-act4behav/releases). The current version is **v2**:

* **v2.0.0**: generic version, for any species and any number of behaviours (`--behaviors` list), any animal identifier (`animal_id` column, or the file name), option to split the training and test sets by window or by animal (`--split`), and several bug fixes (labels of the windows, file names, parallelization on Windows).
* **v1.0.0** and **v1.0.1** (July 2024): first version, developed on dairy goats (four behaviours, `id_goat` column). These releases correspond to an older version of the scripts.

If you cite the pipeline, please cite the article (see <a href="#references">References</a>) and the version of the code you used (see the DOI above).

<p align="right">(<a href="#readme-top">back to top</a>)</p>



<!-- PREPARING YOUR DATA -->
## Preparing your data

### Folder structure

Put your accelerometer files in a folder named after your experiment (for example `my_experiment`), in a sub-folder called `raw`, **inside the `pipeline-act4behav` folder**. The scripts look for the data relative to the `scripts` folder, so the data must be at this place.

```
pipeline-act4behav/
├── scripts/                      <- the pipeline scripts (do not move them)
├── my_experiment/                <- the name you give as "data folder" (id_expe)
│   └── raw/                      <- your input files: one .csv file per animal
│       ├── animal_A01.csv
│       ├── animal_A02.csv
│       └── ...
└── README.md
```

The other folders are created automatically when the pipeline runs:

```
pipeline-act4behav/
├── my_experiment/
│   ├── raw/                      <- your input files (never modified)
│   ├── filtered/                 <- step 1: filtered and/or rotated data
│   └── 10s_window/               <- steps 2 and 3: windows (here for 10 s windows)
├── preprocessed_data/            <- step 4: one row per window, all features and labels
├── scores_features_models/       <- step 5: models (.cbm), scores, feature importances
├── scripts/running/              <- temporary files of step 4
└── catboost_info/                <- CatBoost training logs
```

### Input file format

One `.csv` file per animal, comma-separated, with one row per accelerometer measure and these columns:

| Column | Content | Example |
|---|---|---|
| `animal_id` | Identifier of the animal, the same on every row of the file. Any text or number, without spaces. (`id_goat` and `idgoat`, used in previous versions, are also accepted.) Optional: without this column, the file name (without `.csv`) is used as the identifier | `A01` |
| `TIME` | Date and time of the measure | `2019-05-21 14:01:05.720` |
| `ACCx`, `ACCy`, `ACCz` | Acceleration on the three axes | `0.86` |
| one or more label columns | The behaviours observed (training data only, see below) | `standing` |

Example of the first rows of a file:

```
animal_id,TIME,ACCx,ACCy,ACCz,posture,activity
A01,2019-05-21 14:01:05.720,0.00,0.86,0.47,standing,none
A01,2019-05-21 14:01:05.760,0.00,0.86,0.48,standing,none
A01,2019-05-21 14:01:05.800,0.02,0.84,0.45,standing,walking
```

Notes:
* The measures must be continuous and at a constant sampling rate: windows are made of consecutive rows.
* For training data, keep only the periods where the behaviours were observed (for example the periods covered by video), otherwise the unobserved periods are counted as "behaviour absent".

### Behaviour labels

A label column contains, on each row, the **name of the behaviour** observed at that moment, exactly as you will type it when running the pipeline (for example `standing`, `walking`). Any other value (`none`, `other`, ...) means that the behaviour is absent.

* If an animal can show several behaviours at the same time (for example *standing* and *ruminating*), use several label columns.
* You can also use **one column per behaviour, named after the behaviour** (for example a column `walking` containing `walking` or `none`). This is the safest option: it works even if an animal never shows the behaviour.
* Avoid spaces and special characters in behaviour names (use `ground_pecking` rather than `Ground pecking`): the names are used in the output file names.

A window is labelled **yes** for a behaviour if the behaviour covers **at least half of the window**, otherwise **no**.

### Example data

Two datasets of dairy goats, with acceleration and behaviours annotated from video, are available on Recherche Data Gouv.

**1. Goat behaviour dataset** (https://doi.org/10.57745/LGZBM1), described in the [data paper](https://doi.org/10.1016/j.anopes.2025.100095):

* **Animals**: 8 dairy goats, with an accelerometer attached to the RFID ear tag
* **Acceleration**: x, y and z axes at **5 Hz**, recorded for 24 consecutive hours (two files per goat, one per day)
* **Behaviours**: *ruminating*, *head in the feeder*, *lying* and *standing*, annotated from video recordings for 11 hours by a trained observer, following a pre-established ethogram
* The dataset also contains the pre-processed data and four models (one per behaviour) trained with this pipeline

To try the pipeline on this data, put the `.csv` files in `pipeline-act4behav/adapt/raw/` and use a sampling rate of 5 Hz.

> Reference: Mauny, S., Kwon, J., Friggens, N. C., Duvaux-Ponter, C., & Taghipoor, M. (2025). Data paper: A goat behaviour dataset combining labelled behaviours and accelerometer data for training Machine Learning detection models. *Animal - Open Space*, 4, 100095. https://doi.org/10.1016/j.anopes.2025.100095

**2. Nutritional challenge dataset** (https://doi.org/10.57745/HFYRXG), used in the [application article](https://doi.org/10.1016/j.compag.2026.112196):

* **Animals**: 14 Alpine dairy goats, with an accelerometer attached to a collar
* **Acceleration**: x, y and z axes at **10 Hz**, recorded for 19 consecutive days, including a 2-day nutritional challenge (straw only) between a 7-day control period and a 10-day recovery period
* **Training data**: 180 hours of acceleration from 5 of these goats, with *ruminating*, *head in the feeder* and *lying* behaviours annotated from video recordings by a trained observer, following a pre-established ethogram (provided). The feeding and position behaviours are in two separate label columns
* The dataset also contains the behaviours and features predicted with this pipeline for the 14 goats over the 19 days (60-second windows)

To train models on this data, put the `training_data` files in `pipeline-act4behav/<your_folder>/raw/` (as `.csv`) and use a sampling rate of 10 Hz. These files have no animal identifier column: the pipeline then uses the file name (for example `training_data_goat_04`) as the animal identifier.

> Reference: Mauny, S., Kwon, J., Friggens, N. C., Duvaux-Ponter, C., & Taghipoor, M. (2026). Quantification of group and individual behavioural responses to a nutritional challenge in dairy goats. *Computers and Electronics in Agriculture*, 253, 112196. https://doi.org/10.1016/j.compag.2026.112196

<p align="right">(<a href="#readme-top">back to top</a>)</p>



<!-- USAGE EXAMPLES -->
## Usage

### Basic run

In your terminal, run the `scripts_pipeline.py` file (use `python` or `python3` depending on your system)

   ```sh
   python /your/working/directory/pipeline-act4behav/scripts/scripts_pipeline.py
   ```

Several questions will be asked. Answer them one by one by following the instructions in the parenthesis and press Enter to answer the next question.

<br />
<div align="center">
  <a href="https://github.com/smauny/pipeline-act4behav/tree/main/images">
    <img src="images/Screenshot_scripts_pipeline.png" alt="Screenshot" width="600">
  </a>
</div>

### Parameters

| Question / parameter | Values | Description |
|---|---|---|
| **What is the name of the data folder?** (`id_expe`) | text | Name of your experiment folder (the folder containing `raw/`) |
| **Do you want to filter the data?** (`filter`) | `yes` / `no` | Applies a high-pass Butterworth filter (6th order) to the raw acceleration |
| **What type of reference vector computation do you want?** (`reference_vector_computation`) | `mean` / `median` / blank | Rotates the axes of each file so that the mean (or median) gravity vector points along z. Adds the rotated time series `ACCxf_r`, `ACCyf_r`, `ACCzf_r` |
| **What is the cutoff frequency?** (`cutoff_hz`) | number / blank | Cutoff frequency of the high-pass filter, if `filter` is `yes` |
| **What is the frequency measurement?** (`freq_measure`) | number, e.g. `25` or `12.5` | Sampling rate of the accelerometer, in Hz |
| **What is the size of the time windows?** (`time_windows`) | whole number of seconds | Length of the windows used to cut the data |
| **Do you want to include Euler angles?** (`euler_angles`) | `yes` / `no` | Adds the pitch and roll time series calculated from the acceleration |
| **How many of the best features do you want to select?** (`features_selection`) | number / blank | Keeps only the N most important features and retrains the models. Blank: all features are used |
| **Which behaviours do you want to predict?** (`behaviors`) | list separated by commas, e.g. `standing,walking,lying` | Names of the behaviours to detect (one or more), exactly as written in your label columns. One model is trained per behaviour |
| **How many processes do you want to use?** (`processes`) | number / blank | Number of processes used in parallel to cut the windows (one file per process). Blank: all the processors of your computer |
| **Split train/test sets by window or by animal?** (`split`) | `window` / `animal` / blank | How the data is split between training (60 %), validation (20 %) and test (20 %) sets. `window` (default): windows are split at random, regardless of the animal. `animal`: each animal is in only one of the three sets, so the scores show how the models perform on animals they have never seen. With `window`, scores are usually higher, because neighbouring windows of the same animal end up in both the training and the test sets |

### Multiple runs

To execute several runs automatically, without answering the questions, two scripts work together:

* `control_script_pipeline.py` is where you write the list of the runs you want: one line of parameters per run;
* `scripts_pipeline_chain.py` runs the five steps of the pipeline for one run. The control script launches it once for each run of the list.

Open `control_script_pipeline.py` and enter the parameters of your runs. In this example, several window sizes are tested (10, 20, 30 and 40 seconds):

   ```python
   pipeline_runs = [
    {"id_expe": "adapt", "filter": "no", "reference_vector_computation": "mean", "cutoff_hz": "", "freq_measure": "5", "time_windows": "10", "euler_angles": "yes", "features_selection": "", "behaviors": "ruminating,feeder,standing,lying", "processes": "4", "split": "window"},
    {"id_expe": "adapt", "filter": "no", "reference_vector_computation": "mean", "cutoff_hz": "", "freq_measure": "5", "time_windows": "20", "euler_angles": "yes", "features_selection": "", "behaviors": "ruminating,feeder,standing,lying", "processes": "4", "split": "window"},
    {"id_expe": "adapt", "filter": "no", "reference_vector_computation": "mean", "cutoff_hz": "", "freq_measure": "5", "time_windows": "30", "euler_angles": "yes", "features_selection": "", "behaviors": "ruminating,feeder,standing,lying", "processes": "4", "split": "window"},
    {"id_expe": "adapt", "filter": "no", "reference_vector_computation": "mean", "cutoff_hz": "", "freq_measure": "5", "time_windows": "40", "euler_angles": "yes", "features_selection": "", "behaviors": "ruminating,feeder,standing,lying", "processes": "4", "split": "window"}
   ]
   ```

Save the script and run it: it launches `scripts_pipeline_chain.py` for each run, one after the other.

   ```sh
   python /your/working/directory/pipeline-act4behav/scripts/control_script_pipeline.py
   ```

For a single run, you can also launch `scripts_pipeline_chain.py` directly, with the parameters as arguments:

   ```sh
   python scripts/scripts_pipeline_chain.py --id_expe my_experiment --filter no --reference_vector_computation mean --freq_measure 25 --time_windows 2 --euler_angles yes --behaviors standing,walking,lying,feeding --processes 4 --split window
   ```

### Choosing the parameters

These choices depend on your species and behaviours:

* **Window size.** A window is labelled *yes* only if the behaviour covers at least half of it. Choose windows shorter than the typical duration of the behaviours you want to detect, otherwise short behaviours are almost never labelled *yes*. For example, behaviours lasting a few seconds (pecking, short movements) need windows of about 1 to 2 s, whereas long behaviours (lying, ruminating) can use windows of several tens of seconds. Before running the pipeline, check the duration of your behaviour bouts.
* **Rare behaviours.** A behaviour that covers only a few windows cannot be learned (the model always predicts *no*). Check the number of *yes* windows for each behaviour in the file in `my_experiment/<size>s_window/`.
* **Filter.** The high-pass filter removes the gravity component, that is the posture of the animal. Do not use it if posture helps to distinguish your behaviours (for example standing vs lying, head up vs head down), and do not combine it with Euler angles, which are calculated from the gravity component.
* **Reference vector.** If the accelerometer is not placed exactly in the same orientation on every animal (different attachment, collar that turns...), `mean` or `median` makes the data of the different animals comparable.

<p align="right">(<a href="#readme-top">back to top</a>)</p>



<!-- OUTPUT -->
## Output

### 1. You provided training data (acceleration data + associated behaviours)

The pipeline pre-processes your data and trains one model per behaviour.

* `preprocessed_data/`: the pre-processed data, one row per window, with all features and the labels (`yes_no_<behaviour>` and `proportion_<behaviour>`, the percentage of the window covered by the behaviour).
* `scores_features_models/`:
  * `<parameters>_scores.csv`: scores of each model on the test set (AUC, accuracy, best accuracy and its threshold, balanced accuracy, F1-score, sensitivity, precision)
  * `<parameters>_scores.txt`: the same scores as a text report, with the type of split (and, for the split by animal, the animals in each set)
  * `<parameters>_model_<behaviour>.cbm`: the trained models, to load with CatBoost
  * `<parameters>_feature_importance_<behaviour>.csv`: the importance of each feature in each model

If a behaviour has too few examples (only *yes* or only *no* windows in one of the sets), no model is trained for it and the reason is written in the report.

The output file names contain the parameters of the run, so runs with different parameters do not overwrite each other. If an output file already exists, the corresponding step is skipped: delete it to run the step again.

### 2. You provided acceleration data only (no behaviour labels)

The pipeline pre-processes your data and detects automatically that you do not want to train models. The pre-processed data is saved in `preprocessed_data/`.

<p align="right">(<a href="#readme-top">back to top</a>)</p>



<!-- MORE -->
## More

To have more details on this work, please read:

* **The article presenting the pipeline**: Mauny, S., Kwon, J., Friggens, N. C., Duvaux-Ponter, C., & Taghipoor, M. (2025). A pipeline with pre-processing options to detect behaviour from accelerometer data using Machine Learning tested on dairy goats. *Peer Community Journal*, 5, e41. https://doi.org/10.24072/pcjournal.545
* **The data paper describing the first example dataset** (8 goats, 5 Hz, https://doi.org/10.57745/LGZBM1): Mauny, S., Kwon, J., Friggens, N. C., Duvaux-Ponter, C., & Taghipoor, M. (2025). Data paper: A goat behaviour dataset combining labelled behaviours and accelerometer data for training Machine Learning detection models. *Animal - Open Space*, 4, 100095. https://doi.org/10.1016/j.anopes.2025.100095
* **An application of the pipeline**: the behaviour of 14 dairy goats was characterised over 19 days, during a nutritional challenge (dataset: https://doi.org/10.57745/HFYRXG). Mauny, S., Kwon, J., Friggens, N. C., Duvaux-Ponter, C., & Taghipoor, M. (2026). Quantification of group and individual behavioural responses to a nutritional challenge in dairy goats. *Computers and Electronics in Agriculture*, 253, 112196. https://doi.org/10.1016/j.compag.2026.112196

<!-- CONTACT -->
## Contact

Mauny Sarah - sarah.mauny@inrae.fr

Project Link: https://github.com/smauny/pipeline-act4behav

<p align="right">(<a href="#readme-top">back to top</a>)</p>



<!-- MARKDOWN LINKS & IMAGES -->
[Python.js]: https://img.shields.io/pypi/pyversions/scikit-learn
[Python-url]: https://www.python.org/
