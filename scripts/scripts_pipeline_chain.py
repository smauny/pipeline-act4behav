"""Run the whole pipeline in one command, with the parameters given as arguments.

Example:
  python scripts/scripts_pipeline_chain.py --id_expe my_experiment --filter no --freq_measure 25
      --time_windows 2 --euler_angles yes --behaviors standing,walking,lying --processes 4 --split animal
"""
import argparse

from act4behav_args import PIPELINE_QUESTIONS, run_pipeline

parser = argparse.ArgumentParser()
for arg in PIPELINE_QUESTIONS:
    parser.add_argument(f"--{arg['name']}", help=arg["question"], default=None)
# Previous versions: exactly four behaviours, one argument each (still accepted)
for i in range(1, 5):
    parser.add_argument(f"--behavior{i}", help=argparse.SUPPRESS, default=None)

args = parser.parse_args()
run_pipeline(vars(args))
