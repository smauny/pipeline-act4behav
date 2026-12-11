"""Run the whole pipeline: the parameters are asked one by one in the terminal."""
from act4behav_args import PIPELINE_QUESTIONS, run_pipeline

user_args = {arg["name"]: input(arg["question"]).strip() for arg in PIPELINE_QUESTIONS}
run_pipeline(user_args)
