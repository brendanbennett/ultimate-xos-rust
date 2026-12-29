"""Passes training results on to Weights & Biases. Started by the Rust program.

Reads JSON objects from stdin, one per line: first the run's config, then the results
of each iteration.
"""

import json
import os
import sys

try:
    import wandb
except ImportError:
    sys.exit("wandb isn't installed. To install it: uv pip install wandb")

config = json.loads(sys.stdin.readline())
try:
    run = wandb.init(project=os.environ.get("WANDB_PROJECT", "ultimate-xos"), config=config)
except wandb.Error as error:
    sys.exit(f"wandb couldn't start: {error}")

run.define_metric("iteration")
run.define_metric("*", step_metric="iteration")
for line in sys.stdin:
    run.log(json.loads(line))
run.finish()
