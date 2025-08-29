#!/bin/bash
#SBATCH --job-name=invariant_graph_wandb_sweep   # The name of the job
#SBATCH --partition=long
#SBATCH --cpus-per-task=1                     # Ask for 2 CPUs
#SBATCH --gres=gpu:32gb:1                          # Ask for 1 GPU
#SBATCH --mem=32G                             # Ask for 10 GB of RAM
#SBATCH --time=02:00:00                        # The job will run for 3 hours
#SBATCH --output=%x-%j.out

source $SCRATCH/invariant_graph_env/bin/activate

wandb agent oumarkaba/invariant-graph-networks/zp1pg40q
