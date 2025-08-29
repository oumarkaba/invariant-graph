import os
import sys
# Add the project root to sys.path so imports work when running directly
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_loader.data_generator import DataGenerator
from models.invariant_basic import invariant_basic
from trainers.trainer import Trainer
from utils.config import process_config
from utils.dirs import create_dirs
from utils import doc_utils
from utils.utils import get_args
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim 

import numpy as np
np.random.seed(100)

import wandb

def process(config, exp, fold):
    print("Experiment num = {0}\nFold num = {1}".format(exp, fold))
    # create your data generator
    config.num_fold = fold
    # Initialize wandb for each run
    wandb.init(
        project="invariant-graph-networks",
        entity="oumarkaba",
        config=dict(vars(config)),  # log all config params
        name=f"exp{exp}_fold{fold}",
        reinit=True
    )
    # Overwrite config with sweep values if present
    if hasattr(wandb.config, 'learning_rate'):
        config.learning_rate = wandb.config.learning_rate
    if hasattr(wandb.config, 'decay'):
        config.decay = wandb.config.decay
    if hasattr(wandb.config, 'dataset_name'):
        config.dataset_name = wandb.config.dataset_name
    data = DataGenerator(config)
    # create an instance of the model you want
    model = invariant_basic(config, data)
    # create trainer and pass all the previous components to it
    trainer = Trainer(model, data, config)
    # here you train your model
    acc, loss = trainer.train()
    # Log metrics to wandb
    wandb.log({"val_acc": acc, "val_loss": loss})
    acc = []
    loss = []
    doc_utils.doc_results(acc, loss, exp, fold, config.summary_dir)
    wandb.finish()

def main():
    # capture the config path from the run arguments
    # then process the json configuration file
    try:
        args = get_args()
        config = process_config(args.config)

    except Exception as e:
        print("missing or invalid arguments %s" % e)
        exit(0)

    os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu

    print("lr = {0}".format(config.learning_rate))
    print("decay = {0}".format(config.decay_rate))
    print(config.architecture)
    # create the experiments dirs
    create_dirs([config.summary_dir, config.checkpoint_dir])
    for exp in range(1, config.num_exp + 1):
        for fold in range(1, 11):
            process(config, exp, fold)

    doc_utils.summary_10fold_results(config.summary_dir)
    
if __name__ == '__main__':
    main()
