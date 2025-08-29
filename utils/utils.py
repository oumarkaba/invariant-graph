import os
import argparse


def get_args():
    # Accept sweep/extra args without failing; make --config optional
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=False)
    parser.add_argument('--decay', type=float, required=False)
    parser.add_argument('--learning_rate', type=float, required=False)
    parser.add_argument('--dataset_name', type=str, required=False)
    args, _ = parser.parse_known_args()

    # Normalize common cases where launchers pass literal "None"
    if getattr(args, 'config', None) in (None, 'None', ''):
        args.config = os.environ.get('CONFIG_PATH')
    return args
