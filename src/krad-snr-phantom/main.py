from pathlib import Path
from typing import Dict

import yaml
from plot_results import plot_results
from experiment_manager import run_experiment_batch


def load_cfg() -> Dict:
    """
    Load the experiment configuration from a YAML file.

    Returns:
        cfg (Dict): Configuration parameters loaded from 'config/config.yaml'.
    """

    # Read config file
    cfg_path = str(
        Path(__file__).resolve().parent.parent.parent / "config/config.yaml"
        )
    with open(cfg_path) as stream:
        try:
            cfg = yaml.safe_load(stream)
        except yaml.YAMLError as exc:
            print(exc)

    return cfg


def main() -> None:
    """
    Main execution function:
        1. Load configuration.
        2. Run a batch of experiments.
        3. Plot the experiment results.
    """

    # Load configuration
    cfg = load_cfg()

    # Run experiment for varying acceleration factors)
    run_experiment_batch(cfg)

    # Plot graphs of the estimated SMR results
    # from i) Actual Multiple Replica Approach,
    # ii) Pseudo Multiple Replica Approach,
    # iii) ROI Based Approach, and 
    # iv) Proposed Krad-SNR Approach
    plot_results(cfg)


if __name__ == "__main__":
    main()
