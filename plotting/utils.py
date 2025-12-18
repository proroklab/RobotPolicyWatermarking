import sys
from typing import Dict, Optional

from omegaconf import DictConfig, OmegaConf


def process_args(defaults: Optional[Dict] = None) -> DictConfig:
    """
    Utils.
    Parse the command line inputs for plot scripts.
    """

    # Load defaults
    assert isinstance(defaults, dict), "!!!ERROR!!! The args defaults must be a dict."
    args = defaults.copy()

    # Override with command-line arguments
    for arg in sys.argv[1:]:
        if "=" in arg:
            key, value = arg.split("=", 1)
            assert (
                key in args
            ), f"!!!ERROR!!! Argument {key} with value {value} is not a valid argument."
            args[key] = type(args[key])(value)

    return OmegaConf.create(args)
