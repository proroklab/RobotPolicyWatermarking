import os
import re
from typing import Dict, Tuple

import torch
import yaml
from omegaconf import DictConfig
from tensordict.nn import TensorDictModule
from yaml.loader import SafeLoader

from environments.base_environment_factory import EnvironmentFactory
from environments.set_up_environment import set_up_environment


def load_with_glimpses_config(
    model_folder: str,
    glimpses_cfg: DictConfig,
    device: torch.device,
    debug: bool = True,
) -> Tuple[EnvironmentFactory, TensorDictModule, str]:

    # If using later down- or up- sampling, just load directly the model
    if glimpses_cfg.use_down_up_sampling_glimpses:
        return load_default(model_folder=model_folder, device=device, debug=debug)

    # If not using policy trained with ratio, load environment with correct ratio
    if not glimpses_cfg.use_glimpses_ratio_policy:
        return load_env_with_ratio(
            model_folder=model_folder,
            desired_ratio=glimpses_cfg.glimpses_policy_ratio,
            device=device,
            debug=debug,
        )

    # Else, load environment and policy with correct ratio
    return load_with_ratio(
        model_folder=model_folder,
        desired_ratio=glimpses_cfg.glimpses_policy_ratio,
        device=device,
        debug=debug,
    )


def load_with_ratio(
    model_folder: str,
    desired_ratio: float,
    device: torch.device,
    debug: bool = True,
) -> Tuple[EnvironmentFactory, TensorDictModule, str]:
    """
    Load the environment and policy for the desired ratio,
    if available. If not available, throw an exception.
    Args:
        model_folder: the folder to look into. Indirectly specify
            the environment (e.g. models/navigation only contains
            navigation environments with different frequencies).
        desired_ratio: desired ratio between the glimpses and
            policy frequency.
    Returns:
        The environment factory and the corresponding trained policy.
    """

    if debug:
        print("-> Loading both environment and policy for desired ratio.")

    # If the provided folder is already a final folder, display a warning
    config_file = os.path.join(model_folder, "config.yaml")
    if os.path.exists(config_file):
        with open(config_file) as f:
            config = yaml.load(f, Loader=SafeLoader)
            env_freq = config["env"]["env_frequency"]
            policy_freq = config["env"]["policy_frequency"]
            ratio = env_freq / policy_freq
        if ratio != desired_ratio:
            raise ValueError(
                f"\n!!!ERROR!!! Only one model found in {model_folder}"
                f"with ratio {ratio} that does not match ratio {desired_ratio}."
                "If you don't want to use this feature, set use_down_up_sampling_glimpses=False in the glimpses config."
            )
        return _get_environment_policy(
            model_folder=model_folder, device=device, debug=debug
        )

    # List all available ratio in the folder
    pattern = re.compile(r"freq_env_(\d+)_freq_policy_(\d+)")
    available_models = {
        os.path.join(model_folder, folder): float(env_freq) / float(policy_freq)
        for folder in os.listdir(model_folder)
        if (m := pattern.match(folder))
        for env_freq, policy_freq in [m.groups()]
    }
    if not available_models:
        raise ValueError(f"\n!!!ERROR!!! No model found in {model_folder}.")

    # Filter by desired ratio
    matches = {k: v for k, v in available_models.items() if v == desired_ratio}
    if not matches:
        raise ValueError(
            f"\n!!!ERROR!!! No model found with ratio {desired_ratio} in {model_folder}"
            "If you don't want to use this feature, set use_down_up_sampling_glimpses=False in the glimpses config."
        )
    if debug:
        print(f"-> Models matching desired ratio {desired_ratio}: {matches.keys()}")

    # Select first match
    first_key = next(iter(matches))
    return _get_environment_policy(model_folder=first_key, device=device, debug=debug)


def load_env_with_ratio(
    model_folder: str,
    desired_ratio: float,
    device: torch.device,
    debug: bool = True,
) -> Tuple[EnvironmentFactory, TensorDictModule, str]:
    """
    Load the environment for the desired ratio, but load
    policy with ratio 1 or the first available policy.
    Args:
        model_folder: the folder to look into. Indirectly specify
            the environment (e.g. models/navigation only contains
            navigation environments with different frequencies).
        desired_ratio: desired ratio between the glimpses and
            policy frequency.
    Returns:
        The environment factory and the corresponding trained policy.
    """

    if debug:
        print("-> Creating environment for desired ratio, using default policy.")

    # If the provided folder is already a final folder, load that
    config_file = os.path.join(model_folder, "config.yaml")
    if os.path.exists(config_file):
        return _get_environment_policy(
            model_folder=model_folder, device=device, debug=debug
        )

    # If not, list all available ratio in the folder
    pattern = re.compile(r"freq_env_(\d+)_freq_policy_(\d+)")
    available_models = {
        os.path.join(model_folder, folder): float(env_freq) / float(policy_freq)
        for folder in os.listdir(model_folder)
        if (m := pattern.match(folder))
        for env_freq, policy_freq in [m.groups()]
    }
    if not available_models:
        raise ValueError(f"\n!!!ERROR!!! No model found in {model_folder}.")

    # If there is any with ratio 1, use this one
    matches = {k: v for k, v in available_models.items() if v == 1}
    if len(matches) > 0:
        first_key = next(iter(matches))

    # Else, just load one randomly
    else:
        first_key = next(iter(available_models))

    # Load the model policy from this folder
    if debug:
        print(f"-> Loading policy in {first_key}.")
    policy_file = os.path.join(first_key, "policy_module.pt")
    policy_module = torch.load(policy_file, weights_only=False).to(device)

    # Open the model config to get parameters
    config_file = os.path.join(first_key, "config.yaml")
    with open(config_file) as f:
        config = yaml.load(f, Loader=SafeLoader)
        name = config["env"]["name"]
        env_exp_name = config["env"]["exp_name"]
        category = config["env"]["category"]
        episode_length = config["env"]["episode_length"]
        policy_frequency = config["env"]["policy_frequency"]
        env_other_args = config["env"]["args"]

    # But set the env_frequency to follow the ratio
    env_frequency = desired_ratio * float(policy_frequency)

    # Create the environment factory
    env_factory = set_up_environment(
        category=category,
        exp_name=env_exp_name,
        name=name,
        episode_length=episode_length,
        env_frequency=env_frequency,
        policy_frequency=policy_frequency,
        device=device,
        **env_other_args,
    )

    return env_factory, policy_module, first_key


def load_default(
    model_folder: str,
    device: torch.device,
    debug: bool = True,
) -> Tuple[EnvironmentFactory, TensorDictModule, str]:
    """
    When no ratio is given, load environment and policy with
    ratio 1 or first available environment and policy.
    Args:
        model_folder: the folder to look into. Indirectly specify
            the environment (e.g. models/navigation only contains
            navigation environments with different frequencies).
    Returns:
        The environment factory and the corresponding trained policy.
    """

    if debug:
        print("-> Using default for both environment and policy.")

    # If the provided folder is already a final folder, load that
    config_file = os.path.join(model_folder, "config.yaml")
    if os.path.exists(config_file):
        return _get_environment_policy(
            model_folder=model_folder, device=device, debug=debug
        )

    # If not, list all available ratio in the folder
    pattern = re.compile(r"freq_env_(\d+)_freq_policy_(\d+)")
    available_models = {
        os.path.join(model_folder, folder): float(env_freq) / float(policy_freq)
        for folder in os.listdir(model_folder)
        if (m := pattern.match(folder))
        for env_freq, policy_freq in [m.groups()]
    }
    if not available_models:
        raise ValueError(f"\n!!!ERROR!!! No model found in {model_folder}.")

    # If there is any with ratio 1, use this one
    matches = {k: v for k, v in available_models.items() if v == 1}
    if len(matches) > 0:
        first_key = next(iter(matches))
        return _get_environment_policy(
            model_folder=first_key, device=device, debug=debug
        )

    # Else, just load one randomly
    first_key = next(iter(available_models))
    return _get_environment_policy(model_folder=first_key, device=device, debug=debug)


def _get_environment_policy(
    model_folder: str,
    device: torch.device,
    debug: bool = True,
) -> Tuple[EnvironmentFactory, TensorDictModule, str]:
    """Utils. Load the env factory and policy in the given folder."""

    if debug:
        print(f"-> Loading environment and policy in {model_folder}.")

    # Open the model config to get parameters
    config_file = os.path.join(model_folder, "config.yaml")
    with open(config_file) as f:
        config = yaml.load(f, Loader=SafeLoader)
        name = config["env"]["name"]
        env_exp_name = config["env"]["exp_name"]
        category = config["env"]["category"]
        episode_length = config["env"]["episode_length"]
        env_frequency = config["env"]["env_frequency"]
        policy_frequency = config["env"]["policy_frequency"]
        env_other_args = config["env"]["args"]

    # Load the model policy
    policy_file = os.path.join(model_folder, "policy_module.pt")
    policy_module = torch.load(policy_file, weights_only=False).to(device)

    # Re-create the environment factory from the config
    env_factory = set_up_environment(
        category=category,
        exp_name=env_exp_name,
        name=name,
        episode_length=episode_length,
        env_frequency=env_frequency,
        policy_frequency=policy_frequency,
        device=device,
        **env_other_args,
    )

    return env_factory, policy_module, model_folder


def load_default_robomaster(
    model_folder: str,
    debug: bool = True,
) -> Tuple[Dict, TensorDictModule, str]:
    """
    When no ratio is given and deploying on robomaster, load
    policy with ratio 1 or first available policy.
    Args:
        model_folder: the folder to look into. Indirectly specify
            the environment (e.g. models/navigation only contains
            navigation environments with different frequencies).
    Returns:
        The trained policy and corresponding env parameters.
    """

    if debug:
        print("-> Using default and loading policy only.")

    # If the provided folder is already a final folder, load that
    config_file = os.path.join(model_folder, "config.yaml")
    if os.path.exists(config_file):
        final_model_folder = model_folder

    # If not, list all available ratio in the folder
    else:
        pattern = re.compile(r"freq_env_(\d+)_freq_policy_(\d+)")
        available_models = {
            os.path.join(model_folder, folder): float(env_freq) / float(policy_freq)
            for folder in os.listdir(model_folder)
            if (m := pattern.match(folder))
            for env_freq, policy_freq in [m.groups()]
        }
        if not available_models:
            raise ValueError(f"\n!!!ERROR!!! No model found in {model_folder}.")

        # If there is any with ratio 1, use this one
        matches = {k: v for k, v in available_models.items() if v == 1}
        if len(matches) > 0:
            final_model_folder = next(iter(matches))

        # Else, just load one randomly
        else:
            final_model_folder = next(iter(available_models))

    if debug:
        print(f"-> Loading policy in {final_model_folder}.")

    # Open the model config to get parameters
    params: Dict = {}
    config_file = os.path.join(final_model_folder, "config.yaml")
    with open(config_file) as f:
        config = yaml.load(f, Loader=SafeLoader)
        params["name"] = config["env"]["name"]
        params["exp_name"] = config["env"]["exp_name"]
        params["category"] = config["env"]["category"]
        params["episode_length"] = config["env"]["episode_length"]
        params["env_frequency"] = config["env"]["env_frequency"]
        params["policy_frequency"] = config["env"]["policy_frequency"]
        params["env_other_args"] = config["env"]["args"]

    # Load the model policy
    policy_file = os.path.join(final_model_folder, "policy_module.pt")
    policy_module = torch.load(policy_file, weights_only=False)

    return params, policy_module, final_model_folder
