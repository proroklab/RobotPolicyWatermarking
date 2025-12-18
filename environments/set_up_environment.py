import torch

from environments.base_environment_factory import EnvironmentFactory


def set_up_environment(
    category: str,
    exp_name: str,
    name: str,
    episode_length: int,
    env_frequency: float,
    policy_frequency: float,
    device: torch.device,
    **args,
) -> EnvironmentFactory:
    """
    Build a class with all the methods required for the interfacing,
    allow to encompass multiple libraries of environments under
    the same interface.
    Args:
        category: the library from which the environment is taken.
        name: the name of the specific environment within that category.
        exp_name: name use for printing and analysis, allow to name differently
            experinences that use the same name but different set of parameters.
        episode_length: maximum length of one episode.
        env_frequency: frequency of the environment - i.e. maximum glimpse frequency.
        policy_frequency: frequency of the policy - i.e. condition action repeat.
        device: default device for tensor operations in the factory.
        args: all other env-specific args.
    Returns:
        the corresponding EnvironmentFactory.
    """

    assert (
        env_frequency >= policy_frequency
    ), "!!!ERROR!!! Policy freq cannot be bigger than env freq."

    if category == "mujoco":
        from environments.mujoco_environment_factory import MujocoFactory

        print(
            f"Creating Gym Mujoco environment named {name} "
            f"with episode length {episode_length}, env_frequency {env_frequency} "
            f"and policy_frequency {policy_frequency}."
        )
        return MujocoFactory(
            exp_name=exp_name,
            name=name,
            episode_length=episode_length,
            env_frequency=env_frequency,
            policy_frequency=policy_frequency,
            device=device,
            **args,
        )

    elif category == "vmas":
        from environments.vmas_environment_factory import VMasFactory

        print(
            f"Creating VMas environment named {name} "
            f"with episode length {episode_length}, env_frequency {env_frequency} "
            f"and policy_frequency {policy_frequency}."
        )
        return VMasFactory(
            exp_name=exp_name,
            name=name,
            episode_length=episode_length,
            env_frequency=env_frequency,
            policy_frequency=policy_frequency,
            device=device,
            **args,
        )

    else:
        # Safety Check
        assert 0, "!!!ERROR!!! Unknown env category {category}."
