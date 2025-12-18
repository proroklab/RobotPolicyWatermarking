from abc import abstractmethod
from typing import Any, List, Optional, Tuple

import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from torchrl.envs import EnvBase


class EnvironmentFactory:
    """
    EnvironmentFactory is an abstract class that aims to simplify
    interfacing with different type of environments (Vmas, gym, etc...).
    When adding a new environment to this repo, create a child class
    with the requested methods and this should work in the current code.
    """

    def __init__(
        self,
        exp_name: str,
        name: str,
        episode_length: int,
        env_frequency: float,
        policy_frequency: float,
        device: torch.device,
        **args,
    ):
        """
        Args:
            exp_name: name use for printing and analysis, allow to name differently
                experinences that use the same name but different set of parameters.
            name: name of the specific environment (e.g. "Ant" within MujocoGym),
                might be use to implement some specific particularities.
            episode_length: maximum length of one episode.
            env_frequency: frequency of the environment - i.e. max glimpse frequency.
            policy_frequency: frequency of the policy - i.e. condition action repeat.
            device: default device for tensor operations in this factory.
            args: all other env-specific args.
        """
        self._exp_name = exp_name
        self._name = name
        self._episode_length = episode_length
        self._env_frequency = round(env_frequency)
        self._policy_frequency = round(policy_frequency)
        self._device = device
        self._args = args

        # Transform policy frequency into action_repeat
        self._delta_t = 1 / env_frequency
        self._delta_t_policy = 1 / policy_frequency
        if env_frequency % policy_frequency == 0:
            self._action_repeat = int(env_frequency // policy_frequency)
        else:
            self._action_repeat = round(env_frequency / policy_frequency)
            print(
                f"!!!WARNING!!! Got non-integer ratio: {env_frequency / policy_frequency}. Using {self._action_repeat} repeats."
            )

    @abstractmethod
    def get_learning_environment(
        self,
        environment_device: torch.device,
        num_workers: int,
        norm_load: bool = False,
        norm_file: str = "",
        norm_env: Optional[EnvBase] = None,
    ) -> EnvBase:
        """
        Get a learning environment.
        Args:
            environment_device: the device to put the environments on.
            num_workers: number of parallel envs.
            norm_load: if True, loading the norm status.
            norm_file: file to load the norm params.
            norm_env: env to load the norm params.
        Returns:
            The learning environment.
        """
        pass

    @abstractmethod
    def get_learning_modules(
        self,
        env: EnvBase,
        networks_hidden_layers: int,
        networks_hidden_size: int,
    ) -> Tuple[TensorDictModule, TensorDictModule]:
        """
        Get a policy_module and a value_module initialised
        with the correct key to interact with the environment.
        Args:
            env: environment to get the dimensions.
            networks_hidden_layers: for the policy and value networks.
            networks_hidden_size: for the policy and value networks.
        Returns:
            The policy_module and the value_module.
        """
        pass

    @abstractmethod
    def get_visualisation_environment(
        self,
        environment_device: torch.device,
        num_workers: int = 1,
        save_frames: bool = False,
        norm_load: bool = False,
        norm_file: str = "",
        norm_env: Optional[EnvBase] = None,
        realistic_reset: bool = False,
    ) -> EnvBase:
        """
        Get a visualisation environment that stores some
        additional run information for metric logging.
        Args:
            environment_device: the device to put the environments on.
            save_frames: if True, store the frame of every step.
            norm_load: if True, loading the norm status.
            norm_file: file to load the norm params.
            norm_env: env to load the norm params.
            realistic_reset: if True, uses a reset realistic for
                real robot experiment, i.e. no teleportation and
                stop episode when success.
        Returns:
            The visualisation env.
        """
        pass

    @abstractmethod
    def set_loss_module_keys(self, loss_module: Any) -> Any:
        """
        Set the necessary keys for the loss module.
        Args:
            loss_module: loss module to set keys for.
        Returns:
            the updated loss_module.
        """
        pass

    @abstractmethod
    def set_tensordict(self, tensordict: TensorDict) -> TensorDict:
        """
        Set the necessary keys for the tensordict to be usable
        by other components of the learning loop.
        Args:
            tensordict: tensordict to set keys for.
        Returns:
            the update tensordict.
        """
        pass

    @abstractmethod
    def save_status(
        self,
        save_dir: str,
        env: EnvBase,
        policy_module: TensorDictModule,
        value_module: TensorDictModule,
        policy_weight_file: str = "policy_weight.pt",
        policy_module_file: str = "policy_module.pt",
        value_weight_file: str = "value_weight.pt",
        value_module_file: str = "value_module.pt",
        norm_file: str = "observation_norm.pt",
    ) -> None:
        """
        Save all necessary elements.
        Args:
            save_dir
            env: the learning environment.
            policy_module: the policy.
            value_module: the value function.
            policy_weight_file: name of file for the policy weights.
            policy_module_file: name of file for the policy module.
            value_weight_file: name of file for the value weights.
            value_module_file: name of file for the value module.
            norm_file: name of file for the env norm details.
        """
        pass

    @abstractmethod
    def get_number_tracking_bodies(self) -> int:
        """
        Get the number of bodies to track with video for this
        particular task.
        """
        pass

    @abstractmethod
    def get_tracking_bodies(
        self,
        env: EnvBase,
        idx_worker: int,
        initial_observation: torch.tensor,
    ) -> Tuple[List, List]:
        """
        Get the initial position and width of the bodies
        to track with video for this particular task.
        Args:
            env: the current env from which to track bodies.
            idx_worker: the index of the worker in the env.
            initial_observation: initial observation to extract
                video tracker initial position.
        Returns:
            the initial position and width of all the bodies to track,
            both in pixel with respect to the image dimension.
        """
        pass

    @abstractmethod
    def get_pixel_dimensions(
        self,
        env: EnvBase,
    ) -> Tuple[int, int]:
        """
        Get the pixel per dimension in the image to transfert
        pixel displacements in real unit displacements.
        Args:
            env: the current from which to track bodies.
        Returns:
            pixel_per_x_unit and pixel_per_y_unit
        """
        pass

    @abstractmethod
    def get_glimpses_from_video_tracking(
        self,
        positions: torch.tensor,
        velocities: torch.tensor,
    ) -> torch.tensor:
        """
        Get the glimpses from the estimates extracted from
        the video tracking for this particular task.
        Args:
            velocities: the velocity tracking estimates.
        Returns:
            the corresponding glimpses.
        """
        pass

    @abstractmethod
    def get_tensor(
        self,
        tensordict: TensorDict,
        key: str,
        remove_batch: bool = False,
        include_reset: bool = False,
    ) -> torch.tensor:
        """
        Get the tensor data at key from the tensordict
        outpute by a rollout and reshaped.
        Args:
            tensordict: the tensordict outputed by the rollout.
            key: the desired key.
            remove_batch: if True, remove the batch dimension.
            include_reset: if True, include reset, i.e. use the
                non-next version. This is not defined for some
                keys such as reward and action.
        Returns:
            the requested tensor.
        """
        pass

    @abstractmethod
    def get_intrastep(
        self,
        tensordict: TensorDict,
        key: str,
        remove_batch: bool = False,
        include_reset: bool = False,
    ) -> torch.tensor:
        """
        Get the intra_step data at key from the tensordict
        outpute by a rollout and reshaped.
        Args:
            tensordict: the tensordict outputed by the rollout.
            key: the desired key.
            remove_batch: if True, remove the batch dimension.
            include_reset: if True, include reset, i.e. concatenate
                the reset_intrasteps content. This is not defined
                for some keys such as reward and action.
        Returns:
            the requested tensor.
        """
        pass

    @abstractmethod
    def action_spec(self, env: EnvBase) -> Any:
        """Get the action_spec used by the env."""
        pass

    @property
    @abstractmethod
    def info_key(self) -> Tuple:
        """Get the info key."""
        pass

    @property
    @abstractmethod
    def reward_key(self) -> tuple:
        """get the reward key."""
        pass

    @property
    @abstractmethod
    def observation_key(self) -> Tuple:
        """Get the observation key."""
        pass

    @property
    @abstractmethod
    def action_key(self) -> Tuple:
        """Get the action key."""
        pass

    @property
    @abstractmethod
    def episode_reward_key(self) -> Tuple:
        """Get the episode reward key."""
        pass

    @property
    @abstractmethod
    def step_count_key(self) -> Tuple:
        """Get the step count key."""
        pass

    @property
    @abstractmethod
    def loc_key(self) -> Tuple:
        """Get the loc key."""
        pass

    @property
    @abstractmethod
    def scale_key(self) -> Tuple:
        """Get the scale key."""
        pass

    @property
    @abstractmethod
    def observation_positions_index(self) -> List:
        """Index of the velocities in the observation tensor."""
        pass

    @property
    @abstractmethod
    def observation_velocities_index(self) -> List:
        """Index of the velocities in the observation tensor."""
        pass

    @property
    @abstractmethod
    def action_velocities_index(self) -> List:
        """Index of the velocities in the action tensor."""
        pass

    @property
    def name(self) -> str:
        """Get the name of the env."""
        return self._name

    @property
    def exp_name(self) -> str:
        """Get the name of the env."""
        return self._exp_name

    @property
    def episode_length(self) -> int:
        """Get the episode_length used by the env."""
        return self._episode_length

    @property
    def env_frequency(self) -> float:
        """Get the frequency used by the env."""
        return self._env_frequency

    @property
    def policy_frequency(self) -> float:
        """Get the frequency used by the policy."""
        return self._policy_frequency

    @property
    def delta_t(self) -> float:
        """Get the delta_t used by the env."""
        return self._delta_t

    @property
    def delta_t_policy(self) -> float:
        """Get the delta_t_policy used by the policy."""
        return self._delta_t_policy

    @property
    def action_repeat(self) -> int:
        """Get the action_repeat used by the env."""
        return self._action_repeat

    @property
    def args(self) -> Any:
        """Get the args used by the env."""
        return self._args
