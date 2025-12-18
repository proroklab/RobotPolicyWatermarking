import os
from importlib import util
from pathlib import Path
from typing import Any, List, Optional, Tuple

import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from tensordict.nn.distributions import NormalParamExtractor
from torch import nn
from torchrl.envs import EnvBase, Transform, TransformedEnv
from torchrl.envs.libs.vmas import VmasEnv
from torchrl.modules import MLP, ProbabilisticActor, TanhNormal

from environments.base_environment_factory import EnvironmentFactory


class VMasFactory(EnvironmentFactory):
    """
    For VMas environments.
    """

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

        # NOTE: norm_load has no effect for Vmas

        # Get the scenario
        scenario = self._get_scenario()

        # Create the environment (without max_steps, handled in RepeatStep)
        base_env = VmasEnv(
            scenario=scenario,
            num_envs=num_workers,
            continuous_actions=True,
            device=environment_device,
            n_agents=1,
            dt=self._delta_t,
            policy_dt=self._delta_t_policy,
            **self._args,
        )

        # Set TorchRL environment
        env = TransformedEnv(
            base_env,
            RepeatStep(
                action_repeat=self._action_repeat,
                action_key=self.action_key,
                reward_key=self.reward_key,
                info_key=self.info_key,
                observation_key=self.observation_key,
                episode_reward_key=self.episode_reward_key,
                step_count_key=self.step_count_key,
                max_steps=self._episode_length,
                num_agents=1,
                num_workers=num_workers,
                environment_device=environment_device,
                save_intrastep=False,  # Do nto store intrastep for learning
            ),
        )

        return env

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

        # Get dimensions
        observation_dim = env.observation_spec["agents", "observation"].shape[-1]
        action_dim = env.full_action_spec[env.action_key].shape[-1]
        action_low = torch.tensor(
            env.full_action_spec_unbatched[env.action_key].space.low,
            device=self._device,
        )
        action_high = torch.tensor(
            env.full_action_spec_unbatched[env.action_key].space.high,
            device=self._device,
        )
        print(f"Observation dimensions: {observation_dim}.")
        print(f"Action dimensions: {action_dim}.")
        print(f"Action limits: min: {action_low[0]}, and max: {action_high[0]}.")

        # Create Policy Network
        actor_net = nn.Sequential(
            MLP(
                in_features=observation_dim,
                out_features=2 * action_dim,
                device=self._device,
                depth=networks_hidden_layers,
                num_cells=networks_hidden_size,
                activation_class=nn.Tanh,
            ),
            NormalParamExtractor(),  # ensure outputs are valid loc and scale
        )
        policy_module = TensorDictModule(  # wrap the network to have the correct keys
            actor_net,
            in_keys=[("agents", "observation")],
            out_keys=[("agents", "loc"), ("agents", "scale")],
        )
        policy_module = (
            ProbabilisticActor(  # build a TanhNormal out of the loc and scale
                module=policy_module,
                spec=env.action_spec_unbatched,
                in_keys=[("agents", "loc"), ("agents", "scale")],
                out_keys=[env.action_key],
                distribution_class=TanhNormal,
                distribution_kwargs={
                    "low": action_low,
                    "high": action_high,
                },
                return_log_prob=True,  # ensure log-prob output
            )
        )

        # Create Value Network
        value_net = nn.Sequential(
            MLP(
                in_features=observation_dim,
                out_features=1,
                device=self._device,
                depth=networks_hidden_layers,
                num_cells=networks_hidden_size,
                activation_class=nn.Tanh,
            ),
        )
        value_module = TensorDictModule(
            module=value_net,
            in_keys=[("agents", "observation")],
            out_keys=[("agents", "state_value")],
        )

        # Force initialisation (just because using Lazy modules)
        policy_module(env.reset())
        value_module(env.reset())

        return policy_module, value_module

    def get_visualisation_environment(
        self,
        environment_device: str,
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
            num_workers: number of parallel envs.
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

        # NOTE: norm_load has no effect for Vmas

        # Get the scenario
        scenario = self._get_scenario()

        # Create the environment (without max_steps, handled in RepeatStep)
        base_env = VmasEnv(
            scenario=scenario,
            num_envs=num_workers,
            continuous_actions=True,
            device=environment_device,
            n_agents=1,
            dt=self._delta_t,
            policy_dt=self._delta_t_policy,
            realistic_reset=realistic_reset,  # Avoid teleportation in reset
            **self._args,
        )

        # Set TorchRL environment
        env = TransformedEnv(
            base_env,
            RepeatStep(
                action_repeat=self._action_repeat,
                action_key=self.action_key,
                reward_key=self.reward_key,
                info_key=self.info_key,
                observation_key=self.observation_key,
                episode_reward_key=self.episode_reward_key,
                step_count_key=self.step_count_key,
                max_steps=self._episode_length,
                num_agents=1,
                num_workers=num_workers,
                environment_device=environment_device,
                save_intrastep=True,
                save_frames=save_frames,
                realistic_reset=realistic_reset,  # Handle reset when success
            ),
        )

        return env

    def _get_scenario(self) -> Any:
        """
        Get the VMAS scenario to load from the name.
        """

        # Get the scenario
        if "modified" in self._name:

            # If one of the locally-defined environment
            name = self._name

            # Find the corresponding file
            if not name.endswith(".py"):
                name += ".py"
            pathname = None
            for dirpath, _, filenames in os.walk(os.path.dirname(__file__)):
                if pathname is None:
                    for filename in filenames:
                        if name == filename or Path(name) == Path(dirpath) / Path(
                            filename
                        ):
                            pathname = os.path.join(dirpath, filename)
                            break
            assert pathname is not None, f"{name} scenario not found."

            # Load
            spec = util.spec_from_file_location("", pathname)
            assert (
                spec is not None and spec.loader is not None
            ), f"!!!ERROR!!! Could not load watermarking from {name}."
            module = util.module_from_spec(spec)
            spec.loader.exec_module(module)
            scenario = module.Scenario()

        else:
            # If one of the Vmas default environment
            scenario = self._name

        return scenario

    def set_loss_module_keys(self, loss_module: Any) -> Any:
        """
        Set the necessary keys for the loss module.
        Args:
            loss_module: loss module to set keys for.
        Returns:
            the updated loss_module.
        """
        # Reshape done and terminated tensors by end to be usable
        loss_module.set_keys(
            reward=("agents", "reward"),
            action=("agents", "action"),
            value=("agents", "state_value"),
            done=("agents", "done"),
            terminated=("agents", "terminated"),
        )
        return loss_module

    def set_tensordict(self, tensordict: TensorDict) -> TensorDict:
        """
        Set the necessary keys for the tensordict to be usable
        by other components of the learning loop.
        Args:
            tensordict: tensordict to set keys for.
        Returns:
            the update tensordict.
        """
        tensordict.set(
            ("next", "agents", "done"),
            tensordict.get(("next", "done"))
            .unsqueeze(-1)
            .expand(tensordict.get_item_shape(("next", "agents", "reward"))),
        )
        tensordict.set(
            ("next", "agents", "terminated"),
            tensordict.get(("next", "terminated"))
            .unsqueeze(-1)
            .expand(tensordict.get_item_shape(("next", "agents", "reward"))),
        )
        return tensordict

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

        # NOTE: norm_file has no effect for Vmas

        torch.save(
            policy_module.state_dict(), os.path.join(save_dir, policy_weight_file)
        )
        torch.save(policy_module, os.path.join(save_dir, policy_module_file))
        torch.save(value_module.state_dict(), os.path.join(save_dir, value_weight_file))
        torch.save(value_module, os.path.join(save_dir, value_module_file))

    def get_number_tracking_bodies(self) -> int:
        """
        Get the number of bodies to track with video for this
        particular task.
        """
        return 1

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
        if "modified" not in self._name:
            assert (
                0
            ), f"!!!ERROR!!! glimpses_frames not implemented yet for {self._name} yet."

        image_width, image_height = env.viewer.window.get_framebuffer_size()
        pos_x, pos_y = env.scenario.get_pixel_pos(
            pos_x=initial_observation[self.observation_positions_index[0]],
            pos_y=initial_observation[self.observation_positions_index[1]],
            image_width=image_width,
            image_height=image_height,
        )
        bodies_initial_position = [[pos_x, pos_y]]
        agent_pixel_size = env.scenario.get_agent_pixel_size(
            image_width=image_width, image_height=image_height
        )
        bodies_width = [agent_pixel_size * 1.1]
        return bodies_initial_position, bodies_width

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
        if "modified" not in self._name:
            assert (
                0
            ), f"!!!ERROR!!! glimpses_frames not implemented yet for {self._name} yet."

        image_width, image_height = env.viewer.window.get_framebuffer_size()
        pixel_per_x_unit, pixel_per_y_unit = env.scenario.get_pixel_per_unit(
            image_width=image_width, image_height=image_height
        )
        pixel_per_y_unit = -pixel_per_y_unit  # Inverted y axis
        return pixel_per_x_unit, pixel_per_y_unit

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

        length = velocities.shape[0]

        # Concatenate the velocities of all bodies as glimpses
        glimpses = torch.reshape(velocities, (length, -1))

        return glimpses

    def process_tensor_dims(
        self, tensor: torch.tensor, remove_batch: bool = False
    ) -> torch.tensor:
        """
        Process the final tensor of a rollout and
        remove its unused dimensions for visualisation.
        Args:
            tensor: the tensor to process.
            remove_batch: if True, remove the batch dimension.
        Returns:
            the processed tensor.
        """
        # Remove the Agent dimensions
        tensor = tensor[:, :, 0]

        # Remove the batch dimension if requested
        if remove_batch:
            tensor = tensor[0]

        return tensor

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

        if include_reset:
            tensor = tensordict.get((key))
        else:
            tensor = tensordict.get(("next", key))

        if tensor is None:
            return tensor

        # Remove the Agent dimensions
        tensor = tensor[:, :, 0]

        # Remove the batch dimension if requested
        if remove_batch:
            tensor = tensor[0]

        return tensor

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

        tensor = tensordict.get(("next", "intrastep", key))
        if tensor is None:
            return tensor

        # Reshape the intrastep dimension
        tensor = tensor.reshape(
            tensor.shape[0], tensor.shape[1] * tensor.shape[2], *tensor.shape[3:]
        )

        # Add reset data if requested
        if include_reset:
            reset_tensor = tensordict.get(("reset_intrastep", key))[:, 0:1]
            tensor = torch.concatenate([reset_tensor, tensor], axis=1)

        # Remove the Agent dimensions
        tensor = tensor[:, :, 0]

        # Remove the batch dimension if requested
        if remove_batch:
            tensor = tensor[0]

        return tensor

    def action_spec(self, env: EnvBase) -> Any:
        """Get the action_spec used by the env."""
        return env.full_action_spec_unbatched[env.action_key]

    @property
    def info_key(self) -> tuple:
        """get the info key."""
        return ("agents", "info")

    @property
    def reward_key(self) -> tuple:
        """get the reward key."""
        return ("agents", "reward")

    @property
    def observation_key(self) -> Tuple:
        """Get the observation key."""
        return ("agents", "observation")

    @property
    def action_key(self) -> Tuple:
        """Get the action key."""
        return ("agents", "action")

    @property
    def episode_reward_key(self) -> Tuple:
        """Get the episode reward key."""
        return ("agents", "episode_reward")

    @property
    def step_count_key(self) -> Tuple:
        """Get the step count key."""
        return ("agents", "step_count")

    @property
    def loc_key(self) -> Tuple:
        """Get the loc key."""
        return ("agents", "loc")

    @property
    def scale_key(self) -> Tuple:
        """Get the scale key."""
        return ("agents", "scale")

    @property
    def observation_positions_index(self) -> List:
        """Index of the velocities in the observation tensor."""
        return [0, 1]

    @property
    def observation_velocities_index(self) -> List:
        """Index of the velocities in the observation tensor."""
        return [2, 3]

    @property
    def action_velocities_index(self) -> List:
        """Index of the velocities in the action tensor."""
        return [0, 1]


##############
# RepeatStep #


class RepeatStep(Transform):
    """
    Transform for TorchRL that repeats each action action_repeat times.
    It also stores all needed information in the tensordict to account for this,
    i.e. observation, actions, rewards, steps, etc. It also stored frames
    if requested.
    Note that this is specifically designed for Vmas environments.
    """

    def __init__(
        self,
        action_repeat: int,
        action_key: Tuple,
        reward_key: Tuple,
        info_key: Tuple,
        observation_key: Tuple,
        episode_reward_key: Tuple,
        step_count_key: Tuple,
        max_steps: int,
        num_agents: int,
        num_workers: int,
        environment_device: torch.device,
        save_intrastep: bool = False,
        save_frames: bool = False,
        realistic_reset: bool = False,
    ):
        super().__init__(in_keys=[action_key])
        self.action_repeat = action_repeat
        self.action_key = action_key
        self.reward_key = reward_key
        self.info_key = info_key
        self.observation_key = observation_key
        self.episode_reward_key = episode_reward_key
        self.step_count_key = step_count_key
        self.max_steps = max_steps
        self.num_agents = num_agents
        self.num_workers = num_workers
        self.environment_device = environment_device
        self.save_intrastep = save_intrastep
        self.save_frames = save_frames
        self.realistic_reset = realistic_reset

        self._episode_reward = torch.zeros(
            self.num_workers,
            self.num_agents,
            1,
            dtype=torch.float,
            device=self.environment_device,
        )
        self._step_count = torch.zeros(
            self.num_workers,
            self.num_agents,
            1,
            dtype=torch.long,
            device=self.environment_device,
        )
        self.frame_shape = ()

    def _reset(
        self, tensordict_in: TensorDict, tensordict_out: TensorDict
    ) -> TensorDict:
        """Reset all the stored attributes."""

        tensordict = tensordict_out

        # Initialise attributes
        self._episode_reward = torch.zeros(
            self.num_workers,
            self.num_agents,
            1,
            dtype=torch.float,
            device=self.environment_device,
        )
        self._step_count = torch.zeros(
            self.num_workers,
            self.num_agents,
            1,
            dtype=torch.long,
            device=self.environment_device,
        )
        episode_reward = self._episode_reward.clone()
        step_count = self._step_count.clone()

        # Initialise required tensordict keys
        tensordict[self.episode_reward_key] = episode_reward
        tensordict[self.step_count_key] = step_count

        if self.save_intrastep:
            tensordict["reset_intrastep", "observations"] = tensordict_out[
                self.observation_key
            ].clone()
            tensordict["reset_intrastep", "episode_reward"] = episode_reward
            tensordict["reset_intrastep", "steps"] = step_count

        if self.save_frames:
            base_env = (
                self.parent.base_env
                if hasattr(self.parent, "base_env")
                else self.parent
            )
            frame_array = base_env.render(mode="rgb_array", env_index=0)
            self.frame_shape = frame_array.shape
            frame_tensor = torch.zeros(
                (self.num_workers, *self.frame_shape),
                dtype=torch.uint8,
                device=self.environment_device,
            )
            frame_tensor[0] = torch.from_numpy(frame_array.copy()).to(
                self.environment_device
            )
            for i in range(1, self.num_workers):
                frame_tensor[i] = torch.from_numpy(
                    base_env.render(mode="rgb_array", env_index=i).copy()
                ).to(self.environment_device)
            tensordict["reset_intrastep", "frames"] = frame_tensor.unsqueeze(
                1
            )  # Add agent dim

        return tensordict

    def _step(
        self, tensordict_in: TensorDict, tensordict_out: TensorDict
    ) -> TensorDict:
        """Step the transform. Called within the step function."""

        # At this point, the base_env has been called once already
        tensordict = tensordict_out
        action = tensordict_in[self.action_key].clone()
        tensordict.set(self.action_key, action)

        # Get the env to step
        base_env = (
            self.parent.base_env if hasattr(self.parent, "base_env") else self.parent
        )

        # Store data to accumulate from the first step
        episode_reward = self._episode_reward.clone()
        step_count = self._step_count.clone()
        cumulative_reward = tensordict_out.get(self.reward_key).clone()
        cumulative_info = tensordict_out.get(self.info_key).clone()
        done = tensordict_out.get("done")

        # Store intrastep tensors from the first step
        if self.save_intrastep:
            observations_intrastep = (
                tensordict_out[self.observation_key]
                .clone()
                .unsqueeze(1)
                .repeat(1, self.action_repeat, 1, 1)
            )
            episode_reward_intrastep = (
                (episode_reward + cumulative_reward)
                .unsqueeze(1)
                .repeat(1, self.action_repeat, 1, 1)
            )
            steps_intrastep = (
                (step_count * self.action_repeat)
                .unsqueeze(1)
                .repeat(1, self.action_repeat, 1, 1)
            )

        if self.save_frames:
            frames_intrastep = torch.zeros(
                (self.num_workers, self.action_repeat, *self.frame_shape),
                dtype=torch.uint8,
                device=self.environment_device,
            )
            for i in range(0, self.num_workers):
                frames_intrastep[i, 0] = torch.from_numpy(
                    base_env.render(mode="rgb_array", env_index=i).copy()
                ).to(self.environment_device)

        # Perform the action_repeat
        for step in range(1, self.action_repeat):

            # Step
            tensordict.set(self.action_key, action)
            tensordict = base_env._step(tensordict)

            # Accumulate required data
            cumulative_reward += tensordict.get(self.reward_key)
            current_info_td = tensordict.get(self.info_key)
            for key, value in current_info_td.items():
                if key in cumulative_info.keys():
                    cumulative_info[key] += value.clone()
            done = done | tensordict.get("done")

            # Store the intrasteps data
            if self.save_intrastep:
                observations_intrastep[:, step] = tensordict[
                    self.observation_key
                ].clone()
                episode_reward_intrastep[:, step] = episode_reward + cumulative_reward
                steps_intrastep[:, step] = step_count * self.action_repeat + step
            if self.save_frames:
                for i in range(0, self.num_workers):
                    frames_intrastep[i, step] = torch.from_numpy(
                        base_env.render(mode="rgb_array", env_index=i).copy()
                    ).to(self.environment_device)

            # Handle done
            if torch.all(done):
                break

        # Update episode reward and step count
        self._episode_reward += cumulative_reward
        self._step_count += 1
        episode_reward = self._episode_reward.clone()
        step_count = self._step_count.clone()

        # Assign accumulated values in tensordict
        tensordict.set(self.reward_key, cumulative_reward)
        tensordict.set(self.info_key, cumulative_info)
        tensordict.set(self.episode_reward_key, episode_reward)
        tensordict.set(self.step_count_key, step_count)

        # Update done to account for max step
        max_steps_done = torch.any(step_count >= self.max_steps, dim=1)
        tensordict.set("done", done | max_steps_done)
        tensordict.set("terminated", done | max_steps_done)

        # If using realistic reset, succes in info also triggers a reset
        if self.realistic_reset:
            info = tensordict.get(self.info_key)
            if "success" in info.keys():
                success = torch.all(info["success"], dim=1)
                tensordict.set("done", tensordict.get("done") | success)
                tensordict.set("terminated", tensordict.get("terminated") | success)

        # Store intrastep
        if self.save_intrastep:
            tensordict["intrastep", "observations"] = observations_intrastep
            tensordict["intrastep", "episode_reward"] = episode_reward_intrastep
            tensordict["intrastep", "steps"] = steps_intrastep
            tensordict["intrastep", "actions"] = action.unsqueeze(1).repeat(
                1, self.action_repeat, 1, 1
            )
        if self.save_frames:
            tensordict["intrastep", "frames"] = frames_intrastep.unsqueeze(
                2
            )  # Add agent dim

        return tensordict
