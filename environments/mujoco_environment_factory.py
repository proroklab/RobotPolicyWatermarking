import os
import re
import shutil
import tempfile
import warnings
from copy import deepcopy
from pathlib import Path
from typing import Any, List, Optional, Tuple

import gymnasium as gym
import mujoco
import numpy as np
import torch
from gymnasium.envs.registration import register
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from tensordict.nn.distributions import NormalParamExtractor
from torch import nn
from torchrl import set_auto_unwrap_transformed_env
from torchrl.envs import (
    Compose,
    DoubleToFloat,
    EnvBase,
    GymEnv,
    ParallelEnv,
    Transform,
    TransformedEnv,
    VecNorm,
    set_gym_backend,
)
from torchrl.modules import MLP, ProbabilisticActor, TanhNormal

from environments.base_environment_factory import EnvironmentFactory

warnings.filterwarnings(
    "ignore",
    message="Support of VecNormV2 for containers with non-empty batch-size is experimental",
)

# Keys added to the info of the tensordict if available in the info of teh gym env
mujoco_info_names = [
    "reward_forward",
    "reward_ctrl",
    "reward_contact",
    "reward_survive",
]


class MujocoFactory(EnvironmentFactory):
    """
    For Mujoco environments.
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

        return self._get_environment(
            environment_device=environment_device,
            num_workers=num_workers,
            norm_load=norm_load,
            norm_file=norm_file,
            norm_env=norm_env,
            save_intrastep=False,  # Do not store intrastep for learning
        )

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
        observation_dim = env.observation_spec["observation"].shape[-1]
        action_dim = env.action_spec.shape[-1]
        action_low = torch.tensor(env.action_spec.space.low, device=self._device)
        action_high = torch.tensor(env.action_spec.space.high, device=self._device)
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
            actor_net, in_keys=["observation"], out_keys=["loc", "scale"]
        )
        policy_module = (
            ProbabilisticActor(  # build a TanhNormal out of the loc and scale
                module=policy_module,
                spec=env.action_spec,
                in_keys=["loc", "scale"],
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
            in_keys=["observation"],
            out_keys=["state_value"],
        )

        # Force initialisation (just because using Lazy modules)
        policy_module(env.reset())
        value_module(env.reset())

        return policy_module, value_module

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

        return self._get_environment(
            environment_device=environment_device,
            num_workers=num_workers,
            norm_load=norm_load,
            norm_file=norm_file,
            norm_env=norm_env,
            save_intrastep=True,
            save_frames=save_frames,
            render_mode="rgb_array" if save_frames else None,
            realistic_reset=realistic_reset,
        )

    def _get_environment(
        self,
        environment_device: torch.device,
        num_workers: int,
        norm_load: bool = False,
        norm_file: str = "",
        norm_env: Optional[EnvBase] = None,
        save_intrastep: bool = False,
        save_frames: bool = False,
        render_mode: Optional[Any] = None,
        realistic_reset: bool = False,
    ) -> EnvBase:
        """
        Get an environment.
        Args:
            environment_device: the device to put the environments on.
            num_workers: number of parallel envs.
            norm_load: if True, loading the norm status.
            norm_file: file to load the norm params.
            norm_env: env to load the norm params.
            save_intrastep: if True, save intrastep info in RepeatStep.
            save_frame: if True, save frame info in ActionRepeat.
            render_mode: which render mode to use for the env,
                used for visualisation envs.
            realistic_reset: if True, uses a reset realistic for
                real robot experiment, i.e. no teleportation and
                stop episode when success, used for visualisation envs.
        Returns:
            The learning environment.
        """

        # Get the parameters
        env_args = deepcopy(self._args)
        randomised_params = {
            k: env_args.pop(k, v) for k, v in defaults_randomised_params.items()
        }

        if "modified" not in self._name:
            raise ValueError(f"\n!!!ERROR!!! Modified xml required.")

        # Find the corresponding XML file
        xml_file = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            os.path.join("mujoco_modified_xml", f"{self._name}.xml"),
        )

        # Get the correponding env name
        env_name = self._name[: self._name.find("_modified")]
        env_name = env_name + "-Unlimited"
        # print(f"Using {env_name} with xml file {xml_file}")

        # Write a copy of this XML file with the desired dt
        with tempfile.NamedTemporaryFile(suffix=".xml", delete=False) as tmp_file:
            tmp_xml_path = Path(tmp_file.name)
            shutil.copy(xml_file, tmp_xml_path)
            xml_text = tmp_xml_path.read_text()
            xml_text = re.sub(
                r'<option timestep=".*?"/>',
                f'<option timestep="{self._delta_t}"/>',
                xml_text,
            )
            tmp_xml_path.write_text(xml_text)

        # Set frameskip to 1 and max_episode_steps to None to delegate to RepeatStep

        @set_gym_backend("gymnasium")
        def create_env_with_registration():

            # Do the registration here so it applies for every worker
            if "HalfCheetah-v5-Unlimited" not in gym.envs.registry.keys():
                register(
                    id="HalfCheetah-v5-Unlimited",
                    entry_point="gymnasium.envs.mujoco.half_cheetah_v5:HalfCheetahEnv",
                    max_episode_steps=None,
                    reward_threshold=4800.0,
                )
            if "InvertedPendulum-v5-Unlimited" not in gym.envs.registry.keys():
                register(
                    id="InvertedPendulum-v5-Unlimited",
                    entry_point="gymnasium.envs.mujoco.inverted_pendulum_v5:InvertedPendulumEnv",
                    max_episode_steps=None,
                    reward_threshold=950.0,
                )

            # Create the base GymEnv
            base_gym_env = GymEnv(
                env_name,
                device=environment_device,
                xml_file=str(tmp_xml_path),
                frameskip=1,
                render_mode="rgb_array",
                **env_args,
            )

            # Add attributes and methods necessary for video analysis
            base_gym_env._stored_pixel_positions = None
            base_gym_env._capture_body_positions = (
                lambda body_names: capture_body_positions(base_gym_env, body_names)
            )
            base_gym_env._compute_projections = (
                lambda body_positions: compute_projections(base_gym_env, body_positions)
            )
            base_gym_env.get_camera_projection_params = (
                lambda: get_camera_projection_params(base_gym_env)
            )

            def get_bodies_initial_pixel_position() -> List:
                if base_gym_env._stored_pixel_positions is None:
                    raise RuntimeError(
                        "!!!ERROR!!! No stored pixel positions from reset."
                    )
                return base_gym_env._stored_pixel_positions

            base_gym_env.get_bodies_initial_pixel_position = (
                get_bodies_initial_pixel_position
            )

            # Wrap reset to store body positions at reset
            original_reset = base_gym_env.reset
            body_names_to_track = self.get_names_tracking_bodies()

            def reset_and_store(*args, **kwargs):
                result = original_reset(*args, **kwargs)
                body_positions = base_gym_env._capture_body_positions(
                    body_names=body_names_to_track
                )
                base_gym_env._stored_pixel_positions = (
                    base_gym_env._compute_projections(
                        body_positions=body_positions,
                    )
                )
                return result

            base_gym_env.reset = reset_and_store

            # If requested, wrap the underlying gym environment with RandomisedEnv
            if randomised_params["use_randomisation"]:
                base_gym_env._env = RandomisedEnv(
                    base_gym_env._env,
                    gravity_z_min=randomised_params["gravity_z_min"],
                    gravity_z_max=randomised_params["gravity_z_max"],
                    dof_damping_min=randomised_params["dof_damping_min"],
                    dof_damping_max=randomised_params["dof_damping_max"],
                    friction_min=randomised_params["friction_min"],
                    friction_max=randomised_params["friction_max"],
                    mass_min=randomised_params["mass_min"],
                    mass_max=randomised_params["mass_max"],
                    actuator_strength_min=randomised_params["actuator_strength_min"],
                    actuator_strength_max=randomised_params["actuator_strength_max"],
                    joint_stiffness_min=randomised_params["joint_stiffness_min"],
                    joint_stiffness_max=randomised_params["joint_stiffness_max"],
                    joint_limit_min=randomised_params["joint_limit_min"],
                    joint_limit_max=randomised_params["joint_limit_max"],
                )

            return base_gym_env

        base_env = ParallelEnv(
            num_workers=num_workers,
            create_env_fn=create_env_with_registration,
            device=environment_device,
        )

        # Create
        with set_auto_unwrap_transformed_env(False):
            env = TransformedEnv(
                base_env,
                Compose(
                    VecNorm(
                        in_keys=["observation"], reduce_batch_dims=True, new_api=True
                    ),
                    RepeatStep(
                        action_repeat=self._action_repeat,
                        action_key=self.action_key,
                        reward_key=self.reward_key,
                        info_key=self.info_key,
                        observation_key=self.observation_key,
                        episode_reward_key=self.episode_reward_key,
                        step_count_key=self.step_count_key,
                        max_steps=self._episode_length,
                        num_workers=num_workers,
                        environment_device=environment_device,
                        save_intrastep=save_intrastep,
                        save_frames=save_frames,
                        realistic_reset=realistic_reset,  # Avoid reseting after episode_length
                    ),
                    DoubleToFloat(),
                ),
            )
        # Ensure all transforms are on the correct device
        env = env.to(environment_device)

        if norm_load:
            if norm_env is not None:
                env.transform.load_state_dict(norm_env.transform.state_dict())
            elif norm_file != "":
                # print(f"LOADING Observation Normalisation parameters in {norm_file}.")
                norm_state_dict = torch.load(norm_file, map_location=environment_device)
                env.transform.load_state_dict(norm_state_dict)
            else:
                print("!!!WARNING!!! No norm_env nor norm_file given. Continuying.")

        return env

    def set_loss_module_keys(self, loss_module: Any) -> Any:
        """
        Set the necessary keys for the loss module.
        Args:
            loss_module: loss module to set keys for.
        Returns:
            the updated loss_module.
        """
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
        torch.save(
            policy_module.state_dict(), os.path.join(save_dir, policy_weight_file)
        )
        torch.save(policy_module, os.path.join(save_dir, policy_module_file))
        torch.save(value_module.state_dict(), os.path.join(save_dir, value_weight_file))
        torch.save(value_module, os.path.join(save_dir, value_module_file))
        torch.save(env.transform.state_dict(), os.path.join(save_dir, norm_file))

    def get_number_tracking_bodies(self) -> int:
        """
        Get the number of bodies to track with video for this
        particular task.
        """
        if "HalfCheetah" in self._name:
            return 8
        elif "InvertedPendulum" in self._name:
            return 1
        raise ValueError(f"\n!!!ERROR!!! Unknown {self.name}.")

    def get_names_tracking_bodies(self) -> List:
        """
        Get the names of bodies to track with video for this
        particular task.
        """
        if "HalfCheetah" in self._name:
            return [
                "bthigh",
                "bshin",
                "bfoot",
                "fthigh",
                "fshin",
                "ffoot",
            ]
        elif "InvertedPendulum" in self._name:
            return ["cart"]
        raise ValueError(f"\n!!!ERROR!!! Unknown {self.name}.")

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

        # Interractive mode
        # num_bodies = self.get_number_tracking_bodies()
        # bodies_initial_position = [[None, None] for _ in range(num_bodies)]
        # bodies_width = [None for _ in range(num_bodies)]

        # Send request to worker to get the initial positions
        base_env = env.base_env
        channel = base_env.parent_channels[idx_worker]
        channel.send(("get_bodies_initial_pixel_position", ([], {})))
        msg, bodies_initial_position = channel.recv()

        # Get bodies width
        bodies_width = self._get_bodies_width()

        return bodies_initial_position, bodies_width

    def _get_bodies_width(self) -> List:
        """
        Utils. Get the width of the bodies to track with video.
        """
        if "HalfCheetah" in self._name:
            bodies_width = [
                70,
                70,
                100,
                100,
                70,
                100,
                150,
                150,
            ]
        elif "InvertedPendulum" in self._name:
            bodies_width = [110]
        else:
            raise ValueError(f"\n!!!ERROR!!! Unknown {self.name}.")

        return bodies_width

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

        # Send request to worker to get the projection parameters
        base_env = env.base_env
        channel = base_env.parent_channels[0]
        channel.send(("get_camera_projection_params", ([], {})))
        msg, projection_params = channel.recv()

        return projection_params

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

        if "HalfCheetah" in self._name:

            length = velocities.shape[0]

            # Infer the angular speed from the positions and velocities
            glimpses = torch.zeros(length, 6, device=self._device)

            # Back leg
            for idx_body in range(3):
                for time in range(length):
                    glimpses[time, idx_body] = self._estimate_angular_velocity(
                        pos_anchor=positions[time, idx_body],
                        pos_end=positions[time, idx_body + 1],
                        vel_anchor=velocities[time, idx_body],
                        vel_end=velocities[time, idx_body + 1],
                    )

            # Front leg
            for idx_body in range(3, 6):
                for time in range(length):
                    glimpses[time, idx_body] = self._estimate_angular_velocity(
                        pos_anchor=positions[time, idx_body],
                        pos_end=positions[time, idx_body + 1],
                        vel_anchor=velocities[time, idx_body],
                        vel_end=velocities[time, idx_body + 1],
                    )

        elif "InvertedPendulum" in self._name:

            length = velocities.shape[0]

            # Concatenate the velocities of all bodies as glimpses
            glimpses = torch.reshape(velocities, (length, -1))

            # Get only the x-displacement of the cart as glimpse
            glimpses = glimpses[:, 0:1]

        else:
            raise ValueError(f"\n!!!ERROR!!! Unknown {self.name}.")

        return glimpses

    def _estimate_angular_velocity(
        self,
        pos_anchor: torch.tensor,
        pos_end: torch.tensor,
        vel_anchor: torch.tensor,
        vel_end: torch.tensor,
    ) -> float:
        """
        Estimates the angular velocity of a 2D joint.
        Args:
            pos_anchor: coordinates of the anchor point.
            pos_end: coordinates of the end point.
            vel_anchor: velocity of the anchor point.
            vel_end: velocity of the end point.
        Returns:
            estimated angular velocity (omega) in radians per unit time.
        """

        # 1. Calculate the joint vector from anchor to end
        r_x = pos_end[0] - pos_anchor[0]
        r_y = pos_end[1] - pos_anchor[1]

        # 2. Calculate the squared length of the joint
        squared_length = r_x**2 + r_y**2

        # 3. Calculate the relative velocity of the end with respect to the anchor
        v_rel_x = vel_end[0] - vel_anchor[0]
        v_rel_y = vel_end[1] - vel_anchor[1]

        # 4. Compute angular velocity
        omega = (r_x * v_rel_y - r_y * v_rel_x) / squared_length

        return omega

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

        # Remove the batch dimension if requested
        if remove_batch:
            tensor = tensor[0]

        return tensor

    def action_spec(self, env: EnvBase) -> Any:
        """Get the action_spec used by the env."""
        return env.action_spec

    @property
    def info_key(self) -> Tuple:
        """Get the info key."""
        return ("info",)

    @property
    def reward_key(self) -> tuple:
        """get the reward key."""
        return ("reward",)

    @property
    def observation_key(self) -> Tuple:
        """Get the observation key."""
        return ("observation",)

    @property
    def action_key(self) -> Tuple:
        """Get the action key."""
        return ("action",)

    @property
    def episode_reward_key(self) -> Tuple:
        """Get the episode reward key."""
        return ("episode_reward",)

    @property
    def step_count_key(self) -> Tuple:
        """Get the step count key."""
        return ("step_count",)

    @property
    def loc_key(self) -> Tuple:
        """Get the loc key."""
        return ("loc",)

    @property
    def scale_key(self) -> Tuple:
        """Get the scale key."""
        return ("scale",)

    @property
    def observation_positions_index(self) -> List:
        """Index of the velocities in the observation tensor."""
        if "HalfCheetah" in self._name:
            return [2, 3, 4, 5, 6, 7]  # Angular position of each joint
        elif "InvertedPendulum" in self._name:
            return [0]  # Position of the cart
        raise ValueError(f"\n!!!ERROR!!! Unknown {self.name}.")

    @property
    def observation_velocities_index(self) -> List:
        """Index of the velocities in the observation tensor."""
        if "HalfCheetah" in self._name:
            return [11, 12, 13, 14, 15, 16]  # Angular velocity of each joint
        elif "InvertedPendulum" in self._name:
            return [2]  # Velocity of the cart
        raise ValueError(f"\n!!!ERROR!!! Unknown {self.name}.")

    @property
    def action_velocities_index(self) -> List:
        """Index of the velocities in the action tensor."""
        if "HalfCheetah" in self._name:
            return [0, 1, 2, 3, 4, 5]  # Angular velocity of each joint
        elif "InvertedPendulum" in self._name:
            return [0]  # Velocity of the cart
        raise ValueError(f"\n!!!ERROR!!! Unknown {self.name}.")


###########################################
# Additional functions for video analysis #


def capture_body_positions(self, body_names: List[str]) -> List:
    """
    Capture the positions of the bodies in body_names
    using Mujoco internal objects.
    WARNING meant as a method within each worker.
    Args:
        body_names: list of body names.
    Returns:
        the list of 3D positions of each body.
    """

    # Get Mujoco objects
    model = self._env.unwrapped.model
    data = self._env.unwrapped.data

    # For each body
    body_ids = []
    body_positions = []
    for body_name in body_names:

        # Get its id
        body_id = model.body(body_name).id

        # Get parent joints
        parent_joints = [
            jnt_id
            for jnt_id in range(model.njnt)
            if model.jnt_bodyid[jnt_id] == body_id
        ]

        # Store their positions, if not already stored
        for parent_joint in parent_joints:
            if parent_joint not in body_ids and parent_joint != 0:
                parent_joint_pos = (
                    data.xanchor[parent_joint].copy()
                    if parent_joints
                    else data.xpos[body_id].copy()
                )
                body_ids.append(parent_joint)
                body_positions.append(parent_joint_pos)

        # Get child joints
        child_joints = [
            jnt_id
            for jnt_id in range(model.njnt)
            if model.body_parentid[model.jnt_bodyid[jnt_id]] == body_id
        ]

        # If any, store their positions, if not already stored
        if child_joints:
            for child_joint in child_joints:
                if child_joint not in body_ids:
                    child_joint_pos = data.xanchor[child_joint].copy()
                    body_ids.append(child_joint)
                    body_positions.append(child_joint_pos)

        # Else, store the positions of their extremity (for foot)
        else:
            geom_ids = [
                i for i in range(model.ngeom) if model.geom_bodyid[i] == body_id
            ]

            # Find the furthest point on any geom
            if geom_ids and parent_joints:

                parent_pos = data.xanchor[parent_joints[0]]
                max_dist = 0
                extremity_pos = data.geom_xpos[geom_ids[0]].copy()
                for gid in geom_ids:
                    geom_pos = data.geom_xpos[gid]
                    geom_mat = data.geom_xmat[gid].reshape(3, 3)
                    geom_size = model.geom_size[gid]
                    geom_type = model.geom_type[gid]

                    # For capsule geoms, calculate end points
                    if geom_type == 3:

                        # Capsule extends along z-axis in local frame
                        half_length = geom_size[1]
                        endpoint1 = geom_pos + geom_mat[:, 2] * half_length
                        endpoint2 = geom_pos - geom_mat[:, 2] * half_length

                        # Check both endpoints
                        for endpoint in [endpoint1, endpoint2]:
                            dist = np.linalg.norm(endpoint - parent_pos)
                            if dist > max_dist:
                                max_dist = dist
                                extremity_pos = endpoint.copy()

                    # For other geom types, use center
                    else:
                        dist = np.linalg.norm(geom_pos - parent_pos)
                        if dist > max_dist:
                            max_dist = dist
                            extremity_pos = geom_pos.copy()

                child_joint_pos = extremity_pos

            # Else, use latest geom
            elif geom_ids:
                child_joint_pos = data.geom_xpos[geom_ids[-1]].copy()

            # If no geom, use center
            else:
                child_joint_pos = data.xpos[body_id].copy()

            body_positions.append(child_joint_pos)

    return body_positions


def compute_projections(
    self,
    body_positions: List,
) -> List:
    """
    Compute 2D pixel projections from 3D body positions
    using Mujoco internal camera state.
    WARNING meant as a method within each worker.
    Args:
        body_positions: position of bodies.
    Returns:
        the list of 2D pixel positions of each body.
    """

    # Get Mujoco objects
    model = self._env.unwrapped.model
    data = self._env.unwrapped.data
    renderer = self._env.unwrapped.mujoco_renderer

    # Get image dimension
    width = renderer.width
    height = renderer.height

    # Get camera details
    camera_id = renderer.camera_id
    camera = mujoco.MjvCamera()
    if camera_id >= 0:
        camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        camera.fixedcamid = camera_id
    else:
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.distance = renderer.default_cam_config.get("distance", 4.0)

    # Build scene with camera
    scene = mujoco.MjvScene(model, maxgeom=1000)
    mujoco.mjv_updateScene(
        model,
        data,
        mujoco.MjvOption(),
        None,
        camera,
        mujoco.mjtCatBit.mjCAT_ALL,
        scene,
    )

    # Get camera pose from scene
    cam_pos = np.array(scene.camera[0].pos, dtype=np.float64)
    cam_forward = np.array(scene.camera[0].forward, dtype=np.float64)
    cam_up = np.array(scene.camera[0].up, dtype=np.float64)

    # Build camera coordinate system
    cam_right = np.cross(cam_forward, cam_up)
    cam_right /= np.linalg.norm(cam_right)
    cam_up_normalized = np.cross(cam_right, cam_forward)
    cam_up_normalized /= np.linalg.norm(cam_up_normalized)

    # Get projection parameters
    frustum_top = scene.camera[0].frustum_top
    frustum_near = scene.camera[0].frustum_near
    tan_half_fovy_actual = frustum_top / frustum_near
    aspect = width / height

    # Project each 3D point to 2D
    pixel_positions = []
    for pos_3d in body_positions:
        pos_3d = np.array(pos_3d, dtype=np.float64)

        # Transform to camera space
        rel_pos = pos_3d - cam_pos
        cam_x = np.dot(rel_pos, cam_right)
        cam_y = np.dot(rel_pos, cam_up_normalized)
        cam_z = np.dot(rel_pos, cam_forward)

        # Perspective projection
        if cam_z > 0:
            ndc_x = cam_x / (cam_z * tan_half_fovy_actual * aspect)
            ndc_y = cam_y / (cam_z * tan_half_fovy_actual)
            pixel_x = float(width / 2 * (1 + ndc_x))
            pixel_y = float(height / 2 * (1 - ndc_y))
        else:
            pixel_x = pixel_y = -1.0  # Behind camera

        pixel_positions.append([pixel_x, pixel_y])

    return pixel_positions


def get_camera_projection_params(self) -> Tuple[float, float]:
    """
    Compute 2D pixel projections from 3D body positions
    using Mujoco internal camera state.
    WARNING meant as a method within each worker.
    Args:
        body_positions: position of bodies.
    Returns:
        the list of 2D pixel positions of each body.
    """

    # Get Mujoco objects
    model = self._env.unwrapped.model
    renderer = self._env.unwrapped.mujoco_renderer

    # Get image dimension
    width = renderer.width
    height = renderer.height

    # Get camera details
    camera_id = renderer.camera_id

    # If using a fixed camera
    if camera_id >= 0 and camera_id < model.ncam:
        cam_pos = model.cam_pos[camera_id]
        cam_distance = np.linalg.norm(cam_pos)
        cam_fovy = model.cam_fovy[camera_id]

    # If using a free camera
    else:
        cam_config = renderer.default_cam_config
        cam_distance = cam_config.get("distance", 4.0)
        cam_fovy = model.vis.global_.fovy

    # Calculate vertical FOV scaling
    fovy_rad = cam_fovy * np.pi / 180.0
    view_height_at_distance = 2.0 * cam_distance * np.tan(fovy_rad / 2.0)
    pixel_per_y = height / view_height_at_distance

    # Calculate horizontal scaling (accounting for aspect ratio)
    aspect = width / height
    view_width_at_distance = view_height_at_distance * aspect
    pixel_per_x = width / view_width_at_distance

    return pixel_per_x, pixel_per_y


#######################
# Randomisation Utils #

defaults_randomised_params = {
    "use_randomisation": False,
    "gravity_z_min": -12.0,
    "gravity_z_max": -8.0,
    "dof_damping_min": 0.5,
    "dof_damping_max": 2.0,
    "friction_min": 0.5,
    "friction_max": 1.5,
    "mass_min": 0.7,
    "mass_max": 1.3,
    "actuator_strength_min": 0.7,
    "actuator_strength_max": 1.3,
    "joint_stiffness_min": 0.7,
    "joint_stiffness_max": 1.3,
    "joint_limit_min": 0.95,
    "joint_limit_max": 1.05,
}


class RandomisedEnv(gym.Wrapper):
    """
    Gym wrapper to randomise some physical property.
    Required to get more realistic policies.
    """

    def __init__(
        self,
        env: EnvBase,
        gravity_z_min: float,
        gravity_z_max: float,
        dof_damping_min: float,
        dof_damping_max: float,
        friction_min: float,
        friction_max: float,
        mass_min: float,
        mass_max: float,
        actuator_strength_min: float,
        actuator_strength_max: float,
        joint_stiffness_min: float,
        joint_stiffness_max: float,
        joint_limit_min: float,
        joint_limit_max: float,
    ) -> None:
        super().__init__(env)

        self.gravity_z_range = (gravity_z_min, gravity_z_max)
        self.dof_damping_range = (dof_damping_min, dof_damping_max)
        self.friction_range = (friction_min, friction_max)
        self.mass_range = (mass_min, mass_max)
        self.actuator_strength_range = (actuator_strength_min, actuator_strength_max)
        self.joint_stiffness_range = (joint_stiffness_min, joint_stiffness_max)
        self.joint_limit_range = (joint_limit_min, joint_limit_max)

        # Store original values
        self.original_gravity = self.unwrapped.model.opt.gravity.copy()
        self.original_dof_damping = self.unwrapped.model.dof_damping.copy()
        self.original_geom_friction = self.unwrapped.model.geom_friction.copy()
        self.original_body_mass = self.unwrapped.model.body_mass.copy()
        self.original_actuator_gainprm = self.unwrapped.model.actuator_gainprm.copy()
        self.original_actuator_biasprm = self.unwrapped.model.actuator_biasprm.copy()
        self.original_joint_stiffness = None
        if (
            hasattr(self.unwrapped.model, "joint_stiffness")
            and self.unwrapped.model.joint_stiffness.size > 0
        ):
            self.original_joint_stiffness = self.unwrapped.model.joint_stiffness.copy()
        self.original_jnt_range = None
        if (
            hasattr(self.unwrapped.model, "jnt_range")
            and self.unwrapped.model.jnt_range.size > 0
        ):
            self.original_jnt_range = self.unwrapped.model.jnt_range.copy()

    def _randomise_physics_parameters(self) -> None:

        # Restore original values before applying new randomization
        self.unwrapped.model.opt.gravity[:] = self.original_gravity
        self.unwrapped.model.dof_damping[:] = self.original_dof_damping
        self.unwrapped.model.geom_friction[:] = self.original_geom_friction
        self.unwrapped.model.body_mass[:] = self.original_body_mass
        self.unwrapped.model.actuator_gainprm[:] = self.original_actuator_gainprm
        self.unwrapped.model.actuator_biasprm[:] = self.original_actuator_biasprm
        if self.original_joint_stiffness is not None:
            self.unwrapped.model.joint_stiffness[:] = self.original_joint_stiffness
        if self.original_jnt_range is not None:
            self.unwrapped.model.jnt_range[:] = self.original_jnt_range

        # 1. Randomise gravity (Z-component only)
        random_gravity_z = np.random.uniform(
            self.gravity_z_range[0], self.gravity_z_range[1]
        )
        self.unwrapped.model.opt.gravity[2] = random_gravity_z

        # 2. Randomise joint damping
        random_damping = np.random.uniform(
            self.dof_damping_range[0], self.dof_damping_range[1]
        )
        self.unwrapped.model.dof_damping[:] = self.original_dof_damping * random_damping

        # 3. Randomise Friction Coefficients (geom_friction)
        random_friction = np.random.uniform(
            self.friction_range[0],
            self.friction_range[1],
            size=self.original_geom_friction.shape,
        )
        self.unwrapped.model.geom_friction[:] = (
            self.original_geom_friction * random_friction
        )

        # 4. Randomise Body Masses (body_mass)
        random_mass = np.random.uniform(
            self.mass_range[0], self.mass_range[1], size=self.original_body_mass.shape
        )
        self.unwrapped.model.body_mass[:] = self.original_body_mass * random_mass

        # 5. Randomise Actuator Strengths (actuator_gainprm and actuator_biasprm)
        random_actuator_strength = np.random.uniform(
            self.actuator_strength_range[0],
            self.actuator_strength_range[1],
            size=self.original_actuator_gainprm[:, 0].shape,
        )
        self.unwrapped.model.actuator_gainprm[:, 0] = (
            self.original_actuator_gainprm[:, 0] * random_actuator_strength
        )
        self.unwrapped.model.actuator_biasprm[:, 0] = (
            self.original_actuator_biasprm[:, 0] * random_actuator_strength
        )

        # 6. Randomise Joint Stiffness (joint_stiffness)
        if self.original_joint_stiffness is not None:
            random_stiffness = np.random.uniform(
                self.joint_stiffness_range[0],
                self.joint_stiffness_range[1],
                size=self.original_joint_stiffness.shape,
            )
            self.unwrapped.model.joint_stiffness[:] = (
                self.original_joint_stiffness * random_stiffness
            )

        # 7. Randomise Joint Limits (jnt_range)
        if self.original_jnt_range is not None:
            random_limit = np.random.uniform(
                self.joint_limit_range[0],
                self.joint_limit_range[1],
                size=(self.original_jnt_range.shape[0], 1),
            )
            self.unwrapped.model.jnt_range[:, 0] = (
                self.original_jnt_range[:, 0] * random_limit.flatten()
            )
            self.unwrapped.model.jnt_range[:, 1] = (
                self.original_jnt_range[:, 1] * random_limit.flatten()
            )

    def reset(self, **kwargs):
        self._randomise_physics_parameters()
        return super().reset(**kwargs)

    def close(self) -> None:
        # Restore original values on close
        self.unwrapped.model.opt.gravity[:] = self.original_gravity
        self.unwrapped.model.dof_damping[:] = self.original_dof_damping
        self.unwrapped.model.geom_friction[:] = self.original_geom_friction
        self.unwrapped.model.body_mass[:] = self.original_body_mass
        self.unwrapped.model.actuator_gainprm[:] = self.original_actuator_gainprm
        self.unwrapped.model.actuator_biasprm[:] = self.original_actuator_biasprm
        if self.original_joint_stiffness is not None:
            self.unwrapped.model.joint_stiffness[:] = self.original_joint_stiffness
        if self.original_jnt_range is not None:
            self.unwrapped.model.jnt_range[:] = self.original_jnt_range
        super().close()


##############
# RepeatStep #


class RepeatStep(Transform):
    """
    Transform for TorchRL that repeats each action action_repeat times.
    It also stores all needed information in the tensordict to account for this,
    i.e. observation, actions, rewards, steps, etc. It also stored frames
    if requested.
    Note that this is specifically designed for Mujoco environments.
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
        self.num_workers = num_workers
        self.device = environment_device
        self.save_intrastep = save_intrastep
        self.save_frames = save_frames
        self.realistic_reset = realistic_reset

        self._episode_reward = torch.zeros(
            self.num_workers, 1, dtype=torch.float, device=self.device
        )
        self._step_count = torch.zeros(
            self.num_workers, 1, dtype=torch.long, device=self.device
        )

    def _reset(
        self, tensordict_in: TensorDict, tensordict_out: TensorDict
    ) -> TensorDict:
        """Reset all the stored attributes."""

        tensordict = tensordict_out

        # Initialise attributes
        self._episode_reward = torch.zeros(
            self.num_workers, 1, dtype=torch.float, device=self.device
        )
        self._step_count = torch.zeros(
            self.num_workers, 1, dtype=torch.long, device=self.device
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
            # ParallelEnv.render() returns a tuple of frames, one per worker
            frames = base_env.render()
            frame_shape = frames[0].shape
            frame_tensor = torch.zeros(
                (self.num_workers, *frame_shape), dtype=torch.uint8, device=self.device
            )
            for i in range(self.num_workers):
                frame_tensor[i] = torch.from_numpy(frames[i].copy()).to(self.device)
            tensordict["reset_intrastep", "frames"] = frame_tensor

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
        cumulative_info = TensorDict(
            {
                k: tensordict_out[k].unsqueeze(1).clone()
                for k in mujoco_info_names
                if k in tensordict_out.keys()
            },
            batch_size=self.num_workers,
        )
        done = tensordict_out.get("done").clone()

        # Store intrastep tensors from the first step
        if self.save_intrastep:
            observations_intrastep = (
                tensordict_out[self.observation_key]
                .clone()
                .unsqueeze(1)
                .repeat(1, self.action_repeat, 1)
            )
            episode_reward_intrastep = (
                (episode_reward + cumulative_reward)
                .unsqueeze(1)
                .repeat(1, self.action_repeat, 1)
            )
            steps_intrastep = (
                (step_count * self.action_repeat)
                .unsqueeze(1)
                .repeat(1, self.action_repeat, 1)
            )

        if self.save_frames:
            # ParallelEnv.render() returns a tuple of frames, one per worker
            frames = base_env.render()
            frame_shape = frames[0].shape
            frames_intrastep = torch.zeros(
                (self.num_workers, self.action_repeat, *frame_shape),
                dtype=torch.uint8,
                device=self.device,
            )
            for i in range(self.num_workers):
                frames_intrastep[i, 0] = torch.from_numpy(frames[i].copy()).to(
                    self.device
                )

        # Perform the action_repeat
        for step in range(1, self.action_repeat):

            # Step
            tensordict.set(self.action_key, action)
            tensordict = base_env._step(tensordict)

            # Accumulate required data
            cumulative_reward += tensordict.get(self.reward_key)
            cumulative_info = TensorDict(
                {
                    k: tensordict[k] + cumulative_info[k].clone()
                    for k in mujoco_info_names
                    if k in tensordict.keys()
                },
                batch_size=self.num_workers,
            )
            done = done | tensordict.get("done")

            # Store the intrasteps data
            if self.save_intrastep:
                observations_intrastep[:, step] = tensordict[
                    self.observation_key
                ].clone()
                episode_reward_intrastep[:, step] = episode_reward + cumulative_reward
                steps_intrastep[:, step] = step_count * self.action_repeat + step
            if self.save_frames:
                frames = base_env.render()
                for i in range(self.num_workers):
                    frames_intrastep[i, step] = torch.from_numpy(frames[i].copy()).to(
                        self.device
                    )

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
        max_steps_done = step_count >= self.max_steps
        if self.realistic_reset:
            # The way realistic_reset is implemented is by not reseting after episode_length
            tensordict.set("done", done)
            tensordict.set("terminated", done)
        else:
            tensordict.set("done", done | max_steps_done)
            tensordict.set("terminated", done | max_steps_done)

        # Store intrastep
        if self.save_intrastep:
            tensordict["intrastep", "observations"] = observations_intrastep
            tensordict["intrastep", "episode_reward"] = episode_reward_intrastep
            tensordict["intrastep", "steps"] = steps_intrastep
            tensordict["intrastep", "actions"] = action.unsqueeze(1).repeat(
                1, self.action_repeat, 1
            )
        if self.save_frames:
            tensordict["intrastep", "frames"] = frames_intrastep

        return tensordict
