import traceback
from abc import abstractmethod
from concurrent.futures import ThreadPoolExecutor
from typing import Any, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import DictConfig
from tensordict import TensorDict
from torchrl.envs import EnvBase
from torchrl.modules import ProbabilisticActor

from environments.base_environment_factory import EnvironmentFactory


class WatermarkingBase:
    """
    Abstract Watermarking class to illustrate structure.

    IMPORTANT: assumes the policy is a ProbabilisticActor
    which internal module returns a loc and a scale and which
    sample from a TanhNormal action distribution.
    """

    def __init__(
        self,
        action_high: torch.Tensor,
        action_low: torch.Tensor,
        observation_key: Tuple,
        action_key: Tuple,
        loc_key: Tuple,
        scale_key: Tuple,
        observation_vel_index: List,
        action_vel_index: List,
        policy_frequency: float,
        glimpses_cfg: DictConfig,
        device: torch.device,
        environment_device: torch.device,
        no_warning: bool = False,
    ):
        """
        Args:
            action_high: maximum action in the env.
            action_low: minimum action in the env.
            observation_key: key in the tensordict that gives
                the current observation.
            action_key: key in the tensordict that gives
                the current action.
            loc_key: key in the tensordict outputted by the policy
                that gives the current distribution loc.
            loc_key: key in the tensordict outputted by the policy
                that gives the current distribution scale.
            observation_vel_index: index of the velocities in the
                observation tensor (env-dependent).
            action_vel_index: index of the velocities in the
                action tensor (env-dependent).
            policy_frequency: frequency of the policy in the env.
            glimpses_cfg: glimpse config.
            no_warning: if True, do not print params warnings.
        """

        self.name = "base"
        self.device = device
        self.environment_device = environment_device
        self.action_high = action_high.squeeze().to(self.device)
        self.action_low = action_low.squeeze().to(self.device)
        self.observation_key = observation_key
        self.action_key = action_key
        self.loc_key = loc_key
        self.scale_key = scale_key
        self.observation_vel_index = observation_vel_index
        self.action_vel_index = action_vel_index

        # Process glimpse cfg
        self.use_down_up_sampling_glimpses = glimpses_cfg.use_down_up_sampling_glimpses
        self.glimpses_policy_ratio = glimpses_cfg.glimpses_policy_ratio
        self.glimpses_jitter_std = glimpses_cfg.glimpses_jitter_std
        self.glimpses_offset = glimpses_cfg.glimpses_offset
        if not isinstance(self.glimpses_offset, int):
            if self.glimpses_offset != 0:
                print(
                    f"!!!WARNING!!! Offset is not an integer: {self.glimpses_offset}. Rounding."
                )
            self.glimpses_offset = int(self.glimpses_offset)
        self.glimpses_drop = glimpses_cfg.glimpses_drop
        self.glimpses_noise_std = glimpses_cfg.glimpses_noise_std

        # Store video extractor cfg
        self.video_extractor_cfg = glimpses_cfg.video_extractor

        # Store the frequencies
        self.policy_f = policy_frequency
        self.glimpses_f = policy_frequency * self.glimpses_policy_ratio

        # Initialise the warnings
        self.warning_down_up_printed = no_warning
        self.warning_jitter_printed = no_warning
        self.warning_offset_printed = no_warning
        self.warning_drop_printed = no_warning
        self.warning_noise_printed = no_warning

    # -------------------------------------------------------------------------
    # Core functions
    # -------------------------------------------------------------------------

    @abstractmethod
    def reset(self) -> None:
        """
        Call at the start of each new watermarking episode.
        """
        pass

    @abstractmethod
    def get_random_seed(
        self,
        observation: Any,
    ) -> torch.Tensor:
        """
        Return the random seed based on context.
        Args:
            observation: current observation
        Returns:
            the current random seed
        """
        pass

    @abstractmethod
    def get_action(
        self,
        random_seed: torch.Tensor,
        observation: Any,
        policy_module: ProbabilisticActor,
    ) -> TensorDict:
        """
        Return the next action.
        Args:
            random_seed
            observation: current observation
            policy_module
        Returns:
            the final tensordict, containing the action to perform
        """
        pass

    @abstractmethod
    def get_watermark_detection(
        self,
        time_glimpses: Any,
        glimpses: Any,
    ) -> float:
        """
        Given a trajectoy of glimpses, returns a
        detection value.
        Args:
            time_glimpses: timesteps of glimpses trajectory.
            glimpses: trajectory of glimpses.
        Returns:
            the detection value.
        """
        pass

    # -------------------------------------------------------------------------
    # Glimpses functions
    # -------------------------------------------------------------------------

    def get_ground_truth_actions_glimpses(
        self,
        times: Any,
        actions: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return the Onboard Sensors glimpses from
        the array of actions.
        Args:
            times: tensor of times.
            actions: tensor of actions.
        Returns:
            the times and glimpses.
        """

        # Ensure the types are correct
        actions = self._get_action(action=actions)

        # Get only the velocities
        glimpses = actions[..., self.action_vel_index]

        # Apply all glimpses parameters transformations
        times, glimpses = self._down_up_sample_glimpses(times, glimpses)
        times, glimpses = self._jitter_glimpses(times, glimpses)
        times, glimpses = self._offset_glimpses(times, glimpses)
        times, glimpses = self._drop_glimpses(times, glimpses)
        times, glimpses = self._noise_glimpses(times, glimpses)

        return times, glimpses

    def get_onboard_sensors_glimpses(
        self,
        times: Any,
        observations: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return the Onboard Sensors glimpses from
        the array of observations.
        Args:
            times: tensor of times.
            observations: tensor of observations.
        Returns:
            the times and glimpses.
        """

        # Ensure the types are correct
        observations = self._get_observation(observation=observations)

        # Get only the velocities
        glimpses = observations[..., self.observation_vel_index]

        # Apply all glimpses parameters transformations
        times, glimpses = self._down_up_sample_glimpses(times, glimpses)
        times, glimpses = self._jitter_glimpses(times, glimpses)
        times, glimpses = self._offset_glimpses(times, glimpses)
        times, glimpses = self._drop_glimpses(times, glimpses)
        times, glimpses = self._noise_glimpses(times, glimpses)

        return times, glimpses

    def get_remote_motion_capture_glimpses(
        self,
        times: Any,
        readings: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return the Remote Motion Capture glimpses
        from the array of motion capture readings.
        Args:
            times: tensor of times.
            readings: tensor of readings.
        Returns:
            the times and glimpses.
        """

        # Transform the position readings into velocities
        # TODO: make it general for real legged robot using env_factory
        d_readings = readings[1:] - readings[:-1]
        dt = times[1:] - times[:-1]
        glimpses = d_readings / dt.unsqueeze(-1)
        times = (times[:-1] + times[1:]) / 2

        # Apply all glimpses parameters transformations
        times, glimpses = self._down_up_sample_glimpses(times, glimpses)
        times, glimpses = self._jitter_glimpses(times, glimpses)
        times, glimpses = self._offset_glimpses(times, glimpses)
        times, glimpses = self._drop_glimpses(times, glimpses)
        times, glimpses = self._noise_glimpses(times, glimpses)

        return times, glimpses

    def get_remote_camera_feed_glimpses(
        self,
        frames: List,
        frames_dt: float,
        env_factory: EnvironmentFactory,
        env: EnvBase,
        idx_worker: int,
        initial_observation: Optional[torch.Tensor] = None,
        visualisation_trajectory_file: Optional[str] = None,
        visualisation_trajectory_ground_truth: Optional[torch.Tensor] = None,
        visualisation_frame_file: Optional[str] = None,
        visualisation_video_file: Optional[str] = None,
        visualisation_multiframe_file: Optional[str] = None,
        position_blue: Optional[str] = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return the Remote Camera Feed glimpses from
        a sequence of frames.

        WARNING: Can produce visualisations as well. Putting
        all the visualisation inputs to None (default) skip
        the visualisation computation, making everything faster.

        Args:
            frames: the RGB frames.
            frames_dt: timestep between frames.
            env_factory: details on environment, necessary
                to know how to analyse the frames.
            env: exact environment at hand, necessary
                to know how to analyse the frames.
            idx_worker: index of the worker in environment.
            initial_observation: initial observation of the
                environment, if None, use interraxctive mode.
            visualisation_trajectory_file: file to save the plot
                of the velocities extracted from the velocity.
            visualisation_trajectory_ground_truth: ground truth
                values to plot on the trajectory plot.
            visualisation_frame_file: file to save the trajectory
                superposed on the first frame of the video.
            visualisation_video_file: file to save the whole video
                with the results of the detection superposed.
            visualisation_multiframe_file: file to save a single image
                showing how the camera box content varies over time
                using 5 equally spaced frames.
            position_blue: for visualisation, if True plot blue
                positions, if False, plot black.
        Returns:
            the times and glimpses.
        """

        # 1. Get necessary parameters from the env_factory
        pixel_per_x_unit, pixel_per_y_unit, bodies_initial_position, bodies_width = (
            self._get_remote_camera_feed_glimpses_configuration(
                frames=frames,
                frames_dt=frames_dt,
                env_factory=env_factory,
                env=env,
                idx_worker=idx_worker,
                initial_observation=initial_observation,
            )
        )
        num_bodies = len(bodies_width)

        # 2. Follow all the bodies and get their velocities
        def process_single_body(idx_body):
            positions, velocities, box_half_x, box_half_y = (
                self._process_remote_camera_feed_glimpses(
                    frames=frames,
                    dt=frames_dt,
                    initial_point=bodies_initial_position[idx_body],
                    body_width=bodies_width[idx_body],
                    pixel_per_x_unit=pixel_per_x_unit,
                    pixel_per_y_unit=pixel_per_y_unit,
                )
            )
            return idx_body, positions, velocities, box_half_x, box_half_y

        # If 1 worker, no parallelisation to allow for interactive mode
        if self._has_none(bodies_initial_position) or self._has_none(bodies_width):
            print("Using interractive mode for video processing.")
            results = []
            for idx_body in range(num_bodies):
                results.append(process_single_body(idx_body))
        elif self.video_extractor_cfg.num_workers == 1:
            # print("Not using parallelisation for video processing.")
            results = []
            for idx_body in range(num_bodies):
                results.append(process_single_body(idx_body))
        else:
            # print(f"Parallelising video processing over {self.video_extractor_cfg.num_workers} workers.")
            with ThreadPoolExecutor(
                max_workers=self.video_extractor_cfg.num_workers
            ) as executor:
                results = list(executor.map(process_single_body, range(num_bodies)))

        # Get the results
        length = len(frames) - 1  # Can only extract N - 1 velocity from N frames
        all_positions = torch.zeros((len(frames), num_bodies, 2), device=self.device)
        all_velocities = torch.zeros((length, num_bodies, 2), device=self.device)
        all_box_halves = np.zeros((num_bodies, 2))
        for idx_body, positions, velocities, box_half_x, box_half_y in results:
            all_positions[:, idx_body, :] = torch.tensor(
                positions, dtype=torch.double, device=self.device
            )
            all_velocities[:, idx_body, :] = torch.tensor(
                velocities, dtype=torch.double, device=self.device
            )
            all_box_halves[idx_body, :] = [box_half_x, box_half_y]

        # TODO: Uglily store the latest position and velociy as attributes for robomaster
        self.latest_position = all_positions[-1, 0]
        self.latest_velocity = all_velocities[-1, 0]

        # 3. Feed the estimate back into the env_factory to get the glimpses
        try:
            glimpses = env_factory.get_glimpses_from_video_tracking(
                positions=all_positions,
                velocities=all_velocities,
            )
        except Exception:
            print(
                "!!!ERROR!!! Cannot extract from videos without extraction of glimpses from velocities."
            )
            raise ValueError

        # Convert to double and compute time
        glimpses = glimpses.double()
        times = torch.arange(0, length, step=1, dtype=torch.double) * frames_dt

        # Apply all glimpses parameters transformations
        times, glimpses = self._down_up_sample_glimpses(times, glimpses)
        times, glimpses = self._jitter_glimpses(times, glimpses)
        times, glimpses = self._offset_glimpses(times, glimpses)
        times, glimpses = self._drop_glimpses(times, glimpses)
        times, glimpses = self._noise_glimpses(times, glimpses)

        # 4. Visualise the estimates if requested
        self._visualise_video_predictions(
            env_factory=env_factory,
            frames=frames,
            glimpses=glimpses,
            all_positions=all_positions,
            all_velocities=all_velocities,
            pixel_per_x_unit=pixel_per_x_unit,
            pixel_per_y_unit=pixel_per_y_unit,
            all_box_halves=all_box_halves,
            visualisation_trajectory_file=visualisation_trajectory_file,
            visualisation_trajectory_ground_truth=visualisation_trajectory_ground_truth,
            visualisation_frame_file=visualisation_frame_file,
            visualisation_video_file=visualisation_video_file,
            visualisation_multiframe_file=visualisation_multiframe_file,
            position_blue=position_blue,
        )

        return times, glimpses

    # -------------------------------------------------------------------------
    # Utils functions.
    # -------------------------------------------------------------------------

    def _get_observation(self, observation: Any) -> torch.Tensor:
        """Utils. Ensure observation is a torch.Tensor."""
        if isinstance(observation, TensorDict):
            observation = observation[self.observation_key]
        return observation.to(self.device)

    def _get_action(self, action: Any) -> torch.Tensor:
        """Utils. Ensure action is a torch.Tensor."""
        if isinstance(action, TensorDict):
            action = action[self.action_key]
        return action.to(self.device)

    def _get_tensordict(self, observation: Any) -> TensorDict:
        """Utils. Ensure tensordict is a TensorDict."""
        if isinstance(observation, TensorDict):
            tensordict = observation
        if isinstance(observation, torch.Tensor):
            tensordict = TensorDict()
            tensordict.set(self.observation_key, observation)
        return tensordict.to(self.device)

    def _get_final_tensordict(
        self,
        tensordict: TensorDict,
        loc_scale_output_tensordict: TensorDict,
        action: torch.Tensor,
        loc: torch.Tensor,
        scale: torch.Tensor,
    ) -> TensorDict:
        """Utils. Ensure the final tensordict contains all infos."""

        # Ensure all other outputs such as "_distribution_class" are set as well
        for key, value in loc_scale_output_tensordict.items():
            if key not in tensordict.keys():
                tensordict.set(key, value)

        # Set the size of the action to match the one of the other tensor
        if tensordict.get(self.observation_key).dim() > 1:
            target_shape = tensordict.get(self.observation_key).shape[:-1] + (-1,)
            while action.dim() < tensordict.get(self.observation_key).dim():
                action = action.unsqueeze(-2)
            action = action.expand(target_shape)

        # Populate the output TensorDict
        tensordict.set(self.action_key, action)
        tensordict.set(self.loc_key, loc)
        tensordict.set(self.scale_key, scale)

        return tensordict.to(self.environment_device)

    # -------------------------------------------------------------------------
    # Stochastic Policy Sampling function.
    # -------------------------------------------------------------------------

    def _sample_tanh_normal(
        self,
        standard_normal_sample: torch.Tensor,
        scale: torch.Tensor,
        loc: torch.Tensor,
    ) -> torch.Tensor:
        """
        Utils.
        Given the sample of a standard normal distribution,
        sample from the TanhNormal distribution.

        Args:
            standard_normal_sample: pseudorandom sample
                from a standard normal distribution.
            scale: scale of the TanhNormal.
            loc: loc of the TanhNormal.
        Returns:
            the corresponding TanhNormal sample.
        """

        scaled_normal_sample = standard_normal_sample * scale + loc
        tanh_transformed_sample = torch.tanh(scaled_normal_sample)

        action = (
            (self.action_high - self.action_low) / 2
        ) * tanh_transformed_sample + ((self.action_high + self.action_low) / 2)

        return action

    # -------------------------------------------------------------------------
    # Glimpse processing functions.
    # -------------------------------------------------------------------------

    def _down_up_sample_glimpses(
        self,
        times: torch.Tensor,
        glimpses: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Utils. Down- or up-sample the glimpses using linear interpolation.
        Args:
            times: tensor of times.
            glimpses: tensor of glimpses.
        Returns:
            the times and glimpses.
        """

        # If not using down- or up-sampling, return the glimpses unchanged
        if not self.use_down_up_sampling_glimpses:
            return times, glimpses

        # Estimate the current ratio in the data
        num_glimpses = len(glimpses)
        glimpses_f = round(num_glimpses / (times[-1].item() - times[0].item()))
        current_ratio = max(glimpses_f // self.policy_f, 1)

        # Estimate the required down- or up- sample_factor
        sample_factor = self.glimpses_policy_ratio // current_ratio

        # If sample_factor is 1, return the glimpses unchanged
        if sample_factor == 1:
            return times, glimpses

        # Else, apply down- or up- sample_factor
        if not self.warning_down_up_printed:
            print("!!!WARNING!!! Use glimpses linear down-/up-sampling.")
            self.warning_down_up_printed = True

        # Create uniformly spaced indices for sampling
        new_num_glimpses = int(num_glimpses * sample_factor)
        new_glimpses_indices = torch.arange(new_num_glimpses) / sample_factor

        # Use linear interpolation to down- or up-sample
        lower_indices = (
            torch.floor(new_glimpses_indices).clip(0, num_glimpses - 1).long()
        )
        upper_indices = (
            torch.ceil(new_glimpses_indices).clip(0, num_glimpses - 1).long()
        )
        alpha = new_glimpses_indices - lower_indices
        new_times = times[lower_indices] * (1 - alpha) + times[upper_indices] * alpha
        new_glimpses = (
            glimpses[lower_indices] * (1 - alpha[:, torch.newaxis])
            + glimpses[upper_indices] * alpha[:, torch.newaxis]
        )

        return new_times, new_glimpses

    def _jitter_glimpses(
        self,
        times: torch.Tensor,
        glimpses: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Utils. Add artificial timing jitter to glimpses using linear interpolation.
        Args:
            times: tensor of times.
            glimpses: tensor of glimpses.
        Returns:
            the times and glimpses.
        """

        # If not using jitter, return the glimpses unchanged
        if self.glimpses_jitter_std == 0.0:
            return times, glimpses
        if not self.warning_jitter_printed:
            print("!!!WARNING!!! Use glimpses linear jitter.")
            self.warning_jitter_printed = True

        # Sample jitter intervals from a normal distribution
        num_glimpses = len(glimpses)
        intervals = torch.normal(
            mean=1.0,
            std=self.glimpses_jitter_std,
            size=(num_glimpses,),
        )

        # Clamp to prevent negative or zero intervals
        intervals = torch.clamp(intervals, min=0.001)

        # Transform intervals into indices
        new_glimpses_indices = torch.cumsum(intervals, dim=0)

        # Jitter might lead to go over maximum length, remove those
        new_glimpses_indices = new_glimpses_indices[new_glimpses_indices < num_glimpses]

        # Use linear interpolation to add jitter
        lower_indices = (
            torch.floor(new_glimpses_indices).clip(0, num_glimpses - 1).long()
        )
        upper_indices = (
            torch.ceil(new_glimpses_indices).clip(0, num_glimpses - 1).long()
        )
        alpha = new_glimpses_indices - lower_indices
        new_times = times[lower_indices] * (1 - alpha) + times[upper_indices] * alpha
        new_glimpses = (
            glimpses[lower_indices] * (1 - alpha[:, torch.newaxis])
            + glimpses[upper_indices] * alpha[:, torch.newaxis]
        )

        return new_times, new_glimpses

    def _offset_glimpses(
        self,
        times: torch.Tensor,
        glimpses: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Utils. Offset the glimpses.
        Args:
            times: tensor of times.
            glimpses: tensor of glimpses.
        Returns:
            the times and glimpses.
        """

        # If not using offset, return the glimpses unchanged
        if self.glimpses_offset == 0:
            return times, glimpses
        if not self.warning_offset_printed:
            print("!!!WARNING!!! Use glimpses offset.")
            self.warning_offset_printed = True

        # Remove everything before the offset step
        glimpses = glimpses[self.glimpses_offset :]
        return times, glimpses

    def _drop_glimpses(
        self,
        times: torch.Tensor,
        glimpses: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Utils. Randomly drop a percentage of glimpses.
        Args:
            times: tensor of times.
            glimpses: tensor of glimpses.
        Returns:
            the times and glimpses.
        """

        # If not using drop, return the glimpses unchanged
        if self.glimpses_drop == 0.0:
            return times, glimpses
        if not self.warning_drop_printed:
            print("!!!WARNING!!! Use glimpses drop.")
            self.warning_drop_printed = True

        # Calculate how many glimpses to keep (1 - drop_percentage)
        num_glimpses = len(glimpses)
        drop_rate = self.glimpses_drop / num_glimpses
        keep_percentage = 1.0 - drop_rate

        # Randomly select which glimpses to keep
        random_values = torch.rand(num_glimpses, device=self.device)
        keep_mask = random_values < keep_percentage
        times = times[keep_mask]
        glimpses = glimpses[keep_mask]

        return times, glimpses

    def _noise_glimpses(
        self,
        times: torch.Tensor,
        glimpses: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Utils. Add noise to the glimpses.
        Args:
            times: tensor of times.
            glimpses: tensor of glimpses.
        Returns:
            the times and glimpses.
        """

        if self.glimpses_noise_std == 0:
            return times, glimpses
        if not self.warning_noise_printed:
            print("!!!WARNING!!! Use glimpses additional noise.")
            self.warning_noise_printed = True

        # Additional Gaussian noise
        glimpses = (
            glimpses
            + torch.randn(glimpses.shape, device=self.device) * self.glimpses_noise_std
        )
        return times, glimpses

    # -------------------------------------------------------------------------
    # Video processing functions.
    # -------------------------------------------------------------------------

    def _get_remote_camera_feed_glimpses_configuration(
        self,
        frames: List,
        frames_dt: float,
        env_factory: EnvironmentFactory,
        env: EnvBase,
        idx_worker: int,
        initial_observation: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Return the necessary parameters from the env_factory.
        Args:
            frames: the RGB frames.
            frames_dt: timestep between frames.
            env_factory: details on environment, necessary
                to know how to analyse the frames.
            env: exact environment at hand, necessary
                to know how to analyse the frames.
            idx_worker: index of the worker in environment.
            initial_observation: initial observation of the
                environment, if None, use interraxctive mode.
        Returns:
            the times and glimpses.
        """

        # Handle the weird edge case that lead the first image of Vmas to be white
        if np.count_nonzero(frames[0] != 255) < 0.1 * np.prod(frames[0].shape):
            # print("!!!WARNING!!! White image edge case, copying second one.")
            frames[0] = frames[1].copy()

        # Conversion from pixel to real unit
        pixel_per_x_unit, pixel_per_y_unit = env_factory.get_pixel_dimensions(
            env=env,
        )

        # Number of bodies to track
        num_bodies = env_factory.get_number_tracking_bodies()

        # Initial position and width of all the bodies to track
        try:
            # If no initila observation, use interactive mode
            if self._has_none(initial_observation):
                bodies_initial_position = [[None, None] for _ in range(num_bodies)]
                bodies_width = [None for _ in range(num_bodies)]

            # Else, extract from it
            else:
                bodies_initial_position, bodies_width = env_factory.get_tracking_bodies(
                    env=env,
                    idx_worker=idx_worker,
                    initial_observation=initial_observation,
                )
            assert len(bodies_initial_position) == num_bodies
            assert len(bodies_width) == num_bodies

        except Exception:
            print(
                "!!!WARNING!!! Cannot get the position and width of bodies, using interactive mode."
            )
            traceback.print_exc()
            bodies_initial_position = [[None, None] for _ in range(num_bodies)]
            bodies_width = [None for _ in range(num_bodies)]

        return pixel_per_x_unit, pixel_per_y_unit, bodies_initial_position, bodies_width

    def _process_remote_camera_feed_glimpses(
        self,
        frames: np.ndarray,
        dt: float,
        initial_point: np.ndarray,
        body_width: int,
        pixel_per_x_unit: float,
        pixel_per_y_unit: float,
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        """
        Utils.
        Get the glimpses from a sequence of pixel frames.
        Track a single point using either Lucas-Kanade optical flow or template matching
        and estimates its smoothed position and velocity using a Kalman Filter.

        Args:
            frames: the RGB frames.
            dt: timestep between frames.
            initial_point: (x, y) coordinates of the point to track in the first frame.
            body_width: approximate width of the body in pixels, used to determine the
                template size or Lucas-Kanade window size.
            pixel_per_x_unit: use to convert back into unit per seconds along x.
            pixel_per_y_unit: use to convert back into unit per seconds along y.

        Returns:
            the tracked positions, velocities and the box dimensions.
        """

        use_template_matching = self.video_extractor_cfg.use_template_matching

        assert (
            len(initial_point) == 2
        ), "!!!ERROR!!! Incorrect initial_point dimensions."

        # If any None, initialise the box using interactive mode
        if self._has_none(initial_point) or self._has_none(body_width):
            bbox = cv2.selectROI("Tracking", frames[0], False)
            box_half_x = bbox[2]
            box_half_y = bbox[3]
            center_x = bbox[0] + bbox[2] // 2
            center_y = bbox[1] + bbox[3] // 2
            initial_point = [center_x, center_y]
            print(
                f"Following point at ({center_x, center_y}), with box {bbox} of half-size x {box_half_x} and half-size y {box_half_y}."
            )

        # Else, initialise the box using parameters
        else:
            box_size = int(body_width * self.video_extractor_cfg.bodies_width_factor)
            if box_size % 2 == 0:
                box_size += 1  # OpenCV requirement
            bbox = (
                int(initial_point[0] - box_size // 2),
                int(initial_point[1] - box_size // 2),
                box_size,
                box_size,
            )
            box_half_x = box_size // 2
            box_half_y = box_size // 2
        previous_position = np.array([[initial_point]], dtype=np.float32)

        # Initialise Template matching
        if use_template_matching:
            tracker = cv2.TrackerCSRT_create()
            tracker.init(frames[0], bbox)

        # Initialise Optical Flow
        else:
            lk_params = dict(
                winSize=(box_half_x, box_half_y),
                maxLevel=2,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
            )
            previous_gray_frame = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
            current_gray_frame = np.empty_like(previous_gray_frame)

        # Initialize Kalman filter
        kalman = self._initialise_kalman(dt=dt, initial_point=initial_point)

        # Storage arrays
        positions = np.zeros((len(frames), 2))
        positions[0, :] = [  # Initial position is set based on input
            initial_point[0] / pixel_per_x_unit,
            initial_point[1] / pixel_per_y_unit,
        ]
        velocities = np.zeros((len(frames) - 1, 2))  # Initial velocity is set to 0

        # Process frames one by one
        for idx_frame, current_frame in enumerate(frames[1:]):

            # 1. Kalman Filter Prediction
            kalman_predicted_state = kalman.predict()

            # 2. Tracking
            if use_template_matching:

                success, bbox = tracker.update(current_frame)
                if success:
                    # Extract center of bounding box
                    center_x = bbox[0] + bbox[2] // 2
                    center_y = bbox[1] + bbox[3] // 2
                    tracked_pos = [center_x, center_y]
                else:
                    tracked_pos = None

            else:
                # Convert to gray in-place (minimal RAM usage)
                cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY, dst=current_gray_frame)
                current_position, prediction_status, _ = cv2.calcOpticalFlowPyrLK(
                    prevImg=previous_gray_frame,
                    nextImg=current_gray_frame,
                    prevPts=previous_position,
                    nextPts=None,
                    **lk_params,
                )

                if current_position is not None and prediction_status[0] == 1:
                    tracked_pos = current_position[prediction_status == 1][0]
                else:
                    tracked_pos = None

            # 3. Update prediction
            # If the point was successfully tracked, rely on tracking result
            if tracked_pos is not None:

                measurement = np.array(
                    [[tracked_pos[0]], [tracked_pos[1]]], dtype=np.float32
                )

                # If using Kalman Filter Correction, apply it
                kalman_measurement = kalman.correct(measurement)
                if self.video_extractor_cfg.use_kalman:
                    measurement = kalman_measurement
                    current_x = kalman_measurement[0, 0]
                    current_y = kalman_measurement[1, 0]
                    current_vx = kalman_measurement[2, 0]
                    current_vy = kalman_measurement[3, 0]

                # If not just use tracking estimate
                else:
                    vel_measurement = (
                        measurement[:, 0] - previous_position.squeeze()
                    ) / dt
                    current_x = measurement[0, 0]
                    current_y = measurement[1, 0]
                    current_vx = vel_measurement[0]
                    current_vy = vel_measurement[1]

            # Else, if tracking is lost, rely on Kalman prediction
            else:
                current_x = kalman_predicted_state[0, 0]
                current_y = kalman_predicted_state[1, 0]
                current_vx = kalman_predicted_state[2, 0]
                current_vy = kalman_predicted_state[3, 0]

            # 4. Transform in unit per second and store
            current_unit_x = current_x / pixel_per_x_unit
            current_unit_y = current_y / pixel_per_y_unit
            current_unit_vx = current_vx / pixel_per_x_unit
            current_unit_vy = current_vy / pixel_per_y_unit
            positions[idx_frame + 1, :] = [current_unit_x, current_unit_y]
            velocities[idx_frame, :] = [current_unit_vx, current_unit_vy]

            # 5. Store infos for next iteration
            previous_position = np.array([[[current_x, current_y]]], dtype=np.float32)
            if not use_template_matching:
                previous_gray_frame, current_gray_frame = (
                    current_gray_frame,
                    previous_gray_frame,
                )

        return positions, velocities, box_half_x, box_half_y

    def _initialise_kalman(
        self,
        dt: float,
        initial_point: np.ndarray,
    ) -> Any:
        """
        Utils.
        Initialise all elements needed by _process_remote_camera_feed_glimpses.
        """

        state_dim = 4  # (x, y, vx, vy)
        measurement_dim = 2  # (x, y)

        # Scale based on dt as lot of frames make movement harder to detect
        scaling = dt * 20

        # Transition matrix (F): constant velocity model
        matrix_F = np.array(
            [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]],
            np.float32,
        )

        # Measurement matrix (H): only measure position
        matrix_H = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0]],
            np.float32,
        )

        # Process Noise Covariance (Q): assume noise in velocity only
        noise = (self.video_extractor_cfg.kalman_process_noise_std * scaling) ** 2
        matrix_Q = np.array(
            [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, noise, 0], [0, 0, 0, noise]],
            np.float32,
        )

        # Measurement Noise Covariance (R): nncertainty in the LK measurement
        noise = (self.video_extractor_cfg.kalman_measurement_noise_std * scaling) ** 2
        matrix_R = np.array(
            [
                [noise, 0],
                [0, noise],
            ],
            np.float32,
        )

        # Initial state
        initial_state = np.array(
            [[initial_point[0]], [initial_point[1]], [0.0], [0.0]],
            np.float32,
        )

        # Initial uncertainty covariance
        pos_uncertainty = self.video_extractor_cfg.kalman_measurement_noise_std**2
        vel_uncertainty = (
            self.video_extractor_cfg.kalman_initial_velocity_uncertainty * scaling
        )
        initial_uncertainty = np.array(
            [
                [pos_uncertainty, 0, 0, 0],
                [0, pos_uncertainty, 0, 0],
                [0, 0, vel_uncertainty, 0],
                [0, 0, 0, vel_uncertainty],
            ],
            np.float32,
        )

        # Initialize Kalman Filter
        kalman = cv2.KalmanFilter(state_dim, measurement_dim)
        kalman.transitionMatrix = matrix_F
        kalman.measurementMatrix = matrix_H
        kalman.processNoiseCov = matrix_Q
        kalman.measurementNoiseCov = matrix_R
        kalman.statePost = initial_state
        kalman.errorCovPost = initial_uncertainty

        return kalman

    def _visualise_video_predictions(
        self,
        env_factory: EnvironmentFactory,
        frames: List,
        glimpses: torch.Tensor,
        all_positions: torch.Tensor,
        all_velocities: torch.Tensor,
        pixel_per_x_unit: int,
        pixel_per_y_unit: int,
        all_box_halves: List,
        visualisation_trajectory_file: Optional[str] = None,
        visualisation_trajectory_ground_truth: Optional[torch.Tensor] = None,
        visualisation_frame_file: Optional[str] = None,
        visualisation_video_file: Optional[str] = None,
        visualisation_multiframe_file: Optional[str] = None,
        position_blue: Optional[str] = True,
    ) -> None:
        """
        Utils.
        Print and plot the results of the video predictions.
        """

        # Save the plot of the velocities extracted from the velocity
        if visualisation_trajectory_file is not None:
            num_bodies = glimpses.shape[1]
            plt.figure(figsize=(10, 10))
            for idx_body in range(num_bodies):
                plt.subplot(num_bodies, 1, idx_body + 1)
                infered_velocities = glimpses[:, idx_body]
                plt.plot(infered_velocities, label="Frame-Infered Velocities")
                if visualisation_trajectory_ground_truth is not None:
                    ground_truth_obs = visualisation_trajectory_ground_truth[
                        :, idx_body
                    ]
                    plt.plot(
                        ground_truth_obs,
                        label="Observation Velocities",
                    )
                plt.ylabel("Velocities")
                plt.xlabel("Timesteps")
            plt.legend()
            plt.savefig(visualisation_trajectory_file)
            plt.close()

        # Save the trajectory superposed on the first frame of the video
        if visualisation_frame_file is not None:
            num_bodies = all_positions.shape[1]
            visualisation_frame = frames[0].copy()
            for idx_body in range(num_bodies):
                for time in range(all_positions.shape[0]):
                    current_x = all_positions[time][idx_body][0] * pixel_per_x_unit
                    current_y = all_positions[time][idx_body][1] * pixel_per_y_unit
                    cv2.circle(
                        visualisation_frame,
                        (int(current_x), int(current_y)),
                        5,
                        (102, 178, 255) if position_blue else (32, 32, 32),
                        -1,
                    )
            # Convert RGB to BGR and write
            visualisation_frame_bgr = cv2.cvtColor(
                visualisation_frame, cv2.COLOR_RGB2BGR
            )
            cv2.imwrite(visualisation_frame_file, visualisation_frame_bgr)

        # Save the whole video with the results of the detection superposed
        if visualisation_video_file is not None:

            scale_factor = 1
            num_bodies = all_positions.shape[1]
            fps = max(1, int(1.0 / (env_factory.delta_t * env_factory.action_repeat)))

            # Get frame dimensions from first frame
            height, width = frames[0].shape[:2]

            # Create VideoWriter object
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(
                visualisation_video_file, fourcc, fps, (width, height)
            )

            for time in range(all_velocities.shape[0]):

                # NOTE: to make the code faster, downsample the frame before saving the gif
                if time % env_factory.action_repeat != 0:
                    continue

                current_frame = frames[time].copy()
                status_text = "Vel:"
                for idx_body in range(num_bodies):

                    current_x = all_positions[time][idx_body][0] * pixel_per_x_unit
                    current_y = all_positions[time][idx_body][1] * pixel_per_y_unit
                    current_unit_vx = all_velocities[time][idx_body][0]
                    current_unit_vy = all_velocities[time][idx_body][1]
                    current_vx = current_unit_vx * pixel_per_x_unit
                    current_vy = current_unit_vy * pixel_per_y_unit
                    status_text += f"({current_unit_vx:.2f}, {current_unit_vy:.2f})"

                    # Draw the position as a point
                    cv2.circle(
                        current_frame,
                        (int(current_x), int(current_y)),
                        5,
                        (102, 178, 255) if position_blue else (32, 32, 32),
                        -1,
                    )

                    # Draw the velocity as an arrow
                    end_point = (
                        int(current_x + current_vx * scale_factor),
                        int(current_y + current_vy * scale_factor),
                    )
                    cv2.arrowedLine(
                        current_frame,
                        (int(current_x), int(current_y)),
                        end_point,
                        (0, 0, 255),
                        2,
                        tipLength=0.3,
                    )

                    # Draw the optical flow box as a rectangle
                    top_left = (
                        int(current_x - all_box_halves[idx_body][0]),
                        int(current_y - all_box_halves[idx_body][1]),
                    )
                    bottom_right = (
                        int(current_x + all_box_halves[idx_body][0]),
                        int(current_y + all_box_halves[idx_body][1]),
                    )
                    cv2.rectangle(
                        current_frame,
                        top_left,
                        bottom_right,
                        (255, 0, 0),  # Blue box
                        2,
                    )

                # Display status text
                cv2.putText(
                    current_frame,
                    status_text,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),  # White text color
                    2,
                )

                # Convert RGB to BGR and write to video
                frame_bgr = cv2.cvtColor(current_frame, cv2.COLOR_RGB2BGR)
                out.write(frame_bgr)

            # Release the VideoWriter
            out.release()

        # Save a multiframe visualization showing how the box content varies over time
        if visualisation_multiframe_file is not None:
            num_bodies = all_positions.shape[1]
            num_frames = 4

            # Get indices of equally spaced frames
            total_frames = len(frames)
            frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

            # Use the first frame as the base image
            base_frame = frames[0].copy()
            height, width = base_frame.shape[:2]

            # For each body, extract and paste the box content from each selected frame
            for idx_body in range(num_bodies):
                box_half_x = int(all_box_halves[idx_body][0])
                box_half_y = int(all_box_halves[idx_body][1])

                for i, frame_idx in enumerate(frame_indices):
                    current_frame = frames[frame_idx]

                    # Get the position of the body in this frame
                    current_x = int(
                        all_positions[frame_idx][idx_body][0] * pixel_per_x_unit
                    )
                    current_y = int(
                        all_positions[frame_idx][idx_body][1] * pixel_per_y_unit
                    )

                    # Extract the box content
                    top_left_x = max(0, current_x - box_half_x)
                    top_left_y = max(0, current_y - box_half_y)
                    bottom_right_x = min(width, current_x + box_half_x)
                    bottom_right_y = min(height, current_y + box_half_y)
                    box_content = current_frame[
                        top_left_y:bottom_right_y, top_left_x:bottom_right_x
                    ].copy()

                    # Paste the box content onto the base frame
                    base_frame[top_left_y:bottom_right_y, top_left_x:bottom_right_x] = (
                        box_content
                    )

            # Draw the trajectory on top
            for idx_body in range(num_bodies):
                for time in range(all_positions.shape[0]):
                    current_x = all_positions[time][idx_body][0] * pixel_per_x_unit
                    current_y = all_positions[time][idx_body][1] * pixel_per_y_unit
                    cv2.circle(
                        base_frame,
                        (int(current_x), int(current_y)),
                        5,
                        (102, 178, 255) if position_blue else (32, 32, 32),
                        -1,
                    )

            # Convert RGB to BGR and save
            multiframe_bgr = cv2.cvtColor(base_frame, cv2.COLOR_RGB2BGR)
            cv2.imwrite(visualisation_multiframe_file, multiframe_bgr)

    def _has_none(self, obj: Any) -> bool:
        """Utils. Check if any None in nested list object."""
        if obj is None:
            return True
        if isinstance(obj, list):
            return any(self._has_none(item) for item in obj)
        return False
