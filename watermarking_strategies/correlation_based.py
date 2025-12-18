from math import ceil
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.signal import correlate
from tensordict import TensorDict
from torchrl.modules import ProbabilisticActor

from watermarking_strategies.base import WatermarkingBase


class Watermarking(WatermarkingBase):
    """
    Correlation-Based Watermarking.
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
        glimpses_cfg: Dict,
        device: torch.device,
        environment_device: torch.device,
        no_warning: bool = False,
        **kwargs,
    ):
        """
        Args:
            kwargs contain some attributes specific to this strategy.
        """

        super().__init__(
            action_high=action_high,
            action_low=action_low,
            observation_key=observation_key,
            action_key=action_key,
            loc_key=loc_key,
            scale_key=scale_key,
            observation_vel_index=observation_vel_index,
            action_vel_index=action_vel_index,
            policy_frequency=policy_frequency,
            glimpses_cfg=glimpses_cfg,
            device=device,
            environment_device=environment_device,
            no_warning=no_warning,
        )
        self.name = "correlation_based"

        # Specific attributes
        self.owner_seed = kwargs["owner_seed"]
        self.candidates_f_min = 0.8 * policy_frequency  # kwargs["candidates_f_min"]
        self.candidates_f_max = 1.2 * policy_frequency  # kwargs["candidates_f_max"]
        self.candidates_f = np.arange(self.candidates_f_min, self.candidates_f_max, 1)
        self.number_repetition = kwargs["number_repetition"]

        # Mersenne Twister pseudo-random number generator
        self.rng_w = np.random.RandomState(self.owner_seed)

        # Counter
        self.repetition = 0
        self.standard_normal_sample = None

    # -------------------------------------------------------------------------
    # Core functions
    # -------------------------------------------------------------------------

    def reset(self) -> None:
        """
        Call at the start of each new watermarking episode.
        """
        self.repetition = 0
        self.standard_normal_sample = None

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
        # Unused
        return None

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

        # Create a tensordict to be able to call get_action with it
        tensordict = self._get_tensordict(observation=observation)

        # Get the loc and scale of the action distribution
        loc_scale_output_tensordict = policy_module(tensordict)
        loc = loc_scale_output_tensordict[self.loc_key]
        scale = loc_scale_output_tensordict[self.scale_key]

        # Sample from the pseudo-random number generator
        if (
            self.standard_normal_sample is None
            or self.repetition == self.number_repetition
        ):
            self.standard_normal_sample = self.rng_w.randn()
            self.repetition = 0
        else:
            self.repetition += 1

        # Sample from the TanhNormal action distribution
        action = self._sample_tanh_normal(
            standard_normal_sample=self.standard_normal_sample,
            scale=scale,
            loc=loc,
        )

        # Return final tensordict
        return self._get_final_tensordict(
            tensordict=tensordict,
            loc_scale_output_tensordict=loc_scale_output_tensordict,
            action=action,
            loc=loc,
            scale=scale,
        )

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

        # Convert to numpy
        glimpses = glimpses.numpy()
        time_glimpses = time_glimpses.numpy()

        # Filter the glimpses using a centered rolling mean
        safe_window_size = ceil(self.glimpses_f / np.min(self.candidates_f)) * 2
        filtered_glimpses = np.zeros_like(glimpses)
        for i in range(glimpses.shape[1]):
            glimpses_pd = pd.Series(glimpses[:, i])
            filtered_glimpses[:, i] = (
                (
                    glimpses_pd
                    - glimpses_pd.rolling(
                        window=safe_window_size, min_periods=1, center=True
                    ).mean()
                )
                .fillna(0)
                .values
            )

        # Instantiate a new pseudo-random number generator
        rng = np.random.RandomState(self.owner_seed)

        # Build the base watermarking sequence
        duration = time_glimpses[-1] - time_glimpses[0]
        max_steps = ceil(np.max(self.candidates_f) * duration) + 2
        base_sequence = rng.randn(max_steps // self.number_repetition)
        base_sequence = np.repeat(base_sequence, self.number_repetition, axis=0)

        # Find the most accurate candidate_f
        max_corr_found = -np.inf
        for candidate_f in self.candidates_f:

            # Get the glimpses sequence that would correspond to this frequency
            num_calls_c = ceil(duration * candidate_f) + 2
            upsampled_sequence = self._create_upsampled_sequence(
                sequence=base_sequence[:num_calls_c],
                low_freq=candidate_f,
                high_freq=self.glimpses_f,
                duration=duration,
            )

            # Skip if filtered_glimpses is longer than upsampled_sequence
            if filtered_glimpses.shape[0] > upsampled_sequence.shape[0]:
                print(
                    f"!!!WARNING!!! Filtered glimpses longer than upsampled sequence for candidate freq {candidate_f}. Continuing"
                )
                continue

            # Calculate standard deviations for each action dimension
            s_std = np.std(filtered_glimpses, axis=0, keepdims=True)
            t_std = np.std(upsampled_sequence)

            # Avoid division by 0
            if np.any(s_std < 1e-6) or t_std < 1e-6:
                print(
                    f"!!!WARNING!!! STD of filtered glimpses or upsampled sequence too small for candidate freq {candidate_f}. Continuing."
                )
                continue

            # Normalize the signals
            s_norm = (
                filtered_glimpses - np.mean(filtered_glimpses, axis=0, keepdims=True)
            ) / s_std
            t_norm = (upsampled_sequence - np.mean(upsampled_sequence)) / t_std

            # Compute the correlation for each action dimension
            corr_all = 0
            for i in range(glimpses.shape[1]):
                correlation = correlate(t_norm, s_norm[:, i], mode="full", method="fft")

                # Normalize the peak correlation by the signal length to make the score robust to duration
                corr = np.max(np.abs(correlation)) / s_norm.shape[0]

                # TODO
                # Currently use the average over all action dimensions for robustness
                corr_all += corr

            corr_all = corr_all / glimpses.shape[1]
            max_corr_found = max(max_corr_found, corr_all)

        # Finally return detection
        detection = max_corr_found if max_corr_found != -np.inf else 0.0
        return detection

    # -------------------------------------------------------------------------
    # Utils functions.
    # -------------------------------------------------------------------------

    def _create_upsampled_sequence(
        self,
        sequence: np.ndarray,
        low_freq: float,
        high_freq: float,
        duration: float,
    ) -> np.ndarray:
        """
        Take a low-frequency data sequence and upsamples it to a
        higher frequency using a zero-order hold (forward-fill) method.
        Any time points in the higher-frequency series that occur before the
        first value of the low-frequency sequence will be filled with zeros.

        Args:
            sequence: The low-frequency data sequence to upsample.
            low_freq: frequency of the low-frequency data.
            high_freq: target higher frequency for the upsampled sequence.
            duration: total duratio over which to create the upsampled.
        Returns:
            The upsampled sequence.
        """
        # Timestamps for the low-frequency sequence
        low_freq_times = np.arange(len(sequence)) / low_freq

        # Timestamps for the high-frequency sequence
        high_freq_times = np.arange(ceil(duration * high_freq) + 2) / high_freq

        # Create a pandas Series at the low policy frequency
        low_freq_series = pd.Series(sequence, index=low_freq_times)

        # Reindex to the high glimpse frequency, forward-filling values (zero-order hold)
        high_freq_index = pd.Index(high_freq_times, name="time")
        upsampled_series = low_freq_series.reindex(
            high_freq_index, method="ffill"
        ).fillna(0)

        return upsampled_series.values
