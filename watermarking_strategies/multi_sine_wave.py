from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from tensordict import TensorDict
from torchrl.modules import ProbabilisticActor

from watermarking_strategies.base import WatermarkingBase


class Watermarking(WatermarkingBase):
    """
    Multi-sine wave watermarking. Generates watermark via direct
    multiple sine waves and detects using vectorized DFT.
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
        self.name = "multi_sine_wave"

        # Specific attributes from kwargs
        self.owner_seed = kwargs["owner_seed"]

        # Watermark lives in frequency band [band_min, band_max] (in the time domain)
        self.band_min = kwargs.get("band_min", 0.7)
        self.band_max = kwargs.get("band_max", 1.1)

        # Hyperparameters for detection and key definition
        self.key_M = kwargs.get("key_M", 12)  # Number of secret lines
        self.scale_grid = kwargs.get("scale_grid", 31)  # Granularity of scale search

        # Policy frequency bounds for scale search
        self.f_pi_lb = policy_frequency * 0.8
        self.f_pi_ub = policy_frequency * 1.2

        # --- Watermark Sequence Pre-Generation ---
        self.num_policy_calls = 0
        self.max_episode_len = kwargs.get("max_episode_len", 10000)

        # Initialize storage for secret keys
        self.B_is = None
        self.signs = None

        self._initialize_watermark_sequence()

    # -------------------------------------------------------------------------
    # Core functions
    # -------------------------------------------------------------------------

    def reset(self) -> None:
        """
        Call at the start of each new watermarking episode.
        """
        self.num_policy_calls = 0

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

        if self.num_policy_calls < len(self.watermark_sequence):
            # Get the sample (assuming it's already on the correct device via the .to() method)
            standard_normal_sample = self.watermark_sequence[self.num_policy_calls]

            if standard_normal_sample.device != loc.device:
                # print("Warning: Watermark device mismatch. Performing explicit move.")
                standard_normal_sample = standard_normal_sample.to(loc.device)

        else:
            # Fallback if the rollout is longer than the pre-generated sequence
            print(
                "WARNING: Exceeded pre-generated watermark sequence length. Falling back to standard noise."
            )
            standard_normal_sample = torch.randn_like(loc)

        self.num_policy_calls += 1

        # Ensure the sample shape is compatible (especially if it was a scalar)
        if (
            standard_normal_sample.ndim == 0
            or standard_normal_sample.shape != loc.shape
        ):
            standard_normal_sample = standard_normal_sample.expand_as(loc)

        # Sample from the TanhNormal action distribution
        action = self._sample_tanh_normal(
            standard_normal_sample=standard_normal_sample,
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
        if len(glimpses) == 0:
            return 0.0

        # Keyed detection via max signed tone energy sum over scale search
        x = glimpses.astype(np.float64)

        # Scale search
        scales = np.linspace(self.f_pi_lb, self.f_pi_ub, self.scale_grid)
        best = -np.inf
        for s in scales:

            # Calculate hypothesized time-domain frequencies
            freqs = s * self.B_is

            # Check if the hypothesized frequencies fall within the defined watermark band
            mask = (freqs >= self.band_min) & (freqs <= self.band_max)

            if np.any(mask):
                energies = self._vectorized_tone_energy(x, self.glimpses_f, freqs[mask])
                # Compute the score using vectorized dot product with the secret signs
                score = np.dot(self.signs[mask], energies)

                # Use abs for max to flip negative matches (robustness feature)
                if abs(score) > best:
                    best = abs(score)

        return float(best if np.isfinite(best) else 0.0)

    # -------------------------------------------------------------------------
    # Utils functions.
    # -------------------------------------------------------------------------

    # --- Initialization Helpers ---

    def _build_secret_lines(self, seed, B_low, B_high, M):
        """Simplified: Directly sample M frequencies and signs randomly."""
        rng = np.random.default_rng(seed)
        # Directly sample M frequencies randomly within the normalized band
        B_is = rng.uniform(B_low, B_high, M)
        # Generate secret signs
        signs = np.where(rng.random(M) < 0.5, -1.0, 1.0)
        return B_is, signs

    def _generate_lines_index_only(self, num_calls, rng_w, B_is, signs):
        """Simplified: Generates the watermark sequence using sinusoid sums."""
        M = len(B_is)
        if M == 0 or num_calls == 0:
            return np.zeros(num_calls)

        # 1. Generate random phases using the provided RNG (essential for Gaussian approximation)
        phases = rng_w.uniform(0, 2 * np.pi, M)

        # 2. Generate the time indices (k)
        k = np.arange(num_calls)

        # 3. Vectorized calculation of the sinusoids:
        # Calculate 2 * pi * B_i * k (M x num_calls matrix). B_i is normalized frequency.
        omega_k = 2 * np.pi * np.outer(B_is, k)

        # Calculate cos(omega_k + phase) and apply secret signs
        signals = np.cos(omega_k + phases[:, np.newaxis])
        signed_signals = signals * signs[:, np.newaxis]

        # Sum across all the lines
        y_sum = np.sum(signed_signals, axis=0)

        # 4. Normalize the resulting sequence to standard deviation 1.0
        std_y = np.std(y_sum)
        return y_sum / std_y

    def _initialize_watermark_sequence(self):
        """Pre-generates the watermark sequence and stores the secret key."""
        rng_w = np.random.default_rng(self.owner_seed)
        # Define the bounds in the normalized frequency domain (index domain)
        B_low = self.band_min / self.f_pi_ub
        B_high = self.band_max / self.f_pi_lb
        self.B_is, self.signs = self._build_secret_lines(
            self.owner_seed, B_low, B_high, self.key_M
        )

        # Generate the sequence using the simplified synthesis method
        w_k_long = self._generate_lines_index_only(
            self.max_episode_len, rng_w, self.B_is, self.signs
        )
        self.watermark_sequence = torch.tensor(
            w_k_long, dtype=torch.float32, device=self.device
        )

    # --- Runtime Methods ---

    def to(self, device: torch.device):
        """Moves the pre-generated watermark sequence to the specified device."""
        self.watermark_sequence = self.watermark_sequence.to(device)
        # Ensure base class tensors (like action_high/low) are also moved if necessary by the framework
        return self

    # --- Detection Methods ---

    def _vectorized_tone_energy(
        self, x: np.ndarray, fs: float, freqs: np.ndarray
    ) -> np.ndarray:
        """
        Calculates the energy of signal x at specific frequencies using vectorized DFT.
        Returns an energy value for each frequency in freqs.
        """
        N = x.shape[0]
        if N < 10:  # Avoid issues with very short glimpses
            return np.zeros_like(freqs)

        n = np.arange(N, dtype=float)

        # Vectorized calculation of the DFT matrix components (W)
        # W shape: (len(freqs), N). np.outer creates the matrix of frequency * time indices.
        W = np.exp(-2j * np.pi * np.outer(freqs, n) / fs)

        # Ensure x is 2D (Time x Channels) for consistency
        if x.ndim == 1:
            x_flat = x[:, np.newaxis]
        else:
            # Flatten potential extra dimensions into channels
            x_flat = x.reshape(N, -1)

        num_channels = x_flat.shape[1]

        # Calculate DFT components via Matrix Multiplication (Y = W @ x_flat)
        # Y shape: (len(freqs), num_channels)
        Y = np.dot(W, x_flat)

        # Sum energy (squared magnitude) across channels
        energy_per_freq = np.sum(Y.real**2 + Y.imag**2, axis=1)

        return energy_per_freq / (N * num_channels)
