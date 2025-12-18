from fractions import Fraction
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy.signal import butter, correlate, csd, resample_poly, sosfilt, sosfiltfilt
from tensordict import TensorDict
from torchrl.modules import ProbabilisticActor

from watermarking_strategies.base import WatermarkingBase


class Watermarking(WatermarkingBase):
    """
    CoNoCo watermarking.
    MIMO Colored Noise Coherency approach (Robust to Offsets via Cross-Correlation)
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
        self.name = "conoco"

        # Core parameters
        self.owner_seed = kwargs["owner_seed"]
        self.policy_frequency = policy_frequency

        # --- Colored Noise Parameters ---
        self.band_min = kwargs.get("band_min", 0.1)
        self.band_max = kwargs.get(
            "band_max", 2.49
        )  # should be <= 1/2 glimpse frequency for maximum detection
        self.filter_order = kwargs.get("filter_order", 4)

        # --- Synchronization Parameters ---
        self.scale_grid = kwargs.get("scale_grid", 101)
        self.f_pi_lb = policy_frequency * 0.8
        self.f_pi_ub = policy_frequency * 1.2

        # --- Coherency Estimation Parameters ---
        self.csd_window = kwargs.get("csd_window", "boxcar")
        self.csd_nperseg = kwargs.get("csd_nperseg", 256)

        # --- Dimensionality Setup and MIMO Configuration ---
        if action_high is not None:
            self.action_dim = len(np.atleast_1d(action_high.cpu()))
        else:
            self.action_dim = max(action_vel_index) + 1 if action_vel_index else 0

        self.active_indices_act = action_vel_index
        self.active_indices_obs = observation_vel_index
        self.num_mimo_dims = min(
            len(self.active_indices_act), len(self.active_indices_obs)
        )

        # --- Periodicity Parameter  ---
        self.period_length = kwargs.get("period_length", 0)

        # --- Testing-only Parameters ---
        # self.sim_offset_start_sec = glimpses_cfg.get("sim_offset_start_sec", 0.0)

        # --- Watermark Sequence Pre-Generation ---
        self.num_policy_calls = 0
        self.max_episode_len = kwargs.get("max_episode_len", 10000)
        self.watermark_sequence = self._generate_colored_sequence_mimo(
            self.owner_seed, self.max_episode_len, self.num_mimo_dims
        )
        # Running average of policy scales to stabilize sampling behaviour
        self.scale_running_avg = None
        self.scale_running_avg_weight = kwargs.get("scale_running_avg_weight", 1.0)

    # -------------------------------------------------------------------------
    # Embedding Generation (Methods remain unchanged, included for completeness)
    # -------------------------------------------------------------------------

    def _build_bpf_normalized(self, Bl, Bh, order, Fs_norm=1.0):
        """Builds BPF normalized to the sampling frequency Fs_norm."""
        Wn = [2 * Bl / Fs_norm, 2 * Bh / Fs_norm]
        # Clipping to prevent numerical instability near 0 and Nyquist
        Wn[0] = max(1e-6, min(0.999, Wn[0]))
        Wn[1] = max(Wn[0] + 1e-5, min(0.999, Wn[1]))

        if Wn[0] >= Wn[1]:
            return None
        try:
            # Using Second-Order Sections (sos) for stability
            return butter(order, Wn, btype="band", output="sos")
        except ValueError:
            return None

    def _generate_colored_sequence_mimo(self, seed, num_calls, num_dims):
        """Generates the unique MIMO Colored Noise watermark key sequences."""
        rng_base = np.random.default_rng(seed + 1)

        gen_len = num_calls if self.period_length == 0 else self.period_length
        W_seq_mimo = np.zeros((num_calls, num_dims))

        # Define the normalized bandwidth for the filter design.
        B_low = self.band_min / self.f_pi_ub
        B_high = self.band_max / self.f_pi_lb

        sos = self._build_bpf_normalized(B_low, B_high, self.filter_order, Fs_norm=1.0)

        # Burn-in period to allow filter transients to settle
        burn_in = 1024

        for dim in range(num_dims):
            # Generate independent sequences using distinct seeds
            dim_seed = rng_base.integers(0, 2**32 - 1)
            rng_w = np.random.default_rng(dim_seed)

            # Generate WGN drive signal
            drive = rng_w.standard_normal(burn_in + gen_len)
            # Apply the bandpass filter
            W_seq = sosfilt(sos, drive)[burn_in:]

            # Ensure normalization (Variance=1)
            std_W = np.std(W_seq)
            if std_W > 1e-12:
                W_seq /= std_W

            # Handle periodicity if required
            if self.period_length > 0:
                num_repeats = (num_calls + self.period_length - 1) // self.period_length
                W_seq = np.tile(W_seq, num_repeats)[:num_calls]

            W_seq_mimo[:, dim] = W_seq

        return torch.tensor(W_seq_mimo, dtype=torch.float32, device=self.device)

    # -------------------------------------------------------------------------
    # Core functions (Methods remain unchanged)
    # -------------------------------------------------------------------------

    def reset(self) -> None:
        """
        Call at the start of each new watermarking episode.
        """
        self.num_policy_calls = 0
        self.scale_running_avg = None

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

        tensordict = self._get_tensordict(observation=observation)
        loc_scale_output_tensordict = policy_module(tensordict)
        loc = loc_scale_output_tensordict[self.loc_key]
        scale_output = loc_scale_output_tensordict[self.scale_key]

        scale_detached = scale_output.detach()

        if (
            self.scale_running_avg is None
            or self.scale_running_avg.shape != scale_detached.shape
        ):
            self.scale_running_avg = scale_detached.clone()
        else:
            if (
                self.scale_running_avg.device != scale_detached.device
                or self.scale_running_avg.dtype != scale_detached.dtype
            ):
                self.scale_running_avg = self.scale_running_avg.to(
                    device=scale_detached.device, dtype=scale_detached.dtype
                )
            self.scale_running_avg = (
                (1.0 - self.scale_running_avg_weight) * self.scale_running_avg
                + self.scale_running_avg_weight * scale_detached
            )

        action_scale = self.scale_running_avg.to(
            device=scale_output.device, dtype=scale_output.dtype
        )

        # Prepare the standard normal sample
        standard_normal_sample = torch.randn_like(loc)
        # Inject the MIMO Colored Noise key
        if self.num_policy_calls < len(self.watermark_sequence):
            key_vector = self.watermark_sequence[self.num_policy_calls].to(loc.device)

            if loc.ndim > 1:
                key_vector = key_vector.unsqueeze(0).expand(loc.shape[0], -1)
            mimo_indices_act = self.active_indices_act[: self.num_mimo_dims]

            standard_normal_sample[..., mimo_indices_act] = key_vector

        self.num_policy_calls += 1
        action = self._sample_tanh_normal(
            standard_normal_sample=standard_normal_sample,
            scale=action_scale,
            loc=loc,
        )
        return self._get_final_tensordict(
            tensordict=tensordict,
            loc_scale_output_tensordict=loc_scale_output_tensordict,
            action=action,
            loc=loc,
            scale=action_scale,
        )

    # -------------------------------------------------------------------------
    # Core Watermarking Logic (Detection - Coherency)
    # -------------------------------------------------------------------------

    def _calculate_coherency(self, x, y, fs, N):
        """Calculates Complex Coherency."""
        nperseg = self.csd_nperseg

        window = self.csd_window
        f, Sxx = csd(x, x, fs=fs, nperseg=nperseg, window=window)
        _, Syy = csd(y, y, fs=fs, nperseg=nperseg, window=window)
        f, Sxy = csd(x, y, fs=fs, nperseg=nperseg, window=window)

        denominator = np.sqrt(np.abs(Sxx) * np.abs(Syy))

        valid = denominator > 1e-9
        coherency = np.zeros_like(Sxy, dtype=complex)
        coherency[valid] = Sxy[valid] / denominator[valid]

        return f, coherency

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
        glimpses = glimpses.cpu().numpy()
        if len(glimpses) == 0:
            return 0.0
        N_glimpses = len(glimpses)

        # Calculate observation duration
        glimpses_frequency = self.glimpses_f
        duration_sec = N_glimpses / glimpses_frequency

        # Determine the total duration required for watermark regeneration
        required_watermark_duration_sec = duration_sec

        # --- Key Regeneration (MIMO Colored Noise) ---

        detection_seed = getattr(self, "detection_seed", self.owner_seed)
        sequence_W_mimo = (
            self._generate_colored_sequence_mimo(
                detection_seed, self.max_episode_len, self.num_mimo_dims
            )
            .cpu()
            .numpy()
            .astype(np.float64)  # Use float64 for precision
        )

        # --- Detection Logic ---

        scales = np.linspace(self.f_pi_lb, self.f_pi_ub, self.scale_grid)
        best_score = -np.inf
        num_dims_to_process = min(self.num_mimo_dims, glimpses.shape[1])

        # Define the detection band parameters
        nyquist = glimpses_frequency / 2
        band_max_eff = min(self.band_max, nyquist - 1e-6)

        # Stage 1: Frequency synchronization (Scale search loop).
        for s in scales:
            Fs_watermark = s

            # (Length calculation and boundary checks remain the same)
            N_watermark_required = int(required_watermark_duration_sec * Fs_watermark)
            if N_watermark_required > len(sequence_W_mimo):
                N_watermark_required = len(sequence_W_mimo)
            N_watermark_segment = int(duration_sec * Fs_watermark)
            if N_watermark_required < N_watermark_segment:
                continue

            signal_W_base_mimo = sequence_W_mimo[:N_watermark_required, :]

            # (Resampling ratio calculation remains the same)
            ratio = Fraction(glimpses_frequency / Fs_watermark).limit_denominator(1000)
            up = ratio.numerator
            down = ratio.denominator

            # --- Stage 2A: Resampling ---
            signal_W_resampled_full_raw = resample_poly(
                signal_W_base_mimo, up, down, axis=0
            )

            # --- Stage 3: Coherency Calculation and Robust Aggregation ---
            # NOTE: We use the ORIGINAL (raw) signals for the final coherency metric.

            score_sum = 0.0
            valid_dims = 0

            for dim_idx in range(num_dims_to_process):
                signal_O = glimpses[:, dim_idx].astype(np.float64)

                # Extract the aligned segment
                start_idx = 0
                end_idx = start_idx + N_glimpses

                signal_W_aligned = signal_W_resampled_full_raw[
                    start_idx:end_idx, dim_idx
                ]

                # Calculate Coherency
                f_axis, coherency = self._calculate_coherency(
                    signal_O, signal_W_aligned, glimpses_frequency, N_glimpses
                )

                # --- Robust Aggregation Strategy ---

                in_band_mask = (f_axis >= self.band_min) & (f_axis <= band_max_eff)

                if np.any(in_band_mask):
                    # Average the MAGNITUDE of the coherency within the band.
                    # This is robust to phase instability.
                    incoherent_avg_dim = np.mean(np.abs(coherency[in_band_mask]))

                    # 2. MIMO Aggregation (Across Dimensions)
                    score_sum += incoherent_avg_dim
                    valid_dims += 1

            # 3. Final Scoring
            if valid_dims > 0:
                score = score_sum / valid_dims
                if score > best_score:
                    best_score = score

        return float(
            best_score if np.isfinite(best_score) and best_score > 0.0 else 0.0
        )
