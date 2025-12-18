from fractions import Fraction
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

# Import necessary FFT functions
from scipy.fft import fft, fftfreq, ifft

# Ensure all necessary imports from scipy.signal are present
from scipy.signal import butter, correlate, csd, resample_poly, sosfilt, sosfiltfilt
from tensordict import TensorDict
from torchrl.modules import ProbabilisticActor

from watermarking_strategies.base import WatermarkingBase


class Watermarking(WatermarkingBase):
    """
    CoNoCo watermarking.
    MIMO Colored Noise Coherency approach (Robust to Offsets via GCC-PHAT)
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
        self.name = "conoco_gccphat"

        # Core parameters
        self.owner_seed = kwargs["owner_seed"]
        self.policy_frequency = policy_frequency

        # --- Colored Noise Parameters ---
        self.band_min = kwargs.get("band_min", 0.1)
        self.band_max = kwargs.get("band_max", 2.49)
        self.filter_order = kwargs.get("filter_order", 4)

        # --- Synchronization Parameters ---
        self.scale_grid = kwargs.get("scale_grid", 101)
        self.f_pi_lb = policy_frequency * 0.8
        self.f_pi_ub = policy_frequency * 1.2

        # NEW: Maximum time offset (in seconds) to search for synchronization.
        self.max_offset_sec = kwargs.get("max_offset_sec", 30.0)

        # --- Coherency Estimation Parameters ---
        self.csd_window = kwargs.get("csd_window", "boxcar")
        self.csd_nperseg = kwargs.get("csd_nperseg", 256)

        # --- Dimensionality Setup and MIMO Configuration ---
        if action_high is not None:
            self.action_dim = len(np.atleast_1d(action_high))
        else:
            self.action_dim = max(action_vel_index) + 1 if action_vel_index else 0

        self.active_indices_act = action_vel_index
        self.active_indices_obs = observation_vel_index
        self.num_mimo_dims = min(
            len(self.active_indices_act), len(self.active_indices_obs)
        )

        # --- Periodicity Parameter  ---
        # GCC-PHAT requires aperiodic sequences for unique synchronization.
        self.period_length = kwargs.get("period_length", 0)
        if self.period_length > 0:
            print(
                "WARNING: CoNoCo with GCC-PHAT should use aperiodic watermarks (period_length=0)."
            )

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
    # Embedding Generation (Methods remain unchanged from the original prompt)
    # -------------------------------------------------------------------------

    def _build_bpf_normalized(self, Bl, Bh, order, Fs_norm=1.0):
        """Builds BPF normalized to the sampling frequency Fs_norm."""
        Wn = [2 * Bl / Fs_norm, 2 * Bh / Fs_norm]
        # Clipping to prevent numerical instability near 0 and Nyquist
        Wn[0] = max(1e-6, min(0.999, Wn[0]))
        Wn[1] = max(Wn[0] + 1e-5, min(0.999, Wn[1]))

        assert Wn[0] < Wn[1], "Bandpass filter design failed."

        # Using Second-Order Sections (sos) for stability
        return butter(order, Wn, btype="band", output="sos")

    def _generate_colored_sequence_mimo(self, seed, num_calls, num_dims):
        """Generates the unique MIMO Colored Noise watermark key sequences."""
        rng_base = np.random.default_rng(seed + 1)

        gen_len = num_calls if self.period_length == 0 else self.period_length
        W_seq_mimo = np.zeros((num_calls, num_dims))

        # Define the normalized bandwidth for the filter design.
        B_low = self.band_min / self.f_pi_ub
        B_high = self.band_max / self.f_pi_lb

        sos = self._build_bpf_normalized(B_low, B_high, self.filter_order, Fs_norm=1.0)

        if sos is None:
            raise ValueError("Filter design failed during watermark generation.")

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
    # Core functions (Methods remain unchanged from the original prompt)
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
        # Unused
        return None

    def get_action(
        self,
        random_seed: torch.Tensor,
        observation: Any,
        policy_module: ProbabilisticActor,
    ) -> TensorDict:
        """
        Return the next action. (Implementation unchanged from original)
        """

        tensordict = self._get_tensordict(observation=observation)
        loc_scale_output_tensordict = policy_module(tensordict)
        loc = loc_scale_output_tensordict[self.loc_key]
        scale_output = loc_scale_output_tensordict[self.scale_key]

        scale_detached = scale_output.detach()

        # Logic for updating scale_running_avg (unchanged)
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
    # Core Watermarking Logic (Detection - Coherency + GCC-PHAT)
    # -------------------------------------------------------------------------

    def _calculate_coherency(self, x, y, fs, N):
        """Calculates Complex Coherency."""
        nperseg = self.csd_nperseg
        if nperseg > N:
            nperseg = N

        window = self.csd_window

        # Basic protection against excessively short segments
        if nperseg < 4:
            return np.array([]), np.array([])

        try:
            f, Sxx = csd(x, x, fs=fs, nperseg=nperseg, window=window)
            _, Syy = csd(y, y, fs=fs, nperseg=nperseg, window=window)
            f, Sxy = csd(x, y, fs=fs, nperseg=nperseg, window=window)
        except ValueError:
            return np.array([]), np.array([])

        denominator = np.sqrt(np.abs(Sxx) * np.abs(Syy))

        valid = denominator > 1e-9
        coherency = np.zeros_like(Sxy, dtype=complex)
        coherency[valid] = Sxy[valid] / denominator[valid]

        return f, coherency

    def _gcc_phat_curve(self, sig_ref, sig_target, fs, band_min, band_max):
        """
        Calculates the GCC-PHAT curve (Coherent Cross-Correlation).

        Args:
            sig_ref: The longer reference signal (regenerated key).
            sig_target: The shorter target signal (glimpses).
            fs, band_min, band_max: Parameters for band-limiting.

        Returns:
            The GCC-PHAT curve corresponding to the 'valid' correlation lags.
        """
        N_ref = len(sig_ref)
        N_target = len(sig_target)

        if N_ref < N_target:
            return np.array([])

        # FFT size matching the reference signal length
        N_fft = N_ref

        F_ref = fft(sig_ref, n=N_fft)
        # Target is padded implicitly by setting n=N_fft
        F_target = fft(sig_target, n=N_fft)

        # Calculate the Cross-Power Spectrum: FFT(Ref) * conj(FFT(Target))
        CrossSpec = F_ref * np.conj(F_target)

        # Apply the Phase Transform (PHAT) normalization (Whitening - LTI Invariance)
        # Epsilon added for numerical stability.
        PhatTransform = CrossSpec / (np.abs(CrossSpec) + 1e-12)

        # Apply Band-Limiting (Focus synchronization on the secret band)
        freqs = fftfreq(N_fft, 1 / fs)
        mask = (np.abs(freqs) < band_min) | (np.abs(freqs) > band_max)
        PhatTransform[mask] = 0.0

        # Inverse FFT to get the time-domain GCC-PHAT function
        gcc_phat_curve = ifft(PhatTransform, n=N_fft)

        # We use the magnitude (or absolute value of the real part)
        gcc_phat_curve = np.abs(gcc_phat_curve)

        # The search space corresponds to the length of a 'valid' correlation
        search_space_len = N_ref - N_target + 1

        # The peak corresponding to the starting offset 'tau' is found within
        # the first 'search_space_len' elements of the IFFT result.
        valid_curve = gcc_phat_curve[:search_space_len]

        return valid_curve

    def get_watermark_detection(
        self,
        time_glimpses: Any,
        glimpses: Any,
    ) -> float:
        """
        Given a trajectoy of glimpses, returns a detection value.
        Robust to time offsets via GCC-PHAT synchronization.
        """

        # Convert to numpy and use float64 for precision
        glimpses = glimpses.numpy().astype(np.float64)
        if len(glimpses) == 0:
            return 0.0
        N_glimpses = len(glimpses)

        # Calculate observation duration
        glimpses_frequency = self.glimpses_f
        duration_sec = N_glimpses / glimpses_frequency

        # Determine the total duration required, including the offset search space.
        required_watermark_duration_sec = duration_sec + self.max_offset_sec

        # --- Key Regeneration (MIMO Colored Noise) ---

        detection_seed = self.owner_seed

        # Calculate the maximum number of samples needed
        max_samples_needed = int(required_watermark_duration_sec * self.f_pi_ub) + 1

        # Handle potential truncation if required length exceeds max_episode_len
        if max_samples_needed > self.max_episode_len:
            max_samples_needed = self.max_episode_len
            # Recalculate effective duration (conservative estimate)
            required_watermark_duration_sec = self.max_episode_len / self.f_pi_lb

        # Regenerate the sequence
        sequence_W_mimo = (
            self._generate_colored_sequence_mimo(
                detection_seed, max_samples_needed, self.num_mimo_dims
            )
            .numpy()
            .astype(np.float64)
        )

        # --- Detection Logic Setup ---

        scales = np.linspace(self.f_pi_lb, self.f_pi_ub, self.scale_grid)
        best_score = -np.inf
        num_dims_to_process = min(self.num_mimo_dims, glimpses.shape[1])

        # Define the detection band parameters
        nyquist = glimpses_frequency / 2
        band_max_eff = min(self.band_max, nyquist - 1e-6)

        if band_max_eff <= self.band_min:
            return 0.0

        # Stage 1: Frequency Search (Scale 's').
        for s in scales:
            Fs_watermark = s

            # Length checks
            N_watermark_required = int(required_watermark_duration_sec * Fs_watermark)
            if N_watermark_required > len(sequence_W_mimo):
                N_watermark_required = len(sequence_W_mimo)

            # Ensure the required segment is long enough to cover the glimpse duration itself
            if N_watermark_required < int(duration_sec * Fs_watermark):
                continue

            signal_W_base_mimo = sequence_W_mimo[:N_watermark_required, :]

            # Resampling ratio calculation
            ratio = Fraction(glimpses_frequency / Fs_watermark).limit_denominator(1000)
            up = ratio.numerator
            down = ratio.denominator

            # --- Stage 2: Resampling ---
            signal_W_resampled_full = resample_poly(
                signal_W_base_mimo, up, down, axis=0
            )

            N_W_resampled = len(signal_W_resampled_full)

            # Calculate the length of the correlation search space ('valid' mode)
            corr_len = N_W_resampled - N_glimpses + 1
            if corr_len <= 0:
                continue

            # --- Stage 3: Time Synchronization (GCC-PHAT Aggregation) ---

            # Aggregate the GCC-PHAT curves across dimensions to find a robust consensus offset.
            aggregated_ccc = np.zeros(corr_len)
            valid_sync_dims = 0

            for dim_idx in range(num_dims_to_process):
                signal_G_dim = glimpses[:, dim_idx]
                # The reference signal is the extended regenerated key
                signal_W_ref_dim = signal_W_resampled_full[:, dim_idx]

                # Calculate GCC-PHAT curve (LTI-invariant synchronization)
                ccc = self._gcc_phat_curve(
                    signal_W_ref_dim,
                    signal_G_dim,
                    glimpses_frequency,
                    self.band_min,
                    band_max_eff,
                )
                if len(ccc) == corr_len:
                    # Summing the curves enhances the consensus peak
                    aggregated_ccc += ccc
                    valid_sync_dims += 1

            if valid_sync_dims > 0:
                # Find the lag (offset) corresponding to the maximum aggregated CCC
                best_lag_s = np.argmax(aggregated_ccc)
            else:
                continue

            # --- Stage 4: Coherency Calculation (on Aligned Signals) ---

            start_idx = best_lag_s
            end_idx = start_idx + N_glimpses

            # Boundary check (should be guaranteed by corr_len, but included for safety)
            if end_idx > N_W_resampled:
                continue

            score_sum = 0.0
            valid_dims = 0

            for dim_idx in range(num_dims_to_process):
                signal_O = glimpses[:, dim_idx]

                # Extract the aligned segment using the consensus lag
                signal_W_aligned = signal_W_resampled_full[start_idx:end_idx, dim_idx]

                # Calculate Coherency (The standard CoNoCo metric)
                f_axis, coherency = self._calculate_coherency(
                    signal_O, signal_W_aligned, glimpses_frequency, N_glimpses
                )

                if f_axis.size == 0:
                    continue

                # --- Robust Aggregation Strategy ---
                in_band_mask = (f_axis >= self.band_min) & (f_axis <= band_max_eff)

                if np.any(in_band_mask):
                    # Average the MAGNITUDE of the coherency.
                    incoherent_avg_dim = np.mean(np.abs(coherency[in_band_mask]))
                    score_sum += incoherent_avg_dim
                    valid_dims += 1

            # Final Scoring (Maximizing across 's')
            if valid_dims > 0:
                score = score_sum / valid_dims
                if score > best_score:
                    best_score = score

        return float(
            best_score if np.isfinite(best_score) and best_score > 0.0 else 0.0
        )
