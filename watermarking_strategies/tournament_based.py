from math import log
from typing import Any, Dict, List, Tuple

import torch
from tensordict import TensorDict
from torchrl.modules import ProbabilisticActor

from watermarking_strategies.base import WatermarkingBase


class Watermarking(WatermarkingBase):
    """
    Tournament-Based Watermarking. Synthid-inspired.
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
        self.name = "tournament_based"

        # Get number of layers
        self.num_layers = kwargs["num_layers"]
        self.num_samples = 2 ** (self.num_layers)

        # Get the g functions
        self.g_functions_family = kwargs["g_functions_family"]
        self.g_functions_args = kwargs["g_functions_args"]
        self.owner_seed = kwargs["owner_seed"]
        assert (
            self.g_functions_family in g_function_mapping.keys()
        ), "!!!ERROR!!! Invalid g-functions family."

        self.g_functions = g_function_mapping[self.g_functions_family](
            owner_seed=self.owner_seed,
            num_layers=self.num_layers,
            **self.g_functions_args,
        )

    # -------------------------------------------------------------------------
    # Core functions
    # -------------------------------------------------------------------------

    def reset(self) -> None:
        """
        Call at the start of each new watermarking episode.
        """
        # Unused
        return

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

        # Ensure the type of observation is correct
        observation = self._get_observation(observation=observation)

        # Get only the velocity dimension if necessary
        if len(observation.shape) == 1 and observation.shape[0] > len(
            self.observation_vel_index
        ):
            observation = observation[self.observation_vel_index]
        elif observation.shape[-1] > len(self.observation_vel_index):
            observation = observation[..., self.observation_vel_index]

        # Random seed is the norm of the velocities in the observation
        return torch.linalg.norm(observation)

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

        # Sample num_samples actions from the distribution
        standard_normal_samples = torch.randn(
            (1, self.num_samples, loc.shape[-1]), device=self.device
        )
        action_candidates = self._sample_tanh_normal(
            standard_normal_sample=standard_normal_samples,
            scale=scale,
            loc=loc,
        )
        action_candidates = action_candidates.squeeze(axis=0)

        # Apply tounrnament selection
        action = self._apply_tournament(
            action_candidates=action_candidates,
            random_seed=random_seed,
        )

        # Ensure dimensions match the rest of the tensordict
        if loc.dim() == 1:
            action = action.squeeze(axis=0)
        else:
            target_shape = loc.shape[:-1] + (-1,)
            while action.dim() < loc.dim():
                action = action.unsqueeze(axis=-2)
            action = action.expand(target_shape)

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

        # Store the total score of the trajectory
        total_score = 0.0

        # Go through each glimpse
        random_seeds = []
        for step in range(glimpses.shape[0]):

            glimpse = glimpses[step]

            # Use observation glimpse to get the random key
            random_seed = self.get_random_seed(observation=glimpse)
            random_seeds.append(random_seed)

            # Get the corresponding score
            score = 0.0
            for layer in range(self.num_layers):
                score += float(
                    self.g_functions.get_g_function(
                        actions=glimpse,
                        random_seed=random_seed,
                        layer=layer,
                    )
                )

            # Add to the total score
            total_score += score

        # Return the average score to get something agnostic to the length
        return total_score / glimpses.shape[0]

    # -------------------------------------------------------------------------
    # Utils functions.
    # -------------------------------------------------------------------------

    def _apply_tournament(
        self,
        action_candidates: torch.Tensor,
        random_seed: torch.Tensor,
    ) -> torch.Tensor:
        """
        Utils.
        Apply the tournament selection to a set of action candidates.
        Args:
            action_candidates: the candidates to apply the tournament to.
            random_seed: required to shape the g-function to the context.
        Returns:
            the final selected action.
        """

        # Initialise active indices
        indices = torch.arange(action_candidates.shape[0])

        for layer in range(self.num_layers):

            # 1. Compute the g-value of all remaining candidates
            current_candidates = action_candidates[indices]
            g_values = self.g_functions.get_g_function(
                actions=current_candidates,
                random_seed=random_seed,
                layer=layer,
            )

            # 2. Shuffle and reshape in pairs
            shuffled_indices = torch.randperm(len(indices), device=self.device)
            shuffled_g_values_pairs = g_values[shuffled_indices].view(
                len(indices) // 2, 2
            )

            # 3. Compute the winners
            winners_indices = torch.argmax(shuffled_g_values_pairs, dim=1)

            # 4. Update the indices
            winner_shuffled_indices = (
                torch.arange(len(indices) // 2) * 2 + winners_indices
            )
            indices = indices[shuffled_indices[winner_shuffled_indices]]

        # Return the winning action
        return action_candidates[indices]


class GaussianSinusoidSampled:
    """
    Implement Gaussian g-function, with mean and std determined
    by smooth functions defined as sum of sinusoids.
    """

    def __init__(self, owner_seed: int, num_layers: int, **args):

        self.owner_seed = owner_seed
        self.num_layers = num_layers

        # Specific parameters
        self.n_waves = args.get("gaussian_sinusoid_sampled_waves", 12)

        # Initialise parameters using torch generator (deterministic with seed)
        g = torch.Generator().manual_seed(self.owner_seed)

        self.freqs = torch.stack(
            [
                torch.empty(self.n_waves).uniform_(1.0, 5.0, generator=g)
                for _ in range(self.num_layers)
            ]
        )

        self.phases = torch.stack(
            [
                torch.empty(self.n_waves).uniform_(0, 2 * torch.pi, generator=g)
                for _ in range(self.num_layers)
            ]
        )

        self.amps = torch.stack(
            [
                torch.empty(self.n_waves).normal_(0.0, 1.0, generator=g)
                for _ in range(self.num_layers)
            ]
        )

    def get_g_function(
        self,
        actions: torch.Tensor,
        random_seed: torch.Tensor,
        layer: int,
    ) -> torch.Tensor:
        """
        Args:
            actions: the input actions to compute g-value for.
            random_seed: the current random seed giving the context.
            layer: the layer of the tournament.
        Returns:
            the g-value for these actions, context and layer.
        """

        # Determine mu and sigma based on the random seed
        mu = self._get_smooth(random_seed, layer)
        sigma = self._get_smooth(random_seed + 0.5, layer)

        # Scale them to desired range
        mu = 0.5 + 0.5 * torch.sin(mu)  # [0, 1]
        sigma = 0.05 + 0.25 * (0.5 + 0.5 * torch.sin(sigma))  # [0.05, 0.3]

        # Normalized Gaussian bell curve
        values = (1.0 / (sigma * (2.0 * torch.pi) ** 0.5)) * torch.exp(
            -0.5 * ((actions - mu) / sigma) ** 2
        )

        # Return the average over action dimensions
        return torch.sum(values, axis=-1)

    def _get_smooth(self, random_seed: torch.Tensor, layer: int) -> torch.Tensor:

        # Lot of random seed values are really close to 0, spread them using log
        random_seed = log(random_seed + 1e-8) + 10

        # Apply sinusoidal mixture
        return torch.sum(
            self.amps[layer]
            * torch.sin(
                2 * torch.pi * self.freqs[layer] * random_seed + self.phases[layer]
            )
        )


g_function_mapping = {
    "smooth_sampled_gaussian": GaussianSinusoidSampled,
}
