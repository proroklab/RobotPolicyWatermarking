from copy import deepcopy
from typing import Any

from tensordict import TensorDict
from tensordict.nn import set_composite_lp_aggregate
from torch import nn

set_composite_lp_aggregate(False).set()


class WatermarkedPolicy(nn.Module):
    """
    Class to wrap a policy with a watermarking within a nn.Module.
    """

    def __init__(
        self,
        policy_module: nn.Module,
        watermarking: Any,
        num_workers: int,
        apply_watermarking: int,
    ) -> None:

        super().__init__()

        self.num_workers = num_workers
        self.apply_watermarking = apply_watermarking

        # Create one watermarking per worker, use deepcopy to avoid cross-contamination
        if apply_watermarking:
            self.watermarkings = [
                deepcopy(watermarking) for _ in range(self.num_workers)
            ]
        else:
            self.watermarkings = None  # Save time and RAM

        # Register modules, use deepcopy to avoid cross-contamination
        self.policy_module = deepcopy(policy_module)
        if isinstance(self.policy_module, nn.Module):
            self.add_module("policy_module", self.policy_module)

    def forward(self, tensordict: TensorDict) -> TensorDict:
        """
        Main method, wrap the forward of the policy to add the watermarking.
        """

        if not self.apply_watermarking:
            return self.policy_module(tensordict)

        # Ensure tensordict is not modified in-place
        out_tensordict = tensordict.clone()

        # Apply each watermarking indepently to avoid cross-contamination
        for i in range(self.num_workers):

            observation = out_tensordict[i]

            # Get the watermarking random seed
            random_seed = self.watermarkings[i].get_random_seed(
                observation=observation,
            )

            # Use the watermarking to choose the final action
            out_tensordict[i] = self.watermarkings[i].get_action(
                random_seed=random_seed,
                observation=observation,
                policy_module=self.policy_module,
            )

        return out_tensordict
