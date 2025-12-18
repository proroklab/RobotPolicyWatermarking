import os
import random
import sys
import time
from importlib.util import module_from_spec, spec_from_file_location
from typing import Any

import hydra
import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

# Attemp to improve shared memory cleaning to reduce usage on Linux
if sys.platform == "linux":
    mp.set_sharing_strategy("file_system")
    print("!!!WARNING!!! Using 'file_system' multiprocessing sharing strategy.")

from watermark_analysis.analysis_episodes import analysis_episodes, plot_episodes
from watermark_analysis.analysis_glimpses import analysis_glimpses, plot_glimpses
from watermark_analysis.analysis_length import analysis_length, plot_length
from watermark_analysis.analysis_sensitivity import (
    analysis_sensitivity,
    plot_sensitivity,
)
from watermark_analysis.load_ratio import load_with_glimpses_config


@hydra.main(
    version_base=None, config_path="config_watermark_policy", config_name="config"
)
def main(cfg: DictConfig):

    assert (
        not cfg.remote_motion_capture_glimpses
    ), "!!!ERROR!!! Remote Motion Capture Glimpses can only be used within RoboMaster pipeline and are not defined in simulation."

    print("\nInitialising Watermarking evaluation.")
    start_t = time.time()

    # Save the hydra config
    save_dir = HydraConfig.get().run.dir
    with open(os.path.join(save_dir, "config.yaml"), "w") as f:
        f.write(OmegaConf.to_yaml(cfg))

    # Set devices
    print(f"\nUsing device: {cfg.device} for models.")
    print(f"Using environment_device: {cfg.environment_device} for environments.")
    device = torch.device(cfg.device)
    environment_device = torch.device(cfg.environment_device)

    # Load the watermarking strategy
    name = cfg.watermark.name
    if not name.endswith(".py"):
        name += ".py"
    name = os.path.join("watermarking_strategies/", name)
    print(f"-> Using watermarking strategy in {name}.")
    spec = spec_from_file_location("", name)
    assert (
        spec is not None and spec.loader is not None
    ), f"!!!ERROR!!! Could not load watermarking from {name}."
    watermarking_module = module_from_spec(spec)
    spec.loader.exec_module(watermarking_module)

    # If performing any of the analysis that use the glimpse as such
    if (
        cfg.analysis_episodes.perform_analysis
        or cfg.analysis_length.perform_analysis
        or cfg.analysis_sensitivity.perform_analysis
    ):

        # Load environment and policy with the default glimpse config
        env_factory, policy_module, loaded_model_folder = load_with_glimpses_config(
            model_folder=cfg.model_folder,
            glimpses_cfg=cfg.glimpses,
            device=device,
        )
        env = env_factory.get_visualisation_environment(
            environment_device=environment_device,
            norm_load=True,
            norm_file=os.path.join(loaded_model_folder, "observation_norm.pt"),
        )

        # Create the watermarking module with the default glimpse config
        watermarking = watermarking_module.Watermarking(
            action_high=env_factory.action_spec(env).space.high,
            action_low=env_factory.action_spec(env).space.low,
            observation_key=env_factory.observation_key,
            action_key=env_factory.action_key,
            loc_key=env_factory.loc_key,
            scale_key=env_factory.scale_key,
            observation_vel_index=env_factory.observation_velocities_index,
            action_vel_index=env_factory.action_velocities_index,
            policy_frequency=env_factory.policy_frequency,
            glimpses_cfg=cfg.glimpses,
            device=device,
            environment_device=environment_device,
            **cfg.watermark.args,
        )

    print(f"\nDone with initialisation in {time.time() - start_t}.")

    # 1. Performing analysis of episodes
    if cfg.analysis_episodes.perform_analysis:
        if cfg.ground_truth_actions_glimpses:
            main_analysis_episodes(
                cfg=cfg,
                save_dir=save_dir,
                env_factory=env_factory,
                num_workers=cfg.num_workers,
                loaded_model_folder=loaded_model_folder,
                policy_module=policy_module,
                watermarking=watermarking,
                device=device,
                environment_device=environment_device,
                use_ground_truth_actions_glimpses=True,
            )
        if cfg.onboard_sensors_glimpses:
            main_analysis_episodes(
                cfg=cfg,
                save_dir=save_dir,
                env_factory=env_factory,
                num_workers=cfg.num_workers,
                loaded_model_folder=loaded_model_folder,
                policy_module=policy_module,
                watermarking=watermarking,
                device=device,
                environment_device=environment_device,
                use_onboard_sensors_glimpses=True,
            )
        if cfg.remote_camera_feed_glimpses:
            main_analysis_episodes(
                cfg=cfg,
                save_dir=save_dir,
                env_factory=env_factory,
                num_workers=cfg.num_workers,
                loaded_model_folder=loaded_model_folder,
                policy_module=policy_module,
                watermarking=watermarking,
                device=device,
                environment_device=environment_device,
                use_remote_camera_feed_glimpses=True,
            )

    # 2. Performing analysis of length
    if cfg.analysis_length.perform_analysis:
        if cfg.ground_truth_actions_glimpses:
            main_analysis_length(
                cfg=cfg,
                save_dir=save_dir,
                env_factory=env_factory,
                num_workers=cfg.num_workers,
                loaded_model_folder=loaded_model_folder,
                policy_module=policy_module,
                watermarking=watermarking,
                device=device,
                environment_device=environment_device,
                use_ground_truth_actions_glimpses=True,
            )
        if cfg.onboard_sensors_glimpses:
            main_analysis_length(
                cfg=cfg,
                save_dir=save_dir,
                env_factory=env_factory,
                num_workers=cfg.num_workers,
                loaded_model_folder=loaded_model_folder,
                policy_module=policy_module,
                watermarking=watermarking,
                device=device,
                environment_device=environment_device,
                use_onboard_sensors_glimpses=True,
            )
        if cfg.remote_camera_feed_glimpses:
            main_analysis_length(
                cfg=cfg,
                save_dir=save_dir,
                env_factory=env_factory,
                num_workers=cfg.num_workers,
                loaded_model_folder=loaded_model_folder,
                policy_module=policy_module,
                watermarking=watermarking,
                device=device,
                environment_device=environment_device,
                use_remote_camera_feed_glimpses=True,
            )

    # 3. Performing analysis of sensitivity
    if cfg.analysis_sensitivity.perform_analysis:
        if cfg.ground_truth_actions_glimpses:
            main_analysis_sensitivity(
                cfg=cfg,
                save_dir=save_dir,
                env_factory=env_factory,
                num_workers=cfg.num_workers,
                loaded_model_folder=loaded_model_folder,
                policy_module=policy_module,
                watermarking_module=watermarking_module,
                device=device,
                environment_device=environment_device,
                use_ground_truth_actions_glimpses=True,
            )
        if cfg.onboard_sensors_glimpses:
            main_analysis_sensitivity(
                cfg=cfg,
                save_dir=save_dir,
                env_factory=env_factory,
                num_workers=cfg.num_workers,
                loaded_model_folder=loaded_model_folder,
                policy_module=policy_module,
                watermarking_module=watermarking_module,
                device=device,
                environment_device=environment_device,
                use_onboard_sensors_glimpses=True,
            )
        if cfg.remote_camera_feed_glimpses:
            main_analysis_sensitivity(
                cfg=cfg,
                save_dir=save_dir,
                env_factory=env_factory,
                num_workers=cfg.num_workers,
                loaded_model_folder=loaded_model_folder,
                policy_module=policy_module,
                watermarking_module=watermarking_module,
                device=device,
                environment_device=environment_device,
                use_remote_camera_feed_glimpses=True,
            )

    # 4. Performing analysis of glimpses
    if cfg.analysis_glimpses.perform_analysis:
        if cfg.ground_truth_actions_glimpses:
            main_analysis_glimpses(
                cfg=cfg,
                save_dir=save_dir,
                num_workers=cfg.num_workers,
                watermarking_module=watermarking_module,
                device=device,
                environment_device=environment_device,
                use_ground_truth_actions_glimpses=True,
            )
        if cfg.onboard_sensors_glimpses:
            main_analysis_glimpses(
                cfg=cfg,
                save_dir=save_dir,
                num_workers=cfg.num_workers,
                watermarking_module=watermarking_module,
                device=device,
                environment_device=environment_device,
                use_onboard_sensors_glimpses=True,
            )
        if cfg.remote_camera_feed_glimpses:
            main_analysis_glimpses(
                cfg=cfg,
                save_dir=save_dir,
                num_workers=cfg.num_workers,
                watermarking_module=watermarking_module,
                device=device,
                environment_device=environment_device,
                use_remote_camera_feed_glimpses=True,
            )


def main_analysis_episodes(
    cfg: DictConfig,
    save_dir: str,
    env_factory: Any,
    num_workers: int,
    loaded_model_folder: str,
    policy_module: Any,
    watermarking: Any,
    device: torch.device,
    environment_device: torch.device,
    use_ground_truth_actions_glimpses: bool = False,
    use_onboard_sensors_glimpses: bool = False,
    use_remote_camera_feed_glimpses: bool = False,
) -> None:

    # Create a sub-folder for the results
    start_t = time.time()
    if use_ground_truth_actions_glimpses:
        print("\nStarting the episodes analysis for ground_truth_actions_glimpses.")
        name = "analysis_episodes_ground_truth_actions_glimpses"
    elif use_onboard_sensors_glimpses:
        print("\nStarting the episodes analysis for onboard_sensors_glimpses.")
        name = "analysis_episodes_onboard_sensors_glimpses"
    elif use_remote_camera_feed_glimpses:
        print("\nStarting the episodes analysis for remote_camera_feed_glimpses.")
        name = "analysis_episodes_remote_camera_feed_glimpses"
    else:
        assert 0, "\n!!!ERROR!!! No valid glimpse."
    sub_save_dir = os.path.join(save_dir, name)
    if not os.path.exists(sub_save_dir):
        os.mkdir(sub_save_dir)

    # Set the environment random seed if required
    if cfg.analysis_episodes.same_seed_without_watermarking:
        env_random_seed = random.randint(0, 10000000)
        np.random.seed(env_random_seed)
        torch.manual_seed(env_random_seed)

    # Perform rollouts WITH the watermarking
    print("-> Starting watermarked evaluations.")
    sub_start_t = time.time()
    metrics, glimpses_metrics = analysis_episodes(
        num_replications=cfg.analysis_episodes.num_replications,
        length=cfg.analysis_episodes.length,
        use_realistic_reset=cfg.analysis_episodes.use_realistic_reset,
        save_dir=sub_save_dir,
        save_gif=cfg.analysis_episodes.save_gif,
        env_factory=env_factory,
        num_workers=num_workers,
        loaded_model_folder=loaded_model_folder,
        policy_module=policy_module,
        watermarking=watermarking,
        watermark_name=cfg.watermark.name,
        device=device,
        environment_device=environment_device,
        apply_watermarking=True,
        use_ground_truth_actions_glimpses=use_ground_truth_actions_glimpses,
        use_onboard_sensors_glimpses=use_onboard_sensors_glimpses,
        use_remote_camera_feed_glimpses=use_remote_camera_feed_glimpses,
    )
    print(f"-> Done with watermarked in {time.time() - sub_start_t}.")

    # Re-set the same environment random seed before non-watermarked
    if cfg.analysis_episodes.same_seed_without_watermarking:
        np.random.seed(env_random_seed)
        torch.manual_seed(env_random_seed)

    # Perform rollouts WITHOUT the watermarking
    if cfg.analysis_episodes.run_without_watermarking:
        print("-> Starting NON-watermarked evaluations.")
        sub_start_t = time.time()
        no_w_metrics, no_w_glimpses_metrics = analysis_episodes(
            num_replications=cfg.analysis_episodes.num_replications,
            length=cfg.analysis_episodes.length,
            use_realistic_reset=cfg.analysis_episodes.use_realistic_reset,
            save_dir=sub_save_dir,
            save_gif=cfg.analysis_episodes.save_gif,
            env_factory=env_factory,
            num_workers=num_workers,
            loaded_model_folder=loaded_model_folder,
            policy_module=policy_module,
            watermarking=watermarking,
            watermark_name=cfg.watermark.name,
            device=device,
            environment_device=environment_device,
            apply_watermarking=False,
            use_ground_truth_actions_glimpses=use_ground_truth_actions_glimpses,
            use_onboard_sensors_glimpses=use_onboard_sensors_glimpses,
            use_remote_camera_feed_glimpses=use_remote_camera_feed_glimpses,
        )
        metrics = pd.concat([metrics, no_w_metrics], ignore_index=True)
        glimpses_metrics = pd.concat(
            [glimpses_metrics, no_w_glimpses_metrics], ignore_index=True
        )
        print(f"-> Done with NON-watermarked in {time.time() - sub_start_t}.")

    print("-> Starting analysis and saving.")
    sub_start_t = time.time()

    # Save metrics
    metrics.to_csv(f"{sub_save_dir}/episodes_metrics.csv", index=None)
    glimpses_metrics.to_csv(f"{sub_save_dir}/episodes_glimpses_metrics.csv", index=None)
    plot_episodes(
        metrics=metrics,
        glimpses_metrics=glimpses_metrics,
        save_dir=sub_save_dir,
    )

    print(f"-> Done with analysis and saving in {time.time() - sub_start_t}.")
    print(f"\nDone with the episodes analysis in {time.time() - start_t}.")


def main_analysis_length(
    cfg: DictConfig,
    save_dir: str,
    env_factory: Any,
    num_workers: int,
    loaded_model_folder: str,
    policy_module: Any,
    watermarking: Any,
    device: torch.device,
    environment_device: torch.device,
    use_ground_truth_actions_glimpses: bool = False,
    use_onboard_sensors_glimpses: bool = False,
    use_remote_camera_feed_glimpses: bool = False,
) -> None:

    # Create a sub-folder for the results
    start_t = time.time()
    if use_ground_truth_actions_glimpses:
        print("\nStarting the length analysis for ground_truth_actions_glimpses.")
        name = "analysis_length_ground_truth_actions_glimpses"
    elif use_onboard_sensors_glimpses:
        print("\nStarting the length analysis for onboard_sensors_glimpses.")
        name = "analysis_length_onboard_sensors_glimpses"
    elif use_remote_camera_feed_glimpses:
        print("\nStarting the length analysis for remote_camera_feed_glimpses.")
        name = "analysis_length_remote_camera_feed_glimpses"
    else:
        assert 0, "\n!!!ERROR!!! No valid glimpse."
    sub_save_dir = os.path.join(save_dir, name)
    if not os.path.exists(sub_save_dir):
        os.mkdir(sub_save_dir)

    # Set the environment random seed if required
    if cfg.analysis_length.same_seed_without_watermarking:
        env_random_seed = random.randint(0, 10000000)
        np.random.seed(env_random_seed)
        torch.manual_seed(env_random_seed)

    # Perform rollouts WITH the watermarking
    print("-> Starting watermarked evaluations.")
    sub_start_t = time.time()
    metrics, glimpses_metrics = analysis_length(
        num_replications=cfg.analysis_length.num_replications,
        use_realistic_reset=cfg.analysis_length.use_realistic_reset,
        save_dir=sub_save_dir,
        save_gif=cfg.analysis_length.save_gif,
        min_length=cfg.analysis_length.min_length,
        max_length=cfg.analysis_length.max_length,
        number_intermediate_length=cfg.analysis_length.number_intermediate_length,
        env_factory=env_factory,
        num_workers=num_workers,
        loaded_model_folder=loaded_model_folder,
        policy_module=policy_module,
        watermarking=watermarking,
        watermark_name=cfg.watermark.name,
        device=device,
        environment_device=environment_device,
        apply_watermarking=True,
        use_ground_truth_actions_glimpses=use_ground_truth_actions_glimpses,
        use_onboard_sensors_glimpses=use_onboard_sensors_glimpses,
        use_remote_camera_feed_glimpses=use_remote_camera_feed_glimpses,
    )
    print(f"-> Done with watermarked in {time.time() - sub_start_t}.")

    # Re-set the same environment random seed before non-watermarked
    if cfg.analysis_length.same_seed_without_watermarking:
        np.random.seed(env_random_seed)
        torch.manual_seed(env_random_seed)

    # Perform rollouts WITHOUT the watermarking
    if cfg.analysis_length.run_without_watermarking:
        print("-> Starting NON-watermarked evaluations.")
        sub_start_t = time.time()
        no_w_metrics, no_w_glimpses_metrics = analysis_length(
            num_replications=cfg.analysis_length.num_replications,
            use_realistic_reset=cfg.analysis_length.use_realistic_reset,
            save_dir=sub_save_dir,
            save_gif=cfg.analysis_length.save_gif,
            min_length=cfg.analysis_length.min_length,
            max_length=cfg.analysis_length.max_length,
            number_intermediate_length=cfg.analysis_length.number_intermediate_length,
            env_factory=env_factory,
            num_workers=num_workers,
            loaded_model_folder=loaded_model_folder,
            policy_module=policy_module,
            watermarking=watermarking,
            watermark_name=cfg.watermark.name,
            device=device,
            environment_device=environment_device,
            apply_watermarking=False,
            use_ground_truth_actions_glimpses=use_ground_truth_actions_glimpses,
            use_onboard_sensors_glimpses=use_onboard_sensors_glimpses,
            use_remote_camera_feed_glimpses=use_remote_camera_feed_glimpses,
        )
        metrics = pd.concat([metrics, no_w_metrics], ignore_index=True)
        glimpses_metrics = pd.concat(
            [glimpses_metrics, no_w_glimpses_metrics], ignore_index=True
        )
        print(f"-> Done with NON-watermarked in {time.time() - sub_start_t}.")

    print("-> Starting analysis and saving.")
    sub_start_t = time.time()

    # Save metrics
    metrics.to_csv(f"{sub_save_dir}/length_metrics.csv", index=None)
    glimpses_metrics.to_csv(f"{sub_save_dir}/length_glimpses_metrics.csv", index=None)
    plot_length(
        metrics=metrics, glimpses_metrics=glimpses_metrics, save_dir=sub_save_dir
    )

    print(f"-> Done with analysis and saving in {time.time() - sub_start_t}.")
    print(f"\nDone with the length analysis in {time.time() - start_t}.")


def main_analysis_sensitivity(
    cfg: DictConfig,
    save_dir: str,
    env_factory: Any,
    num_workers: int,
    loaded_model_folder: str,
    policy_module: Any,
    watermarking_module: Any,
    device: torch.device,
    environment_device: torch.device,
    use_ground_truth_actions_glimpses: bool = False,
    use_onboard_sensors_glimpses: bool = False,
    use_remote_camera_feed_glimpses: bool = False,
) -> None:

    # Create a sub-folder for the results
    start_t = time.time()
    if use_ground_truth_actions_glimpses:
        print("\nStarting the sensitivity analysis for ground_truth_actions_glimpses.")
        name = "analysis_sensitivity_ground_truth_actions_glimpses"
    elif use_onboard_sensors_glimpses:
        print("\nStarting the sensitivity analysis for onboard_sensors_glimpses.")
        name = "analysis_sensitivity_onboard_sensors_glimpses"
    elif use_remote_camera_feed_glimpses:
        print("\nStarting the sensitivity analysis for remote_camera_feed_glimpses.")
        name = "analysis_sensitivity_remote_camera_feed_glimpses"
    else:
        assert 0, "\n!!!ERROR!!! No valid glimpse."
    sub_save_dir = os.path.join(save_dir, name)
    if not os.path.exists(sub_save_dir):
        os.mkdir(sub_save_dir)

    # Set the environment random seed if required
    if cfg.analysis_sensitivity.same_seed_without_watermarking:
        env_random_seed = random.randint(0, 10000000)
        np.random.seed(env_random_seed)
        torch.manual_seed(env_random_seed)

    # Perform rollouts WITH the watermarking
    print("-> Starting watermarked evaluations.")
    sub_start_t = time.time()
    metrics = analysis_sensitivity(
        num_replications=cfg.analysis_sensitivity.num_replications,
        length=cfg.analysis_sensitivity.length,
        use_realistic_reset=cfg.analysis_sensitivity.use_realistic_reset,
        save_dir=sub_save_dir,
        env_factory=env_factory,
        num_workers=num_workers,
        loaded_model_folder=loaded_model_folder,
        policy_module=policy_module,
        param_name=cfg.analysis_sensitivity.param_name,
        param_values=cfg.analysis_sensitivity.param_values,
        glimpses_cfg=cfg.glimpses,
        watermark_args=cfg.watermark.args,
        watermarking_module=watermarking_module,
        watermark_name=cfg.watermark.name,
        device=device,
        environment_device=environment_device,
        apply_watermarking=True,
        use_ground_truth_actions_glimpses=use_ground_truth_actions_glimpses,
        use_onboard_sensors_glimpses=use_onboard_sensors_glimpses,
        use_remote_camera_feed_glimpses=use_remote_camera_feed_glimpses,
    )
    print(f"-> Done with watermarked in {time.time() - sub_start_t}.")

    # Re-set the same environment random seed before non-watermarked
    if cfg.analysis_sensitivity.same_seed_without_watermarking:
        np.random.seed(env_random_seed)
        torch.manual_seed(env_random_seed)

    # Perform rollouts WITHOUT the watermarking
    if cfg.analysis_sensitivity.run_without_watermarking:
        print("-> Starting NON-watermarked evaluations.")
        sub_start_t = time.time()
        no_w_metrics = analysis_sensitivity(
            num_replications=cfg.analysis_sensitivity.num_replications,
            length=cfg.analysis_sensitivity.length,
            use_realistic_reset=cfg.analysis_sensitivity.use_realistic_reset,
            save_dir=sub_save_dir,
            env_factory=env_factory,
            num_workers=num_workers,
            loaded_model_folder=loaded_model_folder,
            policy_module=policy_module,
            param_name=cfg.analysis_sensitivity.param_name,
            param_values=cfg.analysis_sensitivity.param_values,
            glimpses_cfg=cfg.glimpses,
            watermark_args=cfg.watermark.args,
            watermarking_module=watermarking_module,
            watermark_name=cfg.watermark.name,
            device=device,
            environment_device=environment_device,
            apply_watermarking=False,
            use_ground_truth_actions_glimpses=use_ground_truth_actions_glimpses,
            use_onboard_sensors_glimpses=use_onboard_sensors_glimpses,
            use_remote_camera_feed_glimpses=use_remote_camera_feed_glimpses,
        )
        metrics = pd.concat([metrics, no_w_metrics], ignore_index=True)
        print(f"-> Done with NON-watermarked in {time.time() - sub_start_t}.")

    print("-> Starting analysis and saving.")
    sub_start_t = time.time()

    # Save metrics
    metrics.to_csv(f"{sub_save_dir}/sensitivity_metrics.csv", index=None)
    plot_sensitivity(metrics=metrics, save_dir=sub_save_dir)

    print(f"-> Done with analysis and saving in {time.time() - sub_start_t}.")
    print(f"\nDone with the sensitivity analysis in {time.time() - start_t}.")


def main_analysis_glimpses(
    cfg: DictConfig,
    save_dir: str,
    num_workers: int,
    watermarking_module: Any,
    device: torch.device,
    environment_device: torch.device,
    use_ground_truth_actions_glimpses: bool = False,
    use_onboard_sensors_glimpses: bool = False,
    use_remote_camera_feed_glimpses: bool = False,
) -> None:

    # Create a sub-folder for the results
    start_t = time.time()
    if use_ground_truth_actions_glimpses:
        print("\nStarting the glimpses analysis for ground_truth_actions_glimpses.")
        name = "analysis_glimpses_ground_truth_actions_glimpses"
    elif use_onboard_sensors_glimpses:
        print("\nStarting the glimpses analysis for onboard_sensors_glimpses.")
        name = "analysis_glimpses_onboard_sensors_glimpses"
    elif use_remote_camera_feed_glimpses:
        print("\nStarting the glimpses analysis for remote_camera_feed_glimpses.")
        name = "analysis_glimpses_remote_camera_feed_glimpses"
    else:
        assert 0, "\n!!!ERROR!!! No valid glimpse."
    sub_save_dir = os.path.join(save_dir, name)
    if not os.path.exists(sub_save_dir):
        os.mkdir(sub_save_dir)

    # Set the environment random seed if required
    if cfg.analysis_glimpses.same_seed_without_watermarking:
        env_random_seed = random.randint(0, 10000000)
        np.random.seed(env_random_seed)
        torch.manual_seed(env_random_seed)

    # Perform rollouts WITH the watermarking
    print("-> Starting watermarked evaluations.")
    sub_start_t = time.time()
    (
        noise_metrics,
        ratio_metrics,
        offset_metrics,
        jitter_metrics,
        drop_metrics,
    ) = analysis_glimpses(
        num_replications=cfg.analysis_glimpses.num_replications,
        length=cfg.analysis_glimpses.length,
        use_realistic_reset=cfg.analysis_glimpses.use_realistic_reset,
        save_dir=sub_save_dir,
        num_workers=num_workers,
        noise_values=cfg.analysis_glimpses.noise_values,
        ratio_values=cfg.analysis_glimpses.ratio_values,
        offset_values=cfg.analysis_glimpses.offset_values,
        jitter_values=cfg.analysis_glimpses.jitter_values,
        drop_values=cfg.analysis_glimpses.drop_values,
        model_folder=cfg.model_folder,
        default_glimpses_cfg=cfg.glimpses,
        watermark_args=cfg.watermark.args,
        watermarking_module=watermarking_module,
        watermark_name=cfg.watermark.name,
        device=device,
        environment_device=environment_device,
        apply_watermarking=True,
        use_ground_truth_actions_glimpses=use_ground_truth_actions_glimpses,
        use_onboard_sensors_glimpses=use_onboard_sensors_glimpses,
        use_remote_camera_feed_glimpses=use_remote_camera_feed_glimpses,
    )
    print(f"-> Done with watermarked in {time.time() - sub_start_t}.")

    # Re-set the same environment random seed before non-watermarked
    if cfg.analysis_glimpses.same_seed_without_watermarking:
        np.random.seed(env_random_seed)
        torch.manual_seed(env_random_seed)

    # Perform rollouts WITHOUT the watermarking
    if cfg.analysis_glimpses.run_without_watermarking:
        print("-> Starting NON-watermarked evaluations.")
        sub_start_t = time.time()
        (
            no_w_noise_metrics,
            no_w_ratio_metrics,
            no_w_offset_metrics,
            no_w_jitter_metrics,
            no_w_drop_metrics,
        ) = analysis_glimpses(
            num_replications=cfg.analysis_glimpses.num_replications,
            length=cfg.analysis_glimpses.length,
            use_realistic_reset=cfg.analysis_glimpses.use_realistic_reset,
            save_dir=sub_save_dir,
            num_workers=num_workers,
            noise_values=cfg.analysis_glimpses.noise_values,
            ratio_values=cfg.analysis_glimpses.ratio_values,
            offset_values=cfg.analysis_glimpses.offset_values,
            jitter_values=cfg.analysis_glimpses.jitter_values,
            drop_values=cfg.analysis_glimpses.drop_values,
            model_folder=cfg.model_folder,
            default_glimpses_cfg=cfg.glimpses,
            watermark_args=cfg.watermark.args,
            watermarking_module=watermarking_module,
            watermark_name=cfg.watermark.name,
            device=device,
            environment_device=environment_device,
            apply_watermarking=False,
            use_ground_truth_actions_glimpses=use_ground_truth_actions_glimpses,
            use_onboard_sensors_glimpses=use_onboard_sensors_glimpses,
            use_remote_camera_feed_glimpses=use_remote_camera_feed_glimpses,
        )
        noise_metrics = pd.concat(
            [noise_metrics, no_w_noise_metrics], ignore_index=True
        )
        ratio_metrics = pd.concat(
            [ratio_metrics, no_w_ratio_metrics], ignore_index=True
        )
        offset_metrics = pd.concat(
            [offset_metrics, no_w_offset_metrics], ignore_index=True
        )
        jitter_metrics = pd.concat(
            [jitter_metrics, no_w_jitter_metrics],
            ignore_index=True,
        )
        drop_metrics = pd.concat(
            [drop_metrics, no_w_drop_metrics],
            ignore_index=True,
        )
        print(f"-> Done with NON-watermarked in {time.time() - sub_start_t}.")

    print("-> Starting analysis and saving.")
    sub_start_t = time.time()

    # Save metrics
    if not noise_metrics.empty:
        noise_metrics.to_csv(f"{sub_save_dir}/glimpses_noise_metrics.csv", index=None)
    if not ratio_metrics.empty:
        ratio_metrics.to_csv(f"{sub_save_dir}/glimpses_ratio_metrics.csv", index=None)
    if not offset_metrics.empty:
        offset_metrics.to_csv(f"{sub_save_dir}/glimpses_offset_metrics.csv", index=None)
    if not jitter_metrics.empty:
        jitter_metrics.to_csv(f"{sub_save_dir}/glimpses_jitter_metrics.csv", index=None)
    if not drop_metrics.empty:
        drop_metrics.to_csv(f"{sub_save_dir}/glimpses_drop_metrics.csv", index=None)
    plot_glimpses(
        noise_metrics=noise_metrics,
        ratio_metrics=ratio_metrics,
        offset_metrics=offset_metrics,
        jitter_metrics=jitter_metrics,
        drop_metrics=drop_metrics,
        save_dir=sub_save_dir,
    )

    print(f"-> Done with analysis and saving in {time.time() - sub_start_t}.")
    print(f"\nDone with the glimpses analysis in {time.time() - start_t}.")


if __name__ == "__main__":
    main()
