import gc
import os
from typing import Any, List, Tuple

import numpy as np
import pandas as pd
import seaborn as sns
import torch
from omegaconf import OmegaConf
from tensordict.nn import TensorDictModule, set_composite_lp_aggregate
from torchrl.envs import EnvBase
from torchrl.envs.utils import ExplorationType, set_exploration_type

from plotting.config import env_names, env_order
from plotting.plotting import all_plots
from plotting.roc_curve import compute_roc_scores
from watermark_analysis.load_ratio import (
    load_env_with_ratio,
    load_with_glimpses_config,
    load_with_ratio,
)
from watermark_analysis.watermarked_policy import WatermarkedPolicy

set_composite_lp_aggregate(False).set()


def analysis_glimpses(
    num_replications: int,
    length: int,
    use_realistic_reset: bool,
    save_dir: str,
    num_workers: int,
    noise_values: List,
    ratio_values: List,
    offset_values: List,
    jitter_values: List,
    drop_values: List,
    model_folder: str,
    default_glimpses_cfg: OmegaConf,
    watermark_args: OmegaConf,
    watermarking_module: Any,
    watermark_name: str,
    device: torch.device,
    environment_device: torch.device,
    apply_watermarking: bool,
    use_ground_truth_actions_glimpses: bool,
    use_onboard_sensors_glimpses: bool,
    use_remote_camera_feed_glimpses: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Perform the glimpse analysis.
    Perform num_replications episodes in the environment
    using different glimpses parametres, and record different metrics.

    Args:
        num_replications: the number of replications of the analysis.
        length: length of one episode.
        use_realistic_reset: if True, uses a reset with no teleportation
            and new target when reached.
        save_dir: the folder to save the metrics in.
        num_workers: number of workers.
        noise_values: values of glimpses noises STD to study.
        ratio_values: values of glimpses to observation ratio to study.
        offset_values: values of glimpses offset to study.
        jitter_values: values of jitter STD to study.
        drop_values: values of drop percentage to study.
        model_folder: the folder to load environments and trained policies from.
        default_glimpses_cfg: default glimpse cfg for the strategy.
        watermark_args: used to create the watermarking strategy to apply.
        watermarking_module: used to create the watermarking strategy to apply.
        watermark_name: the name of the watermarkign strategy.
        apply_watermarking: whether or not to apply this watermarking.
        use_ground_truth_actions_glimpses
        use_onboard_sensors_glimpses
        use_remote_camera_feed_glimpses
    Returns:
        Panda dataframes with results.
    """

    # Only apply one glimpse type at a time
    assert not (
        use_ground_truth_actions_glimpses and use_onboard_sensors_glimpses
    ), "!!!ERROR!!! Please only use one glimpse type at a time."
    assert not (
        use_ground_truth_actions_glimpses and use_remote_camera_feed_glimpses
    ), "!!!ERROR!!! Please only use one glimpse type at a time."
    assert not (
        use_onboard_sensors_glimpses and use_remote_camera_feed_glimpses
    ), "!!!ERROR!!! Please only use one glimpse type at a time."

    # Print values tested
    print("-> Testing values:")
    if noise_values != []:
        print(f"    -> Glimpse noise std: {noise_values}")
    if ratio_values != []:
        print(f"    -> Glimpse to observation ratio: {ratio_values}")
    if offset_values != []:
        print(f"    -> Glimpse to observation offset: {offset_values}")
    if jitter_values != []:
        print(f"    -> Glimpse jitter std: {jitter_values}")
    if drop_values != []:
        print(f"    -> Glimpse drop rates: {drop_values}")

    # Load common model with default ratio
    env_factory, policy_module, loaded_model_folder = load_with_glimpses_config(
        model_folder=model_folder,
        glimpses_cfg=default_glimpses_cfg,
        device=device,
    )
    env = env_factory.get_visualisation_environment(
        environment_device=environment_device,
        num_workers=num_workers,
        save_frames=use_remote_camera_feed_glimpses,
        norm_load=True,
        norm_file=os.path.join(loaded_model_folder, "observation_norm.pt"),
        realistic_reset=use_realistic_reset,
    )

    # Perform the runs
    with torch.no_grad():

        # 1. Noise study
        noise_metrics = pd.DataFrame()
        if noise_values != []:
            for noise in noise_values:

                # Setting up the glimpse config
                glimpses_cfg = OmegaConf.merge(
                    default_glimpses_cfg, {"glimpses_noise_std": float(noise)}
                )

                # Creating the corresponding strategy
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
                    glimpses_cfg=glimpses_cfg,
                    device=device,
                    environment_device=environment_device,
                    no_warning=True,
                    **watermark_args,
                )

                # Performing the watermarked evaluations
                noise_metrics = _perform_analysis(
                    num_replications=num_replications,
                    length=length,
                    env_factory=env_factory,
                    env=env,
                    policy_module=policy_module,
                    watermark_name=watermark_name,
                    apply_watermarking=apply_watermarking,
                    metrics=noise_metrics,
                    watermarking=watermarking,
                    metric_name="noise",
                    metric_value=noise,
                    num_workers=num_workers,
                    use_ground_truth_actions_glimpses=use_ground_truth_actions_glimpses,
                    use_onboard_sensors_glimpses=use_onboard_sensors_glimpses,
                    use_remote_camera_feed_glimpses=use_remote_camera_feed_glimpses,
                )

        # 2. Glimpse-observation ratio study
        ratio_metrics = pd.DataFrame()
        if ratio_values != []:
            for ratio in ratio_values:

                # Setting up the glimpse config
                glimpses_cfg = OmegaConf.merge(
                    default_glimpses_cfg,
                    {
                        "glimpses_policy_ratio": float(ratio),
                    },
                )

                # Creating the corresponding strategy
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
                    glimpses_cfg=glimpses_cfg,
                    device=device,
                    environment_device=environment_device,
                    no_warning=True,
                    **watermark_args,
                )

                # If needed, create the occurence with desired ratio
                if default_glimpses_cfg.use_down_up_sampling_glimpses:
                    ratio_env_factory = env_factory
                    ratio_policy_module = policy_module
                    ratio_env = env
                elif not default_glimpses_cfg.use_glimpses_ratio_policy:
                    (
                        ratio_env_factory,
                        ratio_policy_module,
                        ratio_loaded_model_folder,
                    ) = load_env_with_ratio(
                        model_folder=model_folder,
                        desired_ratio=default_glimpses_cfg.glimpses_policy_ratio,
                        device=device,
                    )
                    ratio_env = ratio_env_factory.get_visualisation_environment(
                        environment_device=environment_device,
                        num_workers=num_workers,
                        save_frames=use_remote_camera_feed_glimpses,
                        norm_load=True,
                        norm_file=os.path.join(
                            ratio_loaded_model_folder, "observation_norm.pt"
                        ),
                        realistic_reset=use_realistic_reset,
                    )
                else:
                    (
                        ratio_env_factory,
                        ratio_policy_module,
                        ratio_loaded_model_folder,
                    ) = load_with_ratio(
                        model_folder=model_folder,
                        desired_ratio=float(ratio),
                        device=device,
                    )
                    ratio_env = ratio_env_factory.get_visualisation_environment(
                        environment_device=environment_device,
                        num_workers=num_workers,
                        save_frames=use_remote_camera_feed_glimpses,
                        norm_load=True,
                        norm_file=os.path.join(
                            ratio_loaded_model_folder, "observation_norm.pt"
                        ),
                        realistic_reset=use_realistic_reset,
                    )

                # Performing the watermarked evaluations
                ratio_metrics = _perform_analysis(
                    num_replications=num_replications,
                    length=length,
                    env_factory=ratio_env_factory,
                    env=ratio_env,
                    policy_module=ratio_policy_module,
                    watermark_name=watermark_name,
                    apply_watermarking=apply_watermarking,
                    metrics=ratio_metrics,
                    watermarking=watermarking,
                    metric_name="ratio",
                    metric_value=ratio,
                    num_workers=num_workers,
                    use_ground_truth_actions_glimpses=use_ground_truth_actions_glimpses,
                    use_onboard_sensors_glimpses=use_onboard_sensors_glimpses,
                    use_remote_camera_feed_glimpses=use_remote_camera_feed_glimpses,
                )

        # 3. Glimpse-observation offset study
        offset_metrics = pd.DataFrame()
        if offset_values != []:
            for offset in offset_values:

                # Setting up the glimpse config
                glimpses_cfg = OmegaConf.merge(
                    default_glimpses_cfg, {"glimpses_offset": offset}
                )

                # Creating the corresponding strategy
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
                    glimpses_cfg=glimpses_cfg,
                    device=device,
                    environment_device=environment_device,
                    no_warning=True,
                    **watermark_args,
                )

                # Performing the watermarked evaluations
                offset_metrics = _perform_analysis(
                    num_replications=num_replications,
                    length=length,
                    env_factory=env_factory,
                    env=env,
                    policy_module=policy_module,
                    watermark_name=watermark_name,
                    apply_watermarking=apply_watermarking,
                    metrics=offset_metrics,
                    watermarking=watermarking,
                    metric_name="offset",
                    metric_value=offset,
                    num_workers=num_workers,
                    use_ground_truth_actions_glimpses=use_ground_truth_actions_glimpses,
                    use_onboard_sensors_glimpses=use_onboard_sensors_glimpses,
                    use_remote_camera_feed_glimpses=use_remote_camera_feed_glimpses,
                )

        # 4. Glimpse-observation jitter study
        jitter_metrics = pd.DataFrame()
        if jitter_values != []:
            for jitter in jitter_values:

                # Setting up the glimpse config
                glimpses_cfg = OmegaConf.merge(
                    default_glimpses_cfg,
                    {
                        "glimpses_jitter_std": float(jitter),
                    },
                )

                # Creating the corresponding strategy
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
                    glimpses_cfg=glimpses_cfg,
                    device=device,
                    environment_device=environment_device,
                    no_warning=True,
                    **watermark_args,
                )

                # Performing the watermarked evaluations
                jitter_metrics = _perform_analysis(
                    num_replications=num_replications,
                    length=length,
                    env_factory=env_factory,
                    env=env,
                    policy_module=policy_module,
                    watermark_name=watermark_name,
                    apply_watermarking=apply_watermarking,
                    metrics=jitter_metrics,
                    watermarking=watermarking,
                    metric_name="jitter",
                    metric_value=jitter,
                    num_workers=num_workers,
                    use_ground_truth_actions_glimpses=use_ground_truth_actions_glimpses,
                    use_onboard_sensors_glimpses=use_onboard_sensors_glimpses,
                    use_remote_camera_feed_glimpses=use_remote_camera_feed_glimpses,
                )

        # 5. Glimpse-observation drop study
        drop_metrics = pd.DataFrame()
        if drop_values != []:
            for drop in drop_values:

                # Setting up the glimpse config
                glimpses_cfg = OmegaConf.merge(
                    default_glimpses_cfg,
                    {
                        "glimpses_drop": float(drop),
                    },
                )

                # Creating the corresponding strategy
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
                    glimpses_cfg=glimpses_cfg,
                    device=device,
                    environment_device=environment_device,
                    no_warning=True,
                    **watermark_args,
                )

                # Performing the watermarked evaluations
                drop_metrics = _perform_analysis(
                    num_replications=num_replications,
                    length=length,
                    env_factory=env_factory,
                    env=env,
                    policy_module=policy_module,
                    watermark_name=watermark_name,
                    apply_watermarking=apply_watermarking,
                    metrics=drop_metrics,
                    watermarking=watermarking,
                    metric_name="drop",
                    metric_value=drop,
                    num_workers=num_workers,
                    use_ground_truth_actions_glimpses=use_ground_truth_actions_glimpses,
                    use_onboard_sensors_glimpses=use_onboard_sensors_glimpses,
                    use_remote_camera_feed_glimpses=use_remote_camera_feed_glimpses,
                )

    return noise_metrics, ratio_metrics, offset_metrics, jitter_metrics, drop_metrics


def _perform_analysis(
    num_replications: int,
    length: int,
    env_factory: Any,
    env: EnvBase,
    policy_module: TensorDictModule,
    watermark_name: str,
    apply_watermarking: bool,
    metrics: pd.DataFrame,
    watermarking: Any,
    metric_name: str,
    metric_value: float,
    num_workers: int,
    use_ground_truth_actions_glimpses: bool,
    use_onboard_sensors_glimpses: bool,
    use_remote_camera_feed_glimpses: bool,
) -> pd.DataFrame:
    """
    Utils.
    Perform the analysis for one given watermarking with its config.
    """

    # Batch replications based on number of workers
    num_batches = (num_replications + num_workers - 1) // num_workers
    print(
        f"    Running {num_replications} replications for {metric_name} {metric_value}, on {num_workers} workers, split in {num_batches} batches."
    )
    current_num_replications = 0

    for batch_idx in range(num_batches):

        print(f"      Running batch {batch_idx + 1} / {num_batches}.")
        current_num_replications += num_workers

        # Perform replications
        policy = WatermarkedPolicy(
            policy_module=policy_module,
            watermarking=watermarking,
            num_workers=num_workers,
            apply_watermarking=apply_watermarking,
        )
        with set_exploration_type(ExplorationType.RANDOM):
            tensordict = env.rollout(
                max_steps=length,
                policy=policy,
                auto_cast_to_device=True,
                break_when_any_done=False,
            )

        # Get the intrastep data (env frequency - used for the glimpses)
        all_episode_reward = env_factory.get_intrastep(tensordict, "episode_reward")
        all_observations = env_factory.get_intrastep(tensordict, "observations")
        all_actions = env_factory.get_intrastep(tensordict, "actions")
        if use_remote_camera_feed_glimpses:
            all_frames = (
                env_factory.get_intrastep(tensordict, "frames", include_reset=True)
                .cpu()
                .numpy()
            )
        steps = torch.arange(all_observations.shape[1])
        times = steps * env_factory.delta_t

        # Cut unecessary replications
        if current_num_replications > num_replications:
            extra_replications = current_num_replications - num_replications
            all_episode_reward = all_episode_reward[:-extra_replications]
            all_observations = all_observations[:-extra_replications]
            all_actions = all_actions[:-extra_replications]
            if use_remote_camera_feed_glimpses:
                all_frames = all_frames[:-extra_replications]

        # Perform detection
        for num_replication in range(all_observations.shape[0]):

            episode_reward = all_episode_reward[num_replication]
            actions = all_actions[num_replication]
            observations = all_observations[num_replication]

            # Get Ground Truth Actions Glimpses
            if use_ground_truth_actions_glimpses:
                (
                    time_glimpses,
                    glimpses,
                ) = watermarking.get_ground_truth_actions_glimpses(
                    times=times,
                    actions=actions,
                )
            # Get Onboard Sensors Glimpses
            elif use_onboard_sensors_glimpses:
                (
                    time_glimpses,
                    glimpses,
                ) = watermarking.get_onboard_sensors_glimpses(
                    times=times,
                    observations=observations,
                )
            # Get Remote Camera Feed Glimpses
            elif use_remote_camera_feed_glimpses:
                frames = all_frames[num_replication]
                time_glimpses, glimpses = watermarking.get_remote_camera_feed_glimpses(
                    frames=frames,
                    frames_dt=env_factory.delta_t,
                    env_factory=env_factory,
                    env=env,
                    idx_worker=num_replication,
                    initial_observation=observations[0, :],
                )

            # Compute watermark detection
            watermarked_detection = watermarking.get_watermark_detection(
                time_glimpses=time_glimpses,
                glimpses=glimpses,
            )

            # Add metrics to dataframe
            episode_reward = episode_reward.cpu().numpy()
            reward = np.diff(episode_reward, prepend=0)
            reward = np.where(episode_reward == 0, 0, reward)
            rep_id = np.random.randint(0, 1000000)
            metrics = add_metrics_glimpses(
                metrics=metrics,
                env_factory=env_factory,
                metric_name=metric_name,
                metric_value=metric_value,
                watermark_name=watermark_name,
                apply_watermarking=apply_watermarking,
                rep_id=rep_id,
                length=length,
                episode_reward=episode_reward[-1],
                average_reward=np.average(reward),
                watermarked_detection=watermarked_detection,
                use_ground_truth_actions_glimpses=use_ground_truth_actions_glimpses,
                use_onboard_sensors_glimpses=use_onboard_sensors_glimpses,
                use_remote_camera_feed_glimpses=use_remote_camera_feed_glimpses,
            )

        # Force cleanup of large tensors and shared memory after each batch
        del tensordict
        del all_episode_reward, all_observations, all_actions
        if use_remote_camera_feed_glimpses:
            del all_frames
        gc.collect()

    return metrics


def add_metrics_glimpses(
    metrics: pd.DataFrame,
    env_factory: Any,
    metric_name: str,
    metric_value: float,
    watermark_name: str,
    apply_watermarking: bool,
    rep_id: int,
    length: int,
    episode_reward: np.ndarray,
    average_reward: np.ndarray,
    watermarked_detection: float,
    use_ground_truth_actions_glimpses: bool = False,
    use_onboard_sensors_glimpses: bool = False,
    use_remote_camera_feed_glimpses: bool = False,
    use_remote_motion_capture_glimpses: bool = False,
) -> pd.DataFrame:

    complete_watermark_name = (
        (watermark_name)
        if apply_watermarking
        else (watermark_name + "-non-watermarked")
    )
    if use_ground_truth_actions_glimpses:
        glimpse_type = "Ground Truth Actions"
    elif use_onboard_sensors_glimpses:
        glimpse_type = "Onboard Sensors"
    elif use_remote_camera_feed_glimpses:
        glimpse_type = "Remote Camera Feed Glimpses"
    elif use_remote_motion_capture_glimpses:
        glimpse_type = "Remote Motion Capture"
    else:
        assert 0, "\n!!!ERROR!!! No valid glimpse."

    new_metrics = pd.DataFrame()
    new_metrics["watermarked_detection"] = [watermarked_detection]
    new_metrics["sum_reward"] = episode_reward
    new_metrics["avg_reward"] = average_reward
    new_metrics[f"{metric_name}"] = metric_value
    new_metrics["rep"] = rep_id
    new_metrics["rollout"] = rep_id
    new_metrics["length"] = length
    new_metrics["watermark"] = apply_watermarking
    new_metrics[f"rep_{metric_name}_watermark"] = (
        f"{metric_value} - Watermark - {rep_id}"
        if apply_watermarking
        else f"{metric_value} - {rep_id}"
    )
    new_metrics["env_exp_name"] = env_factory.exp_name
    new_metrics["env_name"] = env_factory.name
    new_metrics["algo"] = complete_watermark_name
    new_metrics["raw_algo"] = watermark_name
    new_metrics["glimpse_type"] = glimpse_type
    metrics = pd.concat([metrics, new_metrics], ignore_index=True)

    return metrics


def plot_glimpses(
    save_dir: str,
    noise_metrics: pd.DataFrame = pd.DataFrame,
    ratio_metrics: pd.DataFrame = pd.DataFrame,
    offset_metrics: pd.DataFrame = pd.DataFrame,
    jitter_metrics: pd.DataFrame = pd.DataFrame,
    drop_metrics: pd.DataFrame = pd.DataFrame,
    projection_metrics: pd.DataFrame = pd.DataFrame,
    use_svg: bool = False,
) -> None:
    """
    Utils. Plots the metrics for this analysis.
    """
    extension = "svg" if use_svg else "png"

    def sub_plot(
        metrics: pd.DataFrame, name: str, file_name: str, title: str, **kwargs
    ) -> None:

        # Get color frames
        labels = metrics["algo"].unique()
        colors = sns.color_palette("Paired", len(labels))
        if len(labels) > 1:
            colors = [
                color
                for i in range(0, len(colors), 2)
                for color in (colors[i + 1], colors[i])
            ]
        colors_dict = dict(zip(labels, colors))

        # Plot raw detection
        all_plots(
            file_name=f"{save_dir}/glimpses_{file_name}_raw_detection.{extension}",
            data_frame=metrics,
            colors_dict=colors_dict,
            xdata=name,
            xlabel=title,
            ydatas=["watermarked_detection"],
            ylabels=["Raw Watermark Detection"],
            column="env_exp_name",
            column_order=env_order,
            column_titles=env_names,
            hue="algo",
            legend_columns=1,
            legend_bottom_size=0.2,
            **kwargs,
        )

        # Plot avg reward
        all_plots(
            file_name=f"{save_dir}/glimpses_{file_name}_average_reward.{extension}",
            data_frame=metrics,
            colors_dict=colors_dict,
            xdata=name,
            xlabel=title,
            ydatas=["avg_reward"],
            ylabels=["Average Reward"],
            column="env_exp_name",
            column_order=env_order,
            column_titles=env_names,
            hue="algo",
            legend_columns=1,
            legend_bottom_size=0.2,
            **kwargs,
        )

        # Plot ROC area if non-watermark data
        if any(~metrics["watermark"]) and any(metrics["watermark"]):

            # Compute the ROC score for each algo, dividing by raw_algo
            target_fpr = 0.01
            roc_auc_frame = []
            roc_frame = []
            for raw_algo, sub_metrics in metrics.groupby("raw_algo", sort=False):
                sub_roc_auc_frame, sub_roc_frame = compute_roc_scores(
                    metrics=sub_metrics, algo_col=name, target_fpr=target_fpr
                )
                sub_roc_auc_frame["raw_algo"] = raw_algo
                sub_roc_frame["raw_algo"] = np.where(
                    sub_roc_frame[name] == "base",
                    "base",
                    f"{raw_algo}_{name}_" + sub_roc_frame[name].astype(str),
                )
                roc_auc_frame.append(sub_roc_auc_frame)
                roc_frame.append(sub_roc_frame)
            roc_auc_frame = pd.concat(roc_auc_frame, ignore_index=True)
            roc_frame = pd.concat(roc_frame, ignore_index=True)

            # Plot
            all_plots(
                file_name=f"{save_dir}/glimpses_{file_name}_roc_auc.{extension}",
                data_frame=roc_auc_frame,
                colors_dict=colors_dict,
                xdata=name,
                xlabel=title,
                ydatas=["roc_auc"],
                ylabels=["Area under the ROC curve"],
                column="env_exp_name",
                column_order=env_order,
                column_titles=env_names,
                hue="raw_algo",
                legend_columns=1,
                legend_bottom_size=0.2,
                ymin=-0.02,
                ymax=1.02,
                **kwargs,
            )
            all_plots(
                file_name=f"{save_dir}/glimpses_{file_name}_tpr_at_{target_fpr}.{extension}",
                data_frame=roc_auc_frame,
                colors_dict=colors_dict,
                xdata=name,
                xlabel=title,
                ydatas=["tpr_at_target_fpr"],
                ylabels=[f"TPR @ FPR = {target_fpr * 100} %"],
                column="env_exp_name",
                column_order=env_order,
                column_titles=env_names,
                hue="raw_algo",
                legend_columns=1,
                legend_bottom_size=0.2,
                ymin=0,
                **kwargs,
            )
            labels = roc_frame["raw_algo"].unique()
            colors = sns.color_palette("colorblind", len(labels))
            colors_dict_all_values = dict(zip(labels, colors))
            colors_dict_all_values["base"] = "0"
            all_plots(
                file_name=f"{save_dir}/glimpses_{file_name}_roc.{extension}",
                data_frame=roc_frame,
                colors_dict=colors_dict_all_values,
                xdata="fpr",
                xlabel="False Positive Rate",
                ydatas=["tpr"],
                ylabels=["True Positive Rate"],
                column="env_exp_name",
                column_order=env_order,
                column_titles=env_names,
                hue="raw_algo",
                **kwargs,
            )

    # Split by glimpses types
    if not noise_metrics.empty:
        for glimpse_type in noise_metrics["glimpse_type"].unique():
            glimpse_type_name = glimpse_type.lower().replace(" ", "_")
            sub_noise_metrics = noise_metrics[
                noise_metrics["glimpse_type"] == glimpse_type
            ]
            sub_plot(
                metrics=sub_noise_metrics,
                name=f"noise",
                file_name=f"noise_{glimpse_type_name}",
                title="Glimpse Noise STD",
            )
    if not ratio_metrics.empty:
        for glimpse_type in ratio_metrics["glimpse_type"].unique():
            glimpse_type_name = glimpse_type.lower().replace(" ", "_")
            sub_ratio_metrics = ratio_metrics[
                ratio_metrics["glimpse_type"] == glimpse_type
            ]
            sub_plot(
                metrics=sub_ratio_metrics,
                name=f"ratio",
                file_name=f"ratio_{glimpse_type_name}",
                title="Glimpse-Observation Ratio",
            )
    if not offset_metrics.empty:
        for glimpse_type in offset_metrics["glimpse_type"].unique():
            glimpse_type_name = glimpse_type.lower().replace(" ", "_")
            sub_offset_metrics = offset_metrics[
                offset_metrics["glimpse_type"] == glimpse_type
            ]
            sub_plot(
                metrics=sub_offset_metrics,
                name=f"offset",
                file_name=f"offset_{glimpse_type_name}",
                title="Glimpse-Observation Offset",
            )
    if not jitter_metrics.empty:
        for glimpse_type in jitter_metrics["glimpse_type"].unique():
            glimpse_type_name = glimpse_type.lower().replace(" ", "_")
            sub_jitter_metrics = jitter_metrics[
                jitter_metrics["glimpse_type"] == glimpse_type
            ]
            sub_plot(
                metrics=sub_jitter_metrics,
                name=f"jitter",
                file_name=f"jitter_{glimpse_type_name}",
                title="Glimpse Time-Jitter STD",
            )

    if not drop_metrics.empty:
        for glimpse_type in drop_metrics["glimpse_type"].unique():
            glimpse_type_name = glimpse_type.lower().replace(" ", "_")
            sub_drop_metrics = drop_metrics[
                drop_metrics["glimpse_type"] == glimpse_type
            ]
            sub_plot(
                metrics=sub_drop_metrics,
                name=f"drop",
                file_name=f"drop_{glimpse_type_name}",
                title="Glimpse Drop (timesteps)",
            )

    if not projection_metrics.empty:
        for glimpse_type in projection_metrics["glimpse_type"].unique():
            glimpse_type_name = glimpse_type.lower().replace(" ", "_")
            sub_projection_metrics = projection_metrics[
                projection_metrics["glimpse_type"] == glimpse_type
            ]
            sub_projection_metrics["projection"] = (
                sub_projection_metrics["projection"].astype(str).str.replace(".00", "")
            )
            sub_plot(
                metrics=sub_projection_metrics,
                name=f"projection",
                file_name=f"projection_{glimpse_type_name}",
                title="Projection normal",
                xticklabels_rotation=90,
            )
