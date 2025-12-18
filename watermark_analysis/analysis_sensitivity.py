import gc
import os
from typing import Any, List

import numpy as np
import pandas as pd
import seaborn as sns
import torch
from omegaconf import OmegaConf
from tensordict.nn import TensorDictModule, set_composite_lp_aggregate
from torchrl.envs.utils import ExplorationType, set_exploration_type

from plotting.config import env_names, env_order
from plotting.plotting import all_plots
from plotting.roc_curve import compute_roc_scores
from watermark_analysis.watermarked_policy import WatermarkedPolicy

set_composite_lp_aggregate(False).set()


def analysis_sensitivity(
    num_replications: int,
    length: int,
    use_realistic_reset: bool,
    save_dir: str,
    env_factory: Any,
    num_workers: int,
    loaded_model_folder: str,
    policy_module: TensorDictModule,
    param_name: str,
    param_values: List,
    glimpses_cfg: OmegaConf,
    watermark_args: OmegaConf,
    watermarking_module: Any,
    watermark_name: str,
    device: torch.device,
    environment_device: torch.device,
    apply_watermarking: bool,
    use_ground_truth_actions_glimpses: bool,
    use_onboard_sensors_glimpses: bool,
    use_remote_camera_feed_glimpses: bool,
) -> pd.DataFrame:
    """
    Perform the sensitivity analysis.
    Perform num_replications episodes in the environment
    using the different value of parameters and save the
    detectability according to all parameter values.

    Args:
        num_replications: the number of replications of the analysis.
        length: length of one episode.
        use_realistic_reset: if True, uses a reset with no teleportation
            and new target when reached.
        save_dir: the folder to save the metrics in.
        env_factory: the factory of the environment in which to evaluate.
        num_workers: number of workers.
        loaded_model_folder: the folder to load the normalisation files
            for the environment.
        policy_module: the policy to rollout.
        param_name: the name of the parameter whose sensitivity is analysed.
        param_values: values of the parameter.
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
        glimpse_type = "Remote Camera Feed"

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
    # Throw an error if the requested parameter is not used by the strategy at hand
    if param_name not in watermark_args:
        print(f"!!!ERROR!!! {param_name} as is not in the arguments of the strategy:")
        print(watermark_args)
        raise ValueError

    # Create environment
    env = env_factory.get_visualisation_environment(
        environment_device=environment_device,
        num_workers=num_workers,
        save_frames=use_remote_camera_feed_glimpses,
        norm_load=True,
        norm_file=os.path.join(loaded_model_folder, "observation_norm.pt"),
        realistic_reset=use_realistic_reset,
    )

    # Perform the runs
    metrics = pd.DataFrame()
    with torch.no_grad():

        for param_value in param_values:

            # Setting up the new watermark config
            updated_watermark_args = OmegaConf.merge(
                watermark_args, {param_name: param_value}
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
                **updated_watermark_args,
            )

            # Batch replications based on number of workers
            num_batches = (num_replications + num_workers - 1) // num_workers
            print(
                f"    Running {num_replications} replications for {param_name} {param_value}, on {num_workers} workers, split in {num_batches} batches."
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
                all_episode_reward = env_factory.get_intrastep(
                    tensordict, "episode_reward"
                )
                all_observations = env_factory.get_intrastep(tensordict, "observations")
                all_actions = env_factory.get_intrastep(tensordict, "actions")
                if use_remote_camera_feed_glimpses:
                    all_frames = (
                        env_factory.get_intrastep(
                            tensordict, "frames", include_reset=True
                        )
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
                rep_ids = []
                episode_rewards = []
                all_glimpses = []
                all_times_glimpses = []
                for num_replication in range(all_observations.shape[0]):
                    rep_id = np.random.randint(0, 1000000)
                    rep_ids.append(rep_id)
                    episode_reward = all_episode_reward[num_replication]
                    episode_rewards.append(episode_reward)
                    actions = all_actions[num_replication]
                    observations = all_observations[num_replication]

                    # Get Ground Truth Actionss Glimpses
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
                        time_glimpses, glimpses = (
                            watermarking.get_remote_camera_feed_glimpses(
                                frames=frames,
                                frames_dt=env_factory.delta_t,
                                env_factory=env_factory,
                                env=env,
                                idx_worker=num_replication,
                                initial_observation=observations[0, :],
                            )
                        )

                    all_glimpses.append(glimpses)
                    all_times_glimpses.append(time_glimpses)

                for other_param_value in param_values:
                    print(
                        f"        Computing detection for param value {other_param_value}."
                    )

                    # Setting up the new watermark config
                    other_watermark_args = OmegaConf.merge(
                        watermark_args, {param_name: other_param_value}
                    )

                    # Creating the corresponding strategy
                    other_watermarking = watermarking_module.Watermarking(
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
                        **other_watermark_args,
                    )

                    for rep in range(len(rep_ids)):

                        rep_id = rep_ids[rep]
                        episode_reward = episode_rewards[rep]
                        glimpses = all_glimpses[rep]
                        time_glimpses = all_times_glimpses[rep]

                        # Compute watermark detection
                        watermarked_detection = (
                            other_watermarking.get_watermark_detection(
                                time_glimpses=time_glimpses,
                                glimpses=glimpses,
                            )
                        )

                        # Add metrics to dataframe
                        new_metrics = pd.DataFrame()
                        new_metrics["param_name"] = [param_name]
                        new_metrics["param_value"] = param_value
                        new_metrics["other_param_value"] = other_param_value
                        new_metrics["watermarked_detection"] = watermarked_detection
                        new_metrics["episode_reward"] = episode_reward[-1].item()
                        new_metrics["rep"] = rep_id
                        new_metrics["rollout"] = rep_id
                        new_metrics["length"] = length
                        new_metrics["watermark"] = apply_watermarking
                        new_metrics["env_exp_name"] = env_factory.exp_name
                        new_metrics["env_name"] = env_factory.name
                        new_metrics["algo"] = complete_watermark_name
                        new_metrics["raw_algo"] = watermark_name
                        new_metrics["glimpse_type"] = glimpse_type
                        metrics = pd.concat([metrics, new_metrics], ignore_index=True)

                # Force cleanup of large tensors and shared memory after each batch
                del tensordict
                del all_episode_reward, all_observations, all_actions
                if use_remote_camera_feed_glimpses:
                    del all_frames
                gc.collect()

    return metrics


def plot_sensitivity(
    save_dir: str,
    metrics: pd.DataFrame,
    use_svg: bool = False,
) -> None:
    """
    Utils. Plots the metrics for this analysis.
    """
    extension = "svg" if use_svg else "png"

    if metrics.empty:
        print("!!!WARNING!!! Empty metrics frame, cannot plot.")
        return

    # Split by glimpses types
    for glimpse_type, glimpse_type_metrics in metrics.groupby(
        "glimpse_type", sort=False
    ):
        glimpse_type_name = glimpse_type.lower().replace(" ", "_")

        # For each studied param and algo
        for param_name, param_metrics in glimpse_type_metrics.groupby(
            "param_name", sort=False
        ):
            for raw_algo, algo_metrics in param_metrics.groupby("raw_algo", sort=False):

                print(f"    Plotting for {param_name} and {raw_algo}.")

                # Create new columns containing param_value and other_param_value
                algo_metrics["name_with_run_value"] = np.where(
                    algo_metrics["watermark"],
                    "Run_with_" + algo_metrics["param_value"].astype(str),
                    "Non-Watermarked",
                )
                algo_metrics["name_with_run_and_detection_value"] = (
                    "Detection_with_"
                    + algo_metrics["other_param_value"].astype(str)
                    + "_"
                    + algo_metrics["name_with_run_value"]
                )
                algo_metrics["run_value"] = "Run_with_" + algo_metrics[
                    "param_value"
                ].astype(str)
                algo_metrics["run_and_detection_value"] = (
                    "Run_with_"
                    + algo_metrics["param_value"].astype(str)
                    + "_Detection_with_"
                    + algo_metrics["other_param_value"].astype(str)
                )

                # Plot raw detection
                labels = algo_metrics["name_with_run_and_detection_value"].unique()
                colors = sns.color_palette("Paired", len(labels))
                if len(labels) > 1:
                    colors = [
                        color
                        for i in range(0, len(colors), 2)
                        for color in (colors[i + 1], colors[i])
                    ]
                colors_dict = dict(zip(labels, colors))
                all_plots(
                    file_name=f"{save_dir}/sensitivity_{glimpse_type_name}_{raw_algo}_{param_name}_raw_detection.{extension}",
                    data_frame=algo_metrics,
                    colors_dict=colors_dict,
                    xdata="",
                    xlabel="",
                    ydatas=["watermarked_detection"],
                    ylabels=["Raw Watermark Detection"],
                    column="env_exp_name",
                    column_order=env_order,
                    column_titles=env_names,
                    hue="name_with_run_and_detection_value",
                    interval=True,
                )

                # Plot episode reward
                labels = algo_metrics["name_with_run_value"].unique()
                colors = sns.color_palette("colorblind", len(labels))
                colors_dict = dict(zip(labels, colors))
                all_plots(
                    file_name=f"{save_dir}/sensitivity_{glimpse_type_name}_{raw_algo}_{param_name}_episode_reward.{extension}",
                    data_frame=algo_metrics,
                    colors_dict=colors_dict,
                    xdata="",
                    xlabel="",
                    ydatas=["episode_reward"],
                    ylabels=["Episode Reward"],
                    column="env_exp_name",
                    column_order=env_order,
                    column_titles=env_names,
                    hue="name_with_run_value",
                    interval=True,
                )

                # Plot ROC area if non-watermark data
                if any(~algo_metrics["watermark"]) and any(algo_metrics["watermark"]):

                    # Compute the ROC score for each couple name_with_run_and_detection_value
                    target_fpr = 0.01
                    roc_auc_frame, roc_frame = compute_roc_scores(
                        metrics=algo_metrics,
                        algo_col="run_and_detection_value",
                        target_fpr=target_fpr,
                    )

                    labels = algo_metrics["run_and_detection_value"].unique()
                    colors = sns.color_palette("colorblind", len(labels))
                    colors_dict = dict(zip(labels, colors))
                    colors_dict["base"] = "0"

                    all_plots(
                        file_name=f"{save_dir}/sensitivity_{glimpse_type_name}_{raw_algo}_{param_name}_roc_auc.{extension}",
                        data_frame=roc_auc_frame,
                        colors_dict=colors_dict,
                        xdata="",
                        xlabel="",
                        ydatas=["roc_auc"],
                        ylabels=["Area under the ROC curve"],
                        column="env_exp_name",
                        column_order=env_order,
                        column_titles=env_names,
                        hue="run_and_detection_value",
                        legend_columns=1,
                        legend_bottom_size=0.2,
                        interval=True,
                        ymin=-0.02,
                        ymax=1.02,
                    )
                    all_plots(
                        file_name=f"{save_dir}/sensitivity_{glimpse_type_name}_{raw_algo}_{param_name}_tpr_at_{target_fpr}.{extension}",
                        data_frame=roc_auc_frame,
                        colors_dict=colors_dict,
                        xdata="",
                        xlabel="",
                        ydatas=["tpr_at_target_fpr"],
                        ylabels=[f"TPR @ FPR = {target_fpr * 100} %"],
                        column="env_exp_name",
                        column_order=env_order,
                        column_titles=env_names,
                        hue="run_and_detection_value",
                        legend_columns=1,
                        legend_bottom_size=0.2,
                        interval=True,
                    )
                    all_plots(
                        file_name=f"{save_dir}/sensitivity_{glimpse_type_name}_{raw_algo}_{param_name}_roc.{extension}",
                        data_frame=roc_frame,
                        colors_dict=colors_dict,
                        xdata="fpr",
                        xlabel="False Positive Rate",
                        ydatas=["tpr"],
                        ylabels=["True Positive Rate"],
                        column="env_exp_name",
                        column_order=env_order,
                        column_titles=env_names,
                        hue="run_and_detection_value",
                    )
