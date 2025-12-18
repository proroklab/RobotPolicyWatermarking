import gc
import os
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from tensordict.nn import TensorDictModule, set_composite_lp_aggregate
from torchrl.envs.utils import ExplorationType, set_exploration_type

from plotting.config import env_names, env_order
from plotting.plotting import all_plots
from plotting.roc_curve import compute_roc_scores
from watermark_analysis.watermarked_policy import WatermarkedPolicy

set_composite_lp_aggregate(False).set()


def analysis_episodes(
    num_replications: int,
    length: int,
    use_realistic_reset: bool,
    save_dir: str,
    save_gif: bool,
    env_factory: Any,
    num_workers: int,
    loaded_model_folder: str,
    policy_module: TensorDictModule,
    watermarking: Any,
    watermark_name: str,
    device: torch.device,
    environment_device: torch.device,
    apply_watermarking: bool,
    use_ground_truth_actions_glimpses: bool,
    use_onboard_sensors_glimpses: bool,
    use_remote_camera_feed_glimpses: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Perform the episodes analysis.
    Perform num_replications episodes in the environment
    using default glimpses, and record different metrics.

    Args:
        num_replications: the number of replications of the analysis.
        length: length of one episode.
        use_realistic_reset: if True, uses a reset with no teleportation
            and new target when reached.
        save_dir: the folder to save the metrics in.
        save_gif: if True, save a gif for every rollouts.
        env_factory: the factory of the environment in which to perform
            the episodes for the analysis.
        num_workers: number of workers.
        loaded_model_folder: the folder to load the normalisation files
            for the environment.
        policy_module: the policy to rollout.
        watermarking: the watermarking startegy to apply.
        watermark_name: the name of the watermarking strategy.
        apply_watermarking: whether or not to apply this watermarking.
        use_ground_truth_actions_glimpses
        use_onboard_sensors_glimpses
        use_remote_camera_feed_glimpses
    Returns:
        Three panda dataframes with results, one for the scores,
        one for the sensor datas, and one for the glimpse datas.
    """

    metrics = pd.DataFrame()
    glimpses_metrics = pd.DataFrame()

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

    # Define the visualisation environment
    env = env_factory.get_visualisation_environment(
        environment_device=environment_device,
        num_workers=num_workers,
        save_frames=save_gif or use_remote_camera_feed_glimpses,
        norm_load=True,
        norm_file=os.path.join(loaded_model_folder, "observation_norm.pt"),
        realistic_reset=use_realistic_reset,
    )

    # Perform the rollouts
    with torch.no_grad():

        # Batch replications based on number of workers
        num_batches = (num_replications + num_workers - 1) // num_workers
        print(
            f"    Running {num_replications} rollouts, on {num_workers} workers, split in {num_batches} batches."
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
            if use_remote_camera_feed_glimpses or save_gif:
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
                if use_remote_camera_feed_glimpses or save_gif:
                    all_frames = all_frames[:-extra_replications]

            # Perform detection
            for num_rollout in range(all_observations.shape[0]):

                rollout_id = np.random.randint(0, 1000000)
                episode_reward = all_episode_reward[num_rollout]
                observations = all_observations[num_rollout]
                actions = all_actions[num_rollout]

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

                    # Save GIF parameters
                    visualisation_trajectory_file = None
                    visualisation_trajectory_ground_truth = None
                    visualisation_frame_file = None
                    visualisation_video_file = None
                    if save_gif:
                        visualisation_trajectory_ground_truth = observations[
                            :, env_factory.observation_velocities_index
                        ]
                        if apply_watermarking:
                            visualisation_trajectory_file = os.path.join(
                                save_dir,
                                f"rollout_watermark_{rollout_id}_trajectories.png",
                            )
                            visualisation_frame_file = os.path.join(
                                save_dir,
                                f"rollout_watermark_{rollout_id}_video_debugging.png",
                            )
                            visualisation_video_file = os.path.join(
                                save_dir,
                                f"rollout_watermark_{rollout_id}_video_debugging.mp4",
                            )
                        else:
                            visualisation_trajectory_file = os.path.join(
                                save_dir,
                                f"rollout_{rollout_id}_trajectories.png",
                            )
                            visualisation_frame_file = os.path.join(
                                save_dir,
                                f"rollout_{rollout_id}_video_debugging.png",
                            )
                            visualisation_video_file = os.path.join(
                                save_dir,
                                f"rollout_{rollout_id}_video_debugging.mp4",
                            )

                    frames = all_frames[num_rollout]
                    time_glimpses, glimpses = (
                        watermarking.get_remote_camera_feed_glimpses(
                            frames=frames,
                            frames_dt=env_factory.delta_t,
                            env_factory=env_factory,
                            env=env,
                            idx_worker=num_rollout,
                            initial_observation=observations[0, :],
                            visualisation_trajectory_file=visualisation_trajectory_file,
                            visualisation_trajectory_ground_truth=visualisation_trajectory_ground_truth,
                            visualisation_frame_file=visualisation_frame_file,
                            visualisation_video_file=visualisation_video_file,
                        )
                    )

                step_glimpses = torch.arange(time_glimpses.shape[0])

                # Compute watermark detection
                watermarked_detection = watermarking.get_watermark_detection(
                    time_glimpses=time_glimpses,
                    glimpses=glimpses,
                )

                # Add metrics to dataframe
                metrics, glimpses_metrics = add_metrics_episodes(
                    metrics=metrics,
                    glimpses_metrics=glimpses_metrics,
                    env_factory=env_factory,
                    watermark_name=watermark_name,
                    apply_watermarking=apply_watermarking,
                    rollout_id=rollout_id,
                    length=length,
                    episode_reward=episode_reward.cpu().numpy(),
                    step_glimpses=step_glimpses.cpu().numpy(),
                    time_glimpses=time_glimpses.cpu().numpy(),
                    glimpses=glimpses.cpu().numpy(),
                    watermarked_detection=watermarked_detection,
                    use_ground_truth_actions_glimpses=use_ground_truth_actions_glimpses,
                    use_onboard_sensors_glimpses=use_onboard_sensors_glimpses,
                    use_remote_camera_feed_glimpses=use_remote_camera_feed_glimpses,
                )

                # Save video
                if save_gif and not use_remote_camera_feed_glimpses:
                    if apply_watermarking:
                        rollout_file_name = os.path.join(
                            save_dir, f"rollout_watermark_{rollout_id}.mp4"
                        )
                    else:
                        rollout_file_name = os.path.join(
                            save_dir, f"rollout_{rollout_id}.mp4"
                        )
                    frames_for_video = all_frames[num_rollout]
                    # NOTE: to make the code faster, downsample the frame before saving the video
                    frames_for_video = frames_for_video[:: env_factory.action_repeat]
                    fps = max(
                        1, int(1.0 / (env_factory.delta_t * env_factory.action_repeat))
                    )

                    # Get frame dimensions
                    height, width = frames_for_video[0].shape[:2]

                    # Create VideoWriter object
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    out = cv2.VideoWriter(
                        rollout_file_name, fourcc, fps, (width, height)
                    )

                    # Write frames
                    for frame in frames_for_video:
                        # Convert RGB to BGR for OpenCV
                        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                        out.write(frame_bgr)

                    # Release the VideoWriter
                    out.release()

            # Force cleanup of large tensors and shared memory after each batch
            del tensordict
            del all_episode_reward, all_observations, all_actions
            if use_remote_camera_feed_glimpses or save_gif:
                del all_frames
            gc.collect()

        print(f"    Done with all replications.")

    return metrics, glimpses_metrics


def add_metrics_episodes(
    metrics: pd.DataFrame,
    glimpses_metrics: pd.DataFrame,
    env_factory: Any,
    watermark_name: str,
    apply_watermarking: bool,
    rollout_id: int,
    length: int,
    episode_reward: np.ndarray,
    step_glimpses: np.ndarray,
    time_glimpses: np.ndarray,
    glimpses: np.ndarray,
    watermarked_detection: float,
    use_ground_truth_actions_glimpses: bool = False,
    use_onboard_sensors_glimpses: bool = False,
    use_remote_camera_feed_glimpses: bool = False,
    use_remote_motion_capture_glimpses: bool = False,
    debug: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Utils.
    Add the metrics for the current run to the dataframe of all metrics.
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
    elif use_remote_motion_capture_glimpses:
        glimpse_type = "Remote Motion Capture"
    else:
        assert 0, "\n!!!ERROR!!! No valid glimpse."
    final_episode_reward = episode_reward[-1].squeeze()
    if debug:
        print(f"    Watermark Detection: {watermarked_detection}.")
        print(f"    Episode Reward: {final_episode_reward}.")

    # 1. Standard metrics
    new_metrics = pd.DataFrame()

    # Add scores
    new_metrics["watermarked_detection"] = [watermarked_detection]
    new_metrics["episode_reward"] = [final_episode_reward]

    # Add to existing dataframe
    new_metrics["rep"] = rollout_id
    new_metrics["rollout"] = rollout_id
    new_metrics["length"] = length
    new_metrics["watermark"] = apply_watermarking
    new_metrics["rollout_watermark"] = (
        f"Watermark - {rollout_id}" if apply_watermarking else f"{rollout_id}"
    )
    new_metrics["env_name"] = env_factory.name
    new_metrics["env_exp_name"] = env_factory.exp_name
    new_metrics["algo"] = complete_watermark_name
    new_metrics["raw_algo"] = watermark_name
    new_metrics["glimpse_type"] = glimpse_type
    metrics = pd.concat([metrics, new_metrics], ignore_index=True)

    # 2. Glimpses metrics
    new_metrics = pd.DataFrame()

    # Add glimpses
    new_metrics["step"] = np.arange(time_glimpses.shape[0])
    new_metrics["time"] = time_glimpses
    for i in range(glimpses.shape[1]):
        new_metrics[f"glimpses_{i}"] = glimpses[:, i]

    # Add to existing dataframe
    new_metrics["rep"] = rollout_id
    new_metrics["rollout"] = rollout_id
    new_metrics["length"] = length
    new_metrics["watermark"] = apply_watermarking
    new_metrics["rollout_watermark"] = (
        f"Watermark - {rollout_id}" if apply_watermarking else f"{rollout_id}"
    )
    new_metrics["env_name"] = env_factory.name
    new_metrics["env_exp_name"] = env_factory.exp_name
    new_metrics["algo"] = complete_watermark_name
    new_metrics["raw_algo"] = watermark_name
    new_metrics["glimpse_type"] = glimpse_type
    glimpses_metrics = pd.concat([glimpses_metrics, new_metrics], ignore_index=True)

    return metrics, glimpses_metrics


def plot_episodes(
    save_dir: str,
    metrics: pd.DataFrame,
    glimpses_metrics: pd.DataFrame,
    use_svg: bool = False,
    anonymity: bool = False,
) -> None:
    """
    Utils. Plots the metrics for this analysis.
    WARNING: Anonymity plots require specific data that need to be
    computed before calling this function (see evaluate_watermark_policy.py).
    Args:
        save_dir: folder to save the resulting plots.
        metrics: dataframe containing main metrics to plot.
        glimpses_metrics: dataframe containing glimpses metrics top plot.
        use_svg: if True, save as svg, else as png.
        anonymity: if True, plot the Anonymity plot instead of normal plots.
    """
    extension = "svg" if use_svg else "png"

    if metrics.empty:
        print("!!!WARNING!!! Empty metrics frame, cannot plot.")
        return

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

    # Plot episode reward with common non-watermarked
    if any(~metrics["watermark"]) and any(metrics["watermark"]):
        non_watermark_common_algo = metrics[
            metrics["algo"].str.contains("Non-Watermarked")
        ]["algo"].values[0:1]
        if non_watermark_common_algo.shape[0] == 0:
            non_watermark_common_algo = metrics[
                metrics["algo"].str.contains("non-watermarked")
            ]["algo"].values[0:1]
        common_algos = metrics["raw_algo"].unique()
        common_algos = np.concat([common_algos, non_watermark_common_algo])
        common_metrics = metrics[metrics["algo"].isin(common_algos)].copy()
        common_metrics["algo"] = common_metrics["algo"].replace(
            non_watermark_common_algo[0], "Non-Watermarked"
        )
        watermarked = common_metrics[common_metrics["algo"] != "Non-Watermarked"]
        non_watermarked = common_metrics[common_metrics["algo"] == "Non-Watermarked"]
        common_metrics = pd.concat([watermarked, non_watermarked], ignore_index=True)
        common_colors_dict = colors_dict.copy()
        common_colors_dict = {"Non-Watermarked": (0, 0, 0), **common_colors_dict}
        all_plots(
            file_name=f"{save_dir}/episodes_common_episode_reward.{extension}",
            data_frame=common_metrics,
            colors_dict=common_colors_dict,
            xdata="time",
            xlabel="Time (s)",
            ydatas=["episode_reward"],
            ylabels=["Episode Reward"],
            column="env_exp_name",
            column_order=env_order,
            column_titles=env_names,
            hue="algo",
            interval=True,
        )

    # Split by glimpses types
    for glimpse_type, glimpse_type_metrics in metrics.groupby(
        "glimpse_type", sort=False
    ):
        glimpse_type_name = glimpse_type.lower().replace(" ", "_")

        # Check if projection column exists, if yes, iterate over projection values
        has_projection = (
            "projection" in glimpse_type_metrics.columns
            and not glimpse_type_metrics["projection"].isna().all()
        )
        projection_groups = (
            glimpse_type_metrics.groupby("projection", sort=False)
            if has_projection
            else [("", glimpse_type_metrics)]
        )

        for projection_key, projection_metrics in projection_groups:

            # Create suffixe for files
            if has_projection:
                projection_str = (
                    str(projection_key).replace(".00", "").replace(".", "_")
                )
                file_suffix = f"{glimpse_type_name}_projection_{projection_str}"
            else:
                file_suffix = glimpse_type_name

            # Standard plots (not for anonnimity)
            if not anonymity:

                # Plot raw detection
                all_plots(
                    file_name=f"{save_dir}/episodes_{file_suffix}_raw_detection.{extension}",
                    data_frame=projection_metrics,
                    colors_dict=colors_dict,
                    xdata="time",
                    xlabel="Time (s)",
                    ydatas=["watermarked_detection", "episode_reward"],
                    ylabels=["Raw Watermark Detection", "Episode Reward"],
                    column="env_exp_name",
                    column_order=env_order,
                    column_titles=env_names,
                    hue="algo",
                    interval=True,
                )

                # Plot episode reward with common non-watermarked
                if any(~projection_metrics["watermark"]) and any(
                    projection_metrics["watermark"]
                ):
                    non_watermark_common_algo = projection_metrics[
                        projection_metrics["algo"].str.contains("Non-Watermarked")
                    ]["algo"].values[0:1]
                    if non_watermark_common_algo.shape[0] == 0:
                        non_watermark_common_algo = projection_metrics[
                            projection_metrics["algo"].str.contains("non-watermarked")
                        ]["algo"].values[0:1]
                    common_algos = projection_metrics["raw_algo"].unique()
                    common_algos = np.concat([common_algos, non_watermark_common_algo])
                    common_metrics = projection_metrics[
                        projection_metrics["algo"].isin(common_algos)
                    ].copy()
                    common_metrics["algo"] = common_metrics["algo"].replace(
                        non_watermark_common_algo[0], "Non-Watermarked"
                    )
                    watermarked = common_metrics[
                        common_metrics["algo"] != "Non-Watermarked"
                    ]
                    non_watermarked = common_metrics[
                        common_metrics["algo"] == "Non-Watermarked"
                    ]
                    common_metrics = pd.concat(
                        [watermarked, non_watermarked], ignore_index=True
                    )
                    common_colors_dict = colors_dict.copy()
                    common_colors_dict = {
                        "Non-Watermarked": (0, 0, 0),
                        **common_colors_dict,
                    }
                    all_plots(
                        file_name=f"{save_dir}/episodes_{file_suffix}_common_episode_reward.{extension}",
                        data_frame=common_metrics,
                        colors_dict=common_colors_dict,
                        xdata="time",
                        xlabel="Time (s)",
                        ydatas=["episode_reward"],
                        ylabels=["Episode Reward"],
                        column="env_exp_name",
                        column_order=env_order,
                        column_titles=env_names,
                        hue="algo",
                        interval=True,
                    )

                # Plot ROC and ROC area if non-watermark data
                if any(~projection_metrics["watermark"]) and any(
                    projection_metrics["watermark"]
                ):

                    # Compute the ROC score
                    target_fpr = 0.01
                    roc_auc_frame, roc_frame = compute_roc_scores(
                        metrics=projection_metrics,
                        target_fpr=target_fpr,
                    )

                    # Plot
                    all_plots(
                        file_name=f"{save_dir}/episodes_{file_suffix}_roc_auc.{extension}",
                        data_frame=roc_auc_frame,
                        colors_dict=colors_dict,
                        xdata="time",
                        xlabel="Time (s)",
                        ydatas=["roc_auc"],
                        ylabels=["Area under the ROC curve"],
                        column="env_exp_name",
                        column_order=env_order,
                        column_titles=env_names,
                        hue="raw_algo",
                        interval=True,
                        ymin=-0.02,
                        ymax=1.02,
                    )
                    all_plots(
                        file_name=f"{save_dir}/episodes_{file_suffix}_tpr_at_{target_fpr}.{extension}",
                        data_frame=roc_auc_frame,
                        colors_dict=colors_dict,
                        xdata="time",
                        xlabel="Time (s)",
                        ydatas=["tpr_at_target_fpr"],
                        ylabels=[f"TPR @ FPR = {target_fpr * 100} %"],
                        column="env_exp_name",
                        column_order=env_order,
                        column_titles=env_names,
                        hue="raw_algo",
                        interval=True,
                    )
                    colors_dict["base"] = "0"
                    all_plots(
                        file_name=f"{save_dir}/episodes_{file_suffix}_roc.{extension}",
                        data_frame=roc_frame,
                        colors_dict=colors_dict,
                        xdata="fpr",
                        xlabel="False Positive Rate",
                        ydatas=["tpr"],
                        ylabels=["True Positive Rate"],
                        column="env_exp_name",
                        column_order=env_order,
                        column_titles=env_names,
                        hue="raw_algo",
                    )

            # Anonymity plots (WARNING: assume correct data)
            else:

                # Plot anonymity raw detection
                all_plots(
                    file_name=f"{save_dir}/episodes_anonymity_{file_suffix}_raw_detection.{extension}",
                    data_frame=projection_metrics,
                    colors_dict=colors_dict,
                    xdata="time",
                    xlabel="Time (s)",
                    ydatas=["watermarked_detection", "episode_reward"],
                    ylabels=["Raw Watermark Detection", "Episode Reward"],
                    column="env_exp_name",
                    column_order=env_order,
                    column_titles=env_names,
                    hue="algo",
                    interval=True,
                )

                # Plot ROC and ROC area if non-watermark data
                if any(~projection_metrics["watermark"]) and any(
                    projection_metrics["watermark"]
                ):

                    # Compute the ROC score
                    target_fpr = 0.01
                    roc_auc_frame, roc_frame = compute_roc_scores(
                        metrics=projection_metrics,
                        target_fpr=target_fpr,
                    )

                    roc_auc_frame["neg_roc_auc"] = 1 - roc_auc_frame["roc_auc"]
                    all_plots(
                        file_name=f"{save_dir}/episodes_anonymity_{file_suffix}.{extension}",
                        data_frame=roc_auc_frame,
                        colors_dict=colors_dict,
                        xdata="time",
                        xlabel="Time (s)",
                        ydatas=["neg_roc_auc"],
                        ylabels=["Anonymity"],
                        column="env_exp_name",
                        column_order=env_order,
                        column_titles=env_names,
                        hue="raw_algo",
                        interval=True,
                        ymin=-0.02,
                        ymax=1.02,
                    )

    # Get color frames
    def plot_fn(
        file_name: str,
        data_frame: pd.DataFrame,
        colors_dict: Dict,
        ydatas: List,
        ylabels: List,
        hue: str,
        **kwargs,
    ):
        all_plots(
            file_name=file_name,
            data_frame=data_frame,
            colors_dict=colors_dict,
            xdata="time",
            xlabel="Time (s)",
            ydatas=ydatas,
            ylabels=ylabels,
            column="algo",
            column_order=[],
            column_titles={},
            hue=hue,
            **kwargs,
        )

    if not glimpses_metrics.empty:

        # Plot per glimpse type
        labels = metrics["rollout_watermark"].unique()
        colors = sns.color_palette("colorblind", len(labels))
        colors_dict = dict(zip(labels, colors))
        for glimpse_type in glimpses_metrics["glimpse_type"].unique():
            glimpses_glimpses_metrics = glimpses_metrics[
                glimpses_metrics["glimpse_type"] == glimpse_type
            ]
            glimpse_type_name = glimpse_type.lower().replace(" ", "_")

            # Check if projection column exists, if yes, iterate over projection values
            has_projection = (
                "projection" in glimpses_glimpses_metrics.columns
                and not glimpses_glimpses_metrics["projection"].isna().all()
            )
            projection_groups = (
                glimpses_glimpses_metrics.groupby("projection", sort=False)
                if has_projection
                else [("", glimpses_glimpses_metrics)]
            )

            for projection_key, projection_glimpses_metrics in projection_groups:

                # Create suffixe for files
                if has_projection:
                    projection_str = (
                        str(projection_key).replace(".00", "").replace(".", "_")
                    )
                    file_suffix = f"{glimpse_type_name}_projection_{projection_str}"
                else:
                    file_suffix = glimpse_type_name

                for (
                    env_exp_name,
                    sub_glimpses_metrics,
                ) in projection_glimpses_metrics.groupby("env_exp_name", sort=False):
                    ydatas = [
                        col for col in sub_glimpses_metrics.columns if "glimpses" in col
                    ]
                    plot_fn(
                        file_name=f"{save_dir}/{env_exp_name}_episodes_{file_suffix}_glimpses.{extension}",
                        data_frame=sub_glimpses_metrics,
                        ydatas=ydatas,
                        ylabels=ydatas,
                        hue="rollout_watermark",
                        colors_dict=colors_dict,
                    )

        # Plot per rep
        labels = metrics["glimpse_type"].unique()
        colors = sns.color_palette("colorblind", len(labels))
        colors_dict = dict(zip(labels, colors))
        for rollout_watermark in glimpses_metrics["rollout_watermark"].unique():
            glimpses_glimpses_metrics = glimpses_metrics[
                glimpses_metrics["rollout_watermark"] == rollout_watermark
            ]

            # Check if projection column exists, if yes, iterate over projection values
            has_projection = (
                "projection" in glimpses_glimpses_metrics.columns
                and not glimpses_glimpses_metrics["projection"].isna().all()
            )
            projection_groups = (
                glimpses_glimpses_metrics.groupby("projection", sort=False)
                if has_projection
                else [("", glimpses_glimpses_metrics)]
            )

            for projection_key, projection_glimpses_metrics in projection_groups:

                # Create suffixe for files
                if has_projection:
                    projection_str = (
                        str(projection_key).replace(".00", "").replace(".", "_")
                    )
                    file_suffix = f"{rollout_watermark}_projection_{projection_str}"
                else:
                    file_suffix = rollout_watermark

                for (
                    env_exp_name,
                    sub_glimpses_metrics,
                ) in projection_glimpses_metrics.groupby("env_exp_name", sort=False):
                    ydatas = [
                        col for col in sub_glimpses_metrics.columns if "glimpses" in col
                    ]
                    plot_fn(
                        file_name=f"{save_dir}/{env_exp_name}_episodes_{file_suffix}_glimpses.{extension}",
                        data_frame=sub_glimpses_metrics,
                        ydatas=ydatas,
                        ylabels=ydatas,
                        hue="glimpse_type",
                        colors_dict=colors_dict,
                        height_per_line=5,
                        width_per_col=10,
                    )
