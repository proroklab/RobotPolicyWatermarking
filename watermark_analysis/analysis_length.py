import gc
import os
from typing import Any, Tuple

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


def analysis_length(
    num_replications: int,
    use_realistic_reset: bool,
    save_dir: str,
    save_gif: bool,
    min_length: int,
    max_length: int,
    number_intermediate_length: int,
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
    Perform the length analysis.
    Perform evaluations of different lengths in the environment.

    Args:
        num_replications: the number of replications of the analysis.
        use_realistic_reset: if True, uses a reset with no teleportation
            and new target when reached.
        save_dir: the folder to save the metrics in.
        save_gif: if True, save a gif for every rollouts.
        min_length: minimum length to test.
        max_length: maximum length to test.
        number_intermediate_length: number of intermediate lengths to test.
        env_factory: the factry of the environment in which to evaluate.
        num_workers: number of workers.
        loaded_model_folder: the folder to load the normalisation files
            for the environment.
        policy_module: the policy to rollout.
        watermarking: the watermarking startegy to apply.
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

    # Compute all the lengths to evaluate (uniform coverage)
    delta_length = (max_length - min_length) / (number_intermediate_length + 1)
    lengths = np.arange(number_intermediate_length + 2) * delta_length + min_length
    lengths[-1] = max_length
    lengths = np.floor(lengths).astype(int)
    print(f"-> Testing {len(lengths)} values: {lengths}")

    # Define the visualisation environment
    env = env_factory.get_visualisation_environment(
        environment_device=environment_device,
        num_workers=num_workers,
        save_frames=save_gif or use_remote_camera_feed_glimpses,
        norm_load=True,
        norm_file=os.path.join(loaded_model_folder, "observation_norm.pt"),
        realistic_reset=use_realistic_reset,
    )

    # Perform the runs
    metrics = pd.DataFrame()
    glimpses_metrics = pd.DataFrame()
    with torch.no_grad():

        for length in lengths:

            # Batch replications based on number of workers
            num_batches = (num_replications + num_workers - 1) // num_workers
            print(
                f"    Running {num_replications} replications for length {length}, on {num_workers} workers, split in {num_batches} batches."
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
                if use_remote_camera_feed_glimpses or save_gif:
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
                    if use_remote_camera_feed_glimpses or save_gif:
                        all_frames = all_frames[:-extra_replications]

                # Perform detection
                for num_replication in range(all_observations.shape[0]):

                    rep_id = np.random.randint(0, 1000000)
                    episode_reward = all_episode_reward[num_replication]
                    observations = all_observations[num_replication]
                    actions = all_actions[num_replication]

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
                                    f"rollout_watermark_{rep_id}_trajectories.png",
                                )
                                visualisation_frame_file = os.path.join(
                                    save_dir,
                                    f"rollout_watermark_{rep_id}_video_debugging.png",
                                )
                                visualisation_video_file = os.path.join(
                                    save_dir,
                                    f"rollout_watermark_{rep_id}_video_debugging.mp4",
                                )
                            else:
                                visualisation_trajectory_file = os.path.join(
                                    save_dir,
                                    f"rollout_{rep_id}_trajectories.png",
                                )
                                visualisation_frame_file = os.path.join(
                                    save_dir,
                                    f"rollout_{rep_id}_video_debugging.png",
                                )
                                visualisation_video_file = os.path.join(
                                    save_dir,
                                    f"rollout_{rep_id}_video_debugging.mp4",
                                )

                        frames = all_frames[num_replication]
                        time_glimpses, glimpses = (
                            watermarking.get_remote_camera_feed_glimpses(
                                frames=frames,
                                frames_dt=env_factory.delta_t,
                                env_factory=env_factory,
                                env=env,
                                idx_worker=num_replication,
                                initial_observation=observations[0, :],
                                visualisation_trajectory_file=visualisation_trajectory_file,
                                visualisation_trajectory_ground_truth=visualisation_trajectory_ground_truth,
                                visualisation_frame_file=visualisation_frame_file,
                                visualisation_video_file=visualisation_video_file,
                            )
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
                    new_metrics = pd.DataFrame()
                    new_metrics["watermarked_detection"] = [watermarked_detection]
                    new_metrics["sum_reward"] = np.sum(reward)
                    new_metrics["avg_reward"] = np.average(reward)
                    new_metrics["length"] = length
                    new_metrics["rep"] = rep_id
                    new_metrics["rollout"] = rep_id
                    new_metrics["watermark"] = apply_watermarking
                    new_metrics["rep_length_watermark"] = (
                        f"{length} - Watermark - {rep_id}"
                        if apply_watermarking
                        else f"{length} - {rep_id}"
                    )
                    new_metrics["env_exp_name"] = env_factory.exp_name
                    new_metrics["env_name"] = env_factory.name
                    new_metrics["algo"] = complete_watermark_name
                    new_metrics["raw_algo"] = watermark_name
                    new_metrics["glimpse_type"] = glimpse_type
                    metrics = pd.concat([metrics, new_metrics], ignore_index=True)

                    # Add glimpses_metrics to dataframe
                    new_metrics = pd.DataFrame()
                    new_metrics["step"] = np.arange(time_glimpses.shape[0])
                    new_metrics["time"] = time_glimpses.cpu().numpy()
                    glimpses = glimpses.cpu().numpy()
                    for i in range(glimpses.shape[1]):
                        new_metrics[f"glimpses_{i}"] = glimpses[:, i]
                    new_metrics["length"] = length
                    new_metrics["rep"] = rep_id
                    new_metrics["rollout"] = rep_id
                    new_metrics["watermark"] = apply_watermarking
                    new_metrics["rep_length_watermark"] = (
                        f"{length} - Watermark - {rep_id}"
                        if apply_watermarking
                        else f"{length} - {rep_id}"
                    )
                    new_metrics["env_exp_name"] = env_factory.exp_name
                    new_metrics["env_name"] = env_factory.name
                    new_metrics["algo"] = complete_watermark_name
                    new_metrics["raw_algo"] = watermark_name
                    new_metrics["glimpse_type"] = glimpse_type
                    glimpses_metrics = pd.concat(
                        [glimpses_metrics, new_metrics], ignore_index=True
                    )

                    # Save video
                    if save_gif and not use_remote_camera_feed_glimpses:
                        if apply_watermarking:
                            rollout_file_name = os.path.join(
                                save_dir, f"rollout_watermark_{rep_id}.mp4"
                            )
                        else:
                            rollout_file_name = os.path.join(
                                save_dir, f"rollout_{rep_id}.mp4"
                            )
                        frames_for_video = all_frames[num_replication]
                        # NOTE: to make the code faster, downsample the frame before saving the video
                        frames_for_video = frames_for_video[
                            :: env_factory.action_repeat
                        ]
                        fps = max(
                            1,
                            int(
                                1.0 / (env_factory.delta_t * env_factory.action_repeat)
                            ),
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

    return metrics, glimpses_metrics


def plot_length(
    save_dir: str,
    metrics: pd.DataFrame,
    glimpses_metrics: pd.DataFrame,
    use_svg: bool = False,
) -> None:
    """
    Utils. Plots the metrics for this analysis.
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

    # Split by glimpses types
    for glimpse_type, glimpse_type_metrics in metrics.groupby(
        "glimpse_type", sort=False
    ):
        glimpse_type_name = glimpse_type.lower().replace(" ", "_")

        # Plot raw detection
        all_plots(
            file_name=f"{save_dir}/length_{glimpse_type_name}_raw_detection.{extension}",
            data_frame=glimpse_type_metrics,
            colors_dict=colors_dict,
            xdata="length",
            xlabel="Evaluation Length (Timesteps)",
            ydatas=["watermarked_detection"],
            ylabels=["Raw Watermark Detection"],
            column="env_exp_name",
            column_order=env_order,
            column_titles=env_names,
            hue="algo",
            legend_columns=1,
            legend_bottom_size=0.2,
        )

        # Plot average reward
        all_plots(
            file_name=f"{save_dir}/length_{glimpse_type_name}_avg_reward.{extension}",
            data_frame=glimpse_type_metrics,
            colors_dict=colors_dict,
            xdata="length",
            xlabel="Evaluation Length (Timesteps)",
            ydatas=["avg_reward"],
            ylabels=["Average Reward"],
            column="env_exp_name",
            column_order=env_order,
            column_titles=env_names,
            hue="algo",
            legend_columns=1,
            legend_bottom_size=0.2,
        )

        # Plot ROC area if non-watermark data
        if any(~glimpse_type_metrics["watermark"]) and any(
            glimpse_type_metrics["watermark"]
        ):

            # Compute the ROC score for each algo, dividing by lengths
            target_fpr = 0.01
            roc_auc_frame = []
            roc_frame = []
            for raw_algo, sub_glimpse_type_metrics in glimpse_type_metrics.groupby(
                "raw_algo", sort=False
            ):
                sub_roc_auc_frame, sub_roc_frame = compute_roc_scores(
                    metrics=sub_glimpse_type_metrics,
                    algo_col="length",
                    target_fpr=target_fpr,
                )
                sub_roc_auc_frame["raw_algo"] = raw_algo
                sub_roc_frame["raw_algo"] = np.where(
                    sub_roc_frame["length"] == "base",
                    "base",
                    f"{raw_algo}_length_" + sub_roc_frame["length"].astype(str),
                )
                roc_auc_frame.append(sub_roc_auc_frame)
                roc_frame.append(sub_roc_frame)
            roc_auc_frame = pd.concat(roc_auc_frame, ignore_index=True)
            roc_frame = pd.concat(roc_frame, ignore_index=True)

            # Plot
            all_plots(
                file_name=f"{save_dir}/length_{glimpse_type_name}_roc_auc.{extension}",
                data_frame=roc_auc_frame,
                colors_dict=colors_dict,
                xdata="length",
                xlabel="Evaluation Length (Timesteps)",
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
            )
            all_plots(
                file_name=f"{save_dir}/length_{glimpse_type_name}_tpr_at_{target_fpr}.{extension}",
                data_frame=roc_auc_frame,
                colors_dict=colors_dict,
                xdata="length",
                xlabel="Evaluation Length (Timesteps)",
                ydatas=["tpr_at_target_fpr"],
                ylabels=[f"TPR @ FPR = {target_fpr * 100} %"],
                column="env_exp_name",
                column_order=env_order,
                column_titles=env_names,
                hue="raw_algo",
                legend_columns=1,
                legend_bottom_size=0.2,
            )
            labels = roc_frame["raw_algo"].unique()
            colors = sns.color_palette("colorblind", len(labels))
            colors_dict_all_values = dict(zip(labels, colors))
            colors_dict_all_values["base"] = "0"
            all_plots(
                file_name=f"{save_dir}/length_{glimpse_type_name}_roc.{extension}",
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
            )
