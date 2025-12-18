import ast
import os
import traceback

import cv2
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from tensordict.nn import set_composite_lp_aggregate

from environments.set_up_environment import set_up_environment
from plotting.config import env_names, env_order
from plotting.loading import load_rl_training
from plotting.plotting import all_plots
from plotting.utils import process_args

set_composite_lp_aggregate(False).set()


def main() -> None:
    """
    Script to combine and visualise multiple outputs of train_policy.py.
    """

    # Configuration (can be configured here or in command line, e.g. outputs=other_outputs)
    base_args = {
        "outputs": "outputs",  # Folder to load results from
        "plots": "plots",  # Folder to save plots in
        "load_dataframe": False,  # If True, reload plots_csv content
        "exclude_algos": "",  # Algos to exclude - separated with '|'
        "success_rate": False,  # If True, compute the success rate of the policy
        "num_success_rate": 20,  # Number of rollouts for success rate (do not save visualisations)
        "rollouts": False,  # If True, visualise rollouts of the policy
        "num_rollouts": 10,  # Number of rollouts for visualisation
        "device": "cpu",
        "environment_device": "cpu",
    }

    # Plotting configuration (has to be modified here)
    always_name: list = []
    not_name: list = ["env_other_args", "folder"]
    replace_name: dict = {
        # Others
        "  ": " ",
        " .0": " ",
    }
    order: list = [
        "ppo",
    ]

    # Process inputs
    args = process_args(defaults=base_args)
    exclude_algos = args.exclude_algos.rstrip().split("|")
    assert os.path.exists(args.outputs), "\n!!!ERROR!!! Empty result folder.\n"

    # Set devices
    device = torch.device(args.device)
    environment_device = torch.device(args.environment_device)

    # Create results folder if needed
    try:
        if not os.path.exists(args.plots):
            os.mkdir(args.plots)
        if not os.path.exists(f"{args.plots}_csv"):
            os.mkdir(f"{args.plots}_csv")
    except Exception:
        print("\n!!!WARNING!!! Cannot create folders for plots.")
        traceback.print_exc()

    # Load everything
    config_frame, metrics = load_rl_training(
        results=args.outputs,
        plots=args.plots,
        exclude_algos=exclude_algos,
        not_name=not_name,
        always_name=always_name,
        replace_name=replace_name,
        order=order,
        load_dataframe=args.load_dataframe,
    )

    # Create the color dict
    labels = config_frame["algo"].unique()
    colors = sns.color_palette("colorblind", len(labels))
    colors_dict = dict(zip(labels, colors))

    print("\nPlotting training datas.")

    # Plot convergence
    file_name = f"{args.plots}/convergence.png"
    all_plots(
        file_name=file_name,
        data_frame=metrics,
        colors_dict=colors_dict,
        xdata="step",
        xlabel="Number of Steps",
        ydatas=["eval_sum_reward", "eval_step_count"],
        ylabels=["Episode Sum of Reward (Test)", "Episode Length (Test)"],
        column="env_exp_name",
        column_order=env_order,
        column_titles=env_names,
        hue="algo",
    )

    # Plot success rate
    if args.success_rate:
        print("\nGetting succes-rate datas.")

        # Visualise some rollouts
        succes_rate_frame = success_rate(
            plots=args.plots,
            config_frame=config_frame,
            num_success_rate=args.num_success_rate,
            device=device,
            environment_device=environment_device,
        )

    # Plot rollouts
    if args.rollouts:
        print("\nGetting rollouts datas.")

        # Visualise some rollouts
        rollout(
            plots=args.plots,
            config_frame=config_frame,
            num_rollouts=args.num_rollouts,
            device=device,
            environment_device=environment_device,
        )

    print("\nDone with analysis.")


#########################
# Success Rate function #


def success_rate(
    plots: str,
    config_frame: pd.DataFrame,
    num_success_rate: int,
    device: torch.device,
    environment_device: torch.device,
) -> pd.DataFrame:

    metrics = pd.DataFrame()

    # For each environment
    for env_exp_name, env_config_frame in config_frame.groupby(
        "env_exp_name", sort=False
    ):

        category = env_config_frame["env.category"].values[0]
        env_name = env_config_frame["env.name"].values[0]
        episode_length = env_config_frame["env.episode_length"].values[0]
        env_frequency = env_config_frame["env.env_frequency"].values[0]
        policy_frequency = env_config_frame["env.policy_frequency"].values[0]
        env_other_args = env_config_frame["env_other_args"].values[0]
        if isinstance(env_other_args, str):
            env_other_args = ast.literal_eval(env_other_args)

        # Initialise the environment
        env_factory = set_up_environment(
            category=category,
            exp_name=env_exp_name,
            name=env_name,
            episode_length=episode_length,
            env_frequency=env_frequency,
            policy_frequency=policy_frequency,
            device=device,
            **env_other_args,
        )

        # For each algo
        for algo, algo_config_frame in env_config_frame.groupby("algo", sort=False):

            # For each rep
            for rep, folder in enumerate(algo_config_frame["folder"]):

                # Reload the policy
                policy_module = torch.load(
                    os.path.join(folder, "policy_module.pt"), weights_only=False
                )
                visu_env = env_factory.get_visualisation_environment(
                    environment_device=environment_device,
                    norm_load=True,
                    norm_file=os.path.join(folder, "observation_norm.pt"),
                )

                # Perform num_success_rate rollouts
                print(
                    f"  Performing {num_success_rate} rollouts in {env_exp_name} with rep {rep} of {algo}."
                )
                successes = 0
                with torch.no_grad():

                    for _ in range(num_success_rate):

                        # Rollout
                        tensordict = visu_env.rollout(
                            max_steps=episode_length,
                            policy=policy_module,
                            auto_cast_to_device=True,
                            break_when_any_done=True,
                        )
                        info = env_factory.get_tensor(tensordict, env_factory.info_key)
                        if "success" not in info.keys():
                            assert (
                                0
                            ), "!!!ERROR!!! success is not part of the infos for this task, cannot compute success rate."
                        successes += info["success"].squeeze(-1)[-1].item()

                # Add metrics
                new_metrics = pd.DataFrame()
                new_metrics["env_name"] = [env_name]
                new_metrics["env_exp_name"] = [env_exp_name]
                new_metrics["algo"] = algo
                new_metrics["rep"] = rep
                new_metrics["success_rate"] = successes / num_success_rate
                metrics = pd.concat([metrics, new_metrics], ignore_index=True)

                print(
                    f"  Done with rollouts. Success rate: {successes / num_success_rate}."
                )

    # Plot success rate
    labels = metrics["algo"].unique()
    colors = sns.color_palette("colorblind", len(labels))
    colors_dict = dict(zip(labels, colors))
    file_name = f"{plots}/success_rate.png"
    all_plots(
        file_name=file_name,
        data_frame=metrics,
        colors_dict=colors_dict,
        xdata="",
        xlabel="",
        ydatas=["success_rate"],
        ylabels=[f"Success Rate ({num_success_rate} reps)"],
        column="env_exp_name",
        column_order=env_order,
        column_titles=env_names,
        hue="algo",
        interval=True,
    )

    return metrics


####################
# Rollout function #


def rollout(
    plots: str,
    config_frame: pd.DataFrame,
    num_rollouts: int,
    device: torch.device,
    environment_device: torch.device,
) -> None:

    # For each environment
    for env_exp_name, env_config_frame in config_frame.groupby(
        "env_exp_name", sort=False
    ):

        category = env_config_frame["env.category"].values[0]
        env_name = env_config_frame["env.name"].values[0]
        episode_length = env_config_frame["env.episode_length"].values[0]
        env_frequency = env_config_frame["env.env_frequency"].values[0]
        policy_frequency = env_config_frame["env.policy_frequency"].values[0]
        env_other_args = env_config_frame["env_other_args"].values[0]
        if isinstance(env_other_args, str):
            env_other_args = ast.literal_eval(env_other_args)

        # Initialise the environment
        env_factory = set_up_environment(
            category=category,
            exp_name=env_exp_name,
            name=env_name,
            episode_length=episode_length,
            env_frequency=env_frequency,
            policy_frequency=policy_frequency,
            device=device,
            **env_other_args,
        )

        # For each algo
        for algo, algo_config_frame in env_config_frame.groupby("algo", sort=False):

            # For each rep
            for rep, folder in enumerate(algo_config_frame["folder"]):

                # Reload the policy
                policy_module = torch.load(
                    os.path.join(folder, "policy_module.pt"), weights_only=False
                )
                visu_env = env_factory.get_visualisation_environment(
                    environment_device=environment_device,
                    save_frames=True,
                    norm_load=True,
                    norm_file=os.path.join(folder, "observation_norm.pt"),
                )

                # Logging
                all_rollouts_metrics = pd.DataFrame()
                print(
                    f"Performing rollouts in {env_exp_name} with rep {rep} of {algo}."
                )

                # Perform num_rollouts rollouts
                with torch.no_grad():

                    for num_rollout in range(num_rollouts):

                        print(
                            f"    Running rollout {num_rollout + 1} / {num_rollouts}."
                        )

                        # Rollout
                        tensordict = visu_env.rollout(
                            max_steps=episode_length,
                            policy=policy_module,
                            auto_cast_to_device=True,
                            break_when_any_done=True,
                        )

                        # Add metrics
                        episode_reward = env_factory.get_intrastep(
                            tensordict, "episode_reward"
                        )
                        episode_reward = episode_reward.squeeze(-1).cpu().numpy()
                        action = env_factory.get_intrastep(tensordict, "actions")
                        action = action.cpu().numpy()
                        observation = env_factory.get_intrastep(
                            tensordict, "observations"
                        )
                        observation = observation.cpu().numpy()
                        steps = env_factory.get_intrastep(tensordict, "steps")
                        steps = steps.squeeze(-1).cpu().numpy()

                        metrics = pd.DataFrame()
                        metrics["sum_reward"] = episode_reward
                        metrics["reward"] = np.diff(episode_reward, prepend=0)
                        metrics["action_x"] = action[
                            :, env_factory.action_velocities_index[0]
                        ]
                        metrics["action_y"] = action[
                            :, env_factory.action_velocities_index[1]
                        ]
                        metrics["pos_x"] = observation[
                            :, env_factory.observation_positions_index[0]
                        ]
                        metrics["pos_y"] = observation[
                            :, env_factory.observation_positions_index[1]
                        ]
                        vel_x = observation[
                            :, env_factory.observation_velocities_index[0]
                        ]
                        vel_y = observation[
                            :, env_factory.observation_velocities_index[1]
                        ]
                        metrics["vel_x"] = vel_x
                        metrics["vel_y"] = vel_y
                        metrics["step"] = steps
                        metrics["rollout"] = num_rollout
                        metrics["acc_x"] = (
                            np.diff(vel_x, prepend=0) / env_factory.delta_t
                        )
                        metrics["acc_y"] = (
                            np.diff(vel_y, prepend=0) / env_factory.delta_t
                        )
                        all_rollouts_metrics = pd.concat(
                            [all_rollouts_metrics, metrics], ignore_index=True
                        )

                        # Save to video
                        rollout_file_name = f"{plots}/rollout_{env_exp_name}_{algo}_{rep}_num_{num_rollout}.mp4"
                        frames = (
                            env_factory.get_intrastep(
                                tensordict, "frames", include_reset=True
                            )
                            .cpu()
                            .numpy()
                        )
                        # NOTE: to make the code faster, downsample the frame before saving the video
                        frames = frames[:: env_factory.action_repeat]
                        fps = max(
                            1,
                            int(
                                1.0 / (env_factory.delta_t * env_factory.action_repeat)
                            ),
                        )

                        # Get frame dimensions
                        height, width = frames[0].shape[:2]

                        # Create VideoWriter object
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        out = cv2.VideoWriter(
                            rollout_file_name, fourcc, fps, (width, height)
                        )

                        # Write frames
                        for frame in frames:
                            # Convert RGB to BGR for OpenCV
                            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                            out.write(frame_bgr)

                        # Release the VideoWriter
                        out.release()

                # Write metrics of all rollouts
                all_rollouts_metrics["rep"] = "rep"
                column_titles = {"rep": f"{env_exp_name} - {algo} - {rep}"}
                labels = all_rollouts_metrics["rollout"].unique()
                colors = sns.color_palette("colorblind", len(labels))
                colors_dict = dict(zip(labels, colors))
                ydatas = [
                    col
                    for col in all_rollouts_metrics.columns
                    if col not in ("rollout", "rep", "step")
                ]
                file_name = f"{plots}/rollout_{env_exp_name}_{algo}_{rep}.png"
                all_plots(
                    file_name=file_name,
                    data_frame=all_rollouts_metrics,
                    colors_dict=colors_dict,
                    xdata="step",
                    xlabel="Number of Steps",
                    ydatas=ydatas,
                    ylabels=ydatas,
                    column="rep",
                    column_order=[],
                    column_titles=column_titles,
                    hue="rollout",
                )


if __name__ == "__main__":
    main()
