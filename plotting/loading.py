import os
import time
import traceback
from typing import Dict, List, Tuple

import pandas as pd
import yaml
from natsort import natsort_keygen, ns
from yaml.loader import SafeLoader


def load_metrics(
    config_frame: pd.DataFrame,
    plots: str,
    order: List,
    metrics_results_file: str = "metrics.csv",
    metrics_save_file: str = "metrics.csv",
    replications_save_file: str = "replications_frame.csv",
    count_replications: int = True,
    load_dataframe: bool = False,
    max_replications: int = 0,
) -> pd.DataFrame:
    """
    Load the metric files.
    Args:
        config_frame: configuration of all the runs.
        plots: plot folder, used to save the loaded data.
        order: order of the algos.
        metrics_results_file: default metrics name to load.
        metrics_save_file: default file to save metrics.
        replications_save_file: default file to save replications.
        count_replications: if True, count the replications in the loaded frame.
        load_dataframe: if True, load the existing dataframe if they exist.
        max_replications: if set, limit the number of replications loaded per configuration.
    Returns:
        The metric dataframe.
    """

    file_name_convergence = f"{plots}_csv/{metrics_save_file}"

    # If requested, try to load existing metrics
    if load_dataframe:

        if os.path.exists(file_name_convergence):
            print(f"\n-> Loading existing metrics in {file_name_convergence}.")
            metrics = pd.read_csv(
                file_name_convergence, header=0, index_col=False, low_memory=False
            )
            metrics = sort_data(metrics, ["env_exp_name", "algo", "rep"], order)
            return metrics

        print(f"!!!WARNING!!! Loading requested but do not exist. Re-creating.")

    # Otherwise, read the metrics
    print(f"\n-> Trying to read metrics in {metrics_results_file}.")
    start_t = time.time()
    metrics = pd.DataFrame()

    # 1. Load all metric files
    config_frame = config_frame.reset_index(drop=True)
    rep = 0
    for line in range(config_frame.shape[0]):

        folder = config_frame["folder"][line]
        metrics_file = os.path.join(folder, metrics_results_file)

        if not os.path.exists(metrics_file):
            # print(f"!!!WARNING!!! {metrics_file} does not exist. Continuing.")
            continue

        try:
            # Read metrics
            new_metrics = pd.read_csv(metrics_file, index_col=False, low_memory=False)
            if new_metrics.empty:
                print(f"!!!WARNING!!! {metrics_file} is empty.")
                print("Continuing.\n")
                continue
            if "env_exp_name" not in new_metrics.columns:
                new_metrics["env_exp_name"] = config_frame["env_exp_name"][line]
            if "rep" not in new_metrics.columns:
                new_metrics["rep"] = rep
            if "algo" not in new_metrics.columns:
                new_metrics["algo"] = config_frame["algo"][line]
            else:
                new_metrics["algo"] = (
                    new_metrics["algo"]
                    .str.replace(
                        config_frame["original_algo"][line], config_frame["algo"][line]
                    )
                    .str.replace("-non-watermarked", " Non-Watermarked")
                )
            if "raw_algo" not in new_metrics.columns:
                new_metrics["raw_algo"] = config_frame["algo"][line]
            else:
                new_metrics["raw_algo"] = new_metrics["raw_algo"].str.replace(
                    config_frame["original_algo"][line], config_frame["algo"][line]
                )
            if "glimpse_type" in config_frame.columns:
                new_metrics["glimpse_type"] = config_frame["glimpse_type"][line]
            metrics = pd.concat([metrics, new_metrics], ignore_index=True)

            # Increment rep counter
            rep += 1

        except Exception:
            print(f"!!!WARNING!!! Cannot read {metrics_file}. Continuing.")
            traceback.print_exc()

    print(f"-> Done reading, took {time.time() - start_t}.")
    start_t = time.time()

    if metrics.empty:
        return pd.DataFrame()

    # 2. Limit replications if max_replications is set
    if max_replications > 0:
        print(f"-> Limiting to {max_replications} replications per configuration.")
        # Group by env_exp_name and algo, and keep only the first max_replications for each group
        metrics = (
            metrics.groupby(["env_exp_name", "algo"], sort=False)
            .head(max_replications)
            .reset_index(drop=True)
        )

    # 3. Sort the metrics
    metrics = sort_data(metrics, ["env_exp_name", "algo", "rep"], order)

    # 4. Save them in a csv
    metrics.to_csv(file_name_convergence, index=None)

    # 5. Fill-in a replication frame
    if count_replications:
        print("-> Counting replications.")
        start_t = time.time()

        # Build replication frame
        replications_frame = (
            metrics.groupby(["env_exp_name", "algo"], sort=False)
            .size()
            .reset_index(name="rep")
        )
        replications_frame = sort_data(
            replications_frame, ["env_exp_name", "algo"], order
        )

        # Save replications frame as csv
        print(f"{replications_frame}")
        replications_frame.to_csv(
            f"{plots}/{replications_save_file}",
            index=None,
            sep=",",
        )
        print(f"-> Done reading replications frame, took {time.time() - start_t}.")

    return metrics


def load_watermarking(
    results: str,
    plots: str,
    always_name: List,
    not_name: List,
    replace_name: Dict,
    order: List,
    analysis_keep_keys: List,
    load_dataframe: bool = False,
    load_timesteps_dataframe: bool = False,
    max_replications: int = 0,
) -> Tuple:
    """
    Load the config and metric files for a Watermarking.
    Args:
        results: results folder, where to load the data.
        plots: plot folder, used to save the loaded data.
        always_name: use for naming, params that are in every names.
        not_name: use for naming, params that are in no names.
        replace_name: use for naming, params to be renamed for brevety.
        order: order of the algos.
        load_dataframe: if True, load the existing dataframe if they exist.
        load_timesteps_dataframe: if True, load the timestep dataframe as well.
        max_replications: if set, limit the number of replications loaded per configuration.
    Returns:
        The metric dataframe for each analysis.
    """

    # 1. Find all config files in the folder
    file_name = f"{plots}_csv/all_configs.csv"

    # If requested, try to load existed dataframes
    if load_dataframe and os.path.exists(file_name):
        print(f"-> Loading existing all_configs in {file_name}.")
        config_frame = pd.read_csv(
            file_name, header=0, index_col=False, low_memory=False
        )

    # If not, open all config files in the folder
    else:
        if load_dataframe:
            print(
                "!!!WARNING!!! Loading requested but the frames do not exist. Re-creating."
            )

        print("-> Opening config files.")
        folders = [
            root
            for root, dirs, files in os.walk(results)
            for name in files
            if ("config.yaml" in name and "/.hydra" not in root)
        ]
        assert len(folders) > 0, "\n!!!ERROR!!! No config files in result folder.\n"
        config_frame = pd.DataFrame()
        for folder in folders:
            with open(os.path.join(folder, "config.yaml")) as f:
                config = yaml.load(f, Loader=SafeLoader)
                config = flatten_dict(config)
                if "watermark.name" not in config.keys():
                    print(
                        f"!!!WARNING!!! Results in {folder} do not appear to be watermarking results. Passing."
                    )
                    continue
                config["folder"] = [folder]
                config["original_algo"] = config["watermark.name"]

                # Remove analysis configuration
                all_keys = list(config.keys())
                for key in all_keys:
                    if "analysis" in key and not any(
                        [s in key for s in analysis_keep_keys]
                    ):
                        config.pop(key)
                config_frame = pd.concat(
                    [config_frame, pd.DataFrame.from_dict(config)], ignore_index=True
                )
        assert (
            config_frame.shape[0] != 0
        ), "\n!!!ERROR!!! No runs refered in config files.\n"

        # Name algorithms
        print("-> Setting up watermarking names.")
        use_in_name: Dict = {}
        for name_algo in config_frame["original_algo"].unique():
            sub_config_frame = config_frame[config_frame["original_algo"] == name_algo]
            use_in_name[name_algo] = []
            for column in sub_config_frame.columns:
                if column in always_name:
                    use_in_name[name_algo].append(column)
                elif column not in not_name:
                    all_values = sub_config_frame[column]
                    all_values = all_values[all_values == all_values]  # remove NaN
                    if not all_values.empty and all_values.nunique() > 1:
                        use_in_name[name_algo].append(column)

        # Add algo name to each line
        algos = []
        for line in range(config_frame.shape[0]):
            algo = config_frame["original_algo"][line]
            for name in use_in_name[config_frame["original_algo"][line]]:
                if config_frame[name][line] == config_frame[name][line]:
                    algo += " " + name + ":" + str(config_frame[name][line])
            for name in replace_name.keys():
                algo = algo.replace(name, replace_name[name])
            algos.append(algo)
        config_frame["algo"] = algos
        config_frame = config_frame.reset_index(drop=True)

        # Write in file
        config_frame = sort_data(config_frame, ["algo"], order)
        config_frame.to_csv(file_name, index=None)

    # 2. Load the metrics
    glimpse_types = [
        "ground_truth_actions_glimpses",
        "onboard_sensors_glimpses",
        "remote_camera_feed_glimpses",
        "remote_motion_capture_glimpses",
    ]

    # Analysis episodes
    metrics_episodes = pd.DataFrame()
    metrics_episodes_glimpses = pd.DataFrame()
    analysis_config_frame = config_frame[
        config_frame["analysis_episodes.perform_analysis"]
    ]
    if not analysis_config_frame.empty:
        for glimpse_type in glimpse_types:
            glimpse_type_config_frame = analysis_config_frame[
                analysis_config_frame[glimpse_type]
            ]
            if glimpse_type_config_frame.empty:
                continue
            new_metrics_episodes = load_metrics(
                config_frame=glimpse_type_config_frame,
                plots=plots,
                order=order,
                metrics_results_file=f"analysis_episodes_{glimpse_type}/episodes_metrics.csv",
                metrics_save_file=f"metrics_episodes_{glimpse_type}.csv",
                replications_save_file=f"replications_episodes_{glimpse_type}.csv",
                load_dataframe=load_dataframe,
                max_replications=max_replications,
            )
            metrics_episodes = pd.concat(
                [metrics_episodes, new_metrics_episodes], ignore_index=True
            )
            if load_timesteps_dataframe:
                new_metrics_episodes_glimpses = load_metrics(
                    config_frame=glimpse_type_config_frame,
                    plots=plots,
                    order=order,
                    metrics_results_file=f"analysis_episodes_{glimpse_type}/episodes_glimpses_metrics.csv",
                    metrics_save_file=f"metrics_episodes_glimpses_{glimpse_type}.csv",
                    count_replications=False,
                    max_replications=max_replications,
                )
                metrics_episodes_glimpses = pd.concat(
                    [metrics_episodes_glimpses, new_metrics_episodes_glimpses],
                    ignore_index=True,
                )

    # Analysis length
    metrics_length = pd.DataFrame()
    metrics_length_glimpses = pd.DataFrame()
    analysis_config_frame = config_frame[
        config_frame["analysis_length.perform_analysis"]
    ]
    if not analysis_config_frame.empty:
        for glimpse_type in glimpse_types:
            glimpse_type_config_frame = analysis_config_frame[
                analysis_config_frame[glimpse_type]
            ]
            if glimpse_type_config_frame.empty:
                continue
            new_metrics_length = load_metrics(
                config_frame=glimpse_type_config_frame,
                plots=plots,
                order=order,
                metrics_results_file=f"analysis_length_{glimpse_type}/length_metrics.csv",
                metrics_save_file=f"metrics_length_{glimpse_type}.csv",
                replications_save_file=f"replications_length_{glimpse_type}.csv",
                load_dataframe=load_dataframe,
                max_replications=max_replications,
            )
            metrics_length = pd.concat(
                [metrics_length, new_metrics_length], ignore_index=True
            )
            if load_timesteps_dataframe:
                new_metrics_length_glimpses = load_metrics(
                    config_frame=glimpse_type_config_frame,
                    plots=plots,
                    order=order,
                    metrics_results_file=f"analysis_length_{glimpse_type}/length_glimpses_metrics.csv",
                    metrics_save_file=f"metrics_length_glimpses_{glimpse_type}.csv",
                    count_replications=False,
                    max_replications=max_replications,
                )
                metrics_length_glimpses = pd.concat(
                    [metrics_length_glimpses, new_metrics_length_glimpses],
                    ignore_index=True,
                )

    # Analysis sensitivity
    metrics_sensitivity = pd.DataFrame()
    analysis_config_frame = config_frame[
        config_frame["analysis_sensitivity.perform_analysis"]
    ]
    if not analysis_config_frame.empty:
        for glimpse_type in glimpse_types:
            glimpse_type_config_frame = analysis_config_frame[
                analysis_config_frame[glimpse_type]
            ]
            if glimpse_type_config_frame.empty:
                continue
            new_metrics_sensitivity = load_metrics(
                config_frame=glimpse_type_config_frame,
                plots=plots,
                order=order,
                metrics_results_file=f"analysis_sensitivity_{glimpse_type}/sensitivity_metrics.csv",
                metrics_save_file=f"metrics_sensitivity_{glimpse_type}.csv",
                replications_save_file=f"replications_sensitivity_{glimpse_type}.csv",
                load_dataframe=load_dataframe,
                max_replications=max_replications,
            )
            metrics_sensitivity = pd.concat(
                [metrics_sensitivity, new_metrics_sensitivity], ignore_index=True
            )

    # Analysis glimpses
    metrics_glimpses_noise = pd.DataFrame()
    metrics_glimpses_ratio = pd.DataFrame()
    metrics_glimpses_offset = pd.DataFrame()
    metrics_glimpses_jitter = pd.DataFrame()
    metrics_glimpses_drop = pd.DataFrame()
    metrics_glimpses_projection = pd.DataFrame()
    analysis_config_frame = config_frame[
        config_frame["analysis_glimpses.perform_analysis"]
    ]
    if not analysis_config_frame.empty:
        for glimpse_type in glimpse_types:
            glimpse_type_config_frame = analysis_config_frame[
                analysis_config_frame[glimpse_type]
            ]
            if glimpse_type_config_frame.empty:
                continue
            new_metrics_glimpses_noise = load_metrics(
                config_frame=glimpse_type_config_frame,
                plots=plots,
                order=order,
                metrics_results_file=f"analysis_glimpses_{glimpse_type}/glimpses_noise_metrics.csv",
                metrics_save_file=f"metrics_glimpses_noise_{glimpse_type}.csv",
                replications_save_file=f"replications_glimpses_noise_{glimpse_type}.csv",
                load_dataframe=load_dataframe,
                max_replications=max_replications,
            )
            metrics_glimpses_noise = pd.concat(
                [metrics_glimpses_noise, new_metrics_glimpses_noise], ignore_index=True
            )
            new_metrics_glimpses_ratio = load_metrics(
                config_frame=glimpse_type_config_frame,
                plots=plots,
                order=order,
                metrics_results_file=f"analysis_glimpses_{glimpse_type}/glimpses_ratio_metrics.csv",
                metrics_save_file=f"metrics_glimpses_ratio_{glimpse_type}.csv",
                replications_save_file=f"replications_glimpses_ratio_{glimpse_type}.csv",
                load_dataframe=load_dataframe,
                max_replications=max_replications,
            )
            metrics_glimpses_ratio = pd.concat(
                [metrics_glimpses_ratio, new_metrics_glimpses_ratio], ignore_index=True
            )
            new_metrics_glimpses_offset = load_metrics(
                config_frame=glimpse_type_config_frame,
                plots=plots,
                order=order,
                metrics_results_file=f"analysis_glimpses_{glimpse_type}/glimpses_offset_metrics.csv",
                metrics_save_file=f"metrics_glimpses_offset_{glimpse_type}.csv",
                replications_save_file=f"replications_glimpses_offset_{glimpse_type}.csv",
                load_dataframe=load_dataframe,
                max_replications=max_replications,
            )
            metrics_glimpses_offset = pd.concat(
                [metrics_glimpses_offset, new_metrics_glimpses_offset],
                ignore_index=True,
            )
            new_metrics_glimpses_jitter = load_metrics(
                config_frame=glimpse_type_config_frame,
                plots=plots,
                order=order,
                metrics_results_file=f"analysis_glimpses_{glimpse_type}/glimpses_jitter_metrics.csv",
                metrics_save_file=f"metrics_glimpses_jitter_{glimpse_type}.csv",
                replications_save_file=f"replications_glimpses_jitter_{glimpse_type}.csv",
                load_dataframe=load_dataframe,
                max_replications=max_replications,
            )
            metrics_glimpses_jitter = pd.concat(
                [
                    metrics_glimpses_jitter,
                    new_metrics_glimpses_jitter,
                ],
                ignore_index=True,
            )
            new_metrics_glimpses_drop = load_metrics(
                config_frame=glimpse_type_config_frame,
                plots=plots,
                order=order,
                metrics_results_file=f"analysis_glimpses_{glimpse_type}/glimpses_drop_metrics.csv",
                metrics_save_file=f"metrics_glimpses_drop_{glimpse_type}.csv",
                replications_save_file=f"replications_glimpses_drop_{glimpse_type}.csv",
                load_dataframe=load_dataframe,
                max_replications=max_replications,
            )
            metrics_glimpses_drop = pd.concat(
                [
                    metrics_glimpses_drop,
                    new_metrics_glimpses_drop,
                ],
                ignore_index=True,
            )
            new_metrics_glimpses_projection = load_metrics(
                config_frame=glimpse_type_config_frame,
                plots=plots,
                order=order,
                metrics_results_file=f"analysis_glimpses_{glimpse_type}/glimpses_projection_metrics.csv",
                metrics_save_file=f"metrics_glimpses_projection_{glimpse_type}.csv",
                replications_save_file=f"replications_glimpses_projection_{glimpse_type}.csv",
                load_dataframe=load_dataframe,
                max_replications=max_replications,
            )
            metrics_glimpses_projection = pd.concat(
                [
                    metrics_glimpses_projection,
                    new_metrics_glimpses_projection,
                ],
                ignore_index=True,
            )

    return (
        config_frame,
        metrics_episodes,
        metrics_episodes_glimpses,
        metrics_length,
        metrics_length_glimpses,
        metrics_sensitivity,
        metrics_glimpses_noise,
        metrics_glimpses_ratio,
        metrics_glimpses_offset,
        metrics_glimpses_jitter,
        metrics_glimpses_drop,
        metrics_glimpses_projection,
    )


def load_rl_training(
    results: str,
    plots: str,
    exclude_algos: List,
    always_name: List,
    not_name: List,
    replace_name: Dict,
    order: List,
    load_dataframe: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load the config and metric files for a RL training.
    Args:
        results: results folder, where to load the data.
        plots: plot folder, used to save the loaded data.
        exclude_algos: algos that do not need to be loaded if present.
        always_name: use for naming, params that are in every names.
        not_name: use for naming, params that are in no names.
        replace_name: use for naming, params to be renamed for brevety.
        order: order of the algos.
        load_dataframe: if True, load the existing dataframe if they exist.
    Returns:
        The config and metric dataframe.
    """

    # 1. Find all config files in the folder
    file_name = f"{plots}_csv/all_configs.csv"

    # If requested, try to load existed dataframes
    if load_dataframe and os.path.exists(file_name):
        print(f"-> Loading existing all_configs in {file_name}.")
        config_frame = pd.read_csv(
            file_name, header=0, index_col=False, low_memory=False
        )

    # If not, open all config files in the folder
    else:
        if load_dataframe:
            print(
                f"!!!WARNING!!! Loading requested but the frames do not exist. Re-creating."
            )

        print("-> Opening config files.")
        folders = [
            root
            for root, dirs, files in os.walk(results)
            for name in files
            if ("config.yaml" in name and "/.hydra" not in root)
        ]
        assert len(folders) > 0, "\n!!!ERROR!!! No config files in result folder.\n"
        config_frame = pd.DataFrame()
        for folder in folders:
            with open(os.path.join(folder, "config.yaml")) as f:
                config = yaml.load(f, Loader=SafeLoader)
                env_other_args = config["env"]["args"]
                config = flatten_dict(config)
                config["env_other_args"] = [env_other_args]
                config["folder"] = [folder]
                config_frame = pd.concat(
                    [config_frame, pd.DataFrame.from_dict(config)], ignore_index=True
                )
        assert (
            config_frame.shape[0] != 0
        ), "\n!!!ERROR!!! No runs refered in config files.\n"

        config_frame["env_name"] = config_frame["env.name"]
        config_frame["env_exp_name"] = config_frame["env.exp_name"]
        config_frame["original_algo"] = config_frame["algo_name"]

        # Name algorithms
        print("-> Setting up algorithms names.")
        use_in_name: Dict = {}
        for name_algo in config_frame["original_algo"].unique():
            sub_config_frame = config_frame[config_frame["original_algo"] == name_algo]
            use_in_name[name_algo] = []
            for column in sub_config_frame.columns:
                if column in always_name:
                    use_in_name[name_algo].append(column)
                elif column not in not_name:
                    all_values = sub_config_frame[column]
                    all_values = all_values[all_values == all_values]  # remove NaN
                    if not all_values.empty and all_values.nunique() > 1:
                        use_in_name[name_algo].append(column)
        # print(f"Differences between runs: {use_in_name}.")

        # Add algo name to each line
        algos = []
        for line in range(config_frame.shape[0]):
            algo = config_frame["original_algo"][line]
            for name in use_in_name[config_frame["original_algo"][line]]:
                if config_frame[name][line] == config_frame[name][line]:
                    algo += " " + name + ":" + str(config_frame[name][line])
            for name in replace_name.keys():
                algo = algo.replace(name, replace_name[name])
            algos.append(algo)

        config_frame["algo"] = algos
        config_frame = config_frame.reset_index(drop=True)

        # Write in file
        config_frame = sort_data(config_frame, ["env_exp_name", "algo"], order)
        config_frame.to_csv(file_name, index=None)

    # print(f"Found {config_frame.shape[0]} runs, with algo names: {config_frame['algo'].unique()}.")

    # 2. Filter algorithms that does not need to be ploted
    if exclude_algos != [""]:
        config_frame = config_frame[
            ~config_frame["algo"].str.contains("|".join(exclude_algos))
        ]
    config_frame = config_frame.reset_index(drop=True)
    print(
        f"After filtering, left with {config_frame.shape[0]} runs, with algo names: {config_frame['algo'].unique()}."
    )
    assert config_frame.shape[0] != 0, "\n!!!ERROR!!! No algos left to plot.\n"

    # 3. Load the metrics
    metrics = load_metrics(
        config_frame=config_frame,
        plots=plots,
        order=order,
    )
    return config_frame, metrics


###########################
# Data handling functions #


def flatten_dict(d, parent_key="", sep="."):
    flat = {}
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            flat.update(flatten_dict(v, new_key, sep=sep))
        else:
            flat[new_key] = v
    return flat


def natsort_sorting(data: pd.DataFrame, columns: List):
    # Create a copy to avoid SettingWithCopyWarning
    data = data.copy()
    temp_key_columns = []
    for col in columns:
        temp_col_name = f"_natsort_key_{col}"
        data[temp_col_name] = data[col].apply(natsort_keygen(alg=ns.REAL))
        temp_key_columns.append(temp_col_name)
    data = data.sort_values(by=temp_key_columns, ignore_index=True)
    data = data.drop(columns=temp_key_columns)
    return data


def sort_data(data: pd.DataFrame, columns: List, order: List) -> pd.DataFrame:
    """
    Sort the Pandas DataFrame "data" that contains an "algo" columns, so
    that the "algo" column follows the inputed "order" and the rest of the
    columns are sorted following the order inputed in "columns".
    """

    # Initialize an empty list to store the sorted DataFrames for each algorithm
    sorted_data = []

    # Process each algorithm in the order list
    for algo in order:
        # Filter data for the current algorithm and sort it
        algo_data = data[data["algo"].str.contains(algo, regex=False)].copy()
        algo_data = natsort_sorting(data=algo_data, columns=columns)
        sorted_data.append(algo_data)

        # Remove rows that contain the current algorithm from the data for future iterations
        data = data[~data["algo"].str.contains(algo, regex=False)]

    # Finally, add the remaining rows (non-matching any algorithm in 'order')
    sorted_data.append(natsort_sorting(data=data, columns=columns))
    return pd.concat(sorted_data, ignore_index=True)
