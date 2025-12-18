import os
import traceback
from typing import Dict, List

from plotting.loading import load_watermarking
from plotting.utils import process_args
from watermark_analysis.analysis_episodes import plot_episodes
from watermark_analysis.analysis_glimpses import plot_glimpses
from watermark_analysis.analysis_length import plot_length
from watermark_analysis.analysis_sensitivity import plot_sensitivity


def main() -> None:
    """
    Script to combine and visualise multiple outputs of watermark_policy.py.
    """

    # Configuration (can be configured here or in command line, e.g. outputs=other_outputs)
    base_args = {
        "outputs": "outputs",  # Folder to load results from
        "plots": "plots",  # Folder to save plots in
        "load_dataframe": False,  # If True, reload plots_csv content
        "load_timesteps_dataframe": False,  # Glimpses dataframes are the slowest to load. If True, will plot them.
        "use_svg": False,  # If True, save all images as svg
        "anonymity": False,  # If True, data are considered to be anonymity data
        "max_replications": 0,  # If set, limit the number of replications loaded per configuration
    }

    # Plotting configuration (has to be modified here)
    always_name: List = []
    not_name: List = [
        "folder",
        "model_folder",
        "num_workers",
        "ground_truth_actions_glimpses",
        "onboard_sensors_glimpses",
        "remote_camera_feed_glimpses",
        "remote_motion_capture_glimpses",
        "analysis_episodes.perform_analysis",
        "analysis_length.perform_analysis",
        "analysis_sensitivity.perform_analysis",
        "analysis_glimpses.perform_analysis",
        "glimpses.video_extractor.num_workers",
        "watermark.video_extractor.num_workers",
    ]
    replace_name: Dict = {
        # Glimpses parameters
        "glimpses.glimpses_noise_std": "glimpses_noise",
        "glimpses.glimpses_policy_ratio": "glimpses_ratio",
        # CoNoCo
        "conoco": "CoNoCo (ours)",
        "CoNoCo_gccphat": "CoNoCo-Offset-Handling (ours)",
        " watermark.args.band_min:": " minf:",
        " watermark.args.band_max:": " maxf:",
        # Multi-Sine Wave
        "multi_sine_wave": "Multi-Sine Wave",
        # Correlation-Based
        "correlation_based": "Correlation-Based",
        # Tournament-Based
        "tournament_based": "Tournament-Based",
        # Other
        "  ": " ",
        " .0": " ",
    }
    order: List = [  # Baseline order
        "CoNoCo (ours)",
        "CoNoCo-Offset-Handling (ours)",
        "Multi-Sine Wave",
        "Correlation-Based",
        "Tournament-Based",
    ]
    analysis_keep_keys = [  # Analysis config to keep in frames
        ".perform_analysis",
        ".use_realistic_reset",
        ".length",
    ]

    # Process inputs
    args = process_args(defaults=base_args)
    assert os.path.exists(args.outputs), "\n!!!ERROR!!! Empty result folder.\n"

    # Create results folder if needed
    try:
        if not os.path.exists(args.plots):
            os.mkdir(args.plots)
        if not os.path.exists(f"{args.plots}_csv"):
            os.mkdir(f"{args.plots}_csv")
    except Exception:
        print("\n!!!WARNING!!! Cannot create folders for plots.\n")
        traceback.print_exc()
        print("\nContinuing.\n")

    # Load everything
    print("\nLoading datas.")
    (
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
    ) = load_watermarking(
        results=args.outputs,
        plots=args.plots,
        always_name=always_name,
        not_name=not_name,
        replace_name=replace_name,
        order=order,
        analysis_keep_keys=analysis_keep_keys,
        load_dataframe=args.load_dataframe,
        load_timesteps_dataframe=args.load_timesteps_dataframe,
        max_replications=args.max_replications,
    )
    print("\nDone loading datas. Plotting.")

    # Analysis episodes
    if not metrics_episodes.empty:
        print("\n-> Plotting for episodes analysis.")
        plot_episodes(
            save_dir=args.plots,
            metrics=metrics_episodes,
            glimpses_metrics=metrics_episodes_glimpses,
            use_svg=args.use_svg,
            anonymity=args.anonymity,
        )
        print("-> Done plotting for episodes analysis.")

    # Analysis length
    if not metrics_length.empty:
        print("\n-> Plotting for length analysis.")
        plot_length(
            save_dir=args.plots,
            metrics=metrics_length,
            glimpses_metrics=metrics_length_glimpses,
            use_svg=args.use_svg,
        )
        print("-> Done plotting for length analysis.")

    # Analysis sensitivity
    if not metrics_sensitivity.empty:
        print("\n-> Plotting for sensitivity analysis.")
        plot_sensitivity(
            save_dir=args.plots,
            metrics=metrics_sensitivity,
            use_svg=args.use_svg,
        )
        print("-> Done plotting for sensitivity analysis.")

    # Analysis glimpses
    if (
        not metrics_glimpses_noise.empty
        or not metrics_glimpses_ratio.empty
        or not metrics_glimpses_offset.empty
        or not metrics_glimpses_jitter.empty
        or not metrics_glimpses_drop.empty
        or not metrics_glimpses_projection.empty
    ):
        print("\n-> Plotting for glimpses analysis.")
        plot_glimpses(
            save_dir=args.plots,
            noise_metrics=metrics_glimpses_noise,
            ratio_metrics=metrics_glimpses_ratio,
            offset_metrics=metrics_glimpses_offset,
            jitter_metrics=metrics_glimpses_jitter,
            drop_metrics=metrics_glimpses_drop,
            projection_metrics=metrics_glimpses_projection,
            use_svg=args.use_svg,
        )
        print("-> Done plotting for glimpses analysis.")

    print("\nDone with analysis.")


if __name__ == "__main__":
    main()
