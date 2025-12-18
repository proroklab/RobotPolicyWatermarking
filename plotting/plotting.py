import warnings
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def all_plots(
    file_name: str,
    data_frame: pd.DataFrame,
    colors_dict: Dict,
    xdata: str,
    xlabel: str,
    ydatas: List,
    ylabels: List,
    column: str,
    column_order: List,
    column_titles: Dict,
    hue: Optional[str] = None,
    interval: bool = False,
    split_column: int = 0,
    scientific: bool = False,
    legend_bottom_size: float = 0.2,
    legend_columns: int = 1,
    legend_use: bool = True,
    ymin: Optional[float] = None,
    ymax: Optional[float] = None,
    xticklabels_rotation: float = 0,
    width_per_col: float = 5,
    height_per_line: float = 5,
) -> None:

    assert len(ydatas) == len(
        ylabels
    ), "!!!ERROR!!! Different ydatas and ylabels sizes."
    assert (not interval) or (
        hue is not None
    ), "!!!ERROR!!! Need hue for interval plot."

    # Get all columns
    column_values = data_frame[column].unique()

    # Order columns
    ordered_column_values = []
    for col in column_order:
        if col in column_values:
            ordered_column_values.append(col)
    for col in column_values:
        if col not in ordered_column_values:
            ordered_column_values.append(col)  # If not in order, added at the end
    column_values = ordered_column_values

    # Split rows and columns
    nhues = 1
    if hue is not None:
        nhues = len(data_frame[hue].unique())
    ncols = len(column_values)
    nrows = len(ydatas)
    if split_column > 0:
        assert nrows == 1, "!!!ERROR!!! Multi lines only for single ydata."
        ncols = ncols // split_column
        nrows = nrows * split_column

    # Create subplots
    if interval:
        height = nrows * nhues + 1
        width = ncols * width_per_col + 2
    else:
        height = nrows * height_per_line + 2
        width = ncols * width_per_col + 2
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(width, height),
    )

    # Accumulate all legends
    all_handles: List = []
    all_labels: List = []

    # Plot all columns
    for col in range(ncols):

        # Plot all rows
        for row in range(nrows):

            # Select axis
            if nrows == 1 and ncols == 1:
                ax = axes
            elif nrows == 1:
                ax = axes[col]
            elif ncols == 1:
                ax = axes[row]
            else:
                ax = axes[row, col]

            # Select idx for quantity to plot
            if split_column > 0:
                unsplit_row = 0
                unsplit_col = col * split_column + row
            else:
                unsplit_row = row
                unsplit_col = col

            # Get data_frame to plot
            column_data_frame = data_frame[
                data_frame[column] == column_values[unsplit_col]
            ]

            # Plot
            if interval:
                intervalplot(
                    y=ydatas[unsplit_row],
                    data=column_data_frame,
                    hue=hue,
                    colors_dict=colors_dict,
                    namelabel=(col == 0),
                    ylabel=ylabels[unsplit_row],
                    ax=ax,
                )
                if scientific:
                    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
                ax.set_xlim(ymin, ymax)
            else:
                # Plot
                sns.lineplot(
                    x=xdata,
                    y=ydatas[unsplit_row],
                    data=column_data_frame,
                    hue=hue,
                    palette=colors_dict if hue is not None else None,
                    estimator=np.median,
                    errorbar=("pi", 50),
                    style=hue,
                    ax=ax,
                )
                if scientific:
                    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
                ax.set_ylabel(ylabels[unsplit_row] if col == 0 else None)
                ax.set_xlabel(xlabel)
                ax.set_ylim(ymin, ymax)
                customize_axis(ax)

                # Rotate x-axis labels if specified
                if xticklabels_rotation != 0:
                    ax.tick_params(axis="x", labelrotation=xticklabels_rotation)

                # Accumulate all the legends
                if hue is not None:
                    handles, labels = ax.get_legend_handles_labels()
                    for i in range(len(labels)):
                        if labels[i] not in all_labels:
                            all_handles.append(handles[i])
                            all_labels.append(labels[i])
                    if ax.legend_ is not None:
                        ax.legend_.remove()

            # Add title
            if unsplit_row == 0:
                title = column_values[unsplit_col]
                if title in column_titles.keys():
                    title = column_titles[title]
                ax.set_title(title)

    # Spacing between subplots
    if not interval:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Tight layout not applied")
            plt.tight_layout(h_pad=1.70)
    else:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Tight layout not applied")
            plt.tight_layout(h_pad=2.0, w_pad=2.0)

    # Add legend below the plot
    if not interval and legend_use and hue is not None:
        fig.subplots_adjust(bottom=legend_bottom_size)
        fig.legend(
            handles=all_handles,
            labels=all_labels,
            loc="lower center",
            frameon=False,
            ncol=legend_columns,
        )

    # Save plot
    plt.savefig(file_name)
    plt.close()


def intervalplot(
    y: str,
    data: pd.DataFrame,
    hue: str,
    colors_dict: Dict,
    namelabel: bool,
    ylabel: str,
    ax: Any,
    h: float = 0.6,
) -> None:
    """
    Sub-function for improved version of the standard plots from:
    'Deep Reinforcement Learning at the Edge of the Statistical Precipice'
    """

    hue_values = data[hue].unique()
    hue_values = np.flip(hue_values)
    for hue_idx, hue_value in enumerate(hue_values):

        # Get color
        hue_value_color = colors_dict[hue_value]

        # Get values to plot
        values = np.expand_dims(data[data[hue] == hue_value][y].values, axis=1)
        values = values[values == values]

        # Safeguard in case empty
        if len(values) == 1 and values[0] == 0.0:
            ax.boxplot(
                values,
                vert=False,
                positions=[hue_idx],
                widths=h,
                patch_artist=True,
                boxprops=dict(
                    facecolor=hue_value_color, color=hue_value_color, alpha=0.75
                ),
                medianprops=dict(color="k", linewidth=2),
                whiskerprops=dict(linewidth=2),
                capprops=dict(linewidth=2),
                flierprops=dict(
                    marker="o",
                    color=hue_value_color,
                    alpha=0.5,
                    markersize=10,
                    linestyle="none",
                    linewidth=2,
                ),
            )
            continue

        ax.boxplot(
            values,
            vert=False,
            positions=[hue_idx],
            widths=h,
            patch_artist=True,
            boxprops=dict(facecolor=hue_value_color, color=hue_value_color, alpha=0.75),
            medianprops=dict(color="k", linewidth=2),
            whiskerprops=dict(linewidth=2),
            capprops=dict(linewidth=2),
            flierprops=dict(
                marker="o",
                color=hue_value_color,
                alpha=0.5,
                markersize=10,
                linestyle="none",
                linewidth=2,
            ),
        )

    # Cosmetics
    ax.set_xlabel(ylabel)
    ax.set_yticks(list(range(len(hue_values))))
    ax.tick_params(axis="y", which="both", length=0.0)
    ax.tick_params(axis="x", which="both", length=6)
    if namelabel:
        ax.set_yticklabels(hue_values, weight="bold")
    else:
        ax.set_yticklabels([])

    ax.grid(True, axis="y", alpha=0.25)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_linewidth(2)
    ax.spines["left"].set_position(("outward", 10))
    ax.spines["bottom"].set_position(("outward", 10))


def customize_axis(ax: Any) -> Any:
    """
    Sub-function to customise axis for plots.
    """
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.get_xaxis().tick_bottom()
    ax.tick_params(axis="y", length=0)
    # ax.get_yaxis().tick_left()

    # offset the spines
    for spine in ax.spines.values():
        spine.set_position(("outward", 5))
    # put the grid behind
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.9", linestyle="-", linewidth=1.5)
    return ax
