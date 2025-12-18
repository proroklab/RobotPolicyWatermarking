from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve


def compute_roc_scores(
    metrics: pd.DataFrame,
    detection_col: str = "watermarked_detection",
    label_col: str = "watermark",
    env_col: str = "env_exp_name",
    algo_col: str = "raw_algo",
    target_fpr: float = 0.01,
    n_bootstrap: int = 1000,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Utils.
    Compute the ROC curve for the given metrics dataframe, add
    its area and the TPR at target_fpr as new columns to the
    dataframe and return the curve as a new dataframe.
    Args:
        metrics: the dataframe to consider, must at least the columns
            named algo_col, detection_col and label_col.
        detection_col: the column containing the detection scores.
        label_col: the column containing the labels.
        env_col: colums to iterate against.
        algo_col: second colums to iterate against.
        n_bootstrap: number of bootstrap samples for confidence intervals.
    Returns:
        the updated metrics dataframe with new roc_auc and
        tpr_at_target_fpr columns and a new dataframe
        containing the roc data.
    """

    roc_records = []
    records = []

    # Add the base curve for each environment
    for env in metrics[env_col].unique():
        roc_records.append(
            pd.DataFrame(
                {
                    "fpr": [0.0, 1.0],
                    "tpr": [0.0, 1.0],
                    "thresholds": [0.0, 0.0],
                    algo_col: "base",
                    env_col: env,
                }
            )
        )

    # For each algo and env
    for (algo, env), df_group in metrics.groupby([algo_col, env_col], sort=False):

        y_true = df_group[label_col].values
        y_score = df_group[detection_col].values

        # Handle edge case of 1 sample of each
        if len(y_true) <= 2:
            print(f"!!!WARNING!!! Cannot compute ROC for 1 smpl for {env} and {algo}.")
            roc_records.append(
                pd.DataFrame(
                    {
                        "fpr": [0.0],
                        "tpr": [1.0],
                        algo_col: algo,
                        env_col: env,
                        "bootstrap_sample": 0,
                    }
                )
            )
            records.append(
                {
                    algo_col: algo,
                    env_col: env,
                    "roc_auc": 1.0,
                    "tpr_at_target_fpr": 1.0,
                    "bootstrap_sample": 0,
                }
            )
            continue

        # Separate positive and negative samples
        pos_mask = y_true == 1
        neg_mask = y_true == 0
        pos_indices = np.where(pos_mask)[0]
        neg_indices = np.where(neg_mask)[0]
        n_pos = len(pos_indices)
        n_neg = len(neg_indices)

        # Define common FPR grid for interpolation
        common_fpr = np.linspace(0, 1, 101)  # 101 points from 0 to 1

        # Compute estimates
        bootstrap_aucs = []
        bootstrap_tprs = []
        bootstrap_curves = []
        for _ in range(n_bootstrap):

            # Bootstrap sample - resample positives and negatives independently
            pos_boot_idx = np.random.choice(pos_indices, n_pos, replace=True)
            neg_boot_idx = np.random.choice(neg_indices, n_neg, replace=True)
            boot_indices = np.concatenate([pos_boot_idx, neg_boot_idx])

            # Compute ROC for bootstrap sample
            y_true_boot = y_true[boot_indices]
            y_score_boot = y_score[boot_indices]
            fpr_boot, tpr_boot, _ = roc_curve(y_true_boot, y_score_boot)

            # Compute scores
            auc_boot = auc(fpr_boot, tpr_boot)
            auc_boot = abs(2 * auc_boot - 1)
            tpr_boot_at_target = np.interp(target_fpr, fpr_boot, tpr_boot)

            # Interpolate TPR to common FPR grid for ROC plotting
            tpr_interp = np.interp(common_fpr, fpr_boot, tpr_boot)

            # Ensure (0,0) is included
            # if tpr_interp[0] == 1:
            tpr_interp[0] = 0

            bootstrap_aucs.append(auc_boot)
            bootstrap_tprs.append(tpr_boot_at_target)
            bootstrap_curves.append(tpr_interp)

        # Store all bootstrap curves
        for i, tpr_interp in enumerate(bootstrap_curves):
            roc_records.append(
                pd.DataFrame(
                    {
                        "fpr": common_fpr,
                        "tpr": tpr_interp,
                        algo_col: algo,
                        env_col: env,
                        "bootstrap_sample": i,
                    }
                )
            )

        # Store all bootstrap estimates
        for i in range(len(bootstrap_aucs)):
            records.append(
                {
                    algo_col: algo,
                    env_col: env,
                    "roc_auc": bootstrap_aucs[i],
                    "tpr_at_target_fpr": bootstrap_tprs[i],
                    "bootstrap_sample": i,
                }
            )

    # Concatenate into final dataframes
    roc_frame = pd.concat(roc_records, ignore_index=True)
    roc_auc_frame = pd.DataFrame(records)

    return roc_auc_frame, roc_frame
