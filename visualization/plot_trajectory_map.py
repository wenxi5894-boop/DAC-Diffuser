from pathlib import Path
from matplotlib.ticker import MaxNLocator

import os
import pickle
import argparse

import numpy as np
import matplotlib.pyplot as plt

import cartopy.crs as ccrs
import cartopy.feature as cfeature

from matplotlib import rcParams


# ============================================================
# Global figure settings
# ============================================================

rcParams["font.family"] = "serif"
rcParams["font.serif"] = ["Times New Roman"]
rcParams["mathtext.fontset"] = "stix"
rcParams["axes.unicode_minus"] = False

FIGSIZE = (6.4, 4.8)
FIG_DPI = 300

# Width / height of the geographic map panel
MAP_ASPECT = FIGSIZE[0] / FIGSIZE[1]


# ============================================================
# Coordinate conversion
# ============================================================

def to_lonlat(arr):
    """
    Convert saved trajectory coordinates to longitude and latitude.

    Supported formats:
    1. longitude * 10 and latitude * 10
    2. longitude and latitude
    3. TC-Diffuser internal coordinates
    """
    arr = np.asarray(
        arr,
        dtype=np.float64
    ).copy()

    if arr.size == 0:
        return arr

    x = arr[..., 0]
    y = arr[..., 1]

    # Saved as longitude * 10 and latitude * 10
    if np.nanmean(np.abs(x)) > 300:
        arr[..., 0] = x / 10.0
        arr[..., 1] = y / 10.0
        return arr

    # Already longitude and latitude
    if (
        80 < np.nanmean(x) < 220
        and -20 < np.nanmean(y) < 80
    ):
        return arr

    # Internal TC-Diffuser coordinates
    arr[..., 0] = x * 5.0 + 180.0
    arr[..., 1] = y * 5.0

    return arr


# ============================================================
# Distance and best-of-six selection
# ============================================================

def tc_diffuser_distance_km(
    pred_lonlat,
    gt_lonlat
):
    """
    Reproduce the trajectory-distance calculation used by
    TC-Diffuser evaluation.

    pred_lonlat:
        [sample, T, 2] or [T, 2]

    gt_lonlat:
        [T, 2]

    Returns:
        [sample, T], unit: km
    """
    pred = np.asarray(
        pred_lonlat,
        dtype=np.float64
    )

    gt = np.asarray(
        gt_lonlat,
        dtype=np.float64
    )

    if pred.ndim == 2:
        pred = pred[None, ...]

    delta = pred[..., :2] - gt[None, :, :2]

    distance_x = delta[..., 0] * 111.0

    distance_y = (
        delta[..., 1]
        * 111.0
        * np.cos(
            np.radians(
                gt[None, :, 1]
            )
        )
    )

    return np.sqrt(
        distance_x ** 2
        + distance_y ** 2
    )


def get_best_pred(
    pred_traj,
    gt_traj
):
    """
    Calculate the official horizon-wise best-of-six score and
    select one complete trajectory for visualization.

    The official evaluation may select a different sample at
    each forecast horizon. For visualization, one complete sample
    with the minimum four-horizon error sum is selected.
    """
    pred = np.asarray(
        pred_traj,
        dtype=np.float64
    )

    gt = np.asarray(
        gt_traj,
        dtype=np.float64
    )

    if pred.ndim == 2:
        pred = pred[None, ...]

    if pred.ndim != 3:
        raise ValueError(
            f"Unexpected prediction shape: {pred.shape}. "
            "Expected [T, 2] or [sample, T, 2]."
        )

    if gt.ndim != 2:
        raise ValueError(
            f"Unexpected ground-truth shape: {gt.shape}. "
            "Expected [T, 2]."
        )

    if pred.shape[1] != gt.shape[0]:
        raise ValueError(
            "Prediction and ground-truth lengths do not match: "
            f"{pred.shape} versus {gt.shape}"
        )

    # [sample, T]
    horizon_errors = tc_diffuser_distance_km(
        pred,
        gt
    )

    # Official TC-Diffuser evaluation:
    # each horizon can select a different sample
    official_horizon_errors = np.min(
        horizon_errors,
        axis=0
    )

    official_horizon_indices = np.argmin(
        horizon_errors,
        axis=0
    )

    official_total_error = float(
        np.sum(
            official_horizon_errors
        )
    )

    # One complete trajectory for visualization
    complete_sample_errors = np.sum(
        horizon_errors,
        axis=1
    )

    display_best_idx = int(
        np.argmin(
            complete_sample_errors
        )
    )

    display_best_pred = pred[
        display_best_idx
    ]

    display_best_error = float(
        complete_sample_errors[
            display_best_idx
        ]
    )

    return {
        "display_pred": display_best_pred,
        "display_index": display_best_idx,
        "display_error": display_best_error,
        "official_total_error": official_total_error,
        "official_horizon_errors": official_horizon_errors,
        "official_horizon_indices": official_horizon_indices,
        "all_horizon_errors": horizon_errors
    }


# ============================================================
# Case matching
# ============================================================

def get_case_key(
    case,
    include_node=True
):
    scene_index = int(
        case["scene_index"]
    )

    timestep = int(
        case["timestep"]
    )

    if include_node:
        node = str(
            case.get(
                "node",
                ""
            )
        )

        return scene_index, timestep, node

    return scene_index, timestep


def match_cases(
    ours_cases,
    tc_cases
):
    tc_full_map = {
        get_case_key(
            case,
            include_node=True
        ): case
        for case in tc_cases
    }

    tc_short_map = {
        get_case_key(
            case,
            include_node=False
        ): case
        for case in tc_cases
    }

    matched = []

    full_matches = 0
    fallback_matches = 0

    for ours_case in ours_cases:
        full_key = get_case_key(
            ours_case,
            include_node=True
        )

        short_key = get_case_key(
            ours_case,
            include_node=False
        )

        tc_case = tc_full_map.get(
            full_key
        )

        if tc_case is not None:
            full_matches += 1

        else:
            tc_case = tc_short_map.get(
                short_key
            )

            if tc_case is not None:
                fallback_matches += 1

        if tc_case is None:
            continue

        matched.append(
            {
                "ours": ours_case,
                "tc_diffuser": tc_case
            }
        )

    print(
        f"Full-key matches: {full_matches}"
    )

    print(
        f"Fallback matches: {fallback_matches}"
    )

    print(
        f"Total matched cases: {len(matched)}"
    )

    return matched


def evaluate_pair(pair):
    ours_case = pair["ours"]
    tc_case = pair["tc_diffuser"]

    gt = to_lonlat(
        ours_case["gt_traj"]
    )

    ours_all = to_lonlat(
        ours_case["pred_traj"]
    )

    tc_all = to_lonlat(
        tc_case["pred_traj"]
    )

    ours_result = get_best_pred(
        ours_all,
        gt
    )

    tc_result = get_best_pred(
        tc_all,
        gt
    )

    ours_error = ours_result[
        "official_total_error"
    ]

    tc_error = tc_result[
        "official_total_error"
    ]

    improvement = tc_error - ours_error

    improvement_ratio = (
        improvement / tc_error
        if tc_error > 1e-8
        else 0.0
    )

    result = dict(pair)

    result.update(
        {
            "ours_best": ours_result[
                "display_pred"
            ],

            "ours_best_idx": ours_result[
                "display_index"
            ],

            "ours_display_error": ours_result[
                "display_error"
            ],

            "tc_best": tc_result[
                "display_pred"
            ],

            "tc_best_idx": tc_result[
                "display_index"
            ],

            "tc_display_error": tc_result[
                "display_error"
            ],

            "ours_error": ours_error,
            "tc_error": tc_error,

            "ours_horizon_errors": ours_result[
                "official_horizon_errors"
            ],

            "tc_horizon_errors": tc_result[
                "official_horizon_errors"
            ],

            "ours_horizon_indices": ours_result[
                "official_horizon_indices"
            ],

            "tc_horizon_indices": tc_result[
                "official_horizon_indices"
            ],

            "improvement": improvement,
            "improvement_ratio": improvement_ratio
        }
    )

    return result


# ============================================================
# Typhoon selection
# ============================================================

def typhoon_key(case):
    name = str(
        case.get(
            "typhoon_name",
            "Unknown"
        )
    ).strip().upper()

    year = str(
        case.get(
            "typhoon_year",
            ""
        )
    ).strip()

    return name, year


def select_improved_named_cases(
    matched_cases,
    start,
    num,
    min_improvement=0.0,
    unique_typhoons=True
):
    evaluated_pairs = []

    for pair in matched_cases:
        ours_case = pair["ours"]

        if (
            ours_case.get(
                "name_confidence"
            ) != "HIGH"
            or ours_case.get(
                "typhoon_name"
            ) in (
                None,
                "",
                "Unknown"
            )
        ):
            continue

        evaluated_pairs.append(
            evaluate_pair(pair)
        )

    improved_pairs = [
        pair
        for pair in evaluated_pairs
        if pair["improvement"] > min_improvement
    ]

    improved_pairs.sort(
        key=lambda pair: pair["improvement"],
        reverse=True
    )

    if unique_typhoons:
        deduplicated = []
        used_typhoons = set()

        for pair in improved_pairs:
            key = typhoon_key(
                pair["ours"]
            )

            if key in used_typhoons:
                continue

            used_typhoons.add(key)
            deduplicated.append(pair)

        selectable_pairs = deduplicated

    else:
        selectable_pairs = improved_pairs

    selected = selectable_pairs[
        start:start + num
    ]

    statistics = {
        "named_count": len(
            evaluated_pairs
        ),

        "improved_count": len(
            improved_pairs
        ),

        "selectable_count": len(
            selectable_pairs
        ),

        "win_rate": (
            len(improved_pairs)
            / len(evaluated_pairs)
            if evaluated_pairs
            else 0.0
        )
    }

    return selected, statistics


# ============================================================
# Trajectory connection
# ============================================================

def connect_all_samples(
    current_position,
    predictions
):
    predictions = np.asarray(
        predictions,
        dtype=np.float64
    )

    if predictions.ndim == 3:
        start_points = np.repeat(
            current_position[None, :, :],
            predictions.shape[0],
            axis=0
        )

        return np.concatenate(
            [
                start_points,
                predictions
            ],
            axis=1
        )

    if predictions.ndim == 2:
        return np.concatenate(
            [
                current_position,
                predictions
            ],
            axis=0
        )

    raise ValueError(
        f"Unexpected prediction shape: {predictions.shape}"
    )


def prepare_connected_trajectories(
    history,
    gt,
    ours_best,
    ours_all,
    tc_best,
    tc_all
):
    """
    Connect the last historical position with all future trajectories.
    """
    gt_start = gt[0]

    distances = np.linalg.norm(
        history - gt_start[None, :],
        axis=-1
    )

    current_idx = int(
        np.argmin(distances)
    )

    history_plot = history[
        :current_idx + 1
    ]

    current_position = history[
        current_idx:current_idx + 1
    ].copy()

    # Reverse history if its ordering appears inverted
    if history_plot.shape[0] < 2:
        history_reversed = history[::-1]

        reversed_distances = np.linalg.norm(
            history_reversed - gt_start[None, :],
            axis=-1
        )

        current_idx = int(
            np.argmin(
                reversed_distances
            )
        )

        history_plot = history_reversed[
            :current_idx + 1
        ]

        current_position = history_reversed[
            current_idx:current_idx + 1
        ].copy()

    gt_plot = np.concatenate(
        [
            current_position,
            gt
        ],
        axis=0
    )

    ours_best_plot = np.concatenate(
        [
            current_position,
            ours_best
        ],
        axis=0
    )

    tc_best_plot = np.concatenate(
        [
            current_position,
            tc_best
        ],
        axis=0
    )

    ours_all_plot = connect_all_samples(
        current_position,
        ours_all
    )

    tc_all_plot = connect_all_samples(
        current_position,
        tc_all
    )

    return (
        history_plot,
        current_position[0],
        gt_plot,
        ours_best_plot,
        ours_all_plot,
        tc_best_plot,
        tc_all_plot
    )


# ============================================================
# Fixed-ratio map extent
# ============================================================

def set_map_extent(
    ax,
    history_plot,
    gt_plot,
    ours_all_plot,
    tc_all_plot,
    pad_ratio=0.15,
    min_lon_span=4.0,
    min_lat_span=3.0
):
    """
    Automatically determine the geographic range while keeping
    all output maps at the same rectangular aspect ratio.

    The original map style is not changed. Only the geographic extent
    is adjusted to keep the map panels visually consistent.
    """
    point_groups = [
        np.asarray(
            history_plot
        ).reshape(-1, 2),

        np.asarray(
            gt_plot
        ).reshape(-1, 2),

        np.asarray(
            ours_all_plot
        ).reshape(-1, 2),

        np.asarray(
            tc_all_plot
        ).reshape(-1, 2)
    ]

    points = np.concatenate(
        point_groups,
        axis=0
    )

    points = points[
        np.all(
            np.isfinite(points),
            axis=1
        )
    ]

    if len(points) == 0:
        raise ValueError(
            "No valid geographic points were found"
        )

    lon_min, lat_min = np.min(
        points,
        axis=0
    )

    lon_max, lat_max = np.max(
        points,
        axis=0
    )

    lon_center = (
        lon_min + lon_max
    ) / 2.0

    lat_center = (
        lat_min + lat_max
    ) / 2.0

    lon_span = max(
        float(lon_max - lon_min),
        min_lon_span
    )

    lat_span = max(
        float(lat_max - lat_min),
        min_lat_span
    )

    # Symmetric padding
    lon_span *= (
        1.0 + 2.0 * pad_ratio
    )

    lat_span *= (
        1.0 + 2.0 * pad_ratio
    )

    # Correct for the physical length of one longitude degree
    # at the center latitude.
    latitude_scale = max(
        np.cos(
            np.radians(
                lat_center
            )
        ),
        0.35
    )

    # Physical map aspect:
    # longitude_span * cos(latitude) / latitude_span
    physical_aspect = (
        lon_span
        * latitude_scale
        / lat_span
    )

    if physical_aspect < MAP_ASPECT:
        lon_span = (
            MAP_ASPECT
            * lat_span
            / latitude_scale
        )

    else:
        lat_span = (
            lon_span
            * latitude_scale
            / MAP_ASPECT
        )

    ax.set_extent(
        [
            lon_center - lon_span / 2.0,
            lon_center + lon_span / 2.0,
            lat_center - lat_span / 2.0,
            lat_center + lat_span / 2.0
        ],
        crs=ccrs.PlateCarree()
    )


# ============================================================
# Drawing one comparison case
# ============================================================

def draw_one_case(
    pair,
    save_path,
    title=None,
    draw_all_samples=False,
    legend_path=None,
):
    ours_case = pair["ours"]
    tc_case = pair["tc_diffuser"]

    history = to_lonlat(
        ours_case["history_traj"]
    )

    gt = to_lonlat(
        ours_case["gt_traj"]
    )

    ours_all = to_lonlat(
        ours_case["pred_traj"]
    )

    tc_all = to_lonlat(
        tc_case["pred_traj"]
    )

    ours_best = pair["ours_best"]
    tc_best = pair["tc_best"]

    (
        history_plot,
        current_position,
        gt_plot,
        ours_best_plot,
        ours_all_plot,
        tc_best_plot,
        tc_all_plot
    ) = prepare_connected_trajectories(
        history=history,
        gt=gt,
        ours_best=ours_best,
        ours_all=ours_all,
        tc_best=tc_best,
        tc_all=tc_all
    )

    # Fixed-size canvas for all cases
    fig = plt.figure(
        figsize=FIGSIZE,
        dpi=FIG_DPI,
        facecolor="white"
    )

    ax = plt.axes(
        projection=ccrs.PlateCarree()
    )

    # --------------------------------------------------------
    # Original map style
    # --------------------------------------------------------

    ax.add_feature(
        cfeature.OCEAN,
        facecolor="#d9edf7",
        zorder=0
    )

    ax.add_feature(
        cfeature.LAND,
        facecolor="#f4f0e8",
        zorder=1
    )

    ax.add_feature(
        cfeature.COASTLINE,
        linewidth=0.8,
        zorder=2
    )

    ax.add_feature(
        cfeature.BORDERS,
        linewidth=0.4,
        zorder=2
    )

    # Only adjust geographic extent
    set_map_extent(
        ax=ax,
        history_plot=history_plot,
        gt_plot=gt_plot,
        ours_all_plot=ours_all_plot,
        tc_all_plot=tc_all_plot
    )

    # Grid lines and labels
    gridlines = ax.gridlines(
        draw_labels=True,
        linewidth=0.5,
        color="gray",
        alpha=0.5,
        linestyle="--"
    )

    gridlines.top_labels = False
    gridlines.right_labels = False

    # gridlines.xlabel_style = {
    #     "size": 8,
    #     "family": "Times New Roman"
    # }

    # gridlines.ylabel_style = {
    #     "size": 8,
    #     "family": "Times New Roman"
    # }

    # new code
    # 减少经纬度刻度，地图范围不变
    gridlines.xlocator = MaxNLocator(nbins=3)
    gridlines.ylocator = MaxNLocator(nbins=3)
    
    gridlines.xlabel_style = {"size": 28, "family": "Times New Roman"}
    gridlines.ylabel_style = {"size": 28, "family": "Times New Roman"}

    # --------------------------------------------------------
    # Optional: draw all generated samples
    # --------------------------------------------------------

    if draw_all_samples:
        if tc_all_plot.ndim == 3:
            for sample_traj in tc_all_plot:
                ax.plot(
                    sample_traj[:, 0],
                    sample_traj[:, 1],
                    color="#2ca02c",
                    linewidth=0.9,
                    alpha=0.14,
                    linestyle="--",
                    transform=ccrs.PlateCarree(),
                    zorder=3
                )

        if ours_all_plot.ndim == 3:
            for sample_traj in ours_all_plot:
                ax.plot(
                    sample_traj[:, 0],
                    sample_traj[:, 1],
                    color="#1455ff",
                    linewidth=0.9,
                    alpha=0.14,
                    linestyle="-",
                    transform=ccrs.PlateCarree(),
                    zorder=4
                )

    # --------------------------------------------------------
    # TC-Diffuser prediction
    # --------------------------------------------------------

    ax.plot(
        tc_best_plot[:, 0],
        tc_best_plot[:, 1],
        color="#2ca02c",
        linewidth=2.3,
        linestyle="--",
        marker="s",
        markersize=4.5,
        label="TC-Diffuser",
        transform=ccrs.PlateCarree(),
        zorder=5
    )

    # --------------------------------------------------------
    # Proposed method
    # --------------------------------------------------------

    ax.plot(
        ours_best_plot[:, 0],
        ours_best_plot[:, 1],
        color="#1455ff",
        linewidth=2.5,
        linestyle="-",
        marker="o",
        markersize=4.5,
        label="DAC-Diffuser",
        transform=ccrs.PlateCarree(),
        zorder=6
    )

    # --------------------------------------------------------
    # Ground truth
    # --------------------------------------------------------

    ax.plot(
        gt_plot[:, 0],
        gt_plot[:, 1],
        color="red",
        linewidth=2.4,
        linestyle="-",
        marker="o",
        markersize=4.5,
        label="Ground Truth",
        transform=ccrs.PlateCarree(),
        zorder=7
    )

    # --------------------------------------------------------
    # Historical trajectory
    # --------------------------------------------------------

    ax.plot(
        history_plot[:, 0],
        history_plot[:, 1],
        color="black",
        linewidth=2.2,
        linestyle="-",
        marker="o",
        markersize=4,
        label="History",
        transform=ccrs.PlateCarree(),
        zorder=8
    )

    # Current observed position
    ax.scatter(
        current_position[0],
        current_position[1],
        s=130,
        color="#FFD43B",
        edgecolor="black",
        linewidth=1.1,
        marker="*",
        label="Current Position",
        transform=ccrs.PlateCarree(),
        zorder=10
    )

    # --------------------------------------------------------
    # Title
    # --------------------------------------------------------

    if title is None:
        typhoon_name = ours_case.get(
            "typhoon_name",
            "Unknown"
        )

        typhoon_year = ours_case.get(
            "typhoon_year",
            ""
        )

        if typhoon_name not in (
            None,
            "",
            "Unknown"
        ):
            title = (
                f"{str(typhoon_name).upper()} "
                f"({typhoon_year})"
            )

        else:
            scene_index = ours_case.get(
                "scene_index",
                ""
            )

            title = (
                "Trajectory Forecast Comparison "
                f"(Scene {scene_index})"
            )

    ax.set_title(
        title,
        fontsize=20,
        fontfamily="Times New Roman",
        fontweight="bold",
        pad=12
    )

    # --------------------------------------------------------
    # Legend
    # --------------------------------------------------------

    # legend = ax.legend(
    #     loc="upper right",
    #     fontsize=9,
    #     frameon=True,
    #     framealpha=0.88
    # )

    # for text in legend.get_texts():
    #     text.set_fontfamily(
    #         "Times New Roman"
    #     )


    # new code
    if legend_path is not None:
        legend_path = Path(legend_path)
        if not legend_path.exists():
            legend_path.parent.mkdir(parents=True, exist_ok=True)
            handles, labels = ax.get_legend_handles_labels()
    
            legend_fig = plt.figure(figsize=(7.0, 0.36), facecolor="white")
            legend_fig.legend(
                handles, labels,
                loc="center",
                ncol=5,
                frameon=False,
                fontsize=10,
                handlelength=1.6,
                handletextpad=0.4,
                columnspacing=1.0,
            )
            legend_fig.savefig(legend_path, dpi=600, facecolor="white")
            plt.close(legend_fig)
    
    
    # Fixed margins
    # fig.subplots_adjust(
    #     left=0.075,
    #     right=0.985,
    #     bottom=0.075,
    #     top=0.90
    # )
#new code 

    fig.subplots_adjust(left=0.23, right=0.95, bottom=0.16, top=0.87)

    output_directory = os.path.dirname(
        save_path
    )

    if output_directory:
        os.makedirs(
            output_directory,
            exist_ok=True
        )

    # Important:
    # Do not use bbox_inches="tight", otherwise every image
    # may be cropped to a different size.
    fig.savefig(
        save_path,
        dpi=FIG_DPI,
        facecolor="white",
        edgecolor="none"
    )

    plt.close(fig)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Plot geographic trajectory comparisons between "
            "DAC-Diffuser and TC-Diffuser."
        )
    )

    parser.add_argument(
        "--ours_pkl",
        type=str,
        default=(
            "viz_outputs/"
            "trajectory_cases_ADCR_epoch240_with_names.pkl"
        )
    )

    parser.add_argument(
        "--tc_pkl",
        type=str,
        default=(
            "viz_outputs/"
            "trajectory_cases_TC-Diffuser_epoch230.pkl"
        )
    )

    parser.add_argument(
        "--out_dir",
        type=str,
        default=(
            "viz_outputs/"
            "map_figures_comparison_improved"
        )
    )

    parser.add_argument(
        "--num",
        type=int,
        default=8
    )

    parser.add_argument(
        "--start",
        type=int,
        default=0
    )

    parser.add_argument(
        "--min_improvement",
        type=float,
        default=0.0,
        help=(
            "Minimum required reduction in the four-step "
            "trajectory error, in kilometres."
        )
    )

    parser.add_argument(
        "--draw_all_samples",
        action="store_true"
    )

    parser.add_argument(
        "--allow_duplicate_typhoons",
        action="store_true",
        help=(
            "Allow multiple forecast windows from the "
            "same typhoon."
        )
    )

    args = parser.parse_args()

    with open(
        args.ours_pkl,
        "rb"
    ) as f:
        ours_cases = pickle.load(f)

    with open(
        args.tc_pkl,
        "rb"
    ) as f:
        tc_cases = pickle.load(f)

    print(
        f"Loaded {len(ours_cases)} proposed-method cases "
        f"from {args.ours_pkl}"
    )

    print(
        f"Loaded {len(tc_cases)} TC-Diffuser cases "
        f"from {args.tc_pkl}"
    )

    matched_cases = match_cases(
        ours_cases,
        tc_cases
    )

    selected_pairs, statistics = (
        select_improved_named_cases(
            matched_cases=matched_cases,
            start=args.start,
            num=args.num,
            min_improvement=args.min_improvement,
            unique_typhoons=(
                not args.allow_duplicate_typhoons
            )
        )
    )

    print(
        "High-confidence named matched cases: "
        f"{statistics['named_count']}"
    )

    print(
        "Cases where DAC-Diffuser is better: "
        f"{statistics['improved_count']}"
    )

    print(
        "Best-of-6 case win rate: "
        f"{statistics['win_rate'] * 100:.2f}%"
    )

    print(
        "Available cases after typhoon deduplication: "
        f"{statistics['selectable_count']}"
    )

    print(
        f"Selected comparison cases: "
        f"{len(selected_pairs)}"
    )

    if not selected_pairs:
        raise RuntimeError(
            "No cases satisfy the selected improvement threshold. "
            "Try reducing --min_improvement or allowing duplicate "
            "typhoons."
        )

    os.makedirs(
        args.out_dir,
        exist_ok=True
    )

    for index, pair in enumerate(
        selected_pairs
    ):
        ours_case = pair["ours"]
        tc_case = pair["tc_diffuser"]

        ours_epoch = ours_case.get(
            "epoch",
            "unknown"
        )

        tc_epoch = tc_case.get(
            "epoch",
            "unknown"
        )

        scene_index = ours_case.get(
            "scene_index",
            "unknown"
        )

        timestep = ours_case.get(
            "timestep",
            "unknown"
        )

        name = str(
            ours_case.get(
                "typhoon_name",
                "unknown"
            )
        ).strip().upper()

        year = str(
            ours_case.get(
                "typhoon_year",
                ""
            )
        ).strip()

        safe_name = (
            name.replace(
                " ",
                "_"
            )
            .replace(
                "/",
                "_"
            )
            .replace(
                "\\",
                "_"
            )
        )

        save_name = (
            f"case_{args.start + index:03d}_"
            f"{year}_{safe_name}_"
            f"ours{ours_epoch}_"
            f"tc{tc_epoch}_"
            f"scene{scene_index}_"
            f"t{timestep}_"
            f"oursErr{pair['ours_error']:.2f}_"
            f"tcErr{pair['tc_error']:.2f}_"
            f"gain{pair['improvement']:.2f}.png"
        )

        save_path = os.path.join(
            args.out_dir,
            save_name
        )

        # draw_one_case(
        #     pair=pair,
        #     save_path=save_path,
        #     draw_all_samples=args.draw_all_samples
        # )

        #new code
        draw_one_case(
            evaluate_pair(pair),
            str(dest / filename),
            legend_path=out_dir / "shared_legend.png",
        )

        print(
            f"Saved: {save_path}"
        )

        print(
            f"  DAC-Diffuser display sample: "
            f"{pair['ours_best_idx']}, "
            f"official error={pair['ours_error']:.2f} km"
        )

        print(
            f"  TC-Diffuser display sample: "
            f"{pair['tc_best_idx']}, "
            f"official error={pair['tc_error']:.2f} km"
        )

        print(
            f"  Improvement: "
            f"{pair['improvement']:.2f} km "
            f"({pair['improvement_ratio'] * 100:.2f}%)"
        )


if __name__ == "__main__":
    main()