#!/usr/bin/env python3
"""Run configured Voronoi experiments over every mesh in a dataset."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import trimesh
from pytorch3d.structures import Meshes


REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import pipeline_steps as ps  # noqa: E402


ExperimentConfig = Dict[str, Any]

EXPERIMENTS: Dict[str, ExperimentConfig] = {
    "ultra_high_parsimoney_with_occ_loss": {
        "dataset": "favorites",
        "pipeline_hyperparameter_args": {
            "interior_voxel_grid_resolution": 70,
            "interior_count_factor": 3e-4,
            "interior_count_temperature": 1.0,
            "surface_query_density": 36000,
            "interior_occupancy_loss_factor": 5 * 50e-4,
            "interior_occupancy_cell_temperature": 1e-10,
            "interior_occupancy_sdf_temperature": 1.0,
            "iteration": 5000,
        },
        "generate_missing_skeletons": True,
    },
     "high_parsimoney_with_occ_loss": {
        "dataset": "favorites",
        "pipeline_hyperparameter_args": {
            "interior_voxel_grid_resolution": 70,
            "interior_count_factor": 1e-4,
            "interior_count_temperature": 1.0,
            "surface_query_density": 36000,
            "interior_occupancy_loss_factor": 5 * 50e-4,
            "interior_occupancy_cell_temperature": 1e-10,
            "interior_occupancy_sdf_temperature": 1.0,
            "iteration": 5000,
        },
        "generate_missing_skeletons": True,
    },
    "high_parsimoney_no_occ_loss": {
        "dataset": "favorites",
        "pipeline_hyperparameter_args": {
            "interior_voxel_grid_resolution": 70,
            "interior_count_factor": 1e-4,
            "interior_count_temperature": 1.0,
            "surface_query_density": 36000,
            "interior_occupancy_loss_factor": 0, # 5 * 50e-4,
            "interior_occupancy_cell_temperature": 1e-10,
            "interior_occupancy_sdf_temperature": 1.0,
            "iteration": 5000,
        },
        "generate_missing_skeletons": True,
    },
    "medium_parsimoney_no_occ_loss": {
        "dataset": "favorites",
        "pipeline_hyperparameter_args": {
            "interior_voxel_grid_resolution": 70,
            "interior_count_factor": .5e-4,
            "interior_count_temperature": 1.0,
            "surface_query_density": 36000,
            "interior_occupancy_loss_factor": 0, # 5 * 50e-4,
            "interior_occupancy_cell_temperature": 1e-10,
            "interior_occupancy_sdf_temperature": 1.0,
            "iteration": 5000,
        },
        "generate_missing_skeletons": True,
    },
    "low_parsimoney_no_occ_loss": {
        "dataset": "favorites",
        "pipeline_hyperparameter_args": {
            "interior_voxel_grid_resolution": 70,
            "interior_count_factor": .1e-4,
            "interior_count_temperature": 1.0,
            "surface_query_density": 36000,
            "interior_occupancy_loss_factor": 0, # 5 * 50e-4,
            "interior_occupancy_cell_temperature": 1e-10,
            "interior_occupancy_sdf_temperature": 1.0,
            "iteration": 5000,
        },
        "generate_missing_skeletons": True,
    },
}

RESULTS_ROOT = REPO_ROOT / "results"
DATA_ROOT = REPO_ROOT / "data"
MESH_EXTENSIONS = {".obj", ".stl", ".ply", ".off"}
REQUIRED_EXPERIMENT_KEYS = {"dataset", "pipeline_hyperparameter_args"}
RUN_PIPELINE_ALLOWED_KWARGS = {
    name
    for name in inspect.signature(ps.run_pipeline).parameters
    if name not in {"mesh", "verts", "faces", "interior_occupancy_points"}
}
RUN_PIPELINE_DEFAULTS = {
    name: parameter.default
    for name, parameter in inspect.signature(ps.run_pipeline).parameters.items()
    if parameter.default is not inspect._empty
}
DEFAULT_INTERIOR_OCCUPANCY_LOSS_FACTOR = float(
    RUN_PIPELINE_DEFAULTS["interior_occupancy_loss_factor"]
)
ALL_EXPERIMENTS_SENTINEL = "all"


class ConfigError(ValueError):
    """Raised when the experiment registry or CLI inputs are invalid."""


@dataclass
class LoadedMesh:
    """Normalized mesh tensors plus the transform needed for skeleton loading."""

    mesh_path: Path
    dataset_dir: Path
    mesh: Meshes
    verts: torch.Tensor
    faces: torch.Tensor
    norm_center: torch.Tensor
    norm_scale: torch.Tensor


@dataclass
class SkeletonStatus:
    """Current state of a mesh skeleton after validation."""

    path: Optional[Path]
    points: Optional[torch.Tensor]
    message: Optional[str]

    @property
    def is_valid(self) -> bool:
        return self.points is not None and int(self.points.shape[0]) > 0


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run configured experiments against dataset meshes.",
    )
    parser.add_argument(
        "experiment_names",
        nargs="*",
        help="Experiment names to run.",
    )
    return parser.parse_args(argv)


def format_available_experiments() -> str:
    if not EXPERIMENTS:
        return f"Available experiments: {ALL_EXPERIMENTS_SENTINEL}"
    names = ", ".join(sorted(EXPERIMENTS))
    return f"Available experiments: {ALL_EXPERIMENTS_SENTINEL}, {names}"


def deduplicate_preserve_order(items: Iterable[str]) -> List[str]:
    seen = set()
    ordered: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        ordered.append(item)
    return ordered


def validate_requested_experiments(requested_names: Sequence[str]) -> List[str]:
    deduplicated = deduplicate_preserve_order(requested_names)
    if not deduplicated:
        raise ConfigError(
            "At least one experiment name is required.\n"
            f"{format_available_experiments()}"
        )

    if ALL_EXPERIMENTS_SENTINEL in deduplicated:
        if not EXPERIMENTS:
            raise ConfigError("No experiments are configured.")
        return sorted(EXPERIMENTS)

    unknown = [name for name in deduplicated if name not in EXPERIMENTS]
    if unknown:
        unknown_names = ", ".join(unknown)
        raise ConfigError(
            f"Unknown experiment name(s): {unknown_names}\n"
            f"{format_available_experiments()}"
        )
    return deduplicated


def validate_experiment_registry(requested_names: Sequence[str]) -> None:
    for experiment_name in requested_names:
        config = EXPERIMENTS[experiment_name]
        missing = REQUIRED_EXPERIMENT_KEYS - set(config)
        if missing:
            missing_names = ", ".join(sorted(missing))
            raise ConfigError(
                f"Experiment '{experiment_name}' is missing required key(s): "
                f"{missing_names}."
            )

        dataset = config["dataset"]
        if not isinstance(dataset, str) or not dataset.strip():
            raise ConfigError(
                f"Experiment '{experiment_name}' must define a non-empty string "
                "for 'dataset'."
            )

        pipeline_args = config["pipeline_hyperparameter_args"]
        if not isinstance(pipeline_args, dict):
            raise ConfigError(
                f"Experiment '{experiment_name}' must define "
                "'pipeline_hyperparameter_args' as a dictionary."
            )

        if "interior_voxel_grid_resolution" not in pipeline_args:
            raise ConfigError(
                f"Experiment '{experiment_name}' must define "
                "'interior_voxel_grid_resolution' in 'pipeline_hyperparameter_args'."
            )

        unknown_args = sorted(set(pipeline_args) - RUN_PIPELINE_ALLOWED_KWARGS)
        if unknown_args:
            raise ConfigError(
                f"Experiment '{experiment_name}' defines unsupported pipeline "
                f"argument(s): {', '.join(unknown_args)}."
            )

        generate_missing_skeletons = config.get("generate_missing_skeletons", True)
        if not isinstance(generate_missing_skeletons, bool):
            raise ConfigError(
                f"Experiment '{experiment_name}' must define "
                "'generate_missing_skeletons' as a boolean when provided."
            )

        try:
            ps._resolve_dataset_dir(dataset, DATA_ROOT)
        except Exception as exc:
            raise ConfigError(
                f"Experiment '{experiment_name}' refers to dataset '{dataset}' "
                f"that could not be resolved: {exc}"
            ) from exc


def effective_experiment_config(
    experiment_name: str,
    config: ExperimentConfig,
) -> Dict[str, Any]:
    return {
        "experiment_name": experiment_name,
        "dataset": config["dataset"],
        "pipeline_hyperparameter_args": dict(config["pipeline_hyperparameter_args"]),
        "generate_missing_skeletons": bool(config.get("generate_missing_skeletons", True)),
    }


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def discover_dataset_meshes(dataset_dir: Path) -> Tuple[List[Tuple[str, Path]], List[str]]:
    grouped_paths: Dict[str, List[Path]] = defaultdict(list)
    for path in dataset_dir.iterdir():
        if not path.is_file():
            continue
        if "skeleton" in path.stem.lower():
            continue
        if path.suffix.lower() not in MESH_EXTENSIONS:
            continue
        grouped_paths[path.stem].append(path)

    mesh_entries: List[Tuple[str, Path]] = []
    errors: List[str] = []
    for mesh_name in sorted(grouped_paths):
        paths = sorted(grouped_paths[mesh_name], key=lambda candidate: candidate.name.lower())
        if len(paths) > 1:
            found = ", ".join(path.name for path in paths)
            errors.append(
                f"{mesh_name}: ValueError: Found multiple mesh files for model "
                f"'{mesh_name}' in '{dataset_dir}': {found}"
            )
            continue
        mesh_entries.append((mesh_name, paths[0]))
    return mesh_entries, errors


def load_normalized_mesh(
    dataset: str,
    mesh_name: str,
    device: torch.device,
) -> LoadedMesh:
    mesh_path, npz_path = ps._resolve_dataset_model_paths(dataset, mesh_name, DATA_ROOT)
    dataset_dir = mesh_path.parent

    try:
        mesh, norm_center, norm_scale = ps.load_mesh_with_normalization(
            mesh_path,
            device=device,
        )
    except Exception as mesh_error:
        if not npz_path.exists():
            raise FileNotFoundError(
                f"Could not load mesh at '{mesh_path}' and no fallback NPZ was found "
                f"at '{npz_path}'."
            ) from mesh_error
        sdf_kwargs = {
            "batch_size": 8192,
            "eikonal_weight": 0.0,
            "num_epochs": 128,
        }
        mesh = ps.train_sdf_and_extract_mesh(
            str(npz_path),
            device=device,
            **sdf_kwargs,
        )
        norm_center, norm_scale = ps.get_normalization_transform(mesh.verts_packed())
        mesh = Meshes(
            verts=[
                ps.apply_normalization_transform(
                    mesh.verts_packed(),
                    norm_center,
                    norm_scale,
                )
            ],
            faces=[mesh.faces_packed()],
        )

    return LoadedMesh(
        mesh_path=mesh_path,
        dataset_dir=dataset_dir,
        mesh=mesh,
        verts=mesh.verts_packed(),
        faces=mesh.faces_packed(),
        norm_center=norm_center,
        norm_scale=norm_scale,
    )


def inspect_existing_skeleton(
    loaded_mesh: LoadedMesh,
    mesh_name: str,
) -> SkeletonStatus:
    skeleton_path = ps._resolve_skeleton_path(loaded_mesh.dataset_dir, mesh_name)
    if skeleton_path is None:
        return SkeletonStatus(path=None, points=None, message="No skeleton file found.")

    try:
        skeleton_points = ps._load_skeleton_points(
            skeleton_path,
            device=loaded_mesh.verts.device,
            dtype=loaded_mesh.verts.dtype,
            center=loaded_mesh.norm_center,
            scale=loaded_mesh.norm_scale,
        )
        skeleton_points = ps._filter_skeleton_points_inside_mesh(
            loaded_mesh.verts,
            loaded_mesh.faces,
            skeleton_points,
        )
    except Exception as exc:
        return SkeletonStatus(
            path=skeleton_path,
            points=None,
            message=f"Failed to load skeleton '{skeleton_path.name}': {exc}",
        )

    if int(skeleton_points.shape[0]) == 0:
        return SkeletonStatus(
            path=skeleton_path,
            points=None,
            message=(
                f"Skeleton '{skeleton_path.name}' contains no strictly interior "
                "points after filtering."
            ),
        )

    return SkeletonStatus(
        path=skeleton_path,
        points=skeleton_points.contiguous(),
        message=None,
    )


def resolve_skeleton_binary() -> Path:
    env_candidate = os.getenv("SKEL_BIN")
    if env_candidate:
        env_path = Path(env_candidate)
        if env_path.is_file():
            return env_path

    which_candidate = shutil.which("skel")
    if which_candidate:
        return Path(which_candidate)

    repo_candidate = REPO_ROOT / "skeletonization" / "build" / "skel"
    if repo_candidate.is_file():
        return repo_candidate

    raise FileNotFoundError(
        "Could not locate the skeleton generation binary. Looked for SKEL_BIN, "
        "'skel' on PATH, and 'skeletonization/build/skel'."
    )


def generate_skeleton(mesh_path: Path, output_path: Path) -> None:
    skeleton_binary = resolve_skeleton_binary()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(skeleton_binary),
        str(mesh_path),
        str(output_path),
        "--format",
        "ply",
    ]
    completed = subprocess.run(
        command,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if completed.returncode != 0:
        stderr = completed.stderr.strip()
        stdout = completed.stdout.strip()
        details = stderr or stdout or "skeleton generator returned a non-zero exit status"
        raise RuntimeError(details)
    if not output_path.is_file():
        raise RuntimeError(
            f"Skeleton generator completed without creating '{output_path}'."
        )


def get_effective_loss_factor(pipeline_args: Dict[str, Any]) -> float:
    return float(
        pipeline_args.get(
            "interior_occupancy_loss_factor",
            DEFAULT_INTERIOR_OCCUPANCY_LOSS_FACTOR,
        )
    )


def resolve_skeleton_points(
    loaded_mesh: LoadedMesh,
    mesh_name: str,
    pipeline_args: Dict[str, Any],
    generate_missing_skeletons: bool,
) -> Optional[torch.Tensor]:
    loss_factor = get_effective_loss_factor(pipeline_args)
    requires_valid_skeleton = loss_factor != 0.0

    skeleton_status = inspect_existing_skeleton(loaded_mesh, mesh_name)
    if skeleton_status.is_valid:
        return skeleton_status.points

    if skeleton_status.message is not None:
        print(f"  skeleton: {skeleton_status.message}")

    if generate_missing_skeletons:
        output_path = loaded_mesh.dataset_dir / f"{mesh_name}.skeleton.ply"
        print(f"  skeleton: generating {output_path.name}")
        try:
            generate_skeleton(loaded_mesh.mesh_path, output_path)
        except Exception as exc:
            if requires_valid_skeleton:
                raise RuntimeError(f"Failed to generate skeleton: {exc}") from exc
            print(f"  skeleton: warning: generation failed: {exc}")
            return None

        regenerated_status = inspect_existing_skeleton(loaded_mesh, mesh_name)
        if regenerated_status.is_valid:
            return regenerated_status.points

        message = regenerated_status.message or "Generated skeleton is invalid."
        if requires_valid_skeleton:
            raise RuntimeError(message)
        print(f"  skeleton: warning: {message}")
        return None

    if requires_valid_skeleton:
        raise RuntimeError(
            skeleton_status.message or "A valid skeleton is required but none was found."
        )
    return None


def remove_output_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)


def ensure_clean_output_dir(path: Path) -> None:
    remove_output_dir(path)
    path.mkdir(parents=True, exist_ok=True)


def to_python_scalar(value: Any) -> Any:
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (bool,)):
        return value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def set_equal_axes(ax: Any, points: np.ndarray) -> None:
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    center = 0.5 * (mins + maxs)
    radius = 0.5 * float(np.max(maxs - mins))
    if radius <= 0:
        radius = 1e-6
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1.0, 1.0, 1.0))


def save_mesh_image(mesh: trimesh.Trimesh, output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    if mesh.vertices.size == 0 or mesh.faces.size == 0:
        raise ValueError("Cannot render an empty mesh.")

    fig = plt.figure(figsize=(8, 8), dpi=128)
    fig.patch.set_facecolor("white")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("white")
    face_vertices = mesh.vertices[mesh.faces]
    face_colors = None
    if hasattr(mesh.visual, "face_colors") and len(mesh.visual.face_colors) == len(mesh.faces):
        face_colors = np.asarray(mesh.visual.face_colors, dtype=np.float32) / 255.0
    elif hasattr(mesh.visual, "vertex_colors") and len(mesh.visual.vertex_colors) == len(mesh.vertices):
        vertex_colors = np.asarray(mesh.visual.vertex_colors, dtype=np.float32) / 255.0
        face_colors = vertex_colors[mesh.faces].mean(axis=1)
    else:
        face_colors = np.tile(
            np.array([[0.82745098, 0.82745098, 0.82745098, 1.0]], dtype=np.float32),
            (len(mesh.faces), 1),
        )

    collection = Poly3DCollection(
        face_vertices,
        facecolors=face_colors,
        edgecolors="none",
        linewidths=0.0,
    )
    ax.add_collection3d(collection)
    set_equal_axes(ax, np.asarray(mesh.vertices))
    ax.view_init(elev=25, azim=45)
    ax.set_axis_off()
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    fig.savefig(output_path, dpi=128, facecolor="white")
    plt.close(fig)


def save_point_cloud_image(
    points: np.ndarray,
    colors: np.ndarray,
    output_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if points.size == 0:
        raise ValueError("Cannot render an empty point cloud.")

    fig = plt.figure(figsize=(8, 8), dpi=128)
    fig.patch.set_facecolor("white")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("white")
    color_values = colors[:, :3].astype(np.float32, copy=False) / 255.0
    ax.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        c=color_values,
        s=4.0,
        depthshade=False,
    )
    set_equal_axes(ax, points)
    ax.view_init(elev=25, azim=45)
    ax.set_axis_off()
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    fig.savefig(output_path, dpi=128, facecolor="white")
    plt.close(fig)


def build_export_point_cloud(
    voro_point_cloud: trimesh.points.PointCloud,
    skeleton_points: Optional[torch.Tensor],
) -> trimesh.points.PointCloud:
    points = np.asarray(voro_point_cloud.vertices)
    colors = np.asarray(voro_point_cloud.colors)

    if skeleton_points is None or int(skeleton_points.shape[0]) == 0:
        return trimesh.points.PointCloud(vertices=points, colors=colors)

    skeleton_np = skeleton_points.detach().cpu().numpy()
    skeleton_colors = np.zeros((skeleton_np.shape[0], 4), dtype=np.uint8)
    skeleton_colors[:, 0] = 50
    skeleton_colors[:, 1] = 205
    skeleton_colors[:, 2] = 50
    skeleton_colors[:, 3] = 255

    combined_points = np.concatenate([points, skeleton_np], axis=0)
    combined_colors = np.concatenate([colors, skeleton_colors], axis=0)
    return trimesh.points.PointCloud(vertices=combined_points, colors=combined_colors)


def build_metrics_record(
    experiment_name: str,
    dataset: str,
    mesh_name: str,
    result: Dict[str, Any],
) -> Dict[str, Any]:
    metrics = {key: to_python_scalar(value) for key, value in result["metrics"].items()}
    voro_mesh: trimesh.Trimesh = result["voro_mesh"]
    return {
        "experiment_name": experiment_name,
        "dataset": dataset,
        "mesh_name": mesh_name,
        **metrics,
        "num_interior_points": int(result["num_interior_points"]),
        "num_exterior_points": int(result["num_exterior_points"]),
        "num_interior_occupancy_points": int(result["num_interior_occupancy_points"]),
        "num_triangles_final_mesh": int(voro_mesh.faces.shape[0]),
        "num_vertices_final_mesh": int(voro_mesh.vertices.shape[0]),
    }


def save_result_artifacts(
    output_dir: Path,
    base_name: str,
    result: Dict[str, Any],
    metrics_record: Dict[str, Any],
    skeleton_points: Optional[torch.Tensor],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    mesh_path = output_dir / f"{base_name}.mesh.ply"
    mesh_image_path = output_dir / f"{base_name}.mesh.png"
    point_cloud_path = output_dir / f"{base_name}.point_cloud.ply"
    point_cloud_image_path = output_dir / f"{base_name}.point_cloud.png"
    metrics_path = output_dir / f"{base_name}.metrics.json"

    voro_mesh: trimesh.Trimesh = result["voro_mesh"]
    voro_point_cloud: trimesh.points.PointCloud = result["voro_point_cloud"]
    export_point_cloud = build_export_point_cloud(voro_point_cloud, skeleton_points)

    voro_mesh.export(mesh_path)
    save_mesh_image(voro_mesh, mesh_image_path)
    export_point_cloud.export(point_cloud_path)
    save_point_cloud_image(
        np.asarray(export_point_cloud.vertices),
        np.asarray(export_point_cloud.colors),
        point_cloud_image_path,
    )
    write_json(metrics_path, metrics_record)


def aggregate_metrics(
    experiment_name: str,
    dataset: str,
    requested_mesh_count: int,
    successful_metrics: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    successful_mesh_count = len(successful_metrics)
    failed_mesh_count = requested_mesh_count - successful_mesh_count

    averages: Dict[str, float] = {}
    if successful_metrics:
        keys = [
            key
            for key in successful_metrics[0]
            if key not in {"experiment_name", "dataset", "mesh_name"}
        ]
        for key in keys:
            first_value = successful_metrics[0][key]
            if isinstance(first_value, bool):
                values = [1.0 if record[key] else 0.0 for record in successful_metrics]
                averages[f"{key}_fraction"] = float(sum(values) / successful_mesh_count)
            elif isinstance(first_value, (int, float, np.integer, np.floating)):
                values = [float(record[key]) for record in successful_metrics]
                averages[key] = float(sum(values) / successful_mesh_count)

    return {
        "experiment_name": experiment_name,
        "dataset": dataset,
        "requested_mesh_count": requested_mesh_count,
        "successful_mesh_count": successful_mesh_count,
        "failed_mesh_count": failed_mesh_count,
        "averages": averages,
    }


def run_experiment(experiment_name: str, config: ExperimentConfig) -> bool:
    effective_config = effective_experiment_config(experiment_name, config)
    dataset = effective_config["dataset"]
    pipeline_args = effective_config["pipeline_hyperparameter_args"]
    generate_missing_skeletons = effective_config["generate_missing_skeletons"]

    experiment_root = RESULTS_ROOT / experiment_name
    dataset_root = experiment_root / dataset
    experiment_root.mkdir(parents=True, exist_ok=True)
    dataset_root.mkdir(parents=True, exist_ok=True)

    write_json(experiment_root / "experiment_params.json", effective_config)

    dataset_dir = ps._resolve_dataset_dir(dataset, DATA_ROOT)
    mesh_entries, discovery_errors = discover_dataset_meshes(dataset_dir)

    errors = list(discovery_errors)
    successful_metrics: List[Dict[str, Any]] = []
    requested_mesh_count = len(mesh_entries) + len(discovery_errors)

    print(f"Experiment '{experiment_name}' on dataset '{dataset}'")
    if not mesh_entries and not discovery_errors:
        print("  no meshes found")

    for index, (mesh_name, _mesh_path) in enumerate(mesh_entries, start=1):
        print(f"[{index}/{len(mesh_entries)}] {mesh_name}")
        mesh_output_dir = dataset_root / mesh_name
        ensure_clean_output_dir(mesh_output_dir)
        try:
            loaded_mesh = load_normalized_mesh(dataset, mesh_name, device=get_device())
            skeleton_points = resolve_skeleton_points(
                loaded_mesh,
                mesh_name,
                pipeline_args,
                generate_missing_skeletons,
            )
            result = ps.run_pipeline(
                mesh=loaded_mesh.mesh,
                verts=loaded_mesh.verts,
                faces=loaded_mesh.faces,
                interior_occupancy_points=skeleton_points,
                **pipeline_args,
            )
            metrics_record = build_metrics_record(
                experiment_name,
                dataset,
                mesh_name,
                result,
            )
            base_name = f"{dataset}.{mesh_name}.{experiment_name}"
            save_result_artifacts(
                mesh_output_dir,
                base_name,
                result,
                metrics_record,
                skeleton_points,
            )
            successful_metrics.append(metrics_record)
            print("  success")
        except Exception as exc:
            remove_output_dir(mesh_output_dir)
            mesh_output_dir.mkdir(parents=True, exist_ok=True)
            error = f"{mesh_name}: {type(exc).__name__}: {exc}"
            errors.append(error)
            print(f"  error: {type(exc).__name__}: {exc}")
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    aggregate_payload = aggregate_metrics(
        experiment_name,
        dataset,
        requested_mesh_count,
        successful_metrics,
    )
    write_json(dataset_root / "errors.json", errors)
    write_json(dataset_root / "aggregate_metrics.json", aggregate_payload)
    print(
        "  summary: "
        f"{aggregate_payload['successful_mesh_count']} succeeded, "
        f"{aggregate_payload['failed_mesh_count']} failed"
    )
    return bool(errors)


_DEVICE: Optional[torch.device] = None


def get_device() -> torch.device:
    global _DEVICE
    if _DEVICE is None:
        _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _DEVICE


def main(argv: Sequence[str]) -> int:
    args = parse_args(argv)
    try:
        requested_names = validate_requested_experiments(args.experiment_names)
        validate_experiment_registry(requested_names)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2

    had_mesh_errors = False
    for experiment_name in requested_names:
        had_mesh_errors = run_experiment(experiment_name, EXPERIMENTS[experiment_name]) or had_mesh_errors
    return 1 if had_mesh_errors else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
