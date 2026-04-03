"""Reusable building blocks for the pipeline notebook.

Each helper wraps one conceptual block from ``pipeline.ipynb`` and exposes a
well-scoped function with explicit inputs / outputs so that the notebook can
stay lightweight and declarative.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import open3d as o3d
import torch
import trimesh
from pytorch3d.structures import Meshes
from trimesh.repair import fill_holes, fix_normals

from .mesh import (
    get_mesh_sdf,
    get_mesh_approx_chamfer_dist,
    get_mesh_volume_iou,
    is_inside_mesh,
    mesh_sample,
)
from .medial_axis import compute_medial_axis_points
from .preprocessing import (
    apply_normalization_transform,
    get_normalization_transform,
    load_mesh_with_normalization,
)
from .sdfnet import train_sdf_and_extract_mesh
from .voronoi import (
    VoronoiOptimizerState,
    evaluate_voronoi,
    get_voronoi_mesh,
    remove_non_supporting_vor_cell,
    sample_initial_outer_points_inverse_sdf,
    sample_initial_outer_points_sphere,
    sample_initial_outer_points_sphere_shell,
    train_voronoi,
    train_voronoi_partitioned,
)


ParadigmKwargs = Optional[Dict[str, Union[int, float, str, Path, torch.Tensor]]]


def _mesh_pt3d_to_o3d(mesh: Meshes) -> o3d.geometry.TriangleMesh:
    """Convert a PyTorch3D mesh to an Open3D triangle mesh."""
    verts = mesh.verts_packed().detach().cpu().numpy().astype(np.float64, copy=False)
    faces = mesh.faces_packed().detach().cpu().numpy().astype(np.int32, copy=False)

    mesh_o3d = o3d.geometry.TriangleMesh()
    mesh_o3d.vertices = o3d.utility.Vector3dVector(verts)
    mesh_o3d.triangles = o3d.utility.Vector3iVector(faces)
    mesh_o3d.compute_vertex_normals()
    mesh_o3d.compute_triangle_normals()
    return mesh_o3d


def _sample_poisson_surface_queries(
    mesh: Meshes,
    num_samples: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample surface queries with Open3D Poisson-disk sampling."""
    mesh_o3d = _mesh_pt3d_to_o3d(mesh)
    point_cloud = mesh_o3d.sample_points_poisson_disk(
        number_of_points=int(num_samples),
        init_factor=5,
        use_triangle_normal=True,
    )
    points_np = np.asarray(point_cloud.points)
    normals_np = np.asarray(point_cloud.normals)
    query_points = torch.from_numpy(points_np).to(device=device, dtype=dtype)
    query_normals = torch.from_numpy(normals_np).to(device=device, dtype=dtype)
    return query_points.contiguous(), query_normals.contiguous()


def _sample_triangle_centroid_surface_queries(
    mesh: Meshes,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return one surface query at the centroid of each triangle."""

    verts = mesh.verts_packed().to(device=device, dtype=dtype)
    faces = mesh.faces_packed()
    tri_verts = verts[faces]

    query_points = tri_verts.mean(dim=1)
    edge01 = tri_verts[:, 1] - tri_verts[:, 0]
    edge02 = tri_verts[:, 2] - tri_verts[:, 0]
    query_normals = torch.cross(edge01, edge02, dim=1)
    query_normals = query_normals / query_normals.norm(dim=1, keepdim=True).clamp_min(1e-12)

    return query_points.contiguous(), query_normals.contiguous()


def _get_mesh_surface_area(mesh: Meshes) -> float:
    """Return the total triangle area of a single-mesh PyTorch3D mesh."""
    verts = mesh.verts_packed()
    faces = mesh.faces_packed()
    tri_verts = verts[faces]
    edge01 = tri_verts[:, 1] - tri_verts[:, 0]
    edge02 = tri_verts[:, 2] - tri_verts[:, 0]
    face_areas = 0.5 * torch.linalg.norm(torch.cross(edge01, edge02, dim=1), dim=1)
    return float(face_areas.sum().item())


def _resolve_surface_query_count(
    mesh: Meshes,
    surface_query_density: float,
) -> int:
    """Resolve the Poisson query count from normalized surface area density."""
    density = float(surface_query_density)
    if density <= 0:
        raise ValueError("surface_query_density must be positive.")

    surface_area = _get_mesh_surface_area(mesh)
    query_count = max(1, int(np.ceil(surface_area * density)))
    print(f"Using {query_count} Poisson surface query samples.")
    return query_count


def _prune_voronoi_optimizer_state(
    optimizer_state: Optional[VoronoiOptimizerState],
    keep_mask: torch.Tensor,
) -> Optional[VoronoiOptimizerState]:
    """Slice full-point optimizer buffers with ``keep_mask``.

    Args:
        optimizer_state (dict, optional): Adam state aligned with point rows.
        keep_mask (torch.Tensor): Boolean keep mask of shape ``(N,)``.

    Returns:
        dict | None: Pruned optimizer state aligned with surviving points.
    """
    if optimizer_state is None:
        return None

    if keep_mask.dtype != torch.bool:
        keep_mask = keep_mask.to(dtype=torch.bool)

    keep_mask = keep_mask.to(device=next(
        (v.device for v in optimizer_state.values() if torch.is_tensor(v)),
        keep_mask.device,
    ))

    pruned_state: VoronoiOptimizerState = {}
    step_value = optimizer_state.get("step", 0)
    if torch.is_tensor(step_value):
        pruned_state["step"] = int(step_value.detach().item())
    else:
        pruned_state["step"] = int(step_value)

    for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        value = optimizer_state.get(key)
        if value is None:
            continue
        if not torch.is_tensor(value):
            raise TypeError(f"optimizer_state['{key}'] must be a tensor when provided.")
        if value.shape[0] != keep_mask.shape[0]:
            raise ValueError(
                f"optimizer_state['{key}'] has incompatible leading dimension "
                f"{value.shape[0]} (expected {keep_mask.shape[0]})."
            )
        pruned_state[key] = value[keep_mask].contiguous().clone()

    return pruned_state


def _default_data_root() -> Path:
    """Return the canonical data directory relative to this file."""
    return Path(__file__).resolve().parents[1] / "data"


def _candidate_data_roots(data_root: Union[str, Path]) -> Tuple[Path, ...]:
    """Return the unique data roots to consider for dataset lookups."""
    roots = []
    seen = set()
    for root in (Path(data_root), _default_data_root()):
        key = str(root.resolve(strict=False))
        if key in seen:
            continue
        seen.add(key)
        roots.append(root)
    return tuple(roots)


def _resolve_dataset_dir(dataset: str, data_root: Union[str, Path]) -> Path:
    """Locate the directory for a dataset under the configured data roots."""
    candidates = [root / dataset for root in _candidate_data_roots(data_root)]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate

    tried = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"Could not locate dataset directory '{dataset}'. Tried: {tried}"
    )


def _resolve_dataset_model_mesh_path(dataset_dir: Path, model_name: str) -> Path:
    """Locate exactly one mesh file named ``<model_name>.<extension>``."""
    mesh_extensions = {".obj", ".stl", ".ply", ".off"}
    candidates = sorted(
        path
        for path in dataset_dir.iterdir()
        if path.is_file()
        and path.stem == model_name
        and "skeleton" not in path.stem.lower()
        and path.suffix.lower() in mesh_extensions
    )

    if not candidates:
        raise FileNotFoundError(
            f"Could not locate model '{model_name}' in '{dataset_dir}'. "
            f"Expected a file named '{model_name}.<extension>'."
        )

    if len(candidates) > 1:
        found = ", ".join(str(path.name) for path in candidates)
        raise ValueError(
            f"Found multiple mesh files for model '{model_name}' in '{dataset_dir}': {found}"
        )

    return candidates[0]


def _resolve_dataset_model_paths(
    dataset: str,
    model_name: str,
    data_root: Union[str, Path],
) -> Tuple[Path, Path]:
    """Resolve the mesh and cached NPZ paths for one dataset/model pair."""
    dataset_dir = _resolve_dataset_dir(dataset, data_root)
    mesh_path = _resolve_dataset_model_mesh_path(dataset_dir, model_name)
    return mesh_path, dataset_dir / "voxel_and_sdf.npz"


def _load_outer_points_from_npz(
    npz_path: Union[str, Path],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Load precomputed outside points from an NPZ bundle.

    Args:
        npz_path (str | Path): Location of the ``voxel_and_sdf.npz`` file.
        device (torch.device): Target device for the resulting tensor.
        dtype (torch.dtype): Target dtype for the resulting tensor.

    Returns:
        torch.Tensor: ``(N, 3)`` cloud of outside samples.
    """
    candidate = Path(npz_path)
    candidates = [candidate]

    if not candidate.exists():
        scene_name = candidate.parent.name if candidate.parent.name else None
        if scene_name:
            fallback = _default_data_root() / scene_name / "voxel_and_sdf.npz"
            candidates.append(fallback)

    data = None
    for path in candidates:
        if path.exists():
            data = np.load(path)
            break

    if data is None:
        tried = ", ".join(str(p) for p in candidates)
        raise FileNotFoundError(f"Could not locate npz file. Tried: {tried}")

    sdf_points = torch.from_numpy(data["sdf_points"]).to(device=device, dtype=dtype)
    sdf_values = torch.from_numpy(data["sdf_values"]).to(device=device)
    mask = sdf_values > 0
    out_points = sdf_points[mask]
    if out_points.shape[0] == 0:
        raise ValueError(f"No outer points found in {npz_path}")
    return out_points


def _resolve_skeleton_path(dataset_dir: Path, model_name: str) -> Optional[Path]:
    """Resolve the preferred skeleton file for one dataset/model pair."""
    skeleton_extension_order = {".ply": 0, ".obj": 1}
    skeleton_stem_order = [
        f"{model_name}.skeleton",
        f"{model_name}-skeleton",
        f"{model_name}_skeleton",
    ]

    for stem in skeleton_stem_order:
        candidates = sorted(
            (
                path
                for path in dataset_dir.iterdir()
                if path.is_file()
                and path.stem == stem
                and path.suffix.lower() in skeleton_extension_order
            ),
            key=lambda path: (
                skeleton_extension_order[path.suffix.lower()],
                path.name.lower(),
            ),
        )
        if candidates:
            return candidates[0]

    return None


def _load_skeleton_points(
    skeleton_path: Path,
    device: torch.device,
    dtype: torch.dtype,
    center: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Load skeleton vertices and apply the mesh normalization transform."""
    skeleton_o3d = o3d.io.read_point_cloud(str(skeleton_path))
    points_np = np.asarray(skeleton_o3d.points)

    if points_np.size == 0:
        skeleton_mesh_o3d = o3d.io.read_triangle_mesh(str(skeleton_path))
        points_np = np.asarray(skeleton_mesh_o3d.vertices)

    if points_np.size == 0:
        raise ValueError(f"Skeleton file contains no vertices: {skeleton_path}")

    points = torch.from_numpy(points_np).to(device=device, dtype=dtype)
    return apply_normalization_transform(points, center=center, scale=scale).contiguous()


def _filter_skeleton_points_inside_mesh(
    verts: torch.Tensor,
    faces: torch.Tensor,
    skeleton: torch.Tensor,
) -> torch.Tensor:
    """Keep only normalized skeleton points with strictly negative mesh SDF."""
    if skeleton.numel() == 0:
        return skeleton.contiguous()

    skeleton_sdf = get_mesh_sdf(verts, faces, skeleton)
    keep_mask = skeleton_sdf < 0
    return skeleton[keep_mask].contiguous()


def prepare_mesh(
    dataset: str,
    model_name: str,
    data_root: Union[str, Path] = "./data",
    device: torch.device = torch.device("cpu"),
    sdf_training_kwargs: Optional[Dict[str, Union[int, float]]] = None,
) -> Tuple[Meshes, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Load a normalized mesh for one dataset/model pair.

    Args:
        dataset (str): Dataset directory name under ``data_root``.
        model_name (str): Model filename stem inside the dataset directory.
        data_root (str | Path): Primary data directory root.
        device (torch.device): Device that should host the mesh tensors.
        sdf_training_kwargs (dict, optional): Overrides passed to
            ``train_sdf_and_extract_mesh`` when direct mesh loading fails.

    Returns:
        tuple[Meshes, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        Normalized PyTorch3D mesh, vertex and face tensors, plus normalized
        skeleton points when available.
    """

    mesh_path, npz_path = _resolve_dataset_model_paths(dataset, model_name, data_root)
    dataset_dir = mesh_path.parent

    try:
        mesh, norm_center, norm_scale = load_mesh_with_normalization(
            mesh_path,
            device=device,
        )
    except Exception as mesh_error:
        if not npz_path.exists():
            raise FileNotFoundError(
                f"Could not load mesh at '{mesh_path}' and no fallback NPZ was found at "
                f"'{npz_path}'."
            ) from mesh_error
        sdf_kwargs = {
            "batch_size": 8192,
            "eikonal_weight": 0.0,
            "num_epochs": 128,
        }
        if sdf_training_kwargs:
            sdf_kwargs.update(sdf_training_kwargs)
        mesh = train_sdf_and_extract_mesh(
            str(npz_path),
            device=device,
            **sdf_kwargs,
        )
        norm_center, norm_scale = get_normalization_transform(mesh.verts_packed())
        mesh = Meshes(
            verts=[apply_normalization_transform(mesh.verts_packed(), norm_center, norm_scale)],
            faces=[mesh.faces_packed()],
        )

    verts = mesh.verts_packed()
    faces = mesh.faces_packed()
    skeleton_path = _resolve_skeleton_path(dataset_dir, model_name)
    if skeleton_path is None:
        print(
            f"Warning: could not locate skeleton for model '{model_name}' in '{dataset_dir}'."
        )
        return mesh, verts, faces, None
    skeleton = _load_skeleton_points(
        skeleton_path,
        device=device,
        dtype=verts.dtype,
        center=norm_center,
        scale=norm_scale,
    )
    skeleton = _filter_skeleton_points_inside_mesh(verts, faces, skeleton)
    return mesh, verts, faces, skeleton


def compute_inner_points_baseline_voromesh(
    mesh: Meshes,
    verts: torch.Tensor,
    faces: torch.Tensor,
    baseline_kwargs: Optional[Dict[str, float]] = None,
) -> torch.Tensor:
    """Sample the mesh interior uniformly to match the baseline method.

    Args:
        mesh (Meshes): Mesh to sample from.
        verts (torch.Tensor): Mesh vertices (kept for API parity only).
        faces (torch.Tensor): Mesh faces (kept for API parity only).
        baseline_kwargs (dict, optional): Allows overriding ``num_samples``.

    Returns:
        torch.Tensor: Raw shell samples that serve as inner points.
    """
    params = {
        "num_samples": 65536,
    }
    if baseline_kwargs:
        params.update(baseline_kwargs)

    inner_points = mesh_sample(
        mesh=mesh,
        num_samples=params["num_samples"],
        thickness_in=0.0,
        thickness_out=0.0,
    )[0]
    return inner_points


def compute_initial_points_bbox(
    mesh: Meshes,
    verts: torch.Tensor,
    faces: torch.Tensor,
    num_samples: int = 65536,
    max_resolution: int = 192,
    inside_batch_size: int = 200000,
) -> torch.Tensor:
    """Sample interior voxel centroids from the mesh-aligned bounding box.

    The routine adaptively increases a uniform voxel resolution over the bbox
    until the number of inside-centroid voxels reaches ``num_samples`` (or
    ``max_resolution`` is reached). Returned points are voxel centroids whose
    centers are inside the mesh.

    Args:
        mesh (Meshes): Mesh whose bounds define the sampling region.
        verts (torch.Tensor): Mesh vertices used for inside tests.
        faces (torch.Tensor): Mesh faces used for inside tests.
        num_samples (int): Target number of inside voxel centroids to return.
        max_resolution (int): Upper bound for adaptive voxel resolution.
        inside_batch_size (int): Batch size used for inside/outside checks.

    Returns:
        torch.Tensor: ``(num_samples, 3)`` interior voxel centroids.
    """
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")
    if max_resolution <= 0:
        raise ValueError("max_resolution must be positive.")
    if inside_batch_size <= 0:
        raise ValueError("inside_batch_size must be positive.")

    mesh_verts = mesh.verts_packed()
    bbox_min = mesh_verts.min(dim=0).values
    bbox_max = mesh_verts.max(dim=0).values

    # Degenerate bbox fallback: return repeated bbox center.
    extents = bbox_max - bbox_min
    if float(extents.max().item()) <= 0:
        center = 0.5 * (bbox_min + bbox_max)
        return center.unsqueeze(0).repeat(int(num_samples), 1).contiguous()

    def _voxel_centers_for_resolution(resolution: int) -> torch.Tensor:
        t = (torch.arange(resolution, device=mesh_verts.device, dtype=mesh_verts.dtype) + 0.5) / float(resolution)
        xs = bbox_min[0] + t * extents[0]
        ys = bbox_min[1] + t * extents[1]
        zs = bbox_min[2] + t * extents[2]
        grid = torch.stack(torch.meshgrid(xs, ys, zs, indexing="ij"), dim=-1)
        return grid.reshape(-1, 3).contiguous()

    def _inside_mask_batched(points: torch.Tensor) -> torch.Tensor:
        masks: list[torch.Tensor] = []
        for start in range(0, points.shape[0], int(inside_batch_size)):
            end = min(start + int(inside_batch_size), points.shape[0])
            masks.append(is_inside_mesh(verts, faces, points[start:end]))
        return torch.cat(masks, dim=0)

    count_cache: Dict[int, int] = {}

    def _inside_count(resolution: int) -> int:
        if resolution in count_cache:
            return count_cache[resolution]
        centers = _voxel_centers_for_resolution(resolution)
        inside_count = int(_inside_mask_batched(centers).sum().item())
        count_cache[resolution] = inside_count
        return inside_count

    target = int(num_samples)
    base_resolution = max(1, int(np.ceil(target ** (1.0 / 3.0))))
    base_resolution = min(base_resolution, int(max_resolution))

    base_count = _inside_count(base_resolution)
    chosen_resolution = base_resolution

    if base_count >= target:
        lo, hi = 1, base_resolution
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if _inside_count(mid) >= target:
                hi = mid
            else:
                lo = mid
        chosen_resolution = hi
    else:
        lo = base_resolution
        hi = base_resolution
        hi_count = base_count
        while hi_count < target and hi < int(max_resolution):
            lo = hi
            hi = min(int(max_resolution), hi * 2)
            hi_count = _inside_count(hi)
        if hi_count >= target:
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if _inside_count(mid) >= target:
                    hi = mid
                else:
                    lo = mid
            chosen_resolution = hi
        else:
            chosen_resolution = hi

    centers = _voxel_centers_for_resolution(chosen_resolution)
    inside = _inside_mask_batched(centers)
    inside_centers = centers[inside]
    inside_count = int(inside_centers.shape[0])

    if inside_count == 0:
        raise RuntimeError(
            "No inside voxel centroids were found in the bounding box. "
            "Check mesh watertightness or increase max_resolution."
        )

    if inside_count >= target:
        # Deterministic even subsampling across the inside centroids.
        idx = torch.floor(
            torch.arange(target, device=inside_centers.device, dtype=inside_centers.dtype)
            * (inside_count / float(target))
        ).long()
        points = inside_centers[idx]
    else:
        # If still short at max resolution, pad by cycling existing centroids.
        deficit = target - inside_count
        extra_idx = torch.arange(deficit, device=inside_centers.device) % inside_count
        points = torch.cat((inside_centers, inside_centers[extra_idx]), dim=0)

    return points.contiguous()


def sample_uniform_points_in_mesh_volume(
    mesh: Meshes,
    verts: torch.Tensor,
    faces: torch.Tensor,
    num_samples: int = 16384,
    grid_resolution: Optional[int] = None,
    max_resolution: int = 192,
    inside_batch_size: int = 200000,
) -> torch.Tensor:
    """Sample approximately uniform interior points from volume voxels.

    This uses inside voxel centroids from an adaptive uniform grid over the
    mesh AABB, which avoids any dependence on SDF magnitude.

    Args:
        mesh (Meshes): Mesh whose volume is sampled.
        verts (torch.Tensor): Mesh vertices for inside/outside tests.
        faces (torch.Tensor): Mesh faces for inside/outside tests.
        num_samples (int): Number of interior points to return.
        grid_resolution (int, optional): Fixed voxel-grid resolution used for
            sampling. When omitted, an adaptive resolution is chosen.
        max_resolution (int): Maximum adaptive voxel resolution.
        inside_batch_size (int): Batch size for inside/outside checks.

    Returns:
        torch.Tensor: ``(num_samples, 3)`` interior voxel-centroid samples.
    """
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")
    if grid_resolution is not None:
        grid_resolution = int(grid_resolution)
        if grid_resolution <= 0:
            raise ValueError("grid_resolution must be positive when provided.")
    if max_resolution <= 0:
        raise ValueError("max_resolution must be positive.")
    if inside_batch_size <= 0:
        raise ValueError("inside_batch_size must be positive.")

    if grid_resolution is None:
        return compute_initial_points_bbox(
            mesh=mesh,
            verts=verts,
            faces=faces,
            num_samples=int(num_samples),
            max_resolution=int(max_resolution),
            inside_batch_size=int(inside_batch_size),
        ).contiguous()

    mesh_verts = mesh.verts_packed()
    bbox_min = mesh_verts.min(dim=0).values
    bbox_max = mesh_verts.max(dim=0).values
    extents = bbox_max - bbox_min

    if float(extents.max().item()) <= 0:
        center = 0.5 * (bbox_min + bbox_max)
        return center.unsqueeze(0).repeat(int(num_samples), 1).contiguous()

    resolution = int(grid_resolution)
    t = (
        torch.arange(
            resolution,
            device=mesh_verts.device,
            dtype=mesh_verts.dtype,
        )
        + 0.5
    ) / float(resolution)
    xs = bbox_min[0] + t * extents[0]
    ys = bbox_min[1] + t * extents[1]
    zs = bbox_min[2] + t * extents[2]
    centers = torch.stack(torch.meshgrid(xs, ys, zs, indexing="ij"), dim=-1)
    centers = centers.reshape(-1, 3).contiguous()

    masks: list[torch.Tensor] = []
    for start in range(0, centers.shape[0], int(inside_batch_size)):
        end = min(start + int(inside_batch_size), centers.shape[0])
        masks.append(is_inside_mesh(verts, faces, centers[start:end]))
    inside = torch.cat(masks, dim=0)
    inside_centers = centers[inside]
    inside_count = int(inside_centers.shape[0])
    target = int(num_samples)

    if inside_count == 0:
        raise RuntimeError(
            "No inside voxel centroids were found in the fixed-resolution "
            "grid. Check mesh watertightness or lower grid_resolution."
        )

    if inside_count >= target:
        # Keep a regular voxel-lattice structure by selecting a coarser
        # isotropic sub-grid stride (when possible), then deterministic
        # thinning only within that sub-grid.
        inside_grid = inside.reshape(resolution, resolution, resolution)
        centers_grid = centers.reshape(resolution, resolution, resolution, 3)

        lo, hi = 1, resolution
        best_stride = 1
        while lo <= hi:
            mid = (lo + hi) // 2
            count_mid = int(inside_grid[::mid, ::mid, ::mid].sum().item())
            if count_mid >= target:
                best_stride = mid
                lo = mid + 1
            else:
                hi = mid - 1

        sub_inside = inside_grid[::best_stride, ::best_stride, ::best_stride]
        sub_centers = centers_grid[::best_stride, ::best_stride, ::best_stride]
        selected = sub_centers[sub_inside]
        selected_count = int(selected.shape[0])

        if selected_count > target:
            idx = torch.floor(
                torch.arange(
                    target,
                    device=selected.device,
                    dtype=selected.dtype,
                )
                * (selected_count / float(target))
            ).long()
            points = selected[idx]
        else:
            points = selected
    else:
        deficit = target - inside_count
        extra_idx = torch.arange(deficit, device=inside_centers.device) % inside_count
        points = torch.cat((inside_centers, inside_centers[extra_idx]), dim=0)

    return points.contiguous()


def compute_interior_points_voxel_grid(
    mesh: Meshes,
    verts: torch.Tensor,
    faces: torch.Tensor,
    num_samples: int = 16384,
    voxel_grid_resolution: Optional[int] = None,
    max_resolution: int = 192,
    inside_batch_size: int = 200000,
) -> torch.Tensor:
    """Compute interior support points from a voxel grid.

    Args:
        mesh (Meshes): Mesh to analyze.
        verts (torch.Tensor): Mesh vertices for inside/outside checks.
        faces (torch.Tensor): Mesh faces for inside/outside checks.
        num_samples (int): Number of interior points to return.
        voxel_grid_resolution (int, optional): Fixed voxel-grid resolution for
            sampling density control.
        max_resolution (int): Maximum resolution for adaptive mode.
        inside_batch_size (int): Batch size for inside tests.

    Returns:
        torch.Tensor: ``(num_samples, 3)`` interior voxel-centroid samples.
    """
    return sample_uniform_points_in_mesh_volume(
        mesh=mesh,
        verts=verts,
        faces=faces,
        num_samples=int(num_samples),
        grid_resolution=(
            int(voxel_grid_resolution)
            if voxel_grid_resolution is not None
            else None
        ),
        max_resolution=int(max_resolution),
        inside_batch_size=int(inside_batch_size),
    ).contiguous()


def compute_interior_voxel_centroids(
    verts: torch.Tensor,
    faces: torch.Tensor,
    voxel_grid_resolution: int,
    inside_batch_size: int = 200000,
) -> torch.Tensor:
    """Return centroids of voxels whose centers lie inside the mesh.

    The voxel grid is a uniform ``voxel_grid_resolution^3`` lattice over the
    mesh axis-aligned bounding box, and each retained point is a voxel center.

    Args:
        verts (torch.Tensor): Mesh vertices used for bounds and inside tests.
        faces (torch.Tensor): Mesh faces used for inside tests.
        voxel_grid_resolution (int): Number of voxels per axis.
        inside_batch_size (int): Batch size for inside/outside checks.

    Returns:
        torch.Tensor: ``(N, 3)`` tensor of interior voxel centroids.
    """
    resolution = int(voxel_grid_resolution)
    if resolution <= 0:
        raise ValueError("voxel_grid_resolution must be positive.")
    if inside_batch_size <= 0:
        raise ValueError("inside_batch_size must be positive.")

    bbox_min = verts.min(dim=0).values
    bbox_max = verts.max(dim=0).values
    extents = bbox_max - bbox_min

    if float(extents.max().item()) <= 0.0:
        center = 0.5 * (bbox_min + bbox_max)
        return center.unsqueeze(0).contiguous()

    axis = (
        torch.arange(
            resolution,
            device=verts.device,
            dtype=verts.dtype,
        )
        + 0.5
    ) / float(resolution)
    xs = bbox_min[0] + axis * extents[0]
    ys = bbox_min[1] + axis * extents[1]
    zs = bbox_min[2] + axis * extents[2]

    voxel_centers = torch.stack(
        torch.meshgrid(xs, ys, zs, indexing="ij"),
        dim=-1,
    ).reshape(-1, 3).contiguous()

    inside_masks: list[torch.Tensor] = []
    batch_size = int(inside_batch_size)
    for start in range(0, voxel_centers.shape[0], batch_size):
        end = min(start + batch_size, voxel_centers.shape[0])
        inside_masks.append(is_inside_mesh(verts, faces, voxel_centers[start:end]))

    inside_mask = torch.cat(inside_masks, dim=0)
    return voxel_centers[inside_mask].contiguous()


def compute_initial_points_surface_sdf_pairs(
    mesh: Meshes,
    verts: torch.Tensor,
    faces: torch.Tensor,
    num_pairs: int = 32768,
    surface_offset_ratio: float = 1e-3,
    min_surface_offset: float = 1e-5,
    oversample_factor: float = 2.0,
    max_sampling_rounds: int = 20,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample near-surface inside/outside Voronoi pairs.

    Each pair is created from one surface sample ``p`` and its normal ``n``:
    ``p_in = p - d n`` and ``p_out = p + d n`` (or swapped if needed), so the
    pair points are directly opposite each other around the local ``sdf=0``
    contour.

    Args:
        mesh (Meshes): Mesh used for surface sampling.
        verts (torch.Tensor): Mesh vertices for SDF / inside-outside checks.
        faces (torch.Tensor): Mesh faces for SDF / inside-outside checks.
        num_pairs (int): Number of inside/outside pairs to return.
        surface_offset_ratio (float): Offset as a fraction of mesh bbox diagonal.
        min_surface_offset (float): Lower bound for the absolute offset.
        oversample_factor (float): Extra samples per round to ensure enough
            valid pairs are collected.
        max_sampling_rounds (int): Maximum sampling rounds before failing.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``(inside_points, outside_points)``,
        each of shape ``(num_pairs, 3)``.
    """
    if num_pairs <= 0:
        raise ValueError("num_pairs must be positive.")
    if surface_offset_ratio <= 0:
        raise ValueError("surface_offset_ratio must be positive.")
    if min_surface_offset <= 0:
        raise ValueError("min_surface_offset must be positive.")
    if oversample_factor < 1.0:
        raise ValueError("oversample_factor must be at least 1.0.")
    if max_sampling_rounds <= 0:
        raise ValueError("max_sampling_rounds must be positive.")

    mesh_verts = mesh.verts_packed()
    bbox_diag = (mesh_verts.max(dim=0).values - mesh_verts.min(dim=0).values).norm()
    offset = max(float(bbox_diag * surface_offset_ratio), float(min_surface_offset))

    inside_parts: list[torch.Tensor] = []
    outside_parts: list[torch.Tensor] = []
    total_pairs = 0

    for _ in range(int(max_sampling_rounds)):
        if total_pairs >= int(num_pairs):
            break

        need = int(num_pairs) - total_pairs
        sample_count = max(int(np.ceil(need * float(oversample_factor))), 1024)
        surface_points, surface_normals = mesh_sample(
            mesh=mesh,
            num_samples=sample_count,
            thickness_out=0.0,
            thickness_in=0.0,
        )
        surface_normals = surface_normals / surface_normals.norm(
            dim=-1,
            keepdim=True,
        ).clamp_min(1e-8)

        plus_points = surface_points + offset * surface_normals
        minus_points = surface_points - offset * surface_normals

        plus_sdf = get_mesh_sdf(verts, faces, plus_points)
        minus_sdf = get_mesh_sdf(verts, faces, minus_points)

        plus_is_inside = plus_sdf < minus_sdf
        inside_candidates = torch.where(
            plus_is_inside[:, None],
            plus_points,
            minus_points,
        )
        outside_candidates = torch.where(
            plus_is_inside[:, None],
            minus_points,
            plus_points,
        )

        inside_mask = is_inside_mesh(verts, faces, inside_candidates)
        outside_mask = is_inside_mesh(verts, faces, outside_candidates)
        valid_mask = inside_mask & (~outside_mask)

        if valid_mask.any():
            inside_valid = inside_candidates[valid_mask]
            outside_valid = outside_candidates[valid_mask]
            inside_parts.append(inside_valid)
            outside_parts.append(outside_valid)
            total_pairs += int(inside_valid.shape[0])

    if total_pairs < int(num_pairs):
        raise RuntimeError(
            "Could not collect enough valid inside/outside surface pairs. "
            f"Requested {num_pairs}, collected {total_pairs}. "
            "Try increasing max_sampling_rounds or reducing surface_offset_ratio."
        )

    inside_points = torch.cat(inside_parts, dim=0)[: int(num_pairs)].contiguous()
    outside_points = torch.cat(outside_parts, dim=0)[: int(num_pairs)].contiguous()
    return inside_points, outside_points


def sample_outer_points(
    mesh: Meshes,
    strategy: str = "sphere",
    num_samples: int = 32768,
    **kwargs,
) -> torch.Tensor:
    """Generate outer Voronoi sites with a shared strategy.

    Args:
        mesh (Meshes): Mesh that all outer samples should surround.
        strategy (str): Sampling method (``"sphere"``, ``"sphere_shell"``, or
            ``"inverse_sdf"``).
        num_samples (int): Number of samples to draw.
        **kwargs: Strategy-specific overrides such as ``radius_factor``,
            ``margin``, ``sdf_factor``, ``lr``, or ``step``.

    Returns:
        torch.Tensor: Outer sample coordinates.
    """

    if strategy == "sphere":
        radius_factor = kwargs.get("radius_factor", 3.0)
        return sample_initial_outer_points_sphere(
            mesh,
            num_samples=num_samples,
            radius_factor=radius_factor,
        )
    if strategy == "sphere_shell":
        margin = kwargs.get("margin", 1.05)
        return sample_initial_outer_points_sphere_shell(
            mesh,
            num_samples=num_samples,
            margin=margin,
        )
    if strategy == "inverse_sdf":
        sdf_factor = kwargs.get("sdf_factor", 2.0)
        lr = kwargs.get("lr", 1e-2)
        step = kwargs.get("step", 200)
        return sample_initial_outer_points_inverse_sdf(
            mesh,
            num_samples=num_samples,
            sdf_factor=sdf_factor,
            lr=lr,
            step=step,
        )
    raise ValueError(f"Unknown outer sampling strategy: {strategy}")


def get_outer_sampling_config_for_method(method: str) -> Dict[str, Union[int, float, str]]:
    """Return the preset outer sampling configuration for a given method name.

    Args:
        method (str): Either ``"inverse_sdf"`` or ``"sphere_shell"``.

    Returns:
        dict: Strategy keyword arguments suitable for ``sample_outer_points``.
    """

    if method == "inverse_sdf":
        return {
            "strategy": "inverse_sdf",
            "num_samples": 1024,
            "sdf_factor": 2.0,
            "lr": 1e-2,
            "step": 200,
        }
    if method == "sphere_shell":
        return {
            "strategy": "sphere_shell",
            "num_samples": 1024,
            "margin": 1.05,
        }
    raise ValueError("outer_points_sampling_method must be either 'inverse_sdf' or 'sphere_shell'.")


def train_voronoi_points(
    mesh: Meshes,
    verts: torch.Tensor,
    faces: torch.Tensor,
    voro_points: torch.Tensor,
    interior_occupancy_points: Optional[torch.Tensor] = None,
    fixed_prefix_count: int = 0,
    normal_factor: float = 0.0,
    interior_count_factor: float = 0.0080,
    interior_count_temperature: float = 1e-2,
    interior_occupancy_loss_factor: float = 1.0,
    interior_occupancy_cell_temperature: float = 1e-2,
    interior_occupancy_sdf_temperature: float = 1e-2,
    iteration: int = 2000,
    surface_query_density: float = 1024.0,
    optimizer_state: Optional[VoronoiOptimizerState] = None,
    return_optimizer_state: bool = False,
) -> Union[
    Tuple[torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor, Optional[VoronoiOptimizerState]],
]:
    """Optimize Voronoi sites with the standard joint training process.

    Args:
        mesh (Meshes): Mesh used to render training samples.
        verts (torch.Tensor): Mesh vertices for inside/outside tests.
        faces (torch.Tensor): Mesh faces for inside/outside tests.
        voro_points (torch.Tensor): Initial Voronoi sites.
        interior_occupancy_points (torch.Tensor, optional): Fixed interior
            occupancy samples used by the occupancy loss.
        fixed_prefix_count (int): Number of leading Voronoi sites that stay
            fixed during optimization.
        normal_factor (float): Weight for the normal-alignment term.
        interior_count_factor (float): Weight for the interior-count objective.
        interior_count_temperature (float): Temperature for interior balancing.
        interior_occupancy_loss_factor (float): Weight applied to the
            interior-occupancy loss.
        interior_occupancy_cell_temperature (float): Temperature used by the
            soft Voronoi ownership distribution for interior-occupancy
            supervision.
        interior_occupancy_sdf_temperature (float): Temperature used by the
            site interior probability for interior-occupancy supervision.
        iteration (int): Number of optimization iterations.
        surface_query_density (float): Poisson query density in points per
            unit surface area of the normalized mesh. The surface query set is
            generated once per shape with
            ``ceil(surface_query_density * normalized_surface_area)`` samples.
        optimizer_state (dict, optional): Adam optimizer state aligned with
            ``voro_points`` for warm-starting training continuity.
        return_optimizer_state (bool): Whether to return the updated optimizer
            state aligned with output points.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Trained Voronoi points and a boolean
        mask indicating which lie inside the mesh. When
        ``return_optimizer_state`` is ``True``, a third value is returned:
        optimizer state aligned with the trained points.
    """
    voro_points = voro_points.contiguous()
    num_points = int(voro_points.shape[0])
    fixed_prefix_count = max(0, min(int(fixed_prefix_count), num_points))
    train_mask = torch.ones(num_points, dtype=torch.bool, device=voro_points.device)
    if fixed_prefix_count > 0:
        train_mask[:fixed_prefix_count] = False
    if not bool(train_mask.any()):
        final_mask = is_inside_mesh(verts, faces, voro_points)
        if return_optimizer_state:
            return voro_points.clone(), final_mask, optimizer_state
        return voro_points.clone(), final_mask

    surface_query_count = _resolve_surface_query_count(
        mesh=mesh,
        surface_query_density=surface_query_density,
    )
    query_points_all, query_normal_all = _sample_poisson_surface_queries(
        mesh=mesh,
        num_samples=surface_query_count,
        device=voro_points.device,
        dtype=voro_points.dtype,
    )

    train_result = train_voronoi(
        voro_points=voro_points,
        train_mask=train_mask,
        mesh=mesh,
        query_points_all=query_points_all,
        query_normal_all=query_normal_all,
        interior_occupancy_points=interior_occupancy_points,
        normal_factor=float(normal_factor),
        interior_count_factor=float(interior_count_factor),
        interior_count_temperature=float(interior_count_temperature),
        interior_occupancy_loss_factor=float(interior_occupancy_loss_factor),
        interior_occupancy_cell_temperature=float(
            interior_occupancy_cell_temperature
        ),
        interior_occupancy_sdf_temperature=float(
            interior_occupancy_sdf_temperature
        ),
        iteration=int(iteration),
        optimizer_state=optimizer_state,
    )
    trained_points, returned_optimizer_state = train_result

    final_mask = is_inside_mesh(verts, faces, trained_points)
    if return_optimizer_state:
        return trained_points, final_mask, returned_optimizer_state
    return trained_points, final_mask


def train_voronoi_points_partitioned(
    mesh: Meshes,
    verts: torch.Tensor,
    faces: torch.Tensor,
    inner_points: torch.Tensor,
    outer_points: torch.Tensor,
    paradigm_kwargs: ParadigmKwargs = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Optimize Voronoi sites with partitioned interior/exterior parameters.

    Args:
        mesh (Meshes): Mesh used to render training samples.
        verts (torch.Tensor): Mesh vertices for inside/outside tests.
        faces (torch.Tensor): Mesh faces for inside/outside tests.
        inner_points (torch.Tensor): Initial inside Voronoi sites.
        outer_points (torch.Tensor): Initial outside Voronoi sites.
        paradigm_kwargs (dict, optional): Hyper-parameters for training.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Trained Voronoi points and a boolean
        mask indicating which lie inside the mesh.
    """
    defaults = {
        "norm_factor": 0.0,
        "partition_factor": 1.0,
        "partition_constant": 1e-2,
        "partition_shift": 1e-2,
        "partition_sigma": 1e-2,
        "partition_power": 4.0,
        "iteration": 2000,
        "surface_query_density": 1024.0,
    }
    if paradigm_kwargs:
        defaults.update(paradigm_kwargs)

    out_points = outer_points.to(device=inner_points.device, dtype=inner_points.dtype)
    trained_points = train_voronoi_partitioned(
        interior_voro_points=inner_points,
        exterior_voro_points=out_points,
        mesh=mesh,
        normal_factor=float(defaults["norm_factor"]),
        partition_factor=float(defaults["partition_factor"]),
        partition_constant=float(defaults["partition_constant"]),
        partition_shift=float(defaults["partition_shift"]),
        partition_sigma=float(defaults["partition_sigma"]),
        partition_power=float(defaults["partition_power"]),
        iteration=int(defaults["iteration"]),
        surface_query_density=float(defaults["surface_query_density"]),
    )
    final_mask = is_inside_mesh(verts, faces, trained_points)
    return trained_points, final_mask


def postprocess_voronoi_points(
    mesh: Meshes,
    verts: torch.Tensor,
    faces: torch.Tensor,
    voro_points: torch.Tensor,
    num_shell_samples: int = 16384,
    shell_margin: float = 1.05,
    return_supporting_mask: bool = False,
) -> Union[
    Tuple[torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]:
    """Prune non-supporting Voronoi cells (without shell augmentation).

    Args:
        mesh (Meshes): Mesh used to query inside/outside masks.
        verts (torch.Tensor): Vertices for inside/outside checks.
        faces (torch.Tensor): Faces for inside/outside checks.
        voro_points (torch.Tensor): Candidate Voronoi sites.
        num_shell_samples (int): Unused placeholder kept for API compatibility.
        shell_margin (float): Unused placeholder kept for API compatibility.
        return_supporting_mask (bool): Whether to also return the keep mask
            that maps input points to surviving points.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Post-processed points and inside mask.
    """
    # Shell augmentation is disabled for now: prune only the trained points.
    voro_points_new = voro_points
    voro_is_inside = is_inside_mesh(verts, faces, voro_points_new)
    supporting_mask = remove_non_supporting_vor_cell(voro_points_new, voro_is_inside)
    filtered_points = voro_points_new[supporting_mask].contiguous()
    filtered_mask = is_inside_mesh(verts, faces, filtered_points)
    if return_supporting_mask:
        return filtered_points, filtered_mask, supporting_mask
    return filtered_points, filtered_mask


def build_voronoi_mesh(
    voro_points: torch.Tensor,
    voro_is_inside: torch.Tensor,
) -> trimesh.Trimesh:
    """Generate a Trimesh object from Voronoi sites and the inside mask.

    Args:
        voro_points (torch.Tensor): ``(N, 3)`` Voronoi sites.
        voro_is_inside (torch.Tensor): Boolean mask indicating interior sites.

    Returns:
        trimesh.Trimesh: Colored Voronoi mesh.
    """

    voro_mesh = get_voronoi_mesh(
        voro_points.detach().cpu().numpy(),
        voro_is_inside.detach().cpu().numpy(),
    )
    voro_mesh.unmerge_vertices()
    return voro_mesh


def build_voronoi_point_cloud(
    voro_points: torch.Tensor,
    voro_is_inside: torch.Tensor,
) -> trimesh.points.PointCloud:
    """Generate a colored point cloud from Voronoi sites and the inside mask.

    Interior points are colored red and exterior points are colored blue.

    Args:
        voro_points (torch.Tensor): ``(N, 3)`` Voronoi sites.
        voro_is_inside (torch.Tensor): Boolean mask indicating interior sites.

    Returns:
        trimesh.points.PointCloud: Colored point cloud representation.
    """
    points_np = voro_points.detach().cpu().numpy()
    inside_np = voro_is_inside.detach().cpu().numpy().astype(bool)

    colors = np.zeros((points_np.shape[0], 4), dtype=np.uint8)
    colors[:, 3] = 255
    colors[inside_np, :3] = np.array([255, 0, 0], dtype=np.uint8)   # red interior
    colors[~inside_np, :3] = np.array([0, 0, 255], dtype=np.uint8)  # blue exterior

    return trimesh.points.PointCloud(vertices=points_np, colors=colors)


def show_voronoi_point_cloud(
    voro_points: torch.Tensor,
    voro_is_inside: torch.Tensor,
    point_size: float = 2.0,
    surface_mesh: Optional[Union[trimesh.Trimesh, Meshes]] = None,
    interior_occupancy_points: Optional[Union[torch.Tensor, np.ndarray]] = None,
    mesh_opacity: float = 0.2,
) -> None:
    """Render Voronoi sites as an interactive 3D scatter plot.

    Interior Voronoi points are red and exterior Voronoi points are blue.
    Optionally overlays a translucent mesh and an interior-occupancy point cloud.
    """
    points_np = voro_points.detach().cpu().numpy()
    inside_np = voro_is_inside.detach().cpu().numpy().astype(bool)
    mesh_vertices = None
    mesh_faces = None
    interior_occupancy_np = None
    if surface_mesh is not None:
        if isinstance(surface_mesh, Meshes):
            mesh_vertices = surface_mesh.verts_packed().detach().cpu().numpy()
            mesh_faces = surface_mesh.faces_packed().detach().cpu().numpy()
        else:
            mesh_vertices = np.asarray(surface_mesh.vertices)
            mesh_faces = np.asarray(surface_mesh.faces)
    if interior_occupancy_points is not None:
        if torch.is_tensor(interior_occupancy_points):
            interior_occupancy_np = interior_occupancy_points.detach().cpu().numpy()
        else:
            interior_occupancy_np = np.asarray(interior_occupancy_points)
    if points_np.shape[0] == 0:
        print("No Voronoi points to display.")
        return

    try:
        import plotly.graph_objects as go

        traces = []
        if (
            mesh_vertices is not None
            and mesh_faces is not None
            and mesh_vertices.shape[0] > 0
            and mesh_faces.shape[0] > 0
        ):
            traces.append(
                go.Mesh3d(
                    x=mesh_vertices[:, 0],
                    y=mesh_vertices[:, 1],
                    z=mesh_vertices[:, 2],
                    i=mesh_faces[:, 0],
                    j=mesh_faces[:, 1],
                    k=mesh_faces[:, 2],
                    color="lightgray",
                    opacity=mesh_opacity,
                    name="mesh",
                    showscale=False,
                )
            )
        if inside_np.any():
            p_in = points_np[inside_np]
            traces.append(
                go.Scatter3d(
                    x=p_in[:, 0],
                    y=p_in[:, 1],
                    z=p_in[:, 2],
                    mode="markers",
                    marker=dict(size=point_size, color="red"),
                    name="interior",
                )
            )
        if (~inside_np).any():
            p_out = points_np[~inside_np]
            traces.append(
                go.Scatter3d(
                    x=p_out[:, 0],
                    y=p_out[:, 1],
                    z=p_out[:, 2],
                    mode="markers",
                    marker=dict(size=point_size, color="blue"),
                    name="exterior",
                )
            )
        if interior_occupancy_np is not None and interior_occupancy_np.shape[0] > 0:
            traces.append(
                go.Scatter3d(
                    x=interior_occupancy_np[:, 0],
                    y=interior_occupancy_np[:, 1],
                    z=interior_occupancy_np[:, 2],
                    mode="markers",
                    marker=dict(size=max(point_size + 1.0, point_size * 1.5), color="limegreen"),
                    name="interior occupancy",
                )
            )

        fig = go.Figure(data=traces)
        fig.update_layout(
            scene=dict(aspectmode="data"),
            margin=dict(l=0, r=0, t=30, b=0),
            legend=dict(x=0.01, y=0.99),
        )
        fig.show()
        return
    except Exception:
        # Fallback path when Plotly is unavailable in the runtime.
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection="3d")
        if (
            mesh_vertices is not None
            and mesh_faces is not None
            and mesh_vertices.shape[0] > 0
            and mesh_faces.shape[0] > 0
        ):
            ax.plot_trisurf(
                mesh_vertices[:, 0],
                mesh_vertices[:, 1],
                mesh_vertices[:, 2],
                triangles=mesh_faces,
                color="lightgray",
                alpha=mesh_opacity,
                linewidth=0.0,
                edgecolor="none",
                shade=True,
            )

        if inside_np.any():
            p_in = points_np[inside_np]
            ax.scatter(
                p_in[:, 0],
                p_in[:, 1],
                p_in[:, 2],
                c="red",
                s=point_size,
                label="interior",
                depthshade=False,
            )
        if (~inside_np).any():
            p_out = points_np[~inside_np]
            ax.scatter(
                p_out[:, 0],
                p_out[:, 1],
                p_out[:, 2],
                c="blue",
                s=point_size,
                label="exterior",
                depthshade=False,
            )
        if interior_occupancy_np is not None and interior_occupancy_np.shape[0] > 0:
            ax.scatter(
                interior_occupancy_np[:, 0],
                interior_occupancy_np[:, 1],
                interior_occupancy_np[:, 2],
                c="limegreen",
                s=max(point_size * 4.0, 12.0),
                label="interior occupancy",
                depthshade=False,
            )

        bounds_points = [points_np]
        if mesh_vertices is not None and mesh_vertices.shape[0] > 0:
            bounds_points.append(mesh_vertices)
        if interior_occupancy_np is not None and interior_occupancy_np.shape[0] > 0:
            bounds_points.append(interior_occupancy_np)
        all_points = np.concatenate(bounds_points, axis=0)

        mins = all_points.min(axis=0)
        maxs = all_points.max(axis=0)
        center = 0.5 * (mins + maxs)
        radius = 0.5 * np.max(maxs - mins)
        if radius <= 0:
            radius = 1e-6
        ax.set_xlim(center[0] - radius, center[0] + radius)
        ax.set_ylim(center[1] - radius, center[1] + radius)
        ax.set_zlim(center[2] - radius, center[2] + radius)
        ax.set_box_aspect((1, 1, 1))
        ax.legend(loc="upper right")
        plt.show()


def trimesh_to_pytorch3d(
    mesh: trimesh.Trimesh,
    device: torch.device,
) -> Meshes:
    """Convert a trimesh.Trimesh to a PyTorch3D Meshes object.

    Args:
        mesh (trimesh.Trimesh): Mesh to convert.
        device (torch.device): Device for the resulting tensors.

    Returns:
        Meshes: Single-mesh batch ready for PyTorch3D ops.
    """

    verts = torch.from_numpy(mesh.vertices).float().to(device)
    faces = torch.from_numpy(mesh.faces).long().to(device)
    return Meshes(verts=[verts], faces=[faces])


def evaluate_voronoi_mesh(
    source_mesh: Meshes,
    voro_points: torch.Tensor,
    voro_is_inside: torch.Tensor,
    voro_mesh_trimesh: trimesh.Trimesh,
) -> Dict[str, Union[float, bool]]:
    """Compute quick diagnostics for the generated Voronoi mesh.

    Args:
        source_mesh (Meshes): Reference mesh used for metric comparisons.
        voro_points (torch.Tensor): ``(N, 3)`` Voronoi sites after post-process.
        voro_is_inside (torch.Tensor): Boolean mask indicating interior cells.
        voro_mesh_trimesh (trimesh.Trimesh): Triangle mesh reconstructed from
            the Voronoi diagram.

    Returns:
        dict: Contains Chamfer distance, volumetric IoU, and a watertight flag.
    """

    evaluate_voronoi(voro_points, voro_is_inside)
    voro_mesh_pt3d = trimesh_to_pytorch3d(voro_mesh_trimesh, device=source_mesh.device)
    chamfer = get_mesh_approx_chamfer_dist(source_mesh, voro_mesh_pt3d)
    watertight_mesh = voro_mesh_trimesh.copy()
    watertight_mesh.update_faces(watertight_mesh.unique_faces())
    watertight_mesh.remove_degenerate_faces()
    watertight_mesh.remove_unreferenced_vertices()
    watertight_mesh.merge_vertices()
    fix_normals(watertight_mesh)
    fill_holes(watertight_mesh)
    volume_iou = get_mesh_volume_iou(source_mesh, watertight_mesh)
    return {
        "chamfer": chamfer,
        "volume_iou": volume_iou,
        "watertight": bool(watertight_mesh.is_watertight),
    }


def run_pipeline(
    mesh: Meshes,
    verts: torch.Tensor,
    faces: torch.Tensor,
    interior_occupancy_points: Optional[torch.Tensor],
    interior_voxel_grid_resolution: int,
    interior_count_factor: float = 0.0080,
    interior_count_temperature: float = 1e-2,
    interior_occupancy_loss_factor: float = 1.0,
    num_runs: int = 1,
    iteration: int = 2000,
    surface_query_density: float = 1024.0,
    medial_axis_surface_sample_count: Optional[int] = None,
    interior_occupancy_cell_temperature: float = 1e-2,
    interior_occupancy_sdf_temperature: float = 1e-2,
) -> Dict[
    str,
    Union[
        torch.Tensor,
        trimesh.Trimesh,
        trimesh.points.PointCloud,
        Dict[str, Union[float, bool]],
        int,
    ],
]:
    """Run the entire Voronoi pipeline starting from a prepared mesh.

    Args:
        mesh (Meshes): Watertight mesh used for sampling and supervision.
        verts (torch.Tensor): ``(V, 3)`` vertices of ``mesh`` for SDF queries.
        faces (torch.Tensor): ``(F, 3)`` faces of ``mesh`` for SDF queries.
        interior_occupancy_points (torch.Tensor, optional): ``(N, 3)``
            occupancy supervision points supplied by the caller. When
            ``None``, an empty tensor is used.
        interior_voxel_grid_resolution (int): Fixed voxel-grid resolution used
            when generating interior support points. Larger values produce
            denser voxel candidates.
        interior_count_factor (float): Weight for interior-count optimization.
        interior_count_temperature (float): Temperature for interior-count term.
        interior_occupancy_loss_factor (float): Weight applied to the
            interior-occupancy loss.
        iteration (int): Number of training iterations.
        surface_query_density (float): Poisson query density in points per
            unit surface area of the normalized mesh. The query set is built
            once per shape from this density.
        medial_axis_surface_sample_count (int, optional): Number of Poisson
            boundary samples used by the Voronoi-pole medial-axis extractor.
            When omitted, the extractor selects a dense shape-dependent count.
        interior_occupancy_cell_temperature (float): Temperature used by the
            soft Voronoi cell assignment in the interior-occupancy loss.
        interior_occupancy_sdf_temperature (float): Temperature used by the
            site interior probability in the interior-occupancy loss.

    Returns:
        dict: Collection of intermediate tensors (initial/trained/post points,
        masks), interior-occupancy samples, colored geometry outputs (mesh and
        point cloud), and evaluation metrics.
    """
    interior_voxel_grid_resolution = int(interior_voxel_grid_resolution)
    if interior_voxel_grid_resolution <= 0:
        raise ValueError("interior_voxel_grid_resolution must be positive.")

    interior_points = compute_interior_voxel_centroids(
        verts=verts,
        faces=faces,
        voxel_grid_resolution=interior_voxel_grid_resolution,
    ).to(device=verts.device, dtype=verts.dtype)
    if interior_points.shape[0] == 0:
        raise RuntimeError(
            "run_pipeline requires non-empty interior points for "
            "initialization, but none were produced."
        )

    if interior_occupancy_points is None:
        interior_occupancy_points = torch.empty(
            (0, 3),
            device=verts.device,
            dtype=verts.dtype,
        )
        interior_occupancy_loss_factor = 0

    initial_interior_count_factor = interior_count_factor  # / max(1, int(interior_points.shape[0]))
    voro_points = interior_points.contiguous()
    voro_optimizer_state: Optional[VoronoiOptimizerState] = None

    for i in range(0, num_runs + 1):
        # Continue optimization after pruning with Adam moments from surviving sites.
        if i == 0:
            iterations = 100
        else:
            iterations = iteration
        voro_points, voro_is_inside, voro_optimizer_state = train_voronoi_points(
            mesh=mesh,
            verts=verts,
            faces=faces,
            voro_points=voro_points,
            interior_occupancy_points=interior_occupancy_points,
            normal_factor=0.0,
            interior_count_factor=initial_interior_count_factor,
            interior_count_temperature=interior_count_temperature,
            interior_occupancy_loss_factor=interior_occupancy_loss_factor,
            interior_occupancy_cell_temperature=(
                interior_occupancy_cell_temperature
            ),
            interior_occupancy_sdf_temperature=(
                interior_occupancy_sdf_temperature
            ),
            iteration=iterations,
            surface_query_density=surface_query_density,
            optimizer_state=voro_optimizer_state,
            return_optimizer_state=True,
        )

        voro_points, voro_is_inside, supporting_mask = postprocess_voronoi_points(
            mesh=mesh,
            verts=verts,
            faces=faces,
            voro_points=voro_points,
            return_supporting_mask=True,
        )
        voro_optimizer_state = _prune_voronoi_optimizer_state(
            voro_optimizer_state,
            supporting_mask,
        )

    voro_mesh = build_voronoi_mesh(
        voro_points=voro_points,
        voro_is_inside=voro_is_inside,
    )
    voro_point_cloud = build_voronoi_point_cloud(
        voro_points=voro_points,
        voro_is_inside=voro_is_inside,
    )
    metrics = evaluate_voronoi_mesh(
        source_mesh=mesh,
        voro_points=voro_points,
        voro_is_inside=voro_is_inside,
        voro_mesh_trimesh=voro_mesh,
    )
    num_interior_points = int(voro_is_inside.sum().item())
    num_exterior_points = int(voro_is_inside.numel() - num_interior_points)
    num_interior_occupancy_points = int(interior_occupancy_points.shape[0])

    return {
        "trained_points": voro_points,
        "trained_mask": voro_is_inside,
        "post_points": voro_points,
        "post_mask": voro_is_inside,
        "interior_occupancy_points": interior_occupancy_points,
        "num_interior_points": num_interior_points,
        "num_exterior_points": num_exterior_points,
        "num_interior_occupancy_points": num_interior_occupancy_points,
        "voro_mesh": voro_mesh,
        "voro_point_cloud": voro_point_cloud,
        "metrics": metrics,
    }
