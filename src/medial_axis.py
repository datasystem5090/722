from __future__ import annotations

from typing import Optional

import numpy as np
import open3d as o3d
import torch
from pytorch3d.structures import Meshes
from scipy.spatial import QhullError, Voronoi, cKDTree

from .mesh import get_mesh_sdf, is_inside_mesh


def _mesh_pt3d_to_o3d(mesh: Meshes) -> o3d.geometry.TriangleMesh:
    """Convert a single-mesh PyTorch3D mesh to Open3D."""
    verts = mesh.verts_packed().detach().cpu().numpy().astype(np.float64, copy=False)
    faces = mesh.faces_packed().detach().cpu().numpy().astype(np.int32, copy=False)

    mesh_o3d = o3d.geometry.TriangleMesh()
    mesh_o3d.vertices = o3d.utility.Vector3dVector(verts)
    mesh_o3d.triangles = o3d.utility.Vector3iVector(faces)
    mesh_o3d.compute_vertex_normals()
    mesh_o3d.compute_triangle_normals()
    return mesh_o3d


def _mesh_surface_area(mesh: Meshes) -> float:
    """Return the total triangle area of a single mesh."""
    verts = mesh.verts_packed()
    faces = mesh.faces_packed()
    tri_verts = verts[faces]
    edge01 = tri_verts[:, 1] - tri_verts[:, 0]
    edge02 = tri_verts[:, 2] - tri_verts[:, 0]
    face_areas = 0.5 * torch.linalg.norm(torch.cross(edge01, edge02, dim=1), dim=1)
    return float(face_areas.sum().item())


def _resolve_surface_sample_count(
    mesh: Meshes,
    requested_count: Optional[int],
) -> int:
    """Choose a dense but tractable Poisson sample count for medial-axis extraction."""
    if requested_count is not None:
        count = int(requested_count)
        if count < 64:
            raise ValueError("medial_axis_surface_sample_count must be at least 64.")
        return count

    surface_area = _mesh_surface_area(mesh)
    auto_count = int(np.ceil(surface_area * 1536.0))
    return int(np.clip(auto_count, 1536, 4096))


def _sample_surface_points(
    mesh: Meshes,
    num_samples: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw Poisson-disk samples with normals from the mesh surface."""
    mesh_o3d = _mesh_pt3d_to_o3d(mesh)
    point_cloud = mesh_o3d.sample_points_poisson_disk(
        number_of_points=int(num_samples),
        init_factor=5,
        use_triangle_normal=True,
    )
    points_np = np.asarray(point_cloud.points)
    normals_np = np.asarray(point_cloud.normals)
    points = torch.from_numpy(points_np).to(device=device, dtype=dtype)
    normals = torch.from_numpy(normals_np).to(device=device, dtype=dtype)
    return points.contiguous(), normals.contiguous()


def _estimate_sample_spacing(surface_area: float, sample_count: int) -> float:
    """Approximate the local spacing of a near-uniform surface sample set."""
    return float(np.sqrt(max(surface_area, 1e-12) / max(sample_count, 1)))


def _orient_surface_normals_outward(
    verts: torch.Tensor,
    faces: torch.Tensor,
    points: torch.Tensor,
    normals: torch.Tensor,
    *,
    probe_step: float,
) -> torch.Tensor:
    """Flip sampled normals so they consistently point out of the mesh."""
    normals = torch.nn.functional.normalize(normals, dim=1)
    with torch.no_grad():
        probe_points = points + probe_step * normals
        probe_is_inside = is_inside_mesh(verts, faces, probe_points)
    outward_normals = normals.clone()
    outward_normals[probe_is_inside] *= -1.0
    return outward_normals.contiguous()


def _build_surface_voronoi(
    surface_points: np.ndarray,
    *,
    sample_spacing: float,
) -> Voronoi:
    """Build a robust Voronoi diagram for dense surface samples."""
    qhull_attempts = (
        ("Qbb Qc Qz QJ", 0.0),
        ("Qbb Qc Qz QJ", sample_spacing * 1e-5),
        ("Qbb Qc Qz", sample_spacing * 5e-6),
    )
    rng = np.random.default_rng(0)
    last_error: Optional[Exception] = None

    for qhull_options, jitter_scale in qhull_attempts:
        points = surface_points
        if jitter_scale > 0.0:
            points = surface_points + rng.normal(scale=jitter_scale, size=surface_points.shape)
        try:
            return Voronoi(points, qhull_options=qhull_options)
        except QhullError as exc:
            last_error = exc

    if last_error is None:
        raise RuntimeError("Failed to build the surface Voronoi diagram.")
    raise RuntimeError("Failed to build a stable 3D Voronoi diagram for the surface samples.") from last_error


def _extract_inner_poles(
    vor: Voronoi,
    surface_points: np.ndarray,
    outward_normals: np.ndarray,
    *,
    sample_spacing: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Select one inward pole candidate per surface sample."""
    inward_margin = max(sample_spacing * 0.05, 1e-6)
    pole_points: list[np.ndarray] = []
    owner_indices: list[int] = []

    for point_idx, region_idx in enumerate(vor.point_region):
        region = vor.regions[region_idx]
        if not region:
            continue

        vertex_ids = np.asarray([vertex_id for vertex_id in region if vertex_id >= 0], dtype=np.int64)
        if vertex_ids.size == 0:
            continue

        region_vertices = vor.vertices[vertex_ids]
        finite_mask = np.isfinite(region_vertices).all(axis=1)
        if not finite_mask.any():
            continue
        region_vertices = region_vertices[finite_mask]

        rel = region_vertices - surface_points[point_idx]
        signed_offset = rel @ outward_normals[point_idx]
        inward_mask = signed_offset < -inward_margin
        if not inward_mask.any():
            continue

        inward_vertices = region_vertices[inward_mask]
        inward_rel = rel[inward_mask]
        dist2 = np.einsum("ij,ij->i", inward_rel, inward_rel)
        pole_points.append(inward_vertices[int(np.argmax(dist2))])
        owner_indices.append(point_idx)

    if not pole_points:
        return np.empty((0, 3), dtype=np.float64), np.empty((0,), dtype=np.int64)

    return np.asarray(pole_points, dtype=np.float64), np.asarray(owner_indices, dtype=np.int64)


def _has_diverse_support(
    support_directions: np.ndarray,
    *,
    min_separation_cos: float,
) -> bool:
    """Require at least one pair of supporting contacts with distinct directions."""
    if support_directions.shape[0] < 2:
        return False
    dots = support_directions @ support_directions.T
    pairwise = dots[np.triu_indices(dots.shape[0], k=1)]
    return bool(pairwise.size > 0 and np.min(pairwise) < min_separation_cos)


def _prune_pole_candidates(
    pole_points: np.ndarray,
    owner_indices: np.ndarray,
    surface_points: np.ndarray,
    outward_normals: np.ndarray,
    verts: torch.Tensor,
    faces: torch.Tensor,
    *,
    sample_spacing: float,
    device: torch.device,
    dtype: torch.dtype,
    max_points: int,
) -> torch.Tensor:
    """Keep only stable, well-supported interior poles."""
    if pole_points.shape[0] == 0:
        return torch.empty((0, 3), device=device, dtype=dtype)

    candidate_points = torch.from_numpy(pole_points).to(device=device, dtype=dtype)
    with torch.no_grad():
        signed_distance = get_mesh_sdf(verts, faces, candidate_points)

    radii = (-signed_distance).detach().cpu().numpy()
    inside_mask = radii > 0.0
    if not inside_mask.any():
        return torch.empty((0, 3), device=device, dtype=dtype)

    candidate_np = pole_points[inside_mask]
    owner_indices = owner_indices[inside_mask]
    radii = radii[inside_mask]

    owner_points = surface_points[owner_indices]
    owner_dist = np.linalg.norm(candidate_np - owner_points, axis=1)
    radius_error = np.abs(owner_dist - radii) / np.clip(radii, a_min=1e-8, a_max=None)

    min_radius = max(sample_spacing * 0.75, 2e-3)
    keep_mask = (radii >= min_radius) & (radius_error <= 0.10)
    if not keep_mask.any():
        return torch.empty((0, 3), device=device, dtype=dtype)

    candidate_np = candidate_np[keep_mask]
    radii = radii[keep_mask]
    radius_error = radius_error[keep_mask]

    support_tree = cKDTree(surface_points)
    support_k = min(48, surface_points.shape[0])
    nearest_dist, nearest_idx = support_tree.query(candidate_np, k=support_k)
    if support_k == 1:
        nearest_dist = nearest_dist[:, None]
        nearest_idx = nearest_idx[:, None]

    support_dirs = surface_points[nearest_idx] - candidate_np[:, None, :]
    support_dirs /= np.clip(nearest_dist[..., None], a_min=1e-8, a_max=None)
    normal_alignment = np.einsum("nij,nij->ni", support_dirs, outward_normals[nearest_idx])
    support_tol = np.maximum(sample_spacing * 0.60, radii[:, None] * 0.08)
    support_mask = np.abs(nearest_dist - radii[:, None]) <= support_tol
    support_mask &= normal_alignment >= 0.85

    support_count = support_mask.sum(axis=1)
    min_separation_cos = float(np.cos(np.deg2rad(25.0)))
    diverse_mask = np.zeros(candidate_np.shape[0], dtype=bool)
    for idx in range(candidate_np.shape[0]):
        if support_count[idx] < 2:
            continue
        diverse_mask[idx] = _has_diverse_support(
            support_dirs[idx, support_mask[idx]],
            min_separation_cos=min_separation_cos,
        )

    keep_mask = diverse_mask & (support_count >= 2)
    if keep_mask.sum() == 0:
        keep_mask = support_count >= 2
    if keep_mask.sum() == 0:
        return torch.empty((0, 3), device=device, dtype=dtype)

    candidate_np = candidate_np[keep_mask]
    radii = radii[keep_mask]
    radius_error = radius_error[keep_mask]
    support_count = support_count[keep_mask]

    score = support_count.astype(np.float64) * 8.0 + radii / max(sample_spacing, 1e-8) - 4.0 * radius_error
    order = np.argsort(-score)

    kept_indices: list[int] = []
    kept_points: list[np.ndarray] = []
    for candidate_idx in order:
        candidate = candidate_np[candidate_idx]
        suppression_distance = max(sample_spacing * 0.75, radii[candidate_idx] * 0.12)
        if kept_points:
            dist_to_kept = np.linalg.norm(np.asarray(kept_points) - candidate[None, :], axis=1)
            if np.any(dist_to_kept <= suppression_distance):
                continue
        kept_indices.append(candidate_idx)
        kept_points.append(candidate)
        if len(kept_indices) >= max_points:
            break

    if not kept_indices:
        return torch.empty((0, 3), device=device, dtype=dtype)

    kept = torch.from_numpy(candidate_np[np.asarray(kept_indices, dtype=np.int64)]).to(
        device=device,
        dtype=dtype,
    )
    return kept.contiguous()


def compute_medial_axis_points(
    mesh: Meshes,
    verts: torch.Tensor,
    faces: torch.Tensor,
    *,
    surface_sample_count: Optional[int] = None,
    max_output_points: int = 2048,
) -> torch.Tensor:
    """Approximate the mesh medial axis with stable inner Voronoi poles.

    The method follows the classic surface-sampling / Voronoi-pole approach:
    Poisson-sample the boundary, build the 3D Voronoi diagram, keep inward pole
    candidates, and prune them with mesh SDF and multi-contact support tests.
    """
    if max_output_points <= 0:
        raise ValueError("max_output_points must be positive.")

    device = verts.device
    dtype = verts.dtype
    surface_area = _mesh_surface_area(mesh)
    sample_count = _resolve_surface_sample_count(mesh, surface_sample_count)
    sample_spacing = _estimate_sample_spacing(surface_area, sample_count)

    surface_points, surface_normals = _sample_surface_points(
        mesh=mesh,
        num_samples=sample_count,
        device=device,
        dtype=dtype,
    )
    probe_step = max(sample_spacing * 0.25, 1e-4)
    outward_normals = _orient_surface_normals_outward(
        verts=verts,
        faces=faces,
        points=surface_points,
        normals=surface_normals,
        probe_step=probe_step,
    )

    surface_points_np = surface_points.detach().cpu().numpy().astype(np.float64, copy=False)
    outward_normals_np = outward_normals.detach().cpu().numpy().astype(np.float64, copy=False)

    vor = _build_surface_voronoi(surface_points_np, sample_spacing=sample_spacing)
    pole_points, owner_indices = _extract_inner_poles(
        vor=vor,
        surface_points=surface_points_np,
        outward_normals=outward_normals_np,
        sample_spacing=sample_spacing,
    )

    return _prune_pole_candidates(
        pole_points=pole_points,
        owner_indices=owner_indices,
        surface_points=surface_points_np,
        outward_normals=outward_normals_np,
        verts=verts,
        faces=faces,
        sample_spacing=sample_spacing,
        device=device,
        dtype=dtype,
        max_points=int(max_output_points),
    )
