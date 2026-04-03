import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import open3d as o3d
import torch
from pytorch3d.structures import Meshes

logging.basicConfig(
    level=logging.INFO,  # 或 WARNING / DEBUG
    format="%(asctime)s [%(levelname)s] %(message)s",
)


def _normalize_vertices_to_unit_box(verts: torch.Tensor) -> torch.Tensor:
    """Center vertices and scale the longest bounding-box axis to 1."""
    center, scale = get_normalization_transform(verts)
    return apply_normalization_transform(verts, center, scale)


def get_normalization_transform(verts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return the bbox center and longest-axis scale used for normalization."""
    mins = verts.min(dim=0).values
    maxs = verts.max(dim=0).values
    center = 0.5 * (mins + maxs)
    scale = (maxs - mins).amax().clamp_min(torch.finfo(verts.dtype).eps)
    return center, scale


def apply_normalization_transform(
    verts: torch.Tensor,
    center: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Apply a previously computed normalization transform to vertices/points."""
    return (verts - center) / scale


def normalize_mesh(mesh: Meshes) -> Meshes:
    """Return a mesh centered at the origin and scaled to a unit bounding box."""
    verts = _normalize_vertices_to_unit_box(mesh.verts_packed())
    faces = mesh.faces_packed()
    return Meshes(verts=[verts], faces=[faces])


def load_mesh_with_normalization(
    path: Path,
    device: torch.device = torch.device("cpu"),
) -> Tuple[Meshes, torch.Tensor, torch.Tensor]:
    """Load a mesh and return it together with its normalization transform."""
    mesh_o3d = o3d.io.read_triangle_mesh(str(path))
    if mesh_o3d.is_empty():
        raise ValueError(f"Empty mesh: {path}")

    mesh_o3d.remove_duplicated_vertices()
    mesh_o3d.remove_duplicated_triangles()
    mesh_o3d.remove_degenerate_triangles()
    mesh_o3d.remove_non_manifold_edges()
    mesh_o3d.orient_triangles()

    verts = np.asarray(mesh_o3d.vertices)
    faces = np.asarray(mesh_o3d.triangles, dtype=np.int64)
    verts = torch.from_numpy(verts).to(device, torch.float32)  # (N, 3)
    faces = torch.from_numpy(faces).to(device)  # (M, 3)
    center, scale = get_normalization_transform(verts)
    verts = apply_normalization_transform(verts, center, scale)

    if faces.numel() == 0:
        raise ValueError(f"No faces in mesh: {path}")

    mesh_pt3d = Meshes(verts=[verts], faces=[faces])

    return mesh_pt3d, center, scale


def load_mesh(
    path: Path,
    device: torch.device = torch.device("cpu"),
) -> Meshes:
    """Load, normalize, and sanitize a watertight triangle mesh.

    Args:
        path (Path): Location of the OBJ/PLY file to load.
        device (torch.device): Target device for the resulting tensors.

    Returns:
        Meshes: PyTorch3D mesh with single-element batch.
    """
    mesh_pt3d, _, _ = load_mesh_with_normalization(path, device=device)
    return mesh_pt3d
