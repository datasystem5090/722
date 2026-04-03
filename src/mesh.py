from typing import Union

import torch
import torch.optim as optim
import tqdm
import trimesh
from kaolin.metrics.trianglemesh import point_to_mesh_distance
from kaolin.ops.mesh import check_sign, index_vertices_by_faces
from pytorch3d.loss import chamfer_distance
from pytorch3d.ops import sample_points_from_meshes
from pytorch3d.structures import Meshes
from torch import Tensor
from trimesh import Trimesh


def is_inside_mesh(
    verts: torch.Tensor,
    faces: torch.Tensor,
    query_points: torch.Tensor,
):
    """Test whether query points lie inside a watertight mesh.

    Args:
        verts (torch.Tensor): ``(V, 3)`` vertex positions.
        faces (torch.Tensor): ``(F, 3)`` triangle indices.
        query_points (torch.Tensor): ``(Q, 3)`` points to classify.

    Returns:
        torch.Tensor: Boolean mask of shape ``(Q,)`` indicating inside points.
    """
    is_inside = check_sign(
        verts.unsqueeze(0),
        faces,
        query_points.unsqueeze(0),
    )  # (1, Q) bool
    return is_inside[0]  # (Q,) bool


def get_mesh_sdf(
    verts: torch.Tensor,
    faces: torch.Tensor,
    query_points: torch.Tensor,
):
    """Evaluate the signed distance field of a watertight mesh.

    Args:
        verts (torch.Tensor): ``(V, 3)`` vertex positions.
        faces (torch.Tensor): ``(F, 3)`` triangle indices.
        query_points (torch.Tensor): ``(Q, 3)`` points at which to sample the
            SDF.

    Returns:
        torch.Tensor: Signed distances for each query point.
    """
    # inside / outside
    inside = is_inside_mesh(verts, faces, query_points)

    face_vertices = index_vertices_by_faces(
        verts.unsqueeze(0),
        faces,
    )  # (1, F, 3, 3)
    d2, _, _ = point_to_mesh_distance(
        query_points.unsqueeze(0),
        face_vertices,
    )  # (1, Q)

    dist = torch.sqrt(d2.clamp_min(0.0) + 1e-16)[0]  # (Q,)
    sign = torch.where(inside, -1.0, 1.0).to(dist.dtype)
    return dist * sign  # (Q,)


def mesh_sdf_grad(
    verts: torch.Tensor,
    faces: torch.Tensor,
    query_points: torch.Tensor,
    eps=1e-9,
):
    """Manually compute SDF gradients for each query point.

    Args:
        verts (torch.Tensor): ``(V, 3)`` mesh vertices.
        faces (torch.Tensor): ``(F, 3)`` triangle indices.
        query_points (torch.Tensor): ``(Q, 3)`` evaluation points.
        eps (float): Small clamp applied when normalizing edge projections.

    Returns:
        torch.Tensor: ``(Q, 3)`` gradients pointing toward the surface.
    """

    # 1) inside / outside
    inside = is_inside_mesh(verts, faces, query_points)  # (Q,) bool
    sign = torch.where(inside, -1.0, 1.0).to(query_points.dtype)  # (Q,)

    # 2) gets closest triangle and type
    face_vertices = index_vertices_by_faces(verts.unsqueeze(0), faces)  # (1, F, 3, 3)

    # points_b = points.unsqueeze(0)  # (1, Q, 3)
    d2, face_idx, dist_type = point_to_mesh_distance(
        query_points.unsqueeze(0),
        face_vertices,
    )
    face_idx = face_idx[0]
    dist_type = dist_type[0]

    # 3) extract the corresponding case's ponts
    tris = face_vertices[0, face_idx]  # (Q, 3, 3)
    v0 = tris[:, 0, :]  # (Q, 3)
    v1 = tris[:, 1, :]
    v2 = tris[:, 2, :]

    # p = points  # (Q, 3)
    closest = torch.empty_like(query_points)

    # ---- (a) 顶点三类 ----
    mask_v0 = dist_type == 1
    if mask_v0.any():
        closest[mask_v0] = v0[mask_v0]

    mask_v1 = dist_type == 2
    if mask_v1.any():
        closest[mask_v1] = v1[mask_v1]

    mask_v2 = dist_type == 3
    if mask_v2.any():
        closest[mask_v2] = v2[mask_v2]

    # ---- (b) 三条边 ----
    def _edge_closest(va, vb, mask):
        """Project masked query points onto the edge ``va``-``vb``.

        Args:
            va (torch.Tensor): ``(Q, 3)`` first vertex locations.
            vb (torch.Tensor): ``(Q, 3)`` second vertex locations.
            mask (torch.Tensor): Boolean mask selecting which rows to process.
        """
        if not mask.any():
            return
        va_m = va[mask]
        vb_m = vb[mask]
        p_m = query_points[mask]
        edge = vb_m - va_m  # (M, 3)
        w = p_m - va_m  # (M, 3)
        t = (w * edge).sum(-1) / (edge * edge).sum(-1).clamp_min(eps)  # (M,)
        t = t.clamp(0.0, 1.0)
        closest[mask] = va_m + t.unsqueeze(-1) * edge

    # 边 0-1, 1-2, 2-0
    _edge_closest(v0, v1, dist_type == 4)
    _edge_closest(v1, v2, dist_type == 5)
    _edge_closest(v2, v0, dist_type == 6)

    # ---- (c) 面内部 ----
    mask_face = dist_type == 0
    if mask_face.any():
        v0_f = v0[mask_face]
        v1_f = v1[mask_face]
        v2_f = v2[mask_face]
        p_f = query_points[mask_face]

        e0 = v1_f - v0_f  # (M, 3)
        e1 = v2_f - v0_f
        vp = p_f - v0_f

        d00 = (e0 * e0).sum(-1)
        d01 = (e0 * e1).sum(-1)
        d11 = (e1 * e1).sum(-1)
        d20 = (vp * e0).sum(-1)
        d21 = (vp * e1).sum(-1)

        denom = (d00 * d11 - d01 * d01).clamp_min(eps)
        v = (d11 * d20 - d01 * d21) / denom
        w = (d00 * d21 - d01 * d20) / denom
        u = 1.0 - v - w

        closest_face = u.unsqueeze(-1) * v0_f + v.unsqueeze(-1) * v1_f + w.unsqueeze(-1) * v2_f
        closest[mask_face] = closest_face

    # 4) 用最近点计算梯度
    offset = query_points - closest  # (Q, 3)

    n = offset / d2[0].unsqueeze(-1).clamp_min(eps).sqrt()  # (Q, 3), 无符号法线方向（指向 mesh 表面）

    grad = n * sign.unsqueeze(-1)  # (Q, 3)
    return grad


def mesh_sample(
    mesh: Meshes,
    num_samples: int,
    thickness_out: float = 0.0,
    thickness_in: float = 0.0,
):
    """Sample points on and around a mesh surface with optional thickness.

    Args:
        mesh (Meshes): PyTorch3D mesh to sample from.
        num_samples (int): Number of random samples to generate.
        thickness_out (float): Max offset outward along normals.
        thickness_in (float): Max offset inward along normals.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Sampled points and normals.
    """
    surf_pts, surf_normals = sample_points_from_meshes(
        mesh,
        num_samples=num_samples,
        return_normals=True,
    )

    surf_pts = surf_pts[0]
    surf_normals = surf_normals[0]

    # t ∈ [-thickness_in, thickness_out]
    t = torch.rand(num_samples, 1, device=surf_pts.device)
    t = t * (thickness_out + thickness_in) - thickness_in
    shell_pts = surf_pts + t * surf_normals

    return shell_pts, surf_normals


def sdf_step(
    query_points: Tensor,
    verts: Tensor,
    faces: Tensor,
    target_sdf: Tensor,
    optim_algo: str = "adam",
    lr: float = 3e-3,
    step: int = 2000,
):
    """Project query points along the SDF gradient using optimization.

    Args:
        query_points (Tensor): Initial ``(N, 3)`` starting points.
        verts (Tensor): ``(V, 3)`` mesh vertices.
        faces (Tensor): ``(F, 3)`` triangle indices.
        target_sdf (Tensor): Desired signed distances per point.
        optim_algo (str): Optimizer to use (``"adam"`` or ``"sgd"``).
        lr (float): Learning rate for the optimizer.
        step (int): Number of optimization iterations.

    Returns:
        torch.Tensor: Optimized points.
    """
    assert optim_algo in ["adam", "sgd"]

    points = torch.nn.Parameter(query_points.detach().clone())
    if optim_algo == "adam":
        optimizer = optim.Adam([points], lr=lr)
    elif optim_algo == "sgd":
        optimizer = optim.SGD([points], lr=lr)

    for i in tqdm.trange(step):
        optimizer.zero_grad()
        sdf = get_mesh_sdf(verts, faces, points)
        loss = (sdf - target_sdf).abs().mean()

        loss.backward()
        optimizer.step()

    return points.data.detach()


def _sdf_step_optimize_mean_sdf(
    query_points: Tensor,
    verts: Tensor,
    faces: Tensor,
    maximize: bool,
    optim_algo: str = "adam",
    lr: float = 3e-3,
    step: int = 2000,
):
    """Optimize points by either minimizing or maximizing mean SDF.

    Args:
        query_points (Tensor): Initial ``(N, 3)`` starting points.
        verts (Tensor): ``(V, 3)`` mesh vertices.
        faces (Tensor): ``(F, 3)`` triangle indices.
        maximize (bool): Whether to maximize (instead of minimize) mean SDF.
        optim_algo (str): Optimizer to use (``"adam"`` or ``"sgd"``).
        lr (float): Learning rate for the optimizer.
        step (int): Number of optimization iterations.

    Returns:
        torch.Tensor: Optimized points.
    """
    assert optim_algo in ["adam", "sgd"]

    points = torch.nn.Parameter(query_points.detach().clone())
    if optim_algo == "adam":
        optimizer = optim.Adam([points], lr=lr)
    elif optim_algo == "sgd":
        optimizer = optim.SGD([points], lr=lr)

    for i in tqdm.trange(step):
        optimizer.zero_grad()
        sdf = get_mesh_sdf(verts, faces, points)
        mean_sdf = sdf.mean()
        loss = -mean_sdf if maximize else mean_sdf

        loss.backward()
        optimizer.step()

    return points.data.detach()


def sdf_step_minimize_mean_sdf(
    query_points: Tensor,
    verts: Tensor,
    faces: Tensor,
    optim_algo: str = "adam",
    lr: float = 3e-3,
    step: int = 2000,
):
    """Push points inward by minimizing the average signed distance.

    In this codebase the SDF convention is negative inside and positive outside.
    Minimizing ``sdf.mean()`` therefore drives points toward more interior
    locations.
    """
    return _sdf_step_optimize_mean_sdf(
        query_points=query_points,
        verts=verts,
        faces=faces,
        maximize=False,
        optim_algo=optim_algo,
        lr=lr,
        step=step,
    )


def sdf_step_maximize_mean_sdf(
    query_points: Tensor,
    verts: Tensor,
    faces: Tensor,
    optim_algo: str = "adam",
    lr: float = 3e-3,
    step: int = 2000,
):
    """Push points outward by maximizing the average signed distance.

    In this codebase the SDF convention is negative inside and positive outside.
    Maximizing ``sdf.mean()`` therefore drives points toward more exterior
    locations.
    """
    return _sdf_step_optimize_mean_sdf(
        query_points=query_points,
        verts=verts,
        faces=faces,
        maximize=True,
        optim_algo=optim_algo,
        lr=lr,
        step=step,
    )


@torch.no_grad()
def get_mesh_approx_chamfer_dist(
    mesh_src: Meshes,
    mesh_tgt: Meshes,
    samples_per_batch: int = 65536,
    n_batch: int = 8,
):
    """Approximate the Chamfer distance between two meshes by sampling.

    Args:
        mesh_src (Meshes): Source mesh used as the first operand.
        mesh_tgt (Meshes): Target mesh used as the second operand.
        samples_per_batch (int): Number of random surface points per batch.
        n_batch (int): Number of batches to average over.

    Returns:
        float: Average Chamfer loss.
    """
    losses = []

    for _ in range(n_batch):
        pts_src = sample_points_from_meshes(mesh_src, samples_per_batch)
        pts_tgt = sample_points_from_meshes(mesh_tgt, samples_per_batch)
        _loss, _ = chamfer_distance(pts_src, pts_tgt)
        losses.append(_loss.item())

    return torch.tensor(losses).mean().item()


def mesh_pt3d_to_tm(mesh: Meshes) -> Trimesh:
    """Convert a PyTorch3D mesh to a trimesh.Trimesh copy.

    Args:
        mesh (Meshes): Single-mesh batch to convert.

    Returns:
        trimesh.Trimesh: CPU mesh for downstream trimesh utilities.
    """
    verts = mesh.verts_packed().detach().cpu().numpy()
    faces = mesh.faces_packed().detach().cpu().numpy()

    mesh_tm = Trimesh(
        vertices=verts,
        faces=faces,
        process=False,
    )
    return mesh_tm


def get_mesh_volume_iou(
    mesh_a: Union[Meshes, Trimesh],
    mesh_b: Union[Meshes, Trimesh],
):
    """Compute volumetric IoU between two watertight meshes.

    Args:
        mesh_a (Meshes | Trimesh): First mesh operand.
        mesh_b (Meshes | Trimesh): Second mesh operand.

    Returns:
        float: Intersection-over-union of volumes.
    """
    if isinstance(mesh_a, Meshes):
        tm_a = mesh_pt3d_to_tm(mesh_a)
    else:
        tm_a = mesh_a

    if isinstance(mesh_b, Meshes):
        tm_b = mesh_pt3d_to_tm(mesh_b)
    else:
        tm_b = mesh_b

    assert tm_a.is_watertight
    assert tm_b.is_watertight

    vol_a = float(tm_a.volume)
    vol_b = float(tm_b.volume)

    inter = trimesh.boolean.intersection([tm_a, tm_b])

    assert inter is not None

    vol_i = float(inter.volume)
    assert vol_i >= 0.0

    iou = vol_i / (vol_a + vol_b - vol_i)
    return iou
