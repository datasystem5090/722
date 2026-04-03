from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import tqdm
import trimesh
from pykeops.torch import LazyTensor
from pytorch3d.ops import knn_points
from pytorch3d.structures import Meshes
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.spatial import Voronoi
from scipy.spatial.distance import pdist, squareform

from .mesh import (
    get_mesh_sdf,
    is_inside_mesh,
    mesh_sample,
    sdf_step,
    sdf_step_minimize_mean_sdf,
)

VoronoiOptimizerState = Dict[str, Union[int, torch.Tensor]]


def normalize(a: np.ndarray):
    """Return ``a`` scaled to unit length, guarding against zero vectors."""
    return a / np.clip(np.linalg.norm(a), a_min=1e-8, a_max=None)


def _surface_query_count_from_density(mesh: Meshes, surface_query_density: float) -> int:
    """Convert normalized mesh surface area density into a sample count."""
    density = float(surface_query_density)
    if density <= 0:
        raise ValueError("surface_query_density must be positive.")

    verts = mesh.verts_packed()
    faces = mesh.faces_packed()
    tri_verts = verts[faces]
    edge01 = tri_verts[:, 1] - tri_verts[:, 0]
    edge02 = tri_verts[:, 2] - tri_verts[:, 0]
    surface_area = 0.5 * torch.linalg.norm(torch.cross(edge01, edge02, dim=1), dim=1).sum()
    query_count = max(1, int(np.ceil(float(surface_area.item()) * density)))
    print(f"Using {query_count} Poisson surface query samples.")
    return query_count


def get_voronoi_mesh(
    points: np.ndarray,
    inside_mask: np.ndarray,
) -> trimesh.Trimesh:
    """Generate a mesh for the separating Voronoi faces.

    Args:
        points (np.ndarray): ``(N, 3)`` Voronoi site coordinates.
        inside_mask (np.ndarray): Boolean array marking interior cells.

    Returns:
        trimesh.Trimesh: Colored mesh whose triangles correspond to separating
        faces between inside/outside cells.
    """

    vor = Voronoi(points)

    N = points.shape[0]
    colors = (255 * np.random.rand(N, 4)).astype(np.uint8)
    colors[:, 3] = 255

    vertices = vor.vertices
    faces = []
    faces_colors = []

    for ridge_pair, ridge_vertices in zip(vor.ridge_points, vor.ridge_vertices):

        # infinity or degenerate case
        if len(ridge_vertices) < 3 or -1 in ridge_vertices:
            continue

        idx_i, idx_j = ridge_pair
        in_i, in_j = inside_mask[idx_i], inside_mask[idx_j]
        if in_i == in_j:
            continue
        if not in_i:
            idx_i, idx_j = idx_j, idx_i  # switch

        color = colors[idx_i]
        ridge_vertices = np.array(ridge_vertices)

        # then project the polygon onto 2D
        poly_3d_set = vertices[ridge_vertices]  # [k, 3]
        c = poly_3d_set.mean(axis=0)

        # calculate normal
        e1 = normalize(poly_3d_set[0] - c)
        e2 = normalize(poly_3d_set[1] - c)
        n = normalize(np.cross(e1, e2))
        if np.dot(c - points[idx_i], n) < 0:
            n = -n

        ex = e1
        ey = np.cross(n, ex)

        rel = poly_3d_set - c
        x = rel @ ex
        y = rel @ ey

        angle = np.atan2(y, x)
        order = np.argsort(angle)
        vids = ridge_vertices[order]

        for i in range(1, len(vids) - 1):
            faces.append([vids[0], vids[i], vids[i + 1]])
            faces_colors.append(color)

    faces = np.asarray(faces)
    faces_colors = np.asarray(faces_colors)

    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        face_colors=faces_colors,
        process=False,
    )
    mesh.remove_unreferenced_vertices()
    mesh.unmerge_vertices()
    return mesh


def get_voronoi_surface_indices(
    voro_points: torch.Tensor,
    query_points: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Find which Voronoi cells bound the surface nearest each query point.

    Args:
        voro_points (torch.Tensor): ``(M, 3)`` Voronoi site positions.
        query_points (torch.Tensor): ``(N, 3)`` mesh samples.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Indices of the closest cell and the
        opposing cell that together define the nearest Voronoi face.
    """

    device = voro_points.device
    Q = query_points.contiguous()
    V = voro_points.contiguous()
    N, M = Q.shape[0], V.shape[0]

    _, _ids, _ = knn_points(
        Q.unsqueeze(0),
        V.unsqueeze(0),
        K=1,
    )
    cell_idx = _ids[0, :, 0].long()

    Pi = V[cell_idx]

    Q_i = LazyTensor(Q.view(-1, 1, 3))
    Pi_i = LazyTensor(Pi.view(-1, 1, 3))
    Pj_j = LazyTensor(V.view(1, -1, 3))

    sq_QPj = ((Q_i - Pj_j) ** 2).sum(-1)  # (N, M)
    sq_QPi = ((Q_i - Pi_i) ** 2).sum(-1)  # (N, M)
    sq_PjPi = ((Pj_j - Pi_i) ** 2).sum(-1)  # (N, M)

    delta = sq_QPj - sq_QPi  # (N, M)
    denom = 2.0 * (sq_PjPi + 1e-16).sqrt()
    d = delta / denom

    I_i = LazyTensor(cell_idx.view(N, 1, 1).float())  # (N,1,1)
    J_j = LazyTensor(torch.arange(M, device=device).view(1, M, 1).float())  # (1,M,1)
    same = (I_i == J_j).sum(-1)
    d = d + same * 1e8

    second_idx = d.argmin(dim=1).view(-1).long()

    return cell_idx, second_idx


def get_voronoi_surface_loss(
    query_surface_points: torch.Tensor,
    query_cell_points: torch.Tensor,
    query_oppo_points: torch.Tensor,
):
    """Penalize surface samples that deviate from the bisector plane.

    Args:
        query_surface_points (torch.Tensor): ``(N, 3)`` points drawn from the
            mesh surface.
        query_cell_points (torch.Tensor): Points belonging to the closest cell.
        query_oppo_points (torch.Tensor): Points belonging to the opposing cell.

    Returns:
        torch.Tensor: ``(N,)`` squared distance to the desired bisector plane.
    """
    Q = query_surface_points
    Vi = query_cell_points
    Vj = query_oppo_points

    diff_q_mid = Q - (Vi + Vj) / 2
    diff_ij = Vi - Vj
    norm_ij = F.normalize(diff_ij)
    disk_to_plane = (diff_q_mid * norm_ij).sum(-1)

    surface_loss = disk_to_plane.square()

    return surface_loss


def get_voronoi_normal_loss(
    query_surface_normal: torch.Tensor,
    query_cell_points: torch.Tensor,
    query_oppo_points: torch.Tensor,
    undirectional: bool = False,
):
    """Encourage the segment direction to align with observed normals.

    Args:
        query_surface_normal (torch.Tensor): ``(N, 3)`` surface normals.
        query_cell_points (torch.Tensor): Samples from the closest Voronoi cell.
        query_oppo_points (torch.Tensor): Samples from the opposing Voronoi cell.
        undirectional (bool): Whether to ignore the sign of the alignment.

    Returns:
        torch.Tensor: ``(N,)`` cosine-similarity losses.
    """
    Vi = query_cell_points
    Vj = query_oppo_points

    diff_ij = Vj - Vi
    sim = F.cosine_similarity(diff_ij, query_surface_normal)
    if undirectional:
        sim = sim.abs()
    normal_loss = 1 - sim

    return normal_loss


def get_medial_axis_occupancy_loss(
    interior_occupancy_points: torch.Tensor,
    voro_points: torch.Tensor,
    site_sdf: torch.Tensor,
    *,
    interior_occupancy_cell_temperature: float,
    interior_occupancy_sdf_temperature: float,
) -> torch.Tensor:
    """Encourage interior-occupancy samples to belong to interior Voronoi cells.

    Each interior-occupancy sample softly votes over all Voronoi sites using a
    temperature-controlled distance softmax. A site is treated as interior with
    probability
    ``sigmoid(-sdf / interior_occupancy_sdf_temperature) ** 7``. The loss is
    the mean negative log-likelihood that each interior-occupancy sample
    belongs to an interior cell under this soft assignment.
    """
    if interior_occupancy_points.numel() == 0:
        return voro_points.sum() * 0.0
    if interior_occupancy_cell_temperature <= 0:
        raise ValueError("interior_occupancy_cell_temperature must be positive.")
    if interior_occupancy_sdf_temperature <= 0:
        raise ValueError("interior_occupancy_sdf_temperature must be positive.")

    point_dists = torch.cdist(interior_occupancy_points, voro_points)
    cell_weights = torch.softmax(
        -point_dists / interior_occupancy_cell_temperature,
        dim=1,
    )
    site_inside_prob = torch.sigmoid(
        site_sdf / interior_occupancy_sdf_temperature
    ).pow(7)
    occupancy_point_inside_prob = (
        cell_weights * site_inside_prob.unsqueeze(0)
    ).sum(dim=1)
    return occupancy_point_inside_prob.mean()


def _partition_exploding_sdf_loss(
    points: torch.Tensor,
    verts: torch.Tensor,
    faces: torch.Tensor,
    *,
    expect_interior: bool,
    partition_constant: float,
    partition_shift: float,
    partition_sigma: float,
    partition_power: float,
) -> torch.Tensor:
    """Return a shifted spike barrier for partition-specific separation.

    Interior points are expected to satisfy ``sdf < -partition_shift`` and
    exterior points ``sdf > partition_shift``. Let ``x`` be the shifted
    clearance to that threshold:
    - interior: ``x = (-sdf) - partition_shift``
    - exterior: ``x = sdf - partition_shift``
    Then per-point loss is
    ``c * exp(-((x / sigma) ** power)) / max(x, eps)``
    and summed over points.
    """
    if points.numel() == 0:
        return points.sum() * 0.0

    sdf = get_mesh_sdf(verts, faces, points)
    eps = 1e-12
    c = torch.as_tensor(partition_constant, device=sdf.device, dtype=sdf.dtype)
    shift = torch.as_tensor(partition_shift, device=sdf.device, dtype=sdf.dtype)
    sigma = torch.as_tensor(partition_sigma, device=sdf.device, dtype=sdf.dtype)
    power = torch.as_tensor(partition_power, device=sdf.device, dtype=sdf.dtype)

    if expect_interior:
        x = ((-sdf) - shift).clamp_min(eps)
    else:
        x = (sdf - shift).clamp_min(eps)

    decay = torch.exp(-torch.pow(x / sigma, power))
    return (c * decay / x).sum()


def train_voronoi(
    voro_points: torch.Tensor,
    train_mask: torch.Tensor,
    mesh: Meshes,
    query_points_all: torch.Tensor,
    query_normal_all: torch.Tensor,
    interior_occupancy_points: Optional[torch.Tensor] = None,
    normal_factor: float = 0,
    interior_count_factor: float = 0.0250,
    interior_count_temperature: float = 1e-2,
    interior_occupancy_loss_factor: float = 1.0,
    interior_occupancy_cell_temperature: float = 1e-2,
    interior_occupancy_sdf_temperature: float = 1e-2,
    lr: float = 1e-2,
    iteration: int = 1000,
    optimizer_state: Optional[VoronoiOptimizerState] = None,
) -> Tuple[torch.Tensor, VoronoiOptimizerState]:
    """Optimize Voronoi sites so their bisectors approximate the mesh.

    Args:
        voro_points (torch.Tensor): ``(N, 3)`` initial Voronoi sites.
        train_mask (torch.Tensor): Boolean mask selecting learnable points.
        mesh (Meshes): Mesh used for SDF queries during optimization.
        query_points_all (torch.Tensor): Precomputed surface query points.
        query_normal_all (torch.Tensor): Surface normals aligned with
            ``query_points_all``.
        interior_occupancy_points (torch.Tensor, optional): Fixed interior
            occupancy samples used by the occupancy loss.
        normal_factor (float): Weight applied to the normal-alignment loss.
        interior_count_factor (float): Weight for the interior-site count
            penalty ``mean(sigmoid(-sdf / temperature) ** 7)``.
        interior_count_temperature (float): Temperature used by the sigmoid
            soft-count interior indicator.
        interior_occupancy_loss_factor (float): Weight applied to the
            interior-occupancy loss.
        interior_occupancy_cell_temperature (float): Temperature used by the
            soft Voronoi ownership distribution for interior-occupancy
            supervision.
        interior_occupancy_sdf_temperature (float): Temperature used by the
            site interior probability for interior-occupancy supervision.
        lr (float): Adam learning rate.
        iteration (int): Number of optimization steps.
        optimizer_state (dict, optional): Adam state aligned with
            ``voro_points``. Expected keys are ``"step"``, ``"exp_avg"``, and
            ``"exp_avg_sq"``; ``"max_exp_avg_sq"`` is optional.

    Returns:
        tuple[torch.Tensor, dict]: Updated Voronoi sites and Adam state
        aligned with the returned Voronoi points.
    """
    if interior_count_temperature <= 0:
        raise ValueError("interior_count_temperature must be positive.")
    if interior_occupancy_loss_factor < 0:
        raise ValueError("interior_occupancy_loss_factor must be non-negative.")

    verts = mesh.verts_packed()
    faces = mesh.faces_packed()
    if interior_occupancy_points is not None:
        interior_occupancy_points = interior_occupancy_points.to(
            device=voro_points.device,
            dtype=voro_points.dtype,
        ).contiguous()
    use_interior_occupancy_loss = bool(
        interior_occupancy_loss_factor > 0
        and interior_occupancy_points is not None
        and interior_occupancy_points.shape[0] > 0
    )

    train_points = torch.nn.Parameter(voro_points[train_mask].detach().clone())
    static_points = voro_points[~train_mask].detach().clone()
    optimizer = optim.Adam([train_points], lr=lr)
    if optimizer_state is not None:
        exp_avg_full = optimizer_state.get("exp_avg")
        exp_avg_sq_full = optimizer_state.get("exp_avg_sq")
        if exp_avg_full is None or exp_avg_sq_full is None:
            raise ValueError(
                "optimizer_state must include both 'exp_avg' and 'exp_avg_sq'."
            )
        if not torch.is_tensor(exp_avg_full) or not torch.is_tensor(exp_avg_sq_full):
            raise TypeError("'exp_avg' and 'exp_avg_sq' in optimizer_state must be tensors.")
        if exp_avg_full.shape != voro_points.shape or exp_avg_sq_full.shape != voro_points.shape:
            raise ValueError(
                "optimizer_state buffers must match voro_points shape "
                f"{tuple(voro_points.shape)}."
            )

        param_state = optimizer.state[train_points]
        param_state["exp_avg"] = exp_avg_full[train_mask].detach().clone().to(
            device=train_points.device,
            dtype=train_points.dtype,
        )
        param_state["exp_avg_sq"] = exp_avg_sq_full[train_mask].detach().clone().to(
            device=train_points.device,
            dtype=train_points.dtype,
        )

        max_exp_avg_sq_full = optimizer_state.get("max_exp_avg_sq")
        if max_exp_avg_sq_full is not None:
            if not torch.is_tensor(max_exp_avg_sq_full):
                raise TypeError("'max_exp_avg_sq' in optimizer_state must be a tensor.")
            if max_exp_avg_sq_full.shape != voro_points.shape:
                raise ValueError(
                    "'max_exp_avg_sq' in optimizer_state must match voro_points shape "
                    f"{tuple(voro_points.shape)}."
                )
            param_state["max_exp_avg_sq"] = max_exp_avg_sq_full[train_mask].detach().clone().to(
                device=train_points.device,
                dtype=train_points.dtype,
            )

        step_value = optimizer_state.get("step", 0)
        if torch.is_tensor(step_value):
            step_tensor = step_value.detach().clone().to(
                device="cpu",
                dtype=torch.float32,
            )
        else:
            step_tensor = torch.tensor(
                float(step_value),
                dtype=torch.float32,
            )
        param_state["step"] = step_tensor

    with tqdm.trange(iteration) as train:
        for i in train:
            optimizer.zero_grad()
            query_points = query_points_all
            query_normal = query_normal_all

            voro_points = torch.zeros_like(voro_points)
            voro_points[train_mask] = train_points
            voro_points[~train_mask] = static_points

            with torch.no_grad():
                cell_idx, second_idx = get_voronoi_surface_indices(voro_points, query_points)

            cell_points = voro_points[cell_idx]
            oppo_points = voro_points[second_idx]

            surface_loss = get_voronoi_surface_loss(
                query_points,
                cell_points,
                oppo_points,
            )

            #normal_loss = get_voronoi_normal_loss(
            #   query_normal,
            #   cell_points,
            #   oppo_points,
            #   undirectional=True,
            #)

            if interior_count_factor > 0 or use_interior_occupancy_loss:
                sites_sdf = get_mesh_sdf(verts, faces, voro_points)
            else:
                sites_sdf = torch.zeros(
                    voro_points.shape[0],
                    dtype=voro_points.dtype,
                    device=voro_points.device,
                )

            if interior_count_factor > 0:
                site_inside_prob = torch.sigmoid(
                    -sites_sdf / interior_count_temperature
                )
                interior_count_loss = site_inside_prob.pow(7).sum()
            else:
                interior_count_loss = torch.zeros(
                    (),
                    dtype=voro_points.dtype,
                    device=voro_points.device,
                )

            if use_interior_occupancy_loss:
                interior_occupancy_loss = get_medial_axis_occupancy_loss(
                    interior_occupancy_points=interior_occupancy_points,
                    voro_points=voro_points,
                    site_sdf=sites_sdf,
                    interior_occupancy_cell_temperature=(
                        interior_occupancy_cell_temperature
                    ),
                    interior_occupancy_sdf_temperature=(
                        interior_occupancy_sdf_temperature
                    ),
                )
            else:
                interior_occupancy_loss = torch.zeros(
                    (),
                    dtype=voro_points.dtype,
                    device=voro_points.device,
                )

            loss = surface_loss.mean()
            if use_interior_occupancy_loss:
                loss += interior_occupancy_loss_factor * interior_occupancy_loss
            if interior_count_factor > 0:
                loss += interior_count_factor * interior_count_loss

#            loss = (
#                surface_loss.mean()
#                #+ normal_factor * normal_loss.mean() not using this for now
#                + interior_count_factor * interior_count_loss
#                + interior_occupancy_loss_factor * interior_occupancy_loss
#            )

            loss.backward()
            optimizer.step()

            train.set_postfix(
                surface_loss=f"{surface_loss.mean().item():.5e}",
                #normal_loss=f"{normal_loss.mean().item():.5e}",
                interior_count_loss=f"{interior_count_loss.item():.5e}",
                interior_occupancy_loss=f"{interior_occupancy_loss.item():.5e}",
            )

    voro_points = torch.zeros_like(voro_points)
    voro_points[train_mask] = train_points
    voro_points[~train_mask] = static_points

    result_points = voro_points.contiguous().clone()

    param_state = optimizer.state.get(train_points, {})
    exp_avg_full = torch.zeros_like(result_points)
    exp_avg_sq_full = torch.zeros_like(result_points)
    if "exp_avg" in param_state:
        exp_avg_full[train_mask] = param_state["exp_avg"].detach().to(
            device=result_points.device,
            dtype=result_points.dtype,
        )
    if "exp_avg_sq" in param_state:
        exp_avg_sq_full[train_mask] = param_state["exp_avg_sq"].detach().to(
            device=result_points.device,
            dtype=result_points.dtype,
        )

    step_value = param_state.get("step", 0)
    if torch.is_tensor(step_value):
        step_out = int(step_value.detach().item())
    else:
        step_out = int(step_value)

    optimizer_state_out: VoronoiOptimizerState = {
        "step": step_out,
        "exp_avg": exp_avg_full.contiguous().clone(),
        "exp_avg_sq": exp_avg_sq_full.contiguous().clone(),
    }

    if "max_exp_avg_sq" in param_state:
        max_exp_avg_sq_full = torch.zeros_like(result_points)
        max_exp_avg_sq_full[train_mask] = param_state["max_exp_avg_sq"].detach().to(
            device=result_points.device,
            dtype=result_points.dtype,
        )
        optimizer_state_out["max_exp_avg_sq"] = max_exp_avg_sq_full.contiguous().clone()

    return result_points, optimizer_state_out


def train_voronoi_partitioned(
    interior_voro_points: torch.Tensor,
    exterior_voro_points: torch.Tensor,
    mesh: Meshes,
    normal_factor: float = 0,
    partition_factor: float = 1.0,
    partition_constant: float = 1,
    partition_shift: float = 1e-1,
    partition_sigma: float = 1e-10,
    partition_power: float = 12.0,
    lr: float = 1e-2,
    iteration: int = 10000,
    surface_query_density: float = 1024.0,
):
    """Optimize interior/exterior Voronoi sites with partition-specific losses.

    Args:
        interior_voro_points (torch.Tensor): ``(Ni, 3)`` interior Voronoi sites.
        exterior_voro_points (torch.Tensor): ``(No, 3)`` exterior Voronoi sites.
        mesh (Meshes): Mesh used for sampling surface points.
        normal_factor (float): Weight applied to the normal-alignment loss.
        partition_factor (float): Scalar multiplier applied to the interior and
            exterior partition-specific loss terms.
        partition_constant (float): Shared barrier constant used by both
            interior and exterior partition losses.
        partition_shift (float): Shared SDF threshold magnitude. Interior points
            are penalized heavily near ``-partition_shift`` and exterior points
            near ``+partition_shift``.
        partition_sigma (float): Width parameter controlling spike thickness.
        partition_power (float): Decay sharpness exponent (e.g., 2 or 4).
        lr (float): Adam learning rate.
        iteration (int): Number of optimization steps.
        surface_query_density (float): Surface-query density in points per
            unit area of the normalized mesh.

    Returns:
        torch.Tensor: Updated Voronoi sites in ``[interior; exterior]`` order.
    """
    assert partition_constant > 0.0, "partition_constant must be positive."
    assert partition_shift > 0.0, "partition_shift must be positive."
    assert partition_sigma > 0.0, "partition_sigma must be positive."
    assert partition_power > 0.0, "partition_power must be positive."

    verts = mesh.verts_packed()
    faces = mesh.faces_packed()
    surface_query_count = _surface_query_count_from_density(mesh, surface_query_density)

    interior_train_points = torch.nn.Parameter(interior_voro_points.detach().clone())
    exterior_train_points = torch.nn.Parameter(exterior_voro_points.detach().clone())
    optimizer = optim.Adam([interior_train_points, exterior_train_points], lr=lr)

    with tqdm.trange(iteration) as train:
        for i in train:
            optimizer.zero_grad()
            query_points, query_normal = mesh_sample(mesh, num_samples=surface_query_count)

            voro_points = torch.cat([interior_train_points, exterior_train_points], dim=0)

            with torch.no_grad():
                cell_idx, second_idx = get_voronoi_surface_indices(voro_points, query_points)

            cell_points = voro_points[cell_idx]
            oppo_points = voro_points[second_idx]

            surface_loss = get_voronoi_surface_loss(
                query_points,
                cell_points,
                oppo_points,
            )

            #normal_loss = get_voronoi_normal_loss(
            #   query_normal,
            #   cell_points,
            #   oppo_points,
            #   undirectional=True,
            #

            interior_partition_loss = _partition_exploding_sdf_loss(
                interior_train_points,
                verts,
                faces,
                expect_interior=True,
                partition_constant=partition_constant,
                partition_shift=partition_shift,
                partition_sigma=partition_sigma,
                partition_power=partition_power,
            )
            exterior_partition_loss = _partition_exploding_sdf_loss(
                exterior_train_points,
                verts,
                faces,
                expect_interior=False,
                partition_constant=partition_constant,
                partition_shift=partition_shift,
                partition_sigma=partition_sigma,
                partition_power=partition_power,
            )

            #partition_factor = 0

            loss = (
                surface_loss.mean()
                #+ normal_factor * normal_loss.mean()
                #+ partition_factor * interior_partition_loss
                #+ partition_factor * exterior_partition_loss
            )

            loss.backward()
            optimizer.step()

            train.set_postfix(
                surface_loss=f"{surface_loss.mean().item():.5e}",
                normal_loss=f"{normal_loss.mean().item():.5e}",
                interior_partition_loss=f"{interior_partition_loss.item():.5e}",
                exterior_partition_loss=f"{exterior_partition_loss.item():.5e}",
            )

    voro_points = torch.cat([interior_train_points, exterior_train_points], dim=0)
    return voro_points.contiguous().clone()


def sample_initial_outer_points(
    mesh: Meshes,
    num_samples: int,
    padding: float = 0.1,
    batch_size: int = 8192,
):
    """Sample points outside the mesh to initialize outer Voronoi sites.

    Args:
        mesh (Meshes): Mesh defining the bounding volume.
        num_samples (int): Number of random points to collect.
        padding (float): Uniform padding applied to the sampling AABB.
        batch_size (int): Batch size for rejection sampling.

    Returns:
        torch.Tensor: ``(num_samples, 3)`` outer points.
    """

    verts = mesh.verts_packed()
    faces = mesh.faces_packed()

    bbox_min = verts.min(dim=0).values
    bbox_max = verts.max(dim=0).values
    bbox_extent = bbox_max - bbox_min

    bbox_min = bbox_min - padding * bbox_extent
    bbox_max = bbox_max + padding * bbox_extent

    samples = []
    total = 0

    while total < num_samples:
        batch = torch.rand(batch_size, 3, device=verts.device)
        batch = batch * (bbox_max - bbox_min) + bbox_min
        outside_mask = ~is_inside_mesh(verts, faces, batch)
        if outside_mask.any():
            outside_points = batch[outside_mask]
            samples.append(outside_points)
            total += outside_points.shape[0]

    return torch.cat(samples, dim=0)[:num_samples]


def remove_non_supporting_vor_cell(
    voronoi_points: torch.Tensor,
    inside_mask: torch.Tensor,
    remove_inside: bool = True,
    remove_outside: bool = True,
):
    """Remove Voronoi cells that do not participate in any separating face.

    Args:
        voronoi_points (torch.Tensor): ``(N, 3)`` Voronoi sites.
        inside_mask (torch.Tensor): Boolean mask for inside/outside cells.
        remove_inside (bool): Whether orphaned interior cells should be pruned.
        remove_outside (bool): Whether orphaned exterior cells should be pruned.

    Returns:
        torch.Tensor: Boolean mask of length ``N`` indicating supporting cells.
    """
    vor_arr = voronoi_points.detach().cpu().numpy()
    inm_arr = inside_mask.detach().cpu().numpy()
    to_remove = np.ones_like(inm_arr, dtype=bool)

    vor = Voronoi(vor_arr)

    for pair in vor.ridge_points:
        idx_i, idx_j = pair
        in_i, in_j = inm_arr[idx_i], inm_arr[idx_j]

        if remove_outside is False:
            if not in_i:
                to_remove[idx_i] = False
            if not in_j:
                to_remove[idx_j] = False

        if remove_inside is False:
            if in_i:
                to_remove[idx_i] = False
            if in_j:
                to_remove[idx_j] = False

        if in_i == in_j:
            continue

        to_remove[idx_i] = False
        to_remove[idx_j] = False

    return torch.from_numpy(~to_remove).to(inside_mask)


def compute_mst(points: torch.Tensor) -> np.ndarray:
    """Compute the minimum spanning tree distance matrix for ``points``.

    Args:
        points (torch.Tensor): ``(N, 3)`` array of coordinates.

    Returns:
        np.ndarray: Sparse MST encoded as a CSR matrix.
    """
    dist_condensed = pdist(points.detach().cpu().numpy(), metric="euclidean")  # shape: (N*(N-1)/2,)
    dist_matrix = squareform(dist_condensed)  # (N, N)
    mst = minimum_spanning_tree(dist_matrix)  # csr_matrix, shape: (N, N)

    return mst


def cluster_inside_points(
    points: torch.Tensor,
    inside_mask: torch.Tensor,
    threshold: float,
):
    """Cluster interior points by thresholding the MST edges.

    Args:
        points (torch.Tensor): ``(N, 3)`` Voronoi sites.
        inside_mask (torch.Tensor): Boolean mask selecting interior sites.
        threshold (float): Distance cutoff for pruning MST edges before
            clustering.

    Returns:
        torch.Tensor: Cluster centroids concatenated with all outer points.
    """
    # compute mst
    inside_points = points[inside_mask]
    mst = compute_mst(inside_points)

    # outside
    outer_points = points[~inside_mask]

    mask = mst.data < threshold
    mst.data = mst.data * mask
    mst.eliminate_zeros()
    mst_undirected = mst + mst.T

    n_components, labels = connected_components(csgraph=mst_undirected, directed=False, return_labels=True)
    labels = torch.from_numpy(labels).to(device=points.device, dtype=torch.long)
    labels_expanded = labels[..., None].expand(-1, 3)

    clustered_inner_points = torch.zeros(n_components, 3, dtype=points.dtype, device=points.device)
    clustered_inner_points.scatter_reduce_(
        dim=0,
        index=labels_expanded,
        src=inside_points,
        reduce="mean",  # 关键：这里就支持 'mean'
        include_self=False,  # 起始 out 为 0，不算在 mean 里
    )

    return torch.cat([clustered_inner_points, outer_points], dim=0)


def sample_initial_outer_points_normal_displayment(
    mesh: Meshes,
    num_samples: int = 1024,
    displayment: float = 1.0,
) -> torch.Tensor:
    """Push sampled surface points along normals to obtain outer samples.

    Args:
        mesh (Meshes): Mesh defining the surface.
        num_samples (int): Number of surface samples to draw.
        displayment (float): Offset distance applied along each normal.

    Returns:
        torch.Tensor: Points guaranteed to lie outside the mesh.
    """
    points, normal = mesh_sample(mesh, num_samples)
    points += normal * displayment
    inside_mask = is_inside_mesh(mesh.verts_packed(), mesh.faces_packed(), points)

    return points[~inside_mask].clone()


def sample_initial_outer_points_inverse_sdf(
    mesh: Meshes,
    num_samples: int = 1024,
    sdf_factor: float = 2.0,
    lr: float = 1e-2,
    step: float = 200,
) -> torch.Tensor:
    """Use SDF gradients to march samples outside the mesh.

    Args:
        mesh (Meshes): Mesh whose SDF guides the march.
        num_samples (int): Number of starting samples to draw on the surface.
        sdf_factor (float): Scale applied to the negative inside SDF before
            marching outward.
        lr (float): Learning rate for the ``sdf_step`` optimizer.
        step (int): Number of optimization iterations per direction.

    Returns:
        torch.Tensor: Filtered set of outside samples.
    """
    points, normal = mesh_sample(mesh, num_samples)

    verts = mesh.verts_packed()
    faces = mesh.faces_packed()

    # first push surface samples inward to estimate an interior SDF scale.
    inside_points = sdf_step_minimize_mean_sdf(
        query_points=points,
        verts=verts,
        faces=faces,
        lr=lr,
        step=step,
    )
    target_sdf = -sdf_factor * get_mesh_sdf(verts, faces, inside_points)
    points = sdf_step(
        query_points=points,
        verts=verts,
        faces=faces,
        target_sdf=target_sdf,
        lr=lr,
        step=step,
    )

    inside_mask = is_inside_mesh(verts, faces, points)

    return points[~inside_mask].clone()


def sample_initial_outer_points_sphere(
    mesh: Meshes,
    num_samples: int = 65536,
    radius_factor: float = 3.0,
) -> torch.Tensor:
    """Sample random points inside a bounding sphere and keep exterior ones.

    Args:
        mesh (Meshes): Mesh used to derive the bounding sphere.
        num_samples (int): Number of random directions to sample.
        radius_factor (float): Scalar applied to the mesh's stddev to set the
            sphere radius.

    Returns:
        torch.Tensor: Points outside the mesh.
    """
    verts = mesh.verts_packed()
    faces = mesh.faces_packed()

    certer = verts.mean(dim=0)
    radius = radius_factor * verts.std(dim=0)

    dirs = torch.randn(num_samples, 3, device=verts.device, dtype=verts.dtype)
    dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    u = torch.rand(num_samples, 1, device=verts.device, dtype=verts.dtype)
    r = u.pow(1.0 / 3.0) * radius

    points = dirs * r + certer

    inside_mask = is_inside_mesh(verts, faces, points)

    return points[~inside_mask].clone()


def sample_initial_outer_points_sphere_shell(
    mesh: Meshes,
    num_samples: int = 65536,
    margin: float = 1.05,
) -> torch.Tensor:
    """Sample points on a sphere shell that tightly circumscribes the mesh.

    Args:
        mesh (Meshes): Mesh whose bounding sphere will be used.
        num_samples (int): Number of shell samples to draw.
        margin (float): Radius multiplier controlling how far the shell sits
            from the mesh.

    Returns:
        torch.Tensor: Points outside the mesh.
    """

    verts = mesh.verts_packed()
    faces = mesh.faces_packed()

    center = verts.mean(dim=0)
    offsets = verts - center
    max_radius = offsets.norm(dim=1).max().clamp_min(1e-6)
    radius = float(max_radius * max(margin, 1.0))

    dirs = torch.randn(num_samples, 3, device=verts.device, dtype=verts.dtype)
    dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    points = dirs * radius + center

    inside_mask = is_inside_mesh(verts, faces, points)

    return points[~inside_mask].clone()


def evaluate_voronoi(
    voronoi_points: torch.Tensor,
    inside_mask: torch.Tensor,
):
    """Compute simple statistics describing supporting Voronoi cells.

    Args:
        voronoi_points (torch.Tensor): ``(N, 3)`` sites.
        inside_mask (torch.Tensor): Boolean mask for interior cells.

    Returns:
        dict: Counts and averages for reporting purposes.
    """
    vor_arr = voronoi_points.detach().cpu().numpy()
    inm_arr = inside_mask.detach().cpu().numpy()
    supporting = np.zeros_like(inm_arr, dtype=bool)

    vor = Voronoi(vor_arr)

    num_eff_surface = 0

    for pair in vor.ridge_points:
        idx_i, idx_j = pair
        in_i, in_j = inm_arr[idx_i], inm_arr[idx_j]

        if in_i != in_j:
            supporting[idx_i] = True
            supporting[idx_j] = True

            num_eff_surface += 1

    num_eff_in_cell = (inm_arr * supporting).sum()
    num_eff_out_cell = ((~inm_arr) * supporting).sum()
    num_params = 3 * (num_eff_in_cell + num_eff_out_cell)
    num_avg_surface = num_eff_surface / num_eff_in_cell

    return {
        "num_inner_cell": int(num_eff_in_cell),
        "num_outer_cell": int(num_eff_out_cell),
        "num_params": int(num_params),
        "num_avg_surface_per_inner_cell": float(num_avg_surface),
    }
