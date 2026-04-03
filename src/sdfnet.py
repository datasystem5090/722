import kaolin.ops.conversions as kconv
import numpy as np
import torch
import torch.nn as nn
from pytorch3d.structures import Meshes
from torch.utils.data import DataLoader, TensorDataset
from tqdm import trange


class SDFMLP(nn.Module):
    """Simple coordinate-based MLP that predicts signed distances."""

    def __init__(self, hidden_dim=256, num_layers=4):
        """Initialize the multi-layer perceptron.

        Args:
            hidden_dim (int): Width of each hidden layer.
            num_layers (int): Number of hidden layers before the final head.
        """
        super().__init__()
        layers = []
        in_dim = 3
        for i in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        """Evaluate the network on 3D coordinates.

        Args:
            x (torch.Tensor): ``(N, 3)`` batch of points.

        Returns:
            torch.Tensor: ``(N,)`` signed distances.
        """
        # x: (N, 3)
        return self.net(x).squeeze(-1)  # (N,)


def eikonal_loss(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Penalize deviations from unit-length gradients.

    Args:
        model (nn.Module): SDF network whose gradient should be unit norm.
        x (torch.Tensor): ``(B, 3)`` sample points with ``requires_grad=True``.

    Returns:
        torch.Tensor: Scalar Eikonal loss.
    """
    x.requires_grad_(True)
    sdf_pred = model(x)  # (B,)

    grad_outputs = torch.ones_like(sdf_pred)
    grads = torch.autograd.grad(
        outputs=sdf_pred,
        inputs=x,
        grad_outputs=grad_outputs,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[
        0
    ]  # (B, 3)

    grad_norm = grads.norm(2, dim=-1)  # (B,)
    return ((grad_norm - 1.0) ** 2).mean()


def train_sdf_and_extract_mesh(
    npz_path: str,
    grid_res: int = 256,
    num_epochs: int = 1000,
    batch_size: int = 8192,
    lr: float = 1e-3,
    device: str = "cpu",
    eikonal_weight: float = 0.05,
    eikonal_band: float = 0.2,
):
    """Train an implicit SDF on NPZ samples and extract a mesh via FlexiCubes.

    Args:
        npz_path (str): Path to the dataset containing SDF samples.
        grid_res (int): Resolution of the marching grid used for extraction.
        num_epochs (int): Number of training epochs.
        batch_size (int): Mini-batch size for SGD.
        lr (float): Adam learning rate.
        device (str): Target device string understood by torch.
        eikonal_weight (float): Weight applied to the Eikonal regularizer.
        eikonal_band (float): Signed-distance band used to choose samples for
            the regularizer.

    Returns:
        Meshes: Extracted PyTorch3D mesh reconstructed from the trained model.
    """

    data = np.load(npz_path)
    sdf_points = data["sdf_points"].astype(np.float32)  # (N, 3), in [-1, 1]
    sdf_values = data["sdf_values"].astype(np.float32)  # (N,)
    centroid = data["centroid"].astype(np.float32)  # (3,)
    scale = float(np.array(data["scale"]).reshape(()))  # scalar

    # 转 torch
    pts = torch.from_numpy(sdf_points).to(device)
    sdf = torch.from_numpy(sdf_values).to(device)

    dataset = TensorDataset(pts, sdf)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    model = SDFMLP(hidden_dim=128, num_layers=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mse_loss = nn.MSELoss()

    model.train()
    with trange(num_epochs, ascii=True) as train:
        for epoch in train:
            running_loss = 0.0
            running_mse = 0.0
            running_eik = 0.0
            num_batches = 0

            for x, y in dataloader:

                optimizer.zero_grad()

                pred = model(x)
                l_mse = mse_loss(pred, y)

                if eikonal_weight > 0.0:
                    with torch.no_grad():
                        mask = y.abs() < eikonal_band
                    if mask.any():
                        x_band = x[mask]
                        if x_band.shape[0] > 4096:
                            idx = torch.randperm(x_band.shape[0], device=device)[:4096]
                            x_band = x_band[idx]
                        x_band = x_band.detach().clone()
                        l_eik = eikonal_loss(model, x_band)
                    else:
                        l_eik = torch.zeros((), device=device)
                else:
                    l_eik = torch.zeros((), device=device)

                loss = l_mse + eikonal_weight * l_eik
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                running_mse += l_mse.item()
                running_eik += l_eik.item()
                num_batches += 1

            train.set_postfix(
                loss=f"{running_loss / num_batches:.5e}",
                mse=f"{running_mse / num_batches:.5e}",
                eik=f"{running_eik / num_batches:.5e}",
            )

    model.eval()

    flexicubes = kconv.FlexiCubes(device=device)
    vertices_grid, cube_idx = flexicubes.construct_voxel_grid(grid_res)
    vertices_grid = vertices_grid.to(device)
    cube_idx = cube_idx.to(device)

    sdf_coords = vertices_grid * 2.0  # (num_vertices, 3)

    with torch.no_grad():
        scalar_field_list = []
        chunk = 1_000_000
        num_verts = sdf_coords.shape[0]
        for start in range(0, num_verts, chunk):
            end = min(start + chunk, num_verts)
            scalar_field_list.append(model(sdf_coords[start:end]))
        scalar_field = torch.cat(scalar_field_list, dim=0)  # (num_vertices,)

    verts, faces, _ = flexicubes(
        voxelgrid_vertices=vertices_grid,
        scalar_field=scalar_field,
        cube_idx=cube_idx,
        resolution=grid_res,
        training=False,
        output_tetmesh=False,
        grad_func=None,
    )

    # verts: (V, 3) in [-0.5, 0.5] grid coords
    verts = verts.to(device)
    faces = faces.to(device)

    # verts  [-0.5, 0.5] -> [-1, 1] -> original
    verts_norm = verts * 2.0  # [-1, 1]
    centroid_t = torch.from_numpy(centroid).to(device)  # (3,)
    verts_world = verts_norm * scale + centroid_t

    mesh_pt3d = Meshes(verts=[verts_world], faces=[faces])

    return mesh_pt3d
