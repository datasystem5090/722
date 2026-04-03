# Experiment Runner Design

## Overview

`experiment_runner.py` is a Python utility that runs named experiments against meshes in a dataset and writes per-mesh and per-dataset outputs under `results/`.

The script is intended to run inside the repository container environment. It uses the existing pipeline entry points:

```python
mesh, verts, faces, skeleton = prepare_mesh(dataset=<dataset>, model_name=<mesh_name>, device=device)
result = run_pipeline(
    mesh=mesh,
    verts=verts,
    faces=faces,
    interior_occupancy_points=skeleton,
    **RUN_PIPELINE_KWARGS,
)
```

The implementation must be robust to per-mesh failures. A failure on one mesh must not stop the rest of the dataset.

## Experiment Registry

Experiments are defined in `experiment_runner.py` as a single dictionary keyed by experiment name.

```python
EXPERIMENTS = {
    "example_experiment": {
        "dataset": "toydataset",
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
}
```

Rules:

- The experiment name is the dictionary key. It must not be duplicated inside the value.
- `dataset` is required and must be a non-empty string.
- `pipeline_hyperparameter_args` is required and must be a dictionary.
- `generate_missing_skeletons` is optional. If omitted, its effective value is `True`.

## Allowed Pipeline Arguments

`pipeline_hyperparameter_args` may contain any keyword argument accepted by `run_pipeline(...)` except:

- `mesh`
- `verts`
- `faces`
- `interior_occupancy_points`

Validation rules:

- `interior_voxel_grid_resolution` is required.
- Unknown keys are a configuration error.
- Configuration errors are detected before any experiment begins running.

## Command-Line Interface

Usage:

```bash
./experiment_runner.py <experiment_name> [<experiment_name> ...]
```

Special experiment name:

```text
all
```

If `all` is present in the CLI arguments, the runner executes every configured experiment.

CLI behavior:

- At least one experiment name is required.
- If no experiment names are provided, the script prints usage plus the available experiment names and exits with code `2`.
- If `all` is provided, the runner executes all configured experiments in ascending lexicographic order by experiment name.
- If any requested experiment name is unknown, the script prints all unknown names, prints the available names, and exits with code `2`.
- Duplicate experiment names on the command line are de-duplicated in first-seen order.
- When `all` is not provided, experiments run in the order they are provided on the command line after de-duplication.

Exit codes:

- `0`: all requested experiments finished and no mesh-level errors occurred.
- `1`: at least one requested experiment finished with one or more mesh-level errors.
- `2`: command-line or configuration validation error prevented execution.

## Data Discovery

For each requested experiment, the script scans meshes directly under:

```text
data/<dataset>
```

Supported mesh extensions:

- `.obj`
- `.stl`
- `.ply`
- `.off`

Dataset scan rules:

- Only files directly under `data/<dataset>` are considered.
- Files whose stem contains `skeleton` are ignored.
- `mesh_name` is the file stem without extension.
- Meshes are processed in ascending lexicographic order by `mesh_name`.
- If more than one supported mesh file exists for the same `mesh_name`, that mesh is treated as an error and skipped.

## Device Selection

The runner uses:

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

## Output Layout

All outputs for one experiment live under:

```text
results/<experiment_name>/
```

The full layout is:

```text
results/
  <experiment_name>/
    experiment_params.json
    <dataset>/
      errors.json
      aggregate_metrics.json
      <mesh_name>/
        <dataset>.<mesh_name>.<experiment_name>.mesh.ply
        <dataset>.<mesh_name>.<experiment_name>.mesh.png
        <dataset>.<mesh_name>.<experiment_name>.point_cloud.ply
        <dataset>.<mesh_name>.<experiment_name>.point_cloud.png
        <dataset>.<mesh_name>.<experiment_name>.metrics.json
```

This resolves the directory structure as:

- experiment-level files under `results/<experiment_name>/`
- dataset-level files under `results/<experiment_name>/<dataset>/`
- per-mesh files under `results/<experiment_name>/<dataset>/<mesh_name>/`

## `experiment_params.json`

Before processing any meshes for an experiment, the runner writes:

```text
results/<experiment_name>/experiment_params.json
```

This file contains the effective configuration for the experiment, including defaults applied by the runner:

```json
{
  "experiment_name": "example_experiment",
  "dataset": "toydataset",
  "pipeline_hyperparameter_args": {
    "interior_voxel_grid_resolution": 70,
    "interior_count_factor": 0.0001
  },
  "generate_missing_skeletons": true
}
```

## Per-Mesh Execution

For each discovered mesh:

1. Determine `mesh_name` from the mesh filename stem.
2. Ensure the mesh has an acceptable skeleton state as defined below.
3. Load the mesh and skeleton via `prepare_mesh(...)`.
4. Run `run_pipeline(...)` using the experiment's `pipeline_hyperparameter_args`.
5. Write output artifacts for that mesh.
6. If any step fails, record the error and continue with the next mesh.

## Skeleton Handling

### Accepted Skeleton Filenames

Existing skeleton files are recognized using these stem patterns:

- `<mesh_name>.skeleton`
- `<mesh_name>-skeleton`
- `<mesh_name>_skeleton`

Accepted skeleton extensions:

- `.ply`
- `.obj`

### Canonical Generated Skeleton Filename

When the runner generates a skeleton, it always writes:

```text
data/<dataset>/<mesh_name>.skeleton.ply
```

### Valid Skeleton Definition

A skeleton is considered valid for interior-occupancy supervision only if all of the following are true:

- a recognized skeleton file exists,
- it can be loaded successfully,
- it contains at least one vertex before filtering,
- after normalization and filtering to strictly interior points using mesh SDF, it still contains at least one point.

The SDF sign convention is:

- interior points satisfy `sdf < 0`
- exterior points satisfy `sdf > 0`

The runner must use the `sdf < 0` convention when deciding whether a skeleton contains usable interior points.

### When Skeleton Generation Happens

For each mesh, before the pipeline runs, the runner checks for a valid skeleton.

If no valid skeleton is available and `generate_missing_skeletons` is `True`, the runner attempts to generate one by calling the local skeleton binary directly inside the current container, without launching Docker again.

Equivalent command:

```bash
skel <input_mesh_path> <output_skeleton_path> --format ply
```

`input_mesh_path` is the source mesh file in `data/<dataset>/`.

`output_skeleton_path` is:

```text
data/<dataset>/<mesh_name>.skeleton.ply
```

### When a Missing or Invalid Skeleton Is an Error

Let:

- `loss_factor = pipeline_hyperparameter_args["interior_occupancy_loss_factor"]` if present
- otherwise `loss_factor = run_pipeline`'s default value

Rules:

- If `loss_factor != 0`, a valid skeleton is required.
- If `loss_factor == 0`, a valid skeleton is not required for the run to proceed.

Failure behavior:

- If `loss_factor != 0` and no valid skeleton exists:
  - if `generate_missing_skeletons` is `False`, this mesh is an error.
  - if `generate_missing_skeletons` is `True` and generation fails, this mesh is an error.
  - if `generate_missing_skeletons` is `True` and generation succeeds but the generated skeleton is still invalid, this mesh is an error.
- If `loss_factor == 0` and no valid skeleton exists:
  - the run proceeds with `interior_occupancy_points=None`,
  - a failed generation attempt is treated as a warning, not a mesh error.

## Per-Mesh Output Files

For each successful mesh run, the runner writes these files under:

```text
results/<experiment_name>/<dataset>/<mesh_name>/
```

### Voronoi Mesh

File:

```text
<dataset>.<mesh_name>.<experiment_name>.mesh.ply
```

Contents:

- the `result["voro_mesh"]` mesh

Format:

- ASCII or binary PLY is acceptable
- the implementation should use the simplest reliable export path available from `trimesh`

### Voronoi Mesh Image

File:

```text
<dataset>.<mesh_name>.<experiment_name>.mesh.png
```

Rendering rules:

- white background
- if the mesh file has face or vertex colors, the image must preserve those colors
- otherwise the mesh is colored light gray
- axes hidden
- equal aspect ratio
- fixed camera view with `elev=25` and `azim=45`
- output size `1024x1024`

### Voronoi Point Cloud

File:

```text
<dataset>.<mesh_name>.<experiment_name>.point_cloud.ply
```

Contents:

- the point cloud representation corresponding to `show_voronoi_point_cloud`
- interior Voronoi points colored red
- exterior Voronoi points colored blue
- skeleton points, when present for the run, colored lime green

Format:

- PLY with per-point color

### Voronoi Point Cloud Image

File:

```text
<dataset>.<mesh_name>.<experiment_name>.point_cloud.png
```

Rendering rules:

- white background
- interior points colored red
- exterior points colored blue
- skeleton points, when present for the run, colored lime green
- axes hidden
- equal aspect ratio
- fixed camera view with `elev=25` and `azim=45`
- output size `1024x1024`

### Per-Mesh Metrics

File:

```text
<dataset>.<mesh_name>.<experiment_name>.metrics.json
```

This file contains one flat JSON object with the scalar metrics for that mesh.

Required keys:

```json
{
  "experiment_name": "example_experiment",
  "dataset": "toydataset",
  "mesh_name": "bunny",
  "chamfer": 0.000141,
  "volume_iou": 0.94826,
  "watertight": true,
  "num_interior_points": 123,
  "num_exterior_points": 456,
  "num_interior_occupancy_points": 78,
  "num_triangles_final_mesh": 910,
  "num_vertices_final_mesh": 1112
}
```

Definitions:

- `chamfer`, `volume_iou`, and `watertight` come from `result["metrics"]`
- `num_interior_points` comes from `result["num_interior_points"]`
- `num_exterior_points` comes from `result["num_exterior_points"]`
- `num_interior_occupancy_points` comes from `result["num_interior_occupancy_points"]`
- `num_triangles_final_mesh` is the triangle count of `result["voro_mesh"]`
- `num_vertices_final_mesh` is the vertex count of `result["voro_mesh"]`

## Error Handling

Errors are tracked per dataset in:

```text
results/<experiment_name>/<dataset>/errors.json
```

`errors.json` contains a JSON list of strings. Each failed mesh contributes exactly one string.

Required error string format:

```text
<mesh_name>: <ExceptionType>: <message>
```

Examples:

```json
[
  "bunny: FileNotFoundError: Could not locate dataset directory 'toydataset'.",
  "rod: RuntimeError: run_pipeline requires non-empty interior points for initialization, but none were produced."
]
```

Rules:

- A mesh-level error must not terminate the experiment.
- The runner must continue to the next mesh after recording the error.
- `errors.json` is rewritten from scratch for the current run.
- If there are no mesh-level errors, `errors.json` is still written and contains `[]`.

## Partial Output Cleanup

If a mesh fails:

- no `metrics.json` is written for that mesh,
- the runner should delete any partially written artifacts in that mesh's output directory before recording the error.

The mesh output directory itself may remain present as an empty directory.

## Aggregate Metrics

After all meshes in the dataset have been attempted, the runner writes:

```text
results/<experiment_name>/<dataset>/aggregate_metrics.json
```

This file contains aggregate statistics over successful meshes only.

Required structure:

```json
{
  "experiment_name": "example_experiment",
  "dataset": "toydataset",
  "requested_mesh_count": 12,
  "successful_mesh_count": 10,
  "failed_mesh_count": 2,
  "averages": {
    "chamfer": 0.000201,
    "volume_iou": 0.9321,
    "num_interior_points": 140.3,
    "num_exterior_points": 418.6,
    "num_interior_occupancy_points": 73.9,
    "num_triangles_final_mesh": 850.7,
    "num_vertices_final_mesh": 1012.4,
    "watertight_fraction": 0.9
  }
}
```

Aggregation rules:

- Only successful meshes contribute to `averages`.
- Numeric scalar metrics are summed and divided by `successful_mesh_count`.
- Boolean metrics are converted to `0.0` or `1.0` before averaging.
- Aggregated boolean metrics are stored under the key `<metric_name>_fraction`.
  - Example: per-mesh `watertight` becomes aggregate `watertight_fraction`.

If `successful_mesh_count == 0`:

- `aggregate_metrics.json` is still written,
- `averages` is `{}`,
- counts still reflect the attempted meshes.

## Overwrite and Re-Run Behavior

The runner does not implement resume or skip logic.

Behavior on re-run:

- every requested experiment reprocesses every discovered mesh,
- per-mesh output files for the current run are overwritten,
- `experiment_params.json`, `errors.json`, and `aggregate_metrics.json` are overwritten,
- stale output directories from meshes that are no longer in the dataset are not automatically deleted.

## Logging

The runner should print concise progress to stdout, including:

- experiment start
- current mesh index and mesh name
- skeleton generation attempts
- mesh success
- mesh failure
- dataset summary

The stdout log is informational only. The authoritative machine-readable outputs are the JSON files in `results/`.

## Summary of Required Behavior

- Use an experiment registry dictionary keyed by experiment name.
- Run only the experiment names provided on the command line.
- Process meshes under `data/<dataset>` in sorted order.
- Write outputs under `results/<experiment_name>/<dataset>/<mesh_name>/`.
- Always write `experiment_params.json`, `errors.json`, and `aggregate_metrics.json`.
- Generate missing skeletons in-container when configured to do so.
- Require a valid skeleton only when `interior_occupancy_loss_factor != 0`.
- Continue past per-mesh failures and record them in `errors.json`.
- Aggregate metrics over successful meshes only.
