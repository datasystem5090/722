# CvxNet Overfit Session Handoff (Detailed)

## User Goal
Modify `tensorflow_graphics/projects/cvxnet` to support **single-mesh overfitting**:
- Train CvxNet directly on one 3D mesh.
- Sample points from the mesh and optimize occupancy fit.
- **No latent inference from mesh/image/depth encoder.**
- Keep workflow close to existing CvxNet code and losses.

## Collaboration Constraint Used
Work was done in MR-style increments:
- One small change at a time.
- Stop between changes for user approval.

---

## Final Code Changes Made

### 1) New single-mesh dataset mode
File: `tensorflow_graphics/projects/cvxnet/lib/datasets.py`

Added dataset `mesh(split, args)` and registered it in `dataset_dict`.

Behavior:
- Requires `--mesh_path`.
- Loads mesh via `trimesh`.
- Normalizes mesh into centered unit-ish scale.
- Samples:
  - bbox points: uniform in `[-0.55, 0.55]^3`, labels by `mesh.contains`.
  - surface points: from `trimesh.sample.sample_surface`, labels = 1.
- Returns keys compatible with existing pipeline:
  - `image`, `depth` (dummy zeros for compatibility)
  - `point`, `point_label`, `name`
- Uses `tf.data.Dataset.from_generator` with fixed shapes.

Important fix made later:
- Replaced a callback that returned dict with a proper generator yielding dicts (`yield`) to satisfy TF structure expectations.

Important naming fix for eval stats:
- `name` changed to `"all-<basename>"` so `utils.update_stats` can map class key `all`.

---

### 2) Flags update
File: `tensorflow_graphics/projects/cvxnet/lib/utils.py`

Added:
- `--mesh_path` for `--dataset=mesh`.

Adjusted required flag logic:
- Removed global `flags.mark_flag_as_required("data_dir")`.
- Added explicit check inside `shapenet()` that `--data_dir` must be set when using `--dataset=shapenet`.

---

### 3) Overfit model added (kept close to MultiConvexNet)
File: `tensorflow_graphics/projects/cvxnet/lib/models.py`

Added model class:
- `OverfitMultiConvexNet(MultiConvexNet)`
- registered as `"multiconvex_overfit"` in `model_dict`.

Design (after iteration with user):
- Reuses `MultiConvexNet` decode/loss pipeline.
- Reuses same `Decoder` (`beta_decoder`).
- No encoder inference from input.
- `encode()` uses a **fixed constant code** (`tf.zeros([1, latent_size])`) tiled per batch.
- This gives: no trainable latent variable, no latent inference, but trainable decoder/shape params via backprop.

---

### 4) TF1/Keras update-op compatibility fix
File: `tensorflow_graphics/projects/cvxnet/lib/models.py`

In training branch of `compute_loss`:
- Replaced `self.updates` with `tf.get_collection(tf.GraphKeys.UPDATE_OPS)`.

Also added requested TODO/comment with old line commented:
- `# TODO: Revisit Keras/TF1 update-op handling across supported versions.`
- `# update_ops = self.updates`

---

### 5) Marching cubes compatibility fix
File: `tensorflow_graphics/projects/cvxnet/lib/utils.py`

`skimage.measure.marching_cubes_lewiner` is absent in newer `scikit-image`.
Added fallback:
- if `marching_cubes_lewiner` exists, use it
- else use `measure.marching_cubes`

---

### 6) Decoder initializer workaround for RTX 5090 path
File: `tensorflow_graphics/projects/cvxnet/lib/models.py`

To avoid crash path during Keras stateless random init on Blackwell:
- Dense layers in `Decoder` now specify
  - `kernel_initializer=tf.compat.v1.glorot_uniform_initializer()`

Added requested TODO + old code commented nearby:
- includes previous Dense construction lines commented out.

---

### 7) README updates
File: `tensorflow_graphics/projects/cvxnet/README.md`

Added sections/commands for:
- single-mesh overfit training (`--model=multiconvex_overfit --dataset=mesh --mesh_path ...`)
- single-mesh eval/mesh extraction (`--extract_mesh --eval_once`)

---

### 8) Convenience script added
File: `run_cvxnet_mesh_gpu.sh`

Script does:
- activate `.venv`
- set `PYTHONPATH`
- set `CUDA_VISIBLE_DEVICES=0`
- set `LD_LIBRARY_PATH` from pip NVIDIA wheel libs
- set `TF_CUDA_COMPUTE_CAPABILITIES=9.0` (later workaround attempt)
- run train (10k steps)
- run eval + extract mesh

---

## Commands Run and Outcomes

## Working (CPU) training and extraction
Training succeeded on CPU with:
- `--model=multiconvex_overfit --dataset=mesh --mesh_path=data/meshes/african_head.obj`
- checkpoints at step 0 and step 50 (smoke), also step 180 (about 1-minute run)

Output checkpoint dir example:
- `/tmp/cvxnet/models/overfit_african_head_1min`

Extracted mesh present at:
- `/tmp/cvxnet/models/overfit_african_head_1min/eval/meshes/all/african_head.obj.obj`

(Also one earlier duplicate path from prior naming attempt existed.)

## GPU investigation summary
Observed progression:
1. Initially TensorFlow couldn’t load CUDA libs in venv.
2. Installed `tensorflow[and-cuda]==2.20.0`; GPU detected but training crashed with:
   - `CUDA_ERROR_INVALID_PTX`
   - `LLVM ERROR: PTX version 8.5 does not support target 'sm_120'`
3. Switched to `tf-nightly[and-cuda]` (`2.22.0.dev...`) in venv.
4. In Codex tool sandbox GPU is inaccessible (environment restriction), but on host shell user confirmed GPU visible.
5. User still hit same PTX 8.5 vs `sm_120` crash when running real job on host.
6. `TF_CUDA_COMPUTE_CAPABILITIES=9.0` workaround did not resolve that crash.

Interpretation:
- This is a **toolchain/runtime support mismatch for Blackwell (RTX 5090)** in current TF build path, not core CvxNet logic.

---

## NGC/Docker option discussed
User asked for option 2 (NVIDIA container path).
Given advice:
- use NGC TensorFlow container tags like `25.02-tf2-py3`.
- `26.01-tf2-py3` was not found.
- login via NGC account + API key (`docker login nvcr.io`, username `$oauthtoken`).

One-liner provided to run train + extract inside container with repo mounted:
- writes outputs to host path via volume mount.

---

## Current Repository State to Keep
Modified tracked files:
- `tensorflow_graphics/projects/cvxnet/README.md`
- `tensorflow_graphics/projects/cvxnet/lib/datasets.py`
- `tensorflow_graphics/projects/cvxnet/lib/models.py`
- `tensorflow_graphics/projects/cvxnet/lib/utils.py`

New script:
- `run_cvxnet_mesh_gpu.sh`

Untracked unrelated/local artifacts present (do not auto-revert):
- `.venv/`, `data/`, `tensorflow_graphics/projects/cvxnet/build/`, etc.

---

## Recommended Next Step For Future Codex Instance
1. Keep current code changes.
2. Prioritize getting GPU run through NGC TensorFlow container on host (outside codex sandbox).
3. If NGC still fails with PTX mismatch, test newer NGC tag/release note matching Blackwell support.
4. If immediate progress needed, continue CPU training path (already validated end-to-end).

---

## Quick Resume Commands (Host)

CPU (known to work):
```bash
cd /home/data/School/CvxNet
source .venv/bin/activate
CUDA_VISIBLE_DEVICES="" ./run_cvxnet_mesh_gpu.sh
```

GPU via script (currently may still fail with PTX mismatch on host):
```bash
cd /home/data/School/CvxNet
./run_cvxnet_mesh_gpu.sh
```

NGC container approach (recommended for Blackwell compatibility testing):
```bash
docker login nvcr.io
# username: $oauthtoken
# password: <NGC API key>

docker pull nvcr.io/nvidia/tensorflow:25.02-tf2-py3

docker run --rm -it --gpus all \
  -v /home/data/School/CvxNet:/workspace/CvxNet \
  -w /workspace/CvxNet \
  nvcr.io/nvidia/tensorflow:25.02-tf2-py3 \
  bash -lc 'set -euo pipefail; export PYTHONPATH=/workspace/CvxNet; python tensorflow_graphics/projects/cvxnet/train.py --model=multiconvex_overfit --dataset=mesh --mesh_path=/workspace/CvxNet/data/meshes/african_head.obj --train_dir=/workspace/CvxNet/tmp_ngc/overfit_african_head_gpu --sample_bbx=4096 --sample_surf=4096 --batch_size=1 --max_steps=10000; python tensorflow_graphics/projects/cvxnet/eval.py --model=multiconvex_overfit --dataset=mesh --mesh_path=/workspace/CvxNet/data/meshes/african_head.obj --train_dir=/workspace/CvxNet/tmp_ngc/overfit_african_head_gpu --batch_size=1 --extract_mesh --eval_once'
```

Expected extracted mesh path (container run):
- `/home/data/School/CvxNet/tmp_ngc/overfit_african_head_gpu/eval/meshes/all/african_head.obj.obj`
