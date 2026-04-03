#!/usr/bin/env bash
set -euo pipefail

cd /home/data/School/CvxNet
source .venv/bin/activate

export PYTHONPATH=/home/data/School/CvxNet
export CUDA_VISIBLE_DEVICES=0
export TF_CUDA_COMPUTE_CAPABILITIES=9.0
export LD_LIBRARY_PATH="$(python - <<'PY'
import site
import glob
import os
sp = site.getsitepackages()[0]
print(':'.join(glob.glob(os.path.join(sp, 'nvidia', '*', 'lib'))))
PY
):${LD_LIBRARY_PATH:-}"

python tensorflow_graphics/projects/cvxnet/train.py \
  --model=multiconvex_overfit \
  --dataset=mesh \
  --mesh_path=/home/data/School/CvxNet/data/meshes/african_head.obj \
  --train_dir=/tmp/cvxnet/models/overfit_african_head_gpu \
  --sample_bbx=4096 \
  --sample_surf=4096 \
  --batch_size=1 \
  --max_steps=10000

python tensorflow_graphics/projects/cvxnet/eval.py \
  --model=multiconvex_overfit \
  --dataset=mesh \
  --mesh_path=/home/data/School/CvxNet/data/meshes/african_head.obj \
  --train_dir=/tmp/cvxnet/models/overfit_african_head_gpu \
  --batch_size=1 \
  --extract_mesh \
  --eval_once

echo "Done."
echo "Extracted mesh:"
echo "/tmp/cvxnet/models/overfit_african_head_gpu/eval/meshes/all/african_head.obj.obj"
