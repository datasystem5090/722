# RTX 5090 Docker Build

Use this when running on GeForce RTX 5090 (compute capability 12.0 / `sm_120`).

## Host prerequisites

- NVIDIA Linux driver `>= 570.26` (CUDA 12.8 minimum driver line).
- Docker with NVIDIA Container Toolkit configured (`--gpus all` works).

## Build image

```bash
./build-container.sh \
  --build-arg CUDA_IMAGE_TAG=12.8.1-cudnn-devel-ubuntu24.04 \
  --build-arg TORCH_CUDA_ARCH_LIST="12.0+PTX"
```

If you hit `no kernel image is available` from Kaolin ops, rebuild with Kaolin from source:

```bash
./build-container.sh \
  --build-arg CUDA_IMAGE_TAG=12.8.1-cudnn-devel-ubuntu24.04 \
  --build-arg TORCH_CUDA_ARCH_LIST="12.0+PTX" \
  --build-arg KAOLIN_BUILD_FROM_SOURCE=1
```

## Run container

```bash
docker run --rm -it \
  --gpus all \
  -v "$PWD:/workspace" \
  -w /workspace \
  cmpt764:rtx5090 \
  bash
```

This image also includes the `skeletonization` CGAL toolchain and a prebuilt
`/usr/local/bin/skel` binary, so the main Voronoi container can run the
skeletonization tool directly.

## Verify CUDA inside container

```bash
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("torch cuda runtime:", torch.version.cuda)
print("device:", torch.cuda.get_device_name(0))
print("capability:", torch.cuda.get_device_capability(0))
x = torch.randn(1024, 1024, device="cuda")
y = x @ x
print("matmul ok, norm:", y.norm().item())
PY
```

## Verify KeOps/NVRTC linker path

```bash
python - <<'PY'
import ctypes
ctypes.CDLL("libnvrtc.so")
print("libnvrtc.so load: OK")
PY
```
