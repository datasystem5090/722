# exit when any command fails
set -euo pipefail

# # make sure submodules are updated
# git submodule update --init --recursive

env_name=cmpt464proj
echo "${ENV_FOLDER:-}"

# decide software version
: "${INSTALLED_PYTHON_VERSION:=3.11}"
: "${INSTALLED_CUDA_VERSION:=12.8.0}"
: "${INSTALLED_CUDA_ABBREV:=cu128}"
: "${INSTALLED_GCC_VERSION:=11.2.0}"
: "${INSTALLED_PYTORCH_VERSION:=2.7.1}"
: "${INSTALLED_TORCHVISION_VERSION:=0.22.1}"
: "${INSTALLED_TORCHAUDIO_VERSION:=2.7.1}"
: "${TORCH_CUDA_ARCH_LIST:=12.0+PTX}"
: "${MAX_JOBS:=16}"
: "${INSTALL_CONDA_CUDA_TOOLKIT:=0}"
: "${KAOLIN_BUILD_FROM_SOURCE:=0}"
export TORCH_CUDA_ARCH_LIST
export MAX_JOBS

# create env, install gcc cuda and openblas
conda create --name $env_name --yes python=${INSTALLED_PYTHON_VERSION}
eval "$(conda shell.bash hook)"
conda activate $env_name

conda install -y -c conda-forge gxx=${INSTALLED_GCC_VERSION}
if [[ "${INSTALL_CONDA_CUDA_TOOLKIT}" == "1" ]]; then
    conda install -y -c "nvidia/label/cuda-${INSTALLED_CUDA_VERSION}" cuda-toolkit=${INSTALLED_CUDA_VERSION}
fi

conda deactivate
conda activate ${env_name}

conda_home="$(conda info | grep "active env location : " | cut -d ":" -f2-)"
conda_home="${conda_home#"${conda_home%%[![:space:]]*}"}"

export AM_I_DOCKER=1
export BUILD_WITH_CUDA=1
if [[ -x "$conda_home/bin/gcc" ]]; then
    export CUDA_HOST_COMPILER="$conda_home/bin/gcc"
fi
if [[ -d "/usr/local/cuda" ]]; then
    export CUDA_PATH="/usr/local/cuda"
else
    export CUDA_PATH="$conda_home"
fi
export CUDA_HOME=$CUDA_PATH
export FORCE_CUDA=1
if [[ -n "${REPO_MNT:-}" ]]; then
    export PYTHONPATH="${REPO_MNT}:${PYTHONPATH:-}"
fi
export PATH="$CUDA_HOME/bin:$PATH"

cuda_lib_paths=()
if [[ -d "$CUDA_HOME/lib64" ]]; then
    cuda_lib_paths+=("$CUDA_HOME/lib64")
fi
if [[ -d "$CUDA_HOME/targets/x86_64-linux/lib" ]]; then
    cuda_lib_paths+=("$CUDA_HOME/targets/x86_64-linux/lib")
fi

for lib_path in "${cuda_lib_paths[@]}"; do
    export LD_LIBRARY_PATH="$lib_path:${LD_LIBRARY_PATH:-}"
    export LIBRARY_PATH="$lib_path:${LIBRARY_PATH:-}"
done

if [[ -d "$CUDA_HOME/include" ]]; then
    export CPATH="$CUDA_HOME/include:${CPATH:-}"
fi

# KeOps links with the conda compiler toolchain; mirror NVRTC libs into conda/lib
# so `-lnvrtc` is always resolvable by the linker.
mkdir -p "$conda_home/lib"
shopt -s nullglob
for lib_path in "${cuda_lib_paths[@]}"; do
    for src in "$lib_path"/libnvrtc.so* "$lib_path"/libnvrtc-builtins.so*; do
        base="$(basename "$src")"
        ln -sf "$src" "$conda_home/lib/$base"
        if [[ "$base" == libnvrtc.so.* ]] && [[ ! -e "$conda_home/lib/libnvrtc.so" ]]; then
            ln -sf "$src" "$conda_home/lib/libnvrtc.so"
        fi
    done
done
shopt -u nullglob

echo ${conda_home}

which python
which pip
which nvcc

pip install --upgrade pip setuptools wheel ninja

# Pytorch
pip install torch==${INSTALLED_PYTORCH_VERSION} torchvision==${INSTALLED_TORCHVISION_VERSION} torchaudio==${INSTALLED_TORCHAUDIO_VERSION} --index-url https://download.pytorch.org/whl/${INSTALLED_CUDA_ABBREV}

# pytorch3d
# Use main for better compatibility with newer PyTorch/CUDA combos.
pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git"

# kaolin
if [[ "${KAOLIN_BUILD_FROM_SOURCE}" == "1" ]]; then
    pip install --no-build-isolation "git+https://github.com/NVIDIAGameWorks/kaolin.git@v0.18.0"
else
    pip install kaolin==0.18.0 -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-${INSTALLED_PYTORCH_VERSION}_${INSTALLED_CUDA_ABBREV}.html
fi

# normal packages (include notebook + shared_files deps)
pip install ipykernel==6.29.0 black tqdm matplotlib numpy scipy scikit-learn \
    "trimesh==4.9.0" open3d pykeops jupyterlab notebook arrgh \
    manifold3d

conda clean -afy
rm -rf ~/.cache/pip /tmp/*
