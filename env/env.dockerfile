ARG CUDA_IMAGE_TAG=12.8.1-cudnn-devel-ubuntu24.04
FROM docker.io/nvidia/cuda:${CUDA_IMAGE_TAG}
WORKDIR /
ENV TZ=America/Vancouver
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ >/etc/timezone
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        git curl wget make binutils nano unzip ca-certificates build-essential pkg-config \
        cmake libcgal-dev libboost-all-dev libeigen3-dev \
        libgl1 libglx-mesa0 libglu1-mesa libglib2.0-0 && \
        update-ca-certificates && rm -rf /var/lib/apt/lists/* 
COPY ./skeletonization/skel.cpp ./skeletonization/CMakeLists.txt /tmp/skeletonization/
RUN /usr/bin/cmake \
        -S /tmp/skeletonization \
        -B /tmp/skeletonization/build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_COMPILER=/usr/bin/c++ \
        -DCGAL_DIR=/usr/lib/x86_64-linux-gnu/cmake/CGAL \
        -DCMAKE_PREFIX_PATH="/usr;/usr/lib/x86_64-linux-gnu/cmake" \
        -DGMP_INCLUDE_DIR=/usr/include \
        -DGMP_LIBRARIES=/usr/lib/x86_64-linux-gnu/libgmp.so \
        -DMPFR_INCLUDE_DIR=/usr/include \
        -DMPFR_LIBRARIES=/usr/lib/x86_64-linux-gnu/libmpfr.so && \
    /usr/bin/cmake --build /tmp/skeletonization/build --config Release -j"$(nproc)" && \
    cp /tmp/skeletonization/build/skel /usr/local/bin/skel && \
    rm -rf /tmp/skeletonization
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh && \
    chmod +x /Miniconda3-latest-Linux-x86_64.sh && \
    /Miniconda3-latest-Linux-x86_64.sh -b -p /miniconda3 && \
    rm -rf /Miniconda3-latest-Linux-x86_64.sh && \
    /miniconda3/bin/conda init bash && /miniconda3/bin/conda config --set auto_activate_base false && \
    chmod -R 777 /miniconda3
WORKDIR /
ARG TORCH_CUDA_ARCH_LIST="12.0+PTX"
ARG INSTALL_CONDA_CUDA_TOOLKIT=0
ARG KAOLIN_BUILD_FROM_SOURCE=0
ARG MAX_JOBS=16
ENV ENV_FOLDER=/env \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    INSTALL_CONDA_CUDA_TOOLKIT=${INSTALL_CONDA_CUDA_TOOLKIT} \
    KAOLIN_BUILD_FROM_SOURCE=${KAOLIN_BUILD_FROM_SOURCE} \
    MAX_JOBS=${MAX_JOBS}
SHELL ["/bin/bash", "-c"] 
COPY ./env/install_env.sh /root/install_env.sh
RUN export PATH="/miniconda3/bin:$PATH" && \
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main && \
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r && \
    bash /root/install_env.sh && \
    rm -rf /root/.cache/*
ENV SHELL=/bin/bash \
    PATH=/miniconda3/envs/cmpt464proj/bin:/miniconda3/bin:$PATH \
    CONDA_PREFIX=/miniconda3/envs/cmpt464proj \
    CUDA_HOME=/usr/local/cuda \
    CUDA_PATH=/usr/local/cuda \
    LD_LIBRARY_PATH=/miniconda3/envs/cmpt464proj/lib:/usr/local/cuda/lib64:/usr/local/cuda/targets/x86_64-linux/lib \
    LIBRARY_PATH=/miniconda3/envs/cmpt464proj/lib:/usr/local/cuda/lib64:/usr/local/cuda/targets/x86_64-linux/lib \
    CPATH=/usr/local/cuda/include
