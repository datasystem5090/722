Good code entrypoints for code understanding:
run_pipeline in src/pipeline_steps.
experiment runner docs

Start container:
sudo docker run --rm -it     --name cmpt764-dev     --gpus all     -p 127.0.0.1:8888:8888     -v "$PWD:/workspace"     -w /workspace     cmpt764:rtx5090    bash

Once inside the container, launch Jupyter:
jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root
