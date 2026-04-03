# CGAL skeleton runner

Build the shared RTX image first:

```bash
./build-container.sh
```

That uses [`env/env.dockerfile`](../env/env.dockerfile) and installs the
compiled binary at `/usr/local/bin/skel` inside `cmpt764:rtx5090`.

Run it against a mesh in the current directory:

```bash
./skel-container.sh run input_mesh.obj
```

That defaults to a `.ply` skeleton output unless you explicitly request a
different format or use an output filename ending in `.obj`.

Run it over every matching file in a directory:

```bash
./skel-container.sh batch ./meshes '.*\.(obj|stl|off|ply)$'
```

That regex is matched against filenames in the target directory, and each
matching mesh gets its own `.ply` skeleton output written beside it.

Open a shell inside the container:

```bash
./skel-container.sh shell
```

Inside the shell, the compiled binary is available at `$SKEL_BIN`.
The repo is mounted at `/workspace`, and the current host directory is mounted
at `/work`.
