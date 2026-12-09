# Install

Ember is a Mojo package in the `ember/` folder of the repository. It has no build step:
your program imports it from the repository root with `-I .`.

## Requirements

- **Mojo 1.2.0.** `pyproject.toml` pins this version. Other versions are not tested, and
  Mojo still changes between releases.
- **Linux or macOS.** Mojo does not run directly on Windows. On Windows, use WSL 2 with
  Ubuntu.
- **[uv](https://docs.astral.sh/uv/)** to install Mojo and the Python packages.
- **Python packages:** NumPy for `Tensor.from_numpy`, and PyTorch for the tests and for the
  comparison scripts. `uv sync` installs all of them.

## Steps

```sh
git clone https://github.com/nico-byte/mojo-torch.git
cd mojo-torch
uv sync          # Mojo, NumPy, PyTorch and the dev tools
make test        # compare Ember with PyTorch
```

`make test` must end with `ALL TEST FUNCTIONS PASSED`.

## Use Ember from your own program

Put your file in the repository, or give the path to the repository with `-I`:

```sh
uv run mojo run -I . my_program.mojo
uv run mojo run -I /path/to/mojo-torch my_program.mojo
```

## Make targets

| Target            | What it does                                                    |
| ----------------- | --------------------------------------------------------------- |
| `make test`       | Run all tests. They compare results with PyTorch.               |
| `make run`        | Time a 1024 x 1024 matmul against NumPy and PyTorch.            |
| `make bench`      | Run the GFLOP/s sweep and write `benchmark_results.svg`.        |
| `make mnist-data` | Download MNIST (about 11 MB) into `data/mnist/`.                |
| `make mnist`      | Train the MNIST network.                                        |
| `make sd19-data`  | Download NIST SD19 (about 1 GB) and sample 128 x 128 digits.    |
| `make sd19`       | Train the SD19 network.                                         |
| `make format`     | Format the Mojo and Python files.                               |
| `make docs`       | Build this site into `site/`.                                   |
| `make docs-serve` | Serve this site at http://127.0.0.1:8000 and rebuild on change. |
