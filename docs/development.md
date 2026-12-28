# Development

## Environment

```bash
pip install -r requirement.txt   # numpy, scipy, opencv-python, matplotlib, onnxruntime, torch, pytest
pip install onnxruntime-gpu      # optional, instead of onnxruntime
git clone https://github.com/davnords/vggt-mu && export PYTHONPATH=$PWD/vggt-mu/src
```

Or use the image built from `artifacts/Dockerfile` (CI pushes `ghcr.io/mapmindai/easydeepvo:latest` from master).
`python` is the environment above, CPU only, with vggt-mu installed and onnx/onnxsim for the exports;
`/opt/rknn/bin/python` has rknn-toolkit2 for `vggt_rk3588/convert_rknn.py`. Mount the repo; the weights cache to the
second mount:

```bash
docker pull ghcr.io/mapmindai/easydeepvo:latest   # or: docker build -t ghcr.io/mapmindai/easydeepvo -f artifacts/Dockerfile .
alias easydeepvo='docker run --rm -it -u $(id -u):$(id -g) -v $PWD:/work -v $HOME/.cache/torch:/cache/torch ghcr.io/mapmindai/easydeepvo'
easydeepvo python vggt_mu/run_vggt_mu_onnx.py --image-dir data/<sequence>
easydeepvo bash   # a shell for development
```

`vggt_mu/models/vggtmu.onnx` is stored with git-lfs: run `git lfs pull` if it is a pointer file.

## Test data

Put datasets under `data/` (git-ignored). The localization benchmark reads `--data-root` (default `../data`).

## Running

Run scripts from the repo root, e.g. `python vggt_mu/run_vggt_mu_onnx.py ...`. Imports fall back to
script-relative imports, so the script's folder must be the one on `sys.path`, which `python path/to/script.py` does.

## Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q common/tests   # from repo root, numpy only; CI runs it on PRs
```

`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` avoids crashes from unrelated globally installed pytest plugins (for example
ROS `launch_testing`). `salad/` has a pytest suite on synthetic inputs (needs vggt-mu and
`artifacts/salad_requirements.txt`; not in CI):

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q salad/tests
```

So does `vggt_mu_finetune/dataset_create/` (needs `artifacts/vggt_mu_finetune_requirements.txt`; the loader tests are
skipped without vggt-mu; not in CI):

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q vggt_mu_finetune/dataset_create/tests
```

And `vggt_mu_finetune/head_lora/` (same requirements, needs vggt-mu, CPU; not in CI):

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q vggt_mu_finetune/head_lora/tests
```

The rest of `vggt_mu/` has no automated tests: check it by running the scripts.

The day-to-night API tests inject an editor and run without model weights or CUDA; install the HTTP/Pillow/test
dependencies listed in `tools/day_to_night/requirements.txt`, then run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tools/day_to_night/tests common/tests
```

Deployment and GPU checks: [day_to_night_deployment.md](day_to_night_deployment.md).

## Style

- `black` with `line-length = 120`, `skip-string-normalization = true` (`pyproject.toml`).
- Logging through `common.logging_utils.get_logger(__name__)`; `configure_logging()` only in `__main__`.
- Keep the `try: relative import / except ImportError: absolute import` pattern so files run as scripts and as
  package modules.
- Name pose variables with their direction (`_c2w`, `_w2c`).

## Known gaps

- No packaging (`setup.py` / `[project]` table); modules are run as scripts.
- vggt-mu is not pip-installable here; it goes on `PYTHONPATH`.
