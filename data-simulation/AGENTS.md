# Repository Guidelines

## Project Structure & Module Organization
Core training pipelines live in `train_misr.py` and `train_simulator.py`; both expose Cyclopts CLIs for MISR training and simulator pretraining. Model definitions and reusable modules reside in `simulator_models.py`. CLI helpers for visualization live in `generate_sample.py`. Datasets, cached splits, and YAML split definitions are under `data/`, while archived experiment runs default to `experiment_logs/`. Reusable experiment wrappers stay in `run_experiments/run_experiments`. Quick regression checks live in `tests.py`.

## Environment & Data Prep
Use Python 3.10+ with CUDA-capable PyTorch if you plan to train. Install dependencies from `requirements.txt` after activating a virtualenv. Place the PROBA-V NIR dataset at `data/proba_v` and keep the provided split YAML files unchanged to reproduce published splits. Cached tensors are written beside the dataset; wipe the `*_cache` directories only when regenerating data. Configure MLflow access if you need remote tracking; otherwise the scripts fall back to local filesystem logging.

## Build, Test, and Development Commands
- `python -m venv venv && source venv/bin/activate` — create and enter a local virtual environment.
- `pip install -r requirements.txt` — install Lightning, sr_base, and supporting libs.
- `python -m pytest tests.py` — run simulator regression tests (GPU optional).
- `python train_simulator.py --run-name debug --model-kind variational_unet --epochs 5` — short simulator sanity run with filesystem logging.
- `python train_misr.py --run-name misr-debug --data deepsim --simulator-ckpt <ckpt_uri>` — train MISR using a previously trained simulator.

## Coding Style & Naming Conventions
Follow standard Python 4-space indentation with type hints for public functions. Format code with `python -m black .` (line length 120) and keep imports sorted via `python -m isort .`. Module and file names stay in `snake_case`; class names use `PascalCase`. Maintain docstrings for public entry points, and prefer explicit configuration constants over magic numbers.

## Testing Guidelines
Add `pytest`-style functions in files named `test_*.py`; place quick-start tests next to the code when practical, otherwise extend `tests.py`. Seed random modules or assert tolerances when using stochastic layers. Run `python -m pytest` before pushing; keep runtime under 2 minutes by using small batches or overriding epochs.

## Commit & Pull Request Guidelines
Use imperative, present-tense commit subjects under ~60 characters (e.g., `Add batch norm to simulator blocks`). Group related changes and mention scripts or configs touched in the body. For pull requests, include: purpose summary, datasets or checkpoints required, commands executed, and sample output metrics or screenshots from MLflow if available. Link related issues and flag breaking changes explicitly.
