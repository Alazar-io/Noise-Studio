# Contributing to Noise Studio

Thank you for your interest in contributing to **Noise Studio** (`noise-studio`)!

## Development Setup

```bash
git clone https://github.com/Alazar-io/Noise-Studio.git
cd Noise-Studio
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

If you plan to test ML framework integrations:

```bash
pip install -e ".[dev,all]"
```

## Running Checks

Before submitting a pull request, run the test suite, linter, and type checker:

```bash
pytest
ruff check src tests
mypy src/noise_studio
```

## Engineering Guidelines

1. **Core independence**: Keep `src/noise_studio/core`, `augmentations`, `resources`, and `datasets` independent of heavyweight ML frameworks (`torch`, `datasets`). Place framework adapters under `src/noise_studio/integrations/`.
2. **Reproducibility**: All stochastic operations must accept and use `numpy.random.Generator` rather than global `np.random` or `random` state.
3. **Transcript safety**: Any augmentation involving speech mixing must preserve or explicitly update transcript and speaker annotations; never silently invalidate ASR labels.
4. **Tests with synthetic audio**: Tests must run offline using generated synthetic waveforms and temporary directories—never require downloading external datasets in `pytest`.
5. **Licensing**: Never commit copyrighted or third-party datasets. External resources must record their upstream source URL and license metadata in `noise_studio.resources.registry`.

## Pull Request Process

1. Fork the repository and create a focused feature branch.
2. Add or update tests covering new behavior and edge cases (empty/silent audio, mono/stereo, sample-rate mismatches, reproducibility).
3. Update docstrings and `README.md` / `docs/` when public APIs change.
4. Ensure CI checks pass cleanly.
