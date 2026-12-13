# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

This file starts from the 2026-09 OSS maturity pass. Earlier history (v1.x-3.1.0)
was not retroactively reconstructed into this format — see `git log` and
[docs/internal/ROADMAP_HONEST.md](docs/internal/ROADMAP_HONEST.md) for what changed and when up to that point.

## [Unreleased]

### Changed
- `DepthEstimator()` with no `model` still uses the Sobel-edge `heuristic` placeholder but
  now emits `PlaceholderDepthWarning` on its first estimate. Pass `model="heuristic"` to
  acknowledge the placeholder, or `model="midas"` for real inference.

### Added
- `DepthMap.backend` (`"heuristic"`, `"midas"`, `"<base>+lidar"` after fusion, `"unknown"`
  for caller-built maps) and `DepthMap.is_placeholder`, carried through `upsample`,
  `downsample`, `calibrate_metric_scale` and `fuse_with_lidar`.

## [3.4.0] - 2026-12-07

### Added (robotics ecosystem)
- `pyrobovision.eval`: MOT metrics (SORT conventions), detection precision/recall/F1 sweep with 11-point AP, pure-NumPy perturbations, and the reproducible `eval-report-v1` format.
- `TracksExport`: writes PyRoboStudio's tracks export (schema "1") from tracker state.

### Fixed (robotics ecosystem)
- MOT evaluation treats all-NaN boxes as not visible, so PyRoboFrames ground-truth arrays can be passed directly.
- `eval-report-v1` rejects provenance without scenario, seed, data origin or producer.

### Added
- `DepthMap.calibrate_metric_scale(...)` converts MiDaS relative depth to
  metric meters from one or more known reference points.

- Added Linux and Windows wheel/sdist build jobs to CI.

### Fixed
- Sorted the public re-export block and `__all__` in `pyrobovision.__init__`
  to satisfy Ruff.

### Changed
- Pytest coverage is now opt-in; the default suite no longer requires
  `pytest-cov`, so it runs in minimal environments.
- Updated GitHub Actions to Node 24-compatible releases.

## [3.3.1] - 2026-10-21

### Added
- Synthetic Alpamayo 1.5 and 2 contract fixtures in
  `tests/fixtures/alpamayo/`, covering the 64-waypoint/10 Hz trajectory shape
  and `model_version` provenance without model weights.
- Opt-in live Alpamayo artifact parsing test gated by `ALPAMAYO_ARTIFACT`.

## [3.3.0] - 2026-10-19

### Added
- Optional Alpamayo adapter for ego trajectories, rotations, and
  Chain-of-Causation reasoning. Normalizes NumPy/tensor outputs without
  importing `torch` or downloading model weights, and adds ADE/FDE
  best-sample selection.

## [3.2.0] - 2026-10-19

### Added
- ByteTrack-style two-stage association with low-confidence recovery.
- Optional MIT Supervision adapter for detection and tracker interop.
- Apache-2.0 license metadata corrected in package exports.

## [3.1.2] - 2026-10-18

### Added
- `perception/adaptive.py`: `AdaptiveFrameController` for latency-triggered
  frame skipping and resolution downsampling (RECHECK-028). It tracks an EWMA
  of per-frame processing latency and, when the frame budget is exceeded,
  asks the caller to skip frames (up to `max_skip`) and to process at a
  reduced `scale` (down to `min_scale`), easing both back toward full
  rate/resolution as latency recovers. Includes `downsample()` (OpenCV when
  available, NumPy stride-decimation otherwise), `target_size()`, and
  `effective_fps`/`decide()` introspection. Pure-NumPy, no new hard deps.

### Fixed
- `pyrobovision.__version__` now matches the published wheel version (it had
  been left at 3.0.0 while `pyproject.toml` moved to 3.1.1); both are now
  bumped together (3.1.2).


### Security

- `pyproject.toml`: bumped dev-only dependency ceilings —
  `black>=23.0,<26.0` -> `<27.0` and `pytest>=7.4,<9.0` -> `<10.0` — to allow
  installing versions with known-CVE fixes. Resolves `black` advisories
  `PYSEC-2026-2121`/`PYSEC-2026-2120` (fixed in `26.3.0`/`26.3.1`; installs
  `26.5.1`) and `pytest` advisory `PYSEC-2026-1845` (fixed in `9.0.3`;
  installs `9.1.1`). Verified: `pip-audit` reports zero known vulnerabilities
  after the bump (previously reported all 3); full test suite still
  278 passed / 7 skipped; `black --check src/ tests/` still flags the same
  32/48 files as before the bump (no new formatting drift introduced by the
  newer black). Both are dev-only tooling, not shipped to downstream users.

### Fixed

- `src/pyrobovision/perception/bbox_3d.py:147` and
  `src/pyrobovision/perception/lidar.py:202`: narrowed bare `except:` clauses
  (ruff `E722`) around `np.linalg.eig()` calls to
  `except np.linalg.LinAlgError:`. These previously swallowed every
  exception, including `KeyboardInterrupt`/`SystemExit`; the only failure
  mode `np.linalg.eig` actually raises is `LinAlgError` on non-convergence,
  so the fallback-to-identity/default behavior is preserved for that case
  while everything else now propagates. Verified: full test suite still
  278 passed / 7 skipped; `ruff check src/pyrobovision --select E722` now
  passes with zero findings (previously 2).
- `pyproject.toml`: removed an invalid `[tool.isort]` setting
  (`multi_line_mode = 3`) that caused `isort` to hard-crash with
  `UnsupportedSettings` instead of running.
- `Makefile`: `test-cov` and `lint` targets referenced the package name
  (`pyrobovision`) instead of the `src/` path, the same silent
  "no data collected" coverage bug already worked around in
  `pyproject.toml`'s pytest config but never mirrored here.
- `.github/workflows/tests.yml`: bumped `actions/setup-python` from `v4`
  (deprecated runtime, flagged by `actionlint`) to `v5`.
- `CONTRIBUTING.md` and `CLAUDE.md`: both still referenced the old
  Proprietary license after the project relicensed to Apache License 2.0;
  corrected.
- `CLAUDE.md` and `README.md`: stale test-count/coverage figures
  (277 tests / ~89%, or 276 passing / 87%) replaced with the actual
  re-measured numbers (278 passed / 7 skipped, 84% coverage).

### Added

- `.github/workflows/tests.yml`: `dependency-audit` job running `pip-audit`
  (informational, `continue-on-error: true` — see
  [docs/internal/ROADMAP_HONEST.md](docs/internal/ROADMAP_HONEST.md#technical-debt) for why it isn't a
  hard gate yet).
- `.github/ISSUE_TEMPLATE/bug_report.yml`, `.github/ISSUE_TEMPLATE/feature_request.yml`,
  `.github/pull_request_template.md`.
- `docs/internal/ROADMAP_HONEST.md` "Technical Debt" section: concrete, file/line-level
  findings from `black`, `isort`, `ruff`, `mypy`, and `pip-audit`.
- This `CHANGELOG.md`.

### Removed

- `.github/CI_ERRORS.md`: generic boilerplate linking to
  `CI_ERRORS_REPORT.md`/`TROUBLESHOOTING.md`, neither of which exists in this
  repository.

### Renamed

- `ROADMAP.md` -> `docs/internal/ROADMAP_HONEST.md` (content unchanged aside from the new
  Technical Debt section noted above).
## [3.1.1] - 2026-10-17

### Fixed
- Audit remediation: security hardening, correctness fixes, and lint/CI gates.

