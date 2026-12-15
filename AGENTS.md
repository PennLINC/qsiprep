# AGENTS.md -- QSIPrep

This file provides instructions for AI coding agents and human maintainers working on **QSIPrep**, a BIDS App for preprocessing and reconstructing q-space (diffusion) MRI images.

---

## Shared Instructions (All PennLINC BIDS Apps)

The following conventions apply equally to **qsiprep**, **qsirecon**, **xcp_d**, and **aslprep**. All four are PennLINC BIDS Apps built on the NiPreps stack.

### Ecosystem Context

- These projects belong to the [NiPreps](https://www.nipreps.org/) ecosystem and follow its community guidelines.
- Core dependencies include **nipype** (workflow engine), **niworkflows** (reusable workflow components), **nireports** (visual reports), **pybids** (BIDS dataset querying), and **nibabel** (neuroimaging I/O).
- All four apps are containerized via Docker and distributed on Docker Hub under the `pennlinc/` namespace.
- Contributions follow the [NiPreps contributing guidelines](https://www.nipreps.org/community/CONTRIBUTING/).

### Architecture Overview

Every PennLINC BIDS App follows this execution flow:

```
CLI (parser.py / run.py)
  -> config singleton (config.py, serialized as ToML)
    -> workflow graph construction (workflows/*.py)
      -> Nipype interfaces (interfaces/*.py)
        -> BIDS-compliant derivative outputs
```

- **CLI** (`<pkg>/cli/`): `parser.py` defines argparse arguments; `run.py` is the entry point; `workflow.py` builds the execution graph; `version.py` handles `--version`.
- **Config** (`<pkg>/config.py`): A singleton module with class-based sections (`environment`, `execution`, `workflow`, `nipype`, `seeds`). Config is serialized to ToML and passed across processes via the filesystem. Access settings as `config.section.setting`.
- **Workflows** (`<pkg>/workflows/`): Built using `nipype.pipeline.engine` (`pe.Workflow`, `pe.Node`, `pe.MapNode`). Use `LiterateWorkflow` from `niworkflows.engine.workflows` for auto-documentation. Every workflow factory function must be named `init_<descriptive_name>_wf`.
- **Interfaces** (`<pkg>/interfaces/`): Custom Nipype interfaces wrapping external tools or Python logic. Follow standard Nipype patterns: define `_InputSpec` / `_OutputSpec` with `BaseInterfaceInputSpec` / `TraitedSpec`, implement `_run_interface()`.
- **Utilities** (`<pkg>/utils/`): Shared helper functions. BIDS-specific helpers live in `utils/bids.py`.
- **Reports** (`<pkg>/reports/`): HTML report generation using nireports.
- **Data** (`<pkg>/data/`): Static package data (config files, templates, atlases). Accessed via `importlib.resources` or the `acres` package.
- **Tests** (`<pkg>/tests/`): Pytest-based. Unit tests run without external data. Integration tests are gated behind pytest markers and are skipped by default.

### Workflow Authoring Rules

1. Every workflow factory function must be named `init_<name>_wf` and return a `Workflow` object.
2. Use `LiterateWorkflow` (from `niworkflows.engine.workflows`) to enable automatic workflow graph documentation.
3. Define `inputnode` and `outputnode` as `niu.IdentityInterface` nodes to declare the workflow's external API.
4. Connect nodes using `workflow.connect([(source, dest, [('out_field', 'in_field')])])` syntax.
5. Add `# fmt:skip` after multi-line `workflow.connect()` calls to prevent ruff from reformatting them.
6. Include a docstring with `Workflow Graph` and `.. workflow::` Sphinx directive for auto-generated documentation.
7. Use `config` module values (not function parameters) for global settings inside workflow builders.

### Interface Conventions

1. Input/output specs use Nipype traits (`File`, `traits.Bool`, `traits.Int`, etc.).
2. `mandatory = True` for required inputs; provide `desc=` for all traits.
3. Implement `_run_interface(self, runtime)` -- never `run()`.
4. Return `runtime` from `_run_interface`.
5. Set outputs via `self._results['field'] = value`.

### Config Module Usage

```python
from <pkg> import config

# Read a setting
work_dir = config.execution.work_dir

# Serialize to disk
config.to_filename(path)

# Load from disk (in a subprocess)
config.load(path)
```

The config module is the single source of truth for runtime parameters. Never pass global settings as function arguments when they are available via config.

### Testing Conventions

- **Unit tests**: Files named `test_*.py` in `<pkg>/tests/`. Must not require external neuroimaging data or network access.
- **Integration tests**: Decorated with `@pytest.mark.<marker_name>`. Excluded by default via `addopts` in `pyproject.toml`. Require Docker or pre-downloaded test datasets.
- **Fixtures**: Defined in `conftest.py`. Common fixtures include `data_dir`, `working_dir`, `output_dir`, and `datasets`.
- **Coverage**: Configured in `pyproject.toml` under `[tool.coverage.run]` and `[tool.coverage.report]`.

### Documentation

- Built with Sphinx using `sphinx_rtd_theme`; Read the Docs builds from `.readthedocs.yaml`.
- Source files in `docs/`, ordered as the user's journey: `installation`, `data` (preparing and curating input), `running` (options by decision, in parser-group order), `cli` (the argparse block), `outputs`, `methods/` ("Processing pipeline details", one page per backend: what runs, in what order, which options, limitations, workflow graph), `troubleshooting`, `upgrading` (migration table, verified against the previous release's parser), `changes` (release notes come from the GitHub release drafter; keep only a stub for the unreleased version), `developers`, `api`.
- Keep pages at the level of what runs, which option changes it, and what is written. Method background and artifact explanations belong in the separate dMRI artifacts book.
- Workflow graphs are rendered by `.. workflow::` directives that execute their code block. Blocks in `docs/` import `qsiprep_docs` (from `docs/sphinxext/`), which loads the parser defaults into `qsiprep.config`, writes a fake dataset, and provides `example_unit('single'|'pepolar'|'epi'|'phasediff')`. A block that raises only warns and renders no graph, so check the build log for "Exception occurred in plotting".
- API docs generated via `sphinxcontrib-apidoc`; `qsiplan` objects resolve through intersphinx.
- Bibliography managed with `sphinxcontrib-bibtex` and `qsiprep/data/boilerplate.bib`, shared with the methods boilerplate.

### Docker

- Each app has a base image with runtime dependencies (`Dockerfile.base`) and a main `Dockerfile` that installs the Python environment and the app itself.
- All four apps use **Pixi**-based multi-stage Docker builds: `Dockerfile.base` owns non-Python/non-conda runtime dependencies, while `Dockerfile` uses pixi to create `build`, `test`, and production targets from `pixi.lock`.
- Base image naming is uniform across the four repos: `pennlinc/<pkg>-base:<YYYYMMDD>`, pinned via `ARG BASE_IMAGE` on the first line of `Dockerfile`.
- Entrypoint is the CLI binary in the pixi environment (e.g., `/app/.pixi/envs/<env>/bin/<pkg>`).
- Labels follow the `org.label-schema` convention; the `test` target additionally carries `org.opencontainers.image.revision`, which CI uses to refuse running tests against a stale image.
- The base image is rebuilt only when its `BASE_IMAGE` tag is absent from Docker Hub. Editing `Dockerfile.base` without bumping the date tag does **not** trigger a rebuild, so `image_prep` fails a pull request that changes `Dockerfile.base` without changing `BASE_IMAGE`.
- All four bake TemplateFlow templates into `$HOME/.cache/templateflow` via `scripts/fetch_templates.py`. The other three run it in a separate `uv` stage with an unpinned `templateflow`; qsiprep runs it in the `build` stage with the locked Pixi environment, before `COPY .` so code changes reuse the layer, copies the cache without `--link` (which would reset `$HOME`'s owner and mode), and sets `TEMPLATEFLOW_HOME` explicitly. qsiprep prefetches only the res-1 T1w, T2w and `desc-brain` mask of `MNI152NLin2009cAsym` and `MNI152NLin6Asym`; infant cohorts are downloaded at runtime.

### CircleCI

- All four repos use CircleCI **dynamic configuration**. `.circleci/config.yml` is a `setup: true` workflow that runs the `path-filtering` orb and hands off to `.circleci/continue_config.yml`, which holds the real pipeline. A docs-only push leaves `has_code_changes` false and skips the expensive matrix.
- `continue_config.yml` defines two workflows: `run_tests` (branch pushes, gated on `has_code_changes`) and `deploy` (tag pushes only, which skips the matrix since the tagged commit already passed on `main`). qsiprep's `deploy` additionally runs `deploy_pypi`.
- `image_prep` builds the base image (only if its tag is missing), the `test` image, and — on `main` and tags only — the production image, then pushes to Docker Hub. Integration jobs consume the test image from a local registry seeded out of the build cache.
- The build cache uses two keys: a workflow-scoped key that downstream jobs read from (unique per run, so always written) and a shared `-deps-` key on the checksums of `Dockerfile` (which holds the `BASE_IMAGE` tag), `pixi.lock` and the `scripts/` files `Dockerfile` runs, which lets a later run skip the build entirely. Downstream jobs must not read the deps key — CircleCI caches are immutable, so it can point at an older run's image. Add any new file `Dockerfile` copies or runs, other than the application code that tests mount from the checkout, to the deps key.
- When no rebuild is needed, `image_prep` always pulls the test image from the registry restored with the deps key. It never reuses a `pennlinc/<pkg>:test` image already on the machine: docker layer caching keeps images from earlier runs of any branch, and reusing one ran PRs against stale images (PennLINC/qsirecon#442).
- Docker Hub credentials are **not** named consistently yet: aslprep and xcp_d use `$DOCKERHUB_USERNAME`/`$DOCKERHUB_TOKEN`, qsiprep and qsirecon use `$DOCKER_USER`/`$DOCKER_PASS`. Logins are guarded by a `[[ -n ... ]]` check, so an unset variable skips login silently rather than failing.

### Release Process

- Versions are derived from git tags via `hatch-vcs` (VCS-based versioning).
- GitHub Releases use auto-generated changelogs configured in `.github/release.yml`.
- Release categories: Breaking Changes, New Features, Deprecations, Bug Fixes, Other.
- Docker images are built and pushed via CI on tagged releases.

### Code Style

- **Formatter**: `ruff format` (target: all four repos).
- **Linter**: `ruff check` with an extended rule set (F, E, W, I, UP, YTT, S, BLE, B, A, C4, DTZ, T10, EXE, FA, ISC, ICN, PT, Q).
- **Import sorting**: Handled by ruff's `I` rule (isort-compatible).
- **Pre-commit**: Uses `ruff-pre-commit` hooks for both linting and formatting.
- **Black is disabled**: `[tool.black] exclude = ".*"` in repos that have migrated to ruff.

### BIDS Compliance

- All outputs must conform to the [BIDS Derivatives](https://bids-specification.readthedocs.io/en/stable/derivatives/introduction.html) specification.
- Use `pybids.BIDSLayout` for querying input datasets.
- Use `DerivativesDataSink` (from the project's interfaces or niworkflows) for writing BIDS-compliant output files.
- Entity names, suffixes, and extensions must match the BIDS specification.

---

## QSIPrep-Specific Instructions

### Project Overview

QSIPrep is a BIDS App for preprocessing diffusion MRI (dMRI/DWI) data. It handles:
- Anatomical preprocessing (brain extraction, segmentation, normalization)
- DWI preprocessing (denoising, motion correction, eddy current correction, susceptibility distortion correction)
- Fieldmap-based and fieldmap-less distortion correction
- Head motion and eddy current correction via FSL's `eddy` or SHORELine
- DRBUDDI and TOPUP-based distortion correction
- Intramodal template construction for multi-session data
- Confound estimation (framewise displacement, etc.)

### Repository Details

| Item | Value |
|------|-------|
| Package name | `qsiprep` |
| Default branch | `main` |
| Entry point | `qsiprep.cli.run:main` |
| Python requirement | `>=3.11` |
| Build backend | hatchling + hatch-vcs + cython + numpy |
| Linter | ruff == 0.15.21 |
| Pre-commit | Yes (ruff v0.15.21) |
| Tox | Yes |
| Docker base | `pennlinc/qsiprep-base:<YYYYMMDD>` |
| Dockerfile | Pixi-based multi-stage (`build`, `test`, `qsiprep`) |

### Key Directories

- `qsiprep/workflows/dwi/`: DWI preprocessing workflow modules (motion correction, distortion correction, resampling, confounds)
- `qsiprep/workflows/anatomical/`: Anatomical preprocessing
- `qsiprep/workflows/fieldmap/`: Fieldmap processing (PEPOLAR, phase-difference, SyN, DRBUDDI)
- `qsiprep/interfaces/`: Nipype interfaces wrapping FSL eddy, MRtrix3, DSI Studio, DIPY, ANTs, FreeSurfer, TORTOISE
- `qsiprep/utils/maths.pyx`: Cython extension for performance-critical math operations

### FSL Dependencies

The `fsl-*` packages in `[tool.pixi.dependencies]` come from the FSL conda channel, which publishes one environment file per FSL release. `scripts/update_fsl_pins.py <release>` rewrites those pins so they all come from a single release (`--check` reports drift without editing, `--list` shows the available releases); run `pixi lock` afterwards. It also records the release in `qsiprep/data/fsl_release.json`, which the methods boilerplate uses to name the FSL release, and `--check` fails if that record is stale. FSL renames its CUDA eddy package from time to time -- it went `fsl-eddy-cuda-10.2` -> `fsl-eddy-cuda-11.0` -> `fsl-eddy-cuda` -- so the script verifies each pin against the channel and refuses to write one the channel cannot satisfy.

### GitHub Lockfile Workflow

Two workflows keep `pixi.lock` in sync with `pyproject.toml` on pull requests, split so that the PR's code never runs in a job that can write to the repository (adapted from nipreps/fmriprep#3722, as in xcp_d). `.maint/INSTRUCTIONS.md` describes them step by step.

- `.github/workflows/pixi-lock.yml` ("Pixi lock") runs on every `pull_request` event (not `pull_request_target`) in one job, `check-lockfile`, with a read-only token and `persist-credentials: false`. It runs `pixi lock --check` and then restores the committed file with `git checkout -- pixi.lock`. If the lockfile is stale on a same-repo PR, it runs `datalad run ... -- pixi lock`, uploads the commit as a `pixi-lock` patch artifact, and fails. On a fork PR it only fails. A PR that deletes `pixi.lock` fails with a request to restore it; a deleted lockfile is never regenerated, because the push workflow accepts only a patch that modifies `pixi.lock`.
- `.github/workflows/pixi-lock-push.yml` ("Pixi lock push") runs on `workflow_run` after a failed "Pixi lock" run from a same-repo PR. It has `contents: write` and never runs the PR's code. It treats the artifact as untrusted: it checks the zip's entries, that the PR is open and its head still matches the run, and that the patch changes only `pixi.lock`. It then applies only the diff, writes the commit and its DataLad record itself, and pushes non-forced. Keep these checks if you edit it.
- `workflow_run` uses the copy of `pixi-lock-push.yml` on `main`, so it cannot be tested on a PR; it takes effect after merge. Renaming the "Pixi lock" workflow breaks the link between the two.
- The reset matters: `pixi lock --check` exits 0 but still rewrites the workspace package's hatch-vcs version in `pixi.lock` on every commit. Until 2026-11, the check ran inside `datalad run`, so that rewrite was committed and pushed, and each bot push queued another run (PennLINC/qsirecon#396). Do not move the check back under `datalad run`.
- Checks on the bot's commit do not start on their own: GitHub may hold them as "action required" for a maintainer to approve, or not queue them at all.
- Third-party actions are pinned to commit SHAs with a `# vX.Y.Z` comment.
- `check-lockfile` looks for `pyproject.toml` or `pixi.lock` edits anywhere in the PR (`git diff base...HEAD`), not only the latest commit, and passes without running pixi otherwise. Require it as the status check.

### Linting Notes

QSIPrep pins ruff 0.15.21 in three places that must change together: the `ruff` dev dependency in `pyproject.toml`, the `style` job in `.github/workflows/lint.yml`, and the ruff hook's `rev` in `.pre-commit-config.yaml`. The `style` job runs `ruff check .` and `ruff format --diff .` with that version, and older versions format some code differently, so check a branch with the pinned version before pushing.

There are 12 suppressed lint rules marked with `# TODO: Fix these` in `pyproject.toml`:
- `S605`, `DTZ005`, `B904`, `A001`, `B006`, `S607`, `S108`, `S602`, `E402`, `UP028`, `UP031`, `BLE001`

These should be addressed incrementally. When fixing code that triggers these rules, remove the corresponding ignore entry.

### Truth-Scored Tests (TRXScan Fixtures)

The integration matrix is eleven `trxscan_*` markers in `qsiprep/tests/test_cli.py`. Each one
preprocesses a small dataset simulated by [TRXScan](https://github.com/PennLINC/TRXScan) and
scores the derivatives against the simulator's ground truth. There are no smoke tests on real
data; a code path is covered by a unit test or a workflow-construction test, and gets a
truth-scored run only when it changes what the pipeline estimates.

**Fixtures.** `qsiprep/tests/trxscan_fixtures.py` holds `RECIPES` (one `trxscan-fixture`
invocation each: `rpe`, `epi`, `phasediff`, `gnl`, `motion`, `fieldmapless`, `offsets`) and
`TRXSCAN_VERSION`. `.circleci/trxscan_fixtures.txt` is generated from them with
`python -m qsiprep.tests.trxscan_fixtures --spec > .circleci/trxscan_fixtures.txt`; CI diffs
the two and uses the file's checksum as the fixture cache key, so a version bump or a recipe
change must regenerate it. Fixtures are 3 mm, 16 directions + 2 b=0 per polarity, from the
`sub-60501` phantom (deidentified T1w/T2w included, fetched by `trxscan-fetch sub-60501`);
`derivatives/trxscan/` next to each fixture holds the truths: `desc-displacement` (the
susceptibility displacement, RAS mm), `desc-cleanb0`, `desc-fieldmap`, the applied subject
movements as ITK text transforms (`from-T1w_to-dwi`, `from-fmap_to-dwi`, `..._desc-truth_xfm.txt`),
and for `gnl` the gradient deviation map. Locally, `fixture_dir()` generates a missing fixture
when `trxscan-fixture` is on PATH (`pip install "trxscan[trx]==<TRXSCAN_VERSION>"`).

**Running one.** From `qsiprep/tests`: `python run_local_tests.py -m trxscan_phasediff`
(Docker, 10-25 minutes, 4 CPUs). The scores land in `truth_score.json` next to the derivatives
(`qsiprep/tests/truth_scoring.py::score_run`: `sdc` slope/corr/rms residual against the
displacement truth, `b0_corrected_vs_clean` and `b0_uncorrected_vs_clean`, `coreg_error`
against the recorded movement, `fd_mean_mm` on a static object, `graddev` for GNL). Assertions
go through `_expect(score, path, lo, hi, note)`, whose message names the quantity, its value
and the bound, because CircleCI's Tests tab shows that message and nothing else; `_assert_clean_run`
fails a run that wrote crash files or whose report lists errors. Eddy runs with
`tests/data/eddy_config_trxscan.json` (seeded) so repeats are bit-identical.

**Debugging a registration or correction step.** The work directory keeps every node's
`command.txt` and outputs. The fast loop is to replay the node's own command in the container
with one setting changed and score the result against the truth transform, about a minute per
variant instead of a ten-minute run; only the winner goes back through the full test. ANTs
transforms: `ConvertTransformFile 3 transformComposite.h5 out.txt`, then compose with the
truth (`truth_scoring.read_itk_transform`, `rigid_error`). Registrations between a fieldmap
image and the EPI reference are scored against `from-fmap_to-dwi_..._desc-truth_xfm.txt`, the
rigid the recipe applied to the fieldmap.

**Known fixture limits.** The simulated EPI has no skull unless the recipe asks for the head
(`head=True`, TRXScan 0.3.0; the `fieldmapless` fixture does), so a step that registers a real
T2w to a skull-free b=0 (DRBUDDI's structural rigid) is harder on those fixtures than on real
data; the DRBUDDI T2w path is therefore tested with blip-only metrics under `--sloppy`. The GRE
magnitude is realistic from TRXScan 0.2.1 (proton density, receive bias, Gibbs ringing, scalp
and neck from the T1w); before that it was a flat head that registered to the truth whatever
the settings and hid the `fmap2ref` defects fixed in #1179. When a result looks too good on a
fixture, check what the fixture leaves out before trusting it.

---

## Cross-Project Development Roadmap

This roadmap covers harmonization work across all four PennLINC BIDS Apps (qsiprep, qsirecon, xcp_d, aslprep) to reduce maintenance burden.

### Phase 1: Bring qsirecon to parity

1. **Migrate qsirecon from flake8+black+isort to ruff** -- copy the `[tool.ruff]` config from xcp_d's `pyproject.toml` and remove `[tool.black]`, `[tool.isort]`, `[tool.flake8]` sections.
2. **Add `.pre-commit-config.yaml` to qsirecon** -- identical to the config used by qsiprep, xcp_d, and aslprep.
3. **Add `tox.ini` to qsirecon** -- copy from qsiprep or xcp_d (they are identical).
4. **Add `.github/dependabot.yml` to qsirecon**.
5. **Reformat qsirecon codebase** -- run `ruff format` to switch from double quotes to single quotes.

### Phase 2: Standardize across all four repos

7. **Rename aslprep test extras** from `test` to `tests` for consistency with the other three repos.
8. **Converge on version management** -- recommend the simpler `_version.py` direct-import pattern (used by qsiprep/qsirecon). Migrate xcp_d and aslprep away from `__about__.py`.
9. **Pin the same ruff version** in all four repos' dev dependencies, `.github/workflows/lint.yml` and `.pre-commit-config.yaml`. As of 2026-12-05, qsiprep pins 0.15.21, aslprep 0.15.0, and qsirecon and xcp_d run 0.14.11 in CI (qsirecon's `pyproject.toml` asks for `~= 0.15.0`).
10. **Harmonize ruff ignore lists** -- adopt xcp_d's minimal set (`S105`, `S311`, `S603`) as the target; fix suppressed rules in qsiprep and aslprep incrementally.

### Phase 3: Shared infrastructure

11. **Extract a reusable GitHub Actions workflow** for lint + codespell + build checks, hosted in a shared repo (e.g., `PennLINC/.github`).
12. ~~**Standardize Dockerfile patterns**~~ -- done: all four repos now use pixi-based multi-stage builds with `pennlinc/<pkg>-base:<YYYYMMDD>` base images.
13. **Create a shared `pennlinc-style` package or cookiecutter template** providing `pyproject.toml` lint/test config, `.pre-commit-config.yaml`, `tox.ini`, and CI workflows.
14. **Evaluate `nipreps-versions` calver** -- the `raw-options = { version_scheme = "nipreps-calver" }` line is commented out in all four repos. Decide whether to adopt it.
