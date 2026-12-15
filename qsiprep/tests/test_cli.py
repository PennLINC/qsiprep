"""Command-line interface tests."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from nipype import config as nipype_config

from qsiprep.cli import run
from qsiprep.cli.parser import parse_args
from qsiprep.cli.workflow import build_boilerplate, build_workflow
from qsiprep.reports.core import generate_reports
from qsiprep.tests.utils import check_generated_files, download_test_data, get_test_data_path
from qsiprep.utils.bids import write_bidsignore, write_derivative_description
from qsiprep.workflows.fieldmap.base import GRE_SEEDS_UNPILE

nipype_config.enable_debug_mode()
nipype_config.update_config({'execution': {'remove_unnecessary_outputs': False}})

DEFAULT_NUM_CPUS = 4


def _forrest_gump_dataset(data_dir, working_dir, test_name):
    """Copy forrest_gump with ``TotalReadoutTime`` rescaled to its 5 mm DWI grid.

    The DWI was downsampled from 2 mm, but the sidecar kept the 2 mm readout
    time, which applies the GRE field 2.5x too strongly and makes eddy diverge.
    Drop this once the dataset is replaced.
    """
    source = download_test_data('forrest_gump', data_dir)
    dataset_dir = os.path.join(working_dir, f'{test_name}_bids')
    if not os.path.isdir(dataset_dir):
        shutil.copytree(source, dataset_dir)
    sidecar = Path(dataset_dir) / 'sub-01/ses-forrestgump/dwi/sub-01_ses-forrestgump_dwi.json'
    metadata = json.loads(sidecar.read_text())
    metadata['TotalReadoutTime'] = 0.0188758  # 0.0471895 * 2 mm / 5 mm
    sidecar.write_text(json.dumps(metadata, indent=4))
    return dataset_dir


@pytest.mark.integration
@pytest.mark.cuda
def test_cuda(data_dir, output_dir, working_dir):
    """Run the CUDA test on reverse-PE series data.

    Was in CUDATest.sh.
    XXX: Not called in CircleCI.

    This tests the following features:

    - Blip-up + Blip-down DWI series for TOPUP/Eddy
    - Eddy is run on a CPU
    - Denoising is skipped

    Input data: DSDTI BIDS data (data/drbuddi_rpe_series).
    """
    TEST_NAME = 'cuda'

    from qsiprep.tests.trxscan_fixtures import fixture_dir

    dataset_dir = str(fixture_dir('rpe', data_dir))
    out_dir = os.path.join(output_dir, TEST_NAME)
    work_dir = os.path.join(working_dir, TEST_NAME)
    test_data_path = get_test_data_path()
    eddy_config = os.path.join(test_data_path, 'eddy_config.json')

    parameters = [
        dataset_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        '--sloppy',
        '--anat-modality=none',
        '--denoise-method=none',
        '--dwi-biascorrect=none',
        '--sdc-method=drbuddi',
        f'--eddy-config={eddy_config}',
        '--output-spaces=acpc:res-5mm',
        '--output-spaces=MNI152NLin2009cAsym',
    ]

    _run_and_generate(TEST_NAME, parameters, test_main=False)


def test_parser_accepts_tortoise(tmp_path):
    """Test that the parser accepts ``tortoise`` for --hmc-method.

    ``tortoise`` is the single --hmc-method value for the DIFFPREP backend.
    """
    from qsiprep.cli.parser import _build_parser

    parser = _build_parser()
    bids = tmp_path / 'bids'
    bids.mkdir()
    out = tmp_path / 'out'
    opts = parser.parse_args(
        [
            str(bids),
            str(out),
            'participant',
            '--hmc-method',
            'tortoise',
            '--output-spaces',
            'acpc:res-2mm',
        ]
    )
    assert opts.hmc_method == 'tortoise'


def test_parser_rejects_removed_diffprep_hmc_models(tmp_path):
    """Test that the parser rejects the removed per-mode DIFFPREP --hmc-method values.

    The per-mode values were replaced by "tortoise" + --diffprep-config.
    """
    from qsiprep.cli.parser import _build_parser

    parser = _build_parser()
    bids = tmp_path / 'bids'
    bids.mkdir()
    out = tmp_path / 'out'
    for removed in ('diffprep_motion', 'diffprep_quadratic', 'diffprep_cubic'):
        with pytest.raises(SystemExit):
            parser.parse_args(
                [
                    str(bids),
                    str(out),
                    'participant',
                    '--hmc-method',
                    removed,
                    '--output-spaces',
                    'acpc:res-2mm',
                ]
            )


@pytest.mark.parametrize('forced', ['gradwarp1D', 'gradwarp3D'])
def test_parser_accepts_force_gradwarp_and_gradient_file(tmp_path, forced):
    """Test that the parser accepts --force gradwarp{1,3}D and --gradient-file.

    --force gradwarp{1,3}D and --gradient-file land on the namespace under
    those dests.
    """
    from qsiprep.cli.parser import _build_parser
    from qsiprep.tests.gradient_fixtures import write_siemens_grad

    parser = _build_parser()
    bids = tmp_path / 'bids'
    bids.mkdir()
    out = tmp_path / 'out'
    coeff = write_siemens_grad(tmp_path / 'coeff.grad')
    opts = parser.parse_args(
        [
            str(bids),
            str(out),
            'participant',
            '--force',
            forced,
            '--gradient-file',
            str(coeff),
            '--output-spaces',
            'acpc:res-2mm',
        ]
    )
    assert opts.force == [forced]
    assert opts.gradient_file == coeff


def test_parser_accepts_ignore_gradwarp(tmp_path):
    """Test that --ignore accepts 'gradwarp'.

    'gradwarp' extends the existing --ignore choices.
    """
    from qsiprep.cli.parser import _build_parser

    parser = _build_parser()
    bids = tmp_path / 'bids'
    bids.mkdir()
    out = tmp_path / 'out'
    opts = parser.parse_args(
        [
            str(bids),
            str(out),
            'participant',
            '--ignore',
            'gradwarp',
            '--output-spaces',
            'acpc:res-2mm',
        ]
    )
    assert opts.ignore == ['gradwarp']


def test_parser_accepts_ignore_jacobian(tmp_path):
    """Test that --ignore accepts 'jacobian'.

    'jacobian' is the --ignore off-switch for Jacobian weighting.
    """
    from qsiprep.cli.parser import _build_parser

    parser = _build_parser()
    bids = tmp_path / 'bids'
    bids.mkdir()
    out = tmp_path / 'out'
    opts = parser.parse_args(
        [
            str(bids),
            str(out),
            'participant',
            '--ignore',
            'jacobian',
            '--output-spaces',
            'acpc:res-2mm',
        ]
    )
    assert opts.ignore == ['jacobian']


def test_parser_rejects_force_jacobian(tmp_path):
    """Test that --force jacobian is gone: every susceptibility field is modulated."""
    from qsiprep.cli.parser import _build_parser

    parser = _build_parser()
    bids = tmp_path / 'bids'
    bids.mkdir()
    out = tmp_path / 'out'
    base = [str(bids), str(out), 'participant', '--output-spaces', 'acpc:res-2mm']
    with pytest.raises(SystemExit):
        parser.parse_args([*base, '--force', 'jacobian'])


def test_parser_rejects_removed_jacobian_weighting_flag(tmp_path):
    """Test that the parser rejects the removed --no-jacobian-weighting flag.

    --no-jacobian-weighting was replaced by --ignore jacobian.
    """
    from qsiprep.cli.parser import _build_parser

    parser = _build_parser()
    bids = tmp_path / 'bids'
    bids.mkdir()
    out = tmp_path / 'out'
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                str(bids),
                str(out),
                'participant',
                '--output-spaces',
                'acpc:res-2mm',
                '--no-jacobian-weighting',
            ]
        )


def test_repeated_force_accumulates(tmp_path):
    """Test that repeated --force options accumulate.

    action='store' would keep only the last occurrence, so
    "--force gradwarp1D --force gradwarp3D" would reach the validator as a
    single value and silently apply 3D instead of being rejected.
    """
    from qsiprep.cli.parser import _build_parser

    parser = _build_parser()
    bids = tmp_path / 'bids'
    bids.mkdir()
    out = tmp_path / 'out'
    opts = parser.parse_args(
        [
            str(bids),
            str(out),
            'participant',
            '--force',
            'gradwarp1D',
            '--force',
            'gradwarp3D',
            '--output-spaces',
            'acpc:res-2mm',
        ]
    )
    assert opts.force == ['gradwarp1D', 'gradwarp3D']


def test_repeated_force_does_not_leak_between_parses(tmp_path):
    """Test that --force values do not leak between parses.

    action='extend' appends to whatever is on the namespace, so a shared
    mutable default would carry one parse's values into the next.
    """
    from qsiprep.cli.parser import _build_parser

    parser = _build_parser()
    bids = tmp_path / 'bids'
    bids.mkdir()
    out = tmp_path / 'out'
    base = [str(bids), str(out), 'participant', '--output-spaces', 'acpc:res-2mm']

    assert parser.parse_args([*base, '--force', 'gradwarp1D']).force == ['gradwarp1D']
    assert parser.parse_args([*base, '--force', 'gradwarp3D']).force == ['gradwarp3D']
    assert parser.parse_args(base).force == []


@pytest.mark.parametrize('flag', ['--force', '--ignore'])
def test_parser_rejects_the_old_gradients_value(tmp_path, flag):
    """Test that the parser rejects the old 'gradients' value.

    The pre-rename spelling must fail loudly rather than be silently ignored.
    """
    from qsiprep.cli.parser import _build_parser

    parser = _build_parser()
    bids = tmp_path / 'bids'
    bids.mkdir()
    out = tmp_path / 'out'
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                str(bids),
                str(out),
                'participant',
                flag,
                'gradients',
                '--output-spaces',
                'acpc:res-2mm',
            ]
        )


def test_parser_rejects_unknown_force_value(tmp_path):
    """Test that --force accepts only its documented values."""
    from qsiprep.cli.parser import _build_parser

    parser = _build_parser()
    bids = tmp_path / 'bids'
    bids.mkdir()
    out = tmp_path / 'out'
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                str(bids),
                str(out),
                'participant',
                '--force',
                'bogus',
                '--output-spaces',
                'acpc:res-2mm',
            ]
        )


def test_validate_diffprep_config_missing(tmp_path):
    from qsiprep.utils.misc import validate_diffprep_config

    with pytest.raises(ValueError, match='does not exist'):
        validate_diffprep_config(str(tmp_path / 'nope.json'))


def test_validate_diffprep_config_default_is_valid():
    from qsiprep.data import load as load_data
    from qsiprep.utils.misc import validate_diffprep_config

    validate_diffprep_config(str(load_data('diffprep_params.json')))


def test_validate_diffprep_config_rejects_bad_correction_mode(tmp_path):
    """Test that an invalid correction mode is rejected at parse time.

    A typo must fail at parse time, not deep inside workflow construction.
    """
    import json

    from qsiprep.utils.misc import validate_diffprep_config

    cfg = tmp_path / 'bad_mode.json'
    cfg.write_text(json.dumps({'correction_mode': 'quadratik'}))
    with pytest.raises(ValueError, match='correction_mode'):
        validate_diffprep_config(str(cfg))


def test_validate_diffprep_config_accepts_each_correction_mode(tmp_path):
    import json

    from qsiprep.utils.misc import validate_diffprep_config

    for mode in ('motion', 'quadratic', 'cubic'):
        cfg = tmp_path / f'{mode}.json'
        cfg.write_text(json.dumps({'correction_mode': mode}))
        validate_diffprep_config(str(cfg))


_SHORELINE_DEFAULTS = {'model': '3dshore', 'iters': 2, 'transform': 'Affine'}


def test_load_shoreline_config_defaults_match_the_shipped_file():
    import json

    from qsiprep.data import load as load_data
    from qsiprep.utils.misc import load_shoreline_config

    shipped = load_data('shoreline_params.json')
    assert json.loads(shipped.read_text()) == _SHORELINE_DEFAULTS
    assert load_shoreline_config(None) == _SHORELINE_DEFAULTS
    assert load_shoreline_config(str(shipped)) == _SHORELINE_DEFAULTS


def test_load_shoreline_config_merges_a_partial_file(tmp_path):
    import json

    from qsiprep.utils.misc import load_shoreline_config

    cfg = tmp_path / 'tensor.json'
    cfg.write_text(json.dumps({'model': 'tensor'}))
    assert load_shoreline_config(str(cfg)) == {**_SHORELINE_DEFAULTS, 'model': 'tensor'}


def test_load_shoreline_config_missing(tmp_path):
    from qsiprep.utils.misc import load_shoreline_config

    with pytest.raises(ValueError, match='does not exist'):
        load_shoreline_config(str(tmp_path / 'nope.json'))


@pytest.mark.parametrize(
    ('contents', 'match'),
    [
        ('[1, 2]', 'must contain a JSON object'),
        ('{"model": ', 'not valid JSON'),
        # A typo must fail loudly rather than silently fall back to a default.
        ('{"iter": 3}', 'unknown key'),
        # Values are case-sensitive: the legacy --hmc-model spelling is not accepted.
        ('{"model": "3dSHORE"}', 'model='),
        ('{"transform": "affine"}', 'transform='),
        ('{"iters": 0}', 'iters='),
        ('{"iters": true}', 'iters='),
        ('{"iters": "2"}', 'iters='),
        ('{"iters": 1.5}', 'iters='),
    ],
)
def test_load_shoreline_config_rejects_bad_files(tmp_path, contents, match):
    from qsiprep.utils.misc import load_shoreline_config

    cfg = tmp_path / 'bad.json'
    cfg.write_text(contents)
    with pytest.raises(ValueError, match=match):
        load_shoreline_config(str(cfg))


def test_load_shoreline_config_names_the_file_on_decode_errors(tmp_path):
    """Test that a file that is not UTF-8 produces an error naming the file."""
    from qsiprep.utils.misc import load_shoreline_config

    cfg = tmp_path / 'latin1.json'
    cfg.write_bytes(b'{"model": "\xff"}')
    with pytest.raises(ValueError, match=r'SHORELine configuration file .* is not valid JSON'):
        load_shoreline_config(str(cfg))


def test_load_shoreline_config_names_the_file_on_read_errors(tmp_path):
    """Test that an unreadable path (here a directory) raises ValueError, not a bare OSError."""
    from qsiprep.utils.misc import load_shoreline_config

    with pytest.raises(ValueError, match=r'SHORELine configuration file .* could not be read'):
        load_shoreline_config(str(tmp_path))


def test_load_shoreline_config_model_none_ignores_iters(tmp_path):
    import json

    from qsiprep.utils.misc import load_shoreline_config

    cfg = tmp_path / 'none.json'
    cfg.write_text(json.dumps({'model': 'none', 'iters': 0}))
    assert load_shoreline_config(str(cfg)) == {**_SHORELINE_DEFAULTS, 'model': 'none', 'iters': 0}


def test_load_shoreline_config_legacy_model_override(tmp_path):
    """Test that the deprecated --hmc-model alias overrides the configured model.

    The deprecated --hmc-model alias supplies the model; the file may still set the rest.
    """
    import json

    from qsiprep.utils.misc import load_shoreline_config

    assert load_shoreline_config(None, model='tensor') == {
        **_SHORELINE_DEFAULTS,
        'model': 'tensor',
    }

    iters_only = tmp_path / 'iters.json'
    iters_only.write_text(json.dumps({'iters': 3}))
    assert load_shoreline_config(str(iters_only), model='none') == {
        **_SHORELINE_DEFAULTS,
        'model': 'none',
        'iters': 3,
    }

    with_model = tmp_path / 'with_model.json'
    with_model.write_text(json.dumps({'model': '3dshore'}))
    with pytest.raises(ValueError, match='conflicts'):
        load_shoreline_config(str(with_model), model='tensor')


@pytest.mark.parametrize('forced', ['gradwarp1D', 'gradwarp3D'])
def test_validate_gradient_flags_force_and_ignore_conflict(tmp_path, forced):
    from qsiprep.tests.gradient_fixtures import write_siemens_grad
    from qsiprep.utils.misc import validate_gradient_flags

    coeff = write_siemens_grad(tmp_path / 'coeff.grad')
    with pytest.raises(ValueError, match='contradictory'):
        validate_gradient_flags(str(coeff), force=[forced], ignore=['gradwarp'])


def test_validate_gradient_flags_rejects_both_forced_dimensionalities(tmp_path):
    """Test that forcing both gradwarp dimensionalities is rejected.

    --force takes a list of values, so argparse cannot make the two
    dimensionalities mutually exclusive; the validator does it instead.
    """
    from qsiprep.tests.gradient_fixtures import write_siemens_grad
    from qsiprep.utils.misc import validate_gradient_flags

    coeff = write_siemens_grad(tmp_path / 'coeff.grad')
    with pytest.raises(ValueError, match='mutually exclusive'):
        validate_gradient_flags(str(coeff), force=['gradwarp3D', 'gradwarp1D'], ignore=[])


@pytest.mark.parametrize('forced', ['gradwarp1D', 'gradwarp3D'])
def test_validate_gradient_flags_accepts_a_repeated_identical_dimensionality(tmp_path, forced):
    """Test that a repeated identical gradwarp dimensionality is accepted.

    "--force gradwarp1D gradwarp1D" names one dimensionality, not two.
    """
    from qsiprep.tests.gradient_fixtures import write_siemens_grad
    from qsiprep.utils.misc import validate_gradient_flags

    coeff = write_siemens_grad(tmp_path / 'coeff.grad')
    validate_gradient_flags(str(coeff), force=[forced, forced], ignore=[])


@pytest.mark.parametrize('forced', ['gradwarp1D', 'gradwarp3D'])
def test_validate_gradient_flags_force_requires_gradient_file(forced):
    from qsiprep.utils.misc import validate_gradient_flags

    with pytest.raises(ValueError, match='requires --gradient-file'):
        validate_gradient_flags(None, force=[forced], ignore=[])


def test_validate_gradient_flags_ignores_unrelated_force_values():
    """Test that unrelated --force values are ignored.

    --force sdc-anat-reference has nothing to do with --gradient-file.
    """
    from qsiprep.utils.misc import validate_gradient_flags

    validate_gradient_flags(None, force=['sdc-anat-reference'], ignore=[])


def test_validate_gradient_flags_rejects_unknown_extension(tmp_path):
    """Test that an unknown gradient file extension is rejected.

    TORTOISE only warns and silently disables correction. Silently producing
    uncorrected output is the wrong default for a batch pipeline.
    """
    from qsiprep.utils.misc import validate_gradient_flags

    bogus = tmp_path / 'coeff.txt'
    bogus.write_text('not a coefficient file')
    with pytest.raises(ValueError, match='gradient-file'):
        validate_gradient_flags(str(bogus), force=[], ignore=[])


@pytest.mark.parametrize('extension', ['.grad', '.dat', '.gc', '.nii', '.nii.gz'])
def test_validate_gradient_flags_accepts_every_tortoise_extension(tmp_path, extension):
    from qsiprep.utils.misc import validate_gradient_flags

    path = tmp_path / f'coeff{extension}'
    validate_gradient_flags(str(path), force=[], ignore=[])


def test_validate_gradient_flags_default_is_a_noop():
    """Test that nothing is raised when no gradient flags are given.

    No flags at all: the feature is off and nothing is raised.
    """
    from qsiprep.utils.misc import validate_gradient_flags

    validate_gradient_flags(None, force=[], ignore=[])


def test_validate_gradient_flags_warns_when_ignored_gradient_file_is_unused(tmp_path, caplog):
    from qsiprep.tests.gradient_fixtures import write_siemens_grad
    from qsiprep.utils.misc import validate_gradient_flags

    coeff = write_siemens_grad(tmp_path / 'coeff.grad')
    with caplog.at_level('WARNING', logger='cli'):
        validate_gradient_flags(str(coeff), force=[], ignore=['gradwarp'])

    assert 'unused' in caplog.text.lower()


# ─── TRXScan truth-scored integration tests ──────────────────────────────────
#
# Each runs qsiprep on a simulated fixture (qsiprep/tests/trxscan_fixtures.py) and scores the
# output against the simulator's ground truth (qsiprep/tests/truth_scoring.py) instead of
# comparing file-name manifests. Thresholds come from measured runs of qsiprep 26.1 on these
# fixtures with --sloppy, with margin; a sign error, a wrong readout time or a failed
# registration fails them by a wide gap, a few percent of accuracy does not.

TRXSCAN_COMMON = [
    '--sloppy',
    '--denoise-method=none',
    '--dwi-biascorrect=none',
    '--output-spaces=acpc:res-3mm',
    '--output-spaces=MNI152NLin2009cAsym',
]


def _assert_clean_run(out_dir):
    """Fail on what the HTML report would only show: crash files and a non-empty Errors section."""
    crashes = sorted(Path(out_dir).glob('sub-*/log/*/crash-*.txt'))
    assert not crashes, 'qsiprep wrote crash files: ' + ', '.join(c.name for c in crashes[:5])
    reports = sorted(Path(out_dir).glob('sub-*.html'))
    assert reports, f'no subject HTML report under {out_dir}'
    for report in reports:
        assert 'No errors to report!' in report.read_text(), (
            f'{report.name} lists errors in its Errors section'
        )
    _assert_no_float64_images(out_dir)


def _assert_no_float64_images(out_dir):
    """Fail on any output image stored as float64: twice the size for no precision gained."""
    import nibabel as nb

    doubles = [
        path.name
        for path in sorted(Path(out_dir).glob('sub-*/**/*.nii.gz'))
        if nb.load(path).get_data_dtype() == 'float64'
    ]
    assert not doubles, 'images written as float64: ' + ', '.join(doubles[:5])


def _assert_gradient_tables_consistent(out_dir):
    """Assert that every QC stage found its gradient table the most coherent one.

    cs_dmri's ``gradient_table_ratio`` compares fiber-chain lengths across the 24 axis
    permutations and flips of the bvecs and is 1 when the table as used wins. The phantom's
    fiber field is anatomically structured, so any other value means a bvec was misread
    (raw stage) or misrotated or misreoriented by preprocessing (later stages).
    """
    import pandas as pd

    tables = sorted(Path(out_dir).glob('sub-*/**/dwi/*desc-image_qc.tsv'))
    assert tables, f'no desc-image_qc.tsv under {out_dir}'
    for table in tables:
        row = pd.read_csv(table, sep='\t', na_values='n/a').iloc[0]
        columns = [c for c in row.index if c.endswith('gradient_table_ratio')]
        assert columns, f'{table.name} has no gradient_table_ratio column'
        for column in columns:
            value = row[column]
            assert pd.notna(value), f'{column} is n/a in {table.name}: cs_dmri QC did not run'
            assert value <= 1 + 1e-9, (
                f'{column} = {value:.3g} in {table.name}, expected 1: another axis permutation '
                'or flip of the bvecs gives a more coherent fiber field'
            )


def test_gradient_table_check_reads_every_stage(tmp_path):
    dwi = tmp_path / 'sub-01' / 'dwi'
    dwi.mkdir(parents=True)
    table = dwi / 'sub-01_space-ACPC_desc-image_qc.tsv'
    table.write_text('raw_gradient_table_ratio\tt1_gradient_table_ratio\n1.0\t1.0\n')
    _assert_gradient_tables_consistent(tmp_path)
    table.write_text('raw_gradient_table_ratio\tt1_gradient_table_ratio\n1.0\t1.38\n')
    with pytest.raises(AssertionError, match='t1_gradient_table_ratio = 1.38'):
        _assert_gradient_tables_consistent(tmp_path)
    table.write_text('raw_gradient_table_ratio\tt1_gradient_table_ratio\nn/a\t1.0\n')
    with pytest.raises(AssertionError, match='raw_gradient_table_ratio is n/a'):
        _assert_gradient_tables_consistent(tmp_path)


def _trxscan_run(test_name, fixture, extra, data_dir, output_dir, working_dir):
    from qsiprep.tests.truth_scoring import score_run
    from qsiprep.tests.trxscan_fixtures import fixture_dir

    dataset_dir = str(fixture_dir(fixture, data_dir))
    out_dir = os.path.join(output_dir, test_name)
    work_dir = os.path.join(working_dir, test_name)
    # eddy with a fixed seed (--initrand), 1000 hyperparameter voxels and 3 iterations: the
    # 100-voxel, 2-iteration config the old smoke runs used picks its voxels at random, and
    # on one CI run that halved every motion estimate (correlations 0.95 -> 0.4).
    eddy_config = os.path.join(get_test_data_path(), 'eddy_config_trxscan.json')
    parameters = [
        dataset_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        f'--eddy-config={eddy_config}',
    ]
    parameters += TRXSCAN_COMMON + list(extra)
    # Local runs on a machine with a GPU: QSIPREP_TEST_GPU=1 puts eddy, DIFFPREP and DRBUDDI
    # on it (the container needs --gpus all). CI has no GPU, and the CPU and GPU builds are
    # not numerically identical.
    if os.environ.get('QSIPREP_TEST_GPU'):
        parameters += ['--gpu', 'eddy', 'diffprep', 'drbuddi']
    _run_and_generate(test_name, parameters, test_main=False, check_outputs=False)
    _assert_clean_run(out_dir)
    _assert_gradient_tables_consistent(out_dir)
    score = score_run(dataset_dir, out_dir, work_dir=work_dir)
    # Kept with the derivatives (a CI artifact) and printed, so the numbers are findable
    # whether or not an assertion fires.
    with open(os.path.join(out_dir, 'truth_score.json'), 'w') as f:
        json.dump(score, f, indent=1, default=float)
    print('TRUTH SCORE', test_name, json.dumps(score, default=float))
    return score


def _expect(score, path, lo=None, hi=None, note=None):
    """Assert ``score[path...]`` lies in ``[lo, hi]`` with a message that reads on its own.

    CircleCI's Tests tab shows the assertion message and nothing else, so it names the
    quantity, its value and the bound rather than dumping a dict.
    """
    value = score
    for key in path:
        value = value[key]
    name = '.'.join(str(k) for k in path)
    bounds = ' and '.join(
        s
        for s in (
            f'>= {lo:.3g}' if lo is not None else '',
            f'<= {hi:.3g}' if hi is not None else '',
        )
        if s
    )
    ok = (lo is None or value >= lo) and (hi is None or value <= hi)
    assert ok, f'{name} = {value:.3g}, expected {bounds}' + (f' ({note})' if note else '')


def _assert_topup_quality(score, coreg_deg=1.0):
    """Assert what a correct TOPUP + eddy + coregistration run looks like on these fixtures."""
    _expect(score, ('sdc', 'slope'), 0.85, 1.15, 'estimated / true PE displacement')
    _expect(score, ('sdc', 'corr'), lo=0.95)
    _expect(
        score,
        ('sdc', 'rms_residual'),
        hi=0.3 * score['sdc']['rms_truth'],
        note=f'30% of the {score["sdc"]["rms_truth"]:.2f} mm rms true displacement',
    )
    _expect(
        score,
        ('b0_corrected_vs_clean',),
        lo=score['b0_uncorrected_vs_clean'] + 0.05,
        note=f'uncorrected b0 scores {score["b0_uncorrected_vs_clean"]:.3f}; must beat it by 0.05',
    )
    _expect(score, ('coreg_error', 'rotation_deg'), hi=coreg_deg)
    _expect(score, ('coreg_error', 'translation_mm'), hi=1.5)


@pytest.mark.integration
@pytest.mark.trxscan_rpe_topup
def test_trxscan_rpe_topup(data_dir, output_dir, working_dir):
    """Score a reverse-PE pair through TOPUP and eddy against the simulator's truth.

    The correction, the coregistration and the absence of spurious motion on a static object.
    """
    score = _trxscan_run(
        'trxscan_rpe_topup', 'rpe', ['--sdc-method=topup'], data_dir, output_dir, working_dir
    )
    _assert_topup_quality(score)
    _expect(score, ('fd_mean_mm',), hi=0.1, note='the object does not move')


@pytest.mark.integration
@pytest.mark.trxscan_rpe_drbuddi
def test_trxscan_rpe_drbuddi(data_dir, output_dir, working_dir):
    """Score the same pair through DRBUDDI, with the T2w.

    Under --sloppy DRBUDDI runs its default four-stage schedule rescaled to the sloppy working
    grid (``SLOPPY_DRBUDDI``), with the T2w placed on the b=0 by qsiprep's rotation search and
    rigid refinement, so the field is expected at the level TOPUP reaches. The coregistration
    starts from DRBUDDI's undistorted b=0.
    """
    score = _trxscan_run(
        'trxscan_rpe_drbuddi', 'rpe', ['--sdc-method=drbuddi'], data_dir, output_dir, working_dir
    )
    _expect(score, ('sdc', 'corr'), lo=0.95, note='right pattern and sign')
    _expect(score, ('sdc', 'slope'), 0.8, 1.1)
    _expect(
        score,
        ('b0_corrected_vs_clean',),
        lo=score['b0_uncorrected_vs_clean'] + 0.15,
        note=f'uncorrected b0 scores {score["b0_uncorrected_vs_clean"]:.3f}',
    )
    _expect(score, ('coreg_error', 'rotation_deg'), hi=1.0)
    _expect(score, ('coreg_error', 'translation_mm'), hi=1.5)


@pytest.mark.integration
@pytest.mark.trxscan_epi_topup
def test_trxscan_epi_topup(data_dir, output_dir, working_dir):
    """Score one series plus a reverse-PE epi fieldmap, both under one B0FieldIdentifier."""
    score = _trxscan_run(
        'trxscan_epi_topup', 'epi', ['--sdc-method=topup'], data_dir, output_dir, working_dir
    )
    _assert_topup_quality(score)


@pytest.mark.integration
@pytest.mark.trxscan_epi_drbuddi
def test_trxscan_epi_drbuddi(data_dir, output_dir, working_dir):
    """Score one series plus a reverse-PE epi fieldmap through eddy and DRBUDDI, with the T2w.

    DRBUDDI gets b=0s only here (the mean of the motion-corrected DWI b=0s and the best reverse
    b=0), so it has no FA images and runs ``SLOPPY_DRBUDDI_EPI``, the sloppy schedule without
    the FA metric.
    """
    score = _trxscan_run(
        'trxscan_epi_drbuddi', 'epi', ['--sdc-method=drbuddi'], data_dir, output_dir, working_dir
    )
    # Measured 0.99 / 0.96 / 0.58 of 4.7 mm, corrected b=0 0.98 vs acquired 0.65 (2026-10-15).
    _expect(score, ('sdc', 'corr'), lo=0.95, note='right pattern and sign')
    _expect(score, ('sdc', 'slope'), 0.8, 1.1)
    _expect(
        score,
        ('b0_corrected_vs_clean',),
        lo=score['b0_uncorrected_vs_clean'] + 0.15,
        note=f'uncorrected b0 scores {score["b0_uncorrected_vs_clean"]:.3f}',
    )
    _expect(score, ('coreg_error', 'rotation_deg'), hi=1.0)
    _expect(score, ('coreg_error', 'translation_mm'), hi=1.5)


@pytest.mark.integration
@pytest.mark.trxscan_phasediff
def test_trxscan_phasediff(data_dir, output_dir, working_dir):
    """Score a GRE phasediff fieldmap with the subject moved between the DWI, T1w and fieldmap.

    The fieldmap-to-b0 registration recovers the recorded fieldmap offset (its shift bound is
    what the second registration pass buys: one pass against the distorted b=0 is pulled along
    the phase-encode axis), the field reaches eddy with the right sign and magnitude (what
    extrapolating it beyond the fieldmap's brain mask buys), the corrected b=0 is closer to the
    clean one than the raw b=0, and b0->T1w coregistration recovers the recorded movement.
    """
    score = _trxscan_run('trxscan_phasediff', 'phasediff', [], data_dir, output_dir, working_dir)
    _expect(
        score,
        ('fmap2ref', 'rotation_deg'),
        hi=1.0,
        note='fieldmap-to-b0 registration vs the recorded 5.4 deg fieldmap offset',
    )
    _expect(score, ('fmap2ref', 'translation_mm'), hi=1.0, note='at the centre of the b=0 FOV')
    _expect(score, ('sdc', 'corr'), lo=0.97)
    _expect(score, ('sdc', 'slope'), 0.9, 1.1, 'estimated / true PE displacement')
    _expect(
        score,
        ('b0_corrected_vs_clean',),
        lo=score['b0_uncorrected_vs_clean'] + 0.05,
        note=f'uncorrected b0 scores {score["b0_uncorrected_vs_clean"]:.3f}; must beat it by 0.05',
    )
    assert score['coreg_error']['truth'] == 'movement', 'scored against the recorded movement'
    _expect(
        score, ('coreg_error', 'rotation_deg'), hi=1.0, note='vs the recorded 5.4 deg movement'
    )
    _expect(score, ('coreg_error', 'translation_mm'), hi=2.0)


@pytest.mark.integration
@pytest.mark.trxscan_gnl
def test_trxscan_gnl(data_dir, output_dir, working_dir):
    """Score strong gradient nonlinearity with --gradient-file.

    The geometry is restored and the written gradient deviation matches the truth. The truth
    is carried to ACPC with QSIPrep's own coregistration, so the deviation map has to follow
    the transforms that resampled the data: a map left in the raw frame scores 7.5% of the
    true deviation, one registered by TORTOISE itself 5%, and the right chain 0.04%.
    """
    from qsiprep.tests.trxscan_fixtures import fixture_dir

    coeff = next(
        Path(fixture_dir('gnl', data_dir)).glob(
            'derivatives/trxscan/sub-*/dwi/*_desc-gnlcoeff_dwi.grad'
        )
    )
    score = _trxscan_run(
        'trxscan_gnl',
        'gnl',
        ['--sdc-method=topup', f'--gradient-file={coeff}'],
        data_dir,
        output_dir,
        working_dir,
    )
    _assert_topup_quality(score)
    _expect(score, ('gnl_graddev', 'corr'), lo=0.9999)
    _expect(score, ('gnl_graddev', 'slope'), 0.99, 1.01)
    _expect(
        score,
        ('gnl_graddev', 'rms_residual'),
        hi=0.01 * score['gnl_graddev']['rms_truth_dev'],
        note='1% of the true gradient deviation',
    )


@pytest.mark.integration
@pytest.mark.trxscan_motion
def test_trxscan_motion(data_dir, output_dir, working_dir):
    """Score eddy's motion parameters against the poses the simulator applied (5 mm / 2.8 deg).

    The fixture is one phase encoding with no fieldmap; fieldmap-less SDC is off so the run
    scores eddy alone.
    """
    score = _trxscan_run(
        'trxscan_motion',
        'motion',
        ['--sdc-anat-reference=none'],
        data_dir,
        output_dir,
        working_dir,
    )
    # Same axis, same sign. eddy's estimates vary with its thread count and the sloppy
    # settings: the 5 mm trans_y component scored 0.74 on CircleCI against 0.85 locally.
    # The applied rotations are small (rot_z under a degree) and eddy tracks them less tightly
    # than the translations at the fixtures' noise level; rot_y, the smallest, is not asserted.
    for axis in ('trans_x', 'trans_y', 'trans_z'):
        _expect(score, ('motion', axis, 'corr'), lo=0.6, note='eddy vs applied, same axis')
    _expect(score, ('motion', 'rot_x', 'corr'), lo=0.5, note='eddy vs applied 2.7 deg rotation')
    _expect(score, ('motion', 'rot_z', 'corr'), lo=0.35, note='eddy vs applied 0.8 deg rotation')
    # eddy under --sloppy recovers the shape of the trace (corr 0.83-0.95 on CircleCI) but
    # only a fraction of its amplitude, and the fraction moves between runs: rot_x 0.33 on
    # CircleCI against 0.5 locally. The bound keeps "a fraction", not "most of it".
    for axis in ('trans_y', 'rot_x'):  # the large components
        _expect(score, ('motion', axis, 'amplitude_ratio'), 0.25, 1.3, 'eddy / applied amplitude')


@pytest.mark.integration
@pytest.mark.trxscan_offsets
def test_trxscan_offsets(data_dir, output_dir, working_dir):
    """Score a subject who moved between the T1w and the DWI, and between the AP and PA series.

    The coregistration must recover the recorded movement and TOPUP must still correct the pair.
    """
    score = _trxscan_run(
        'trxscan_offsets', 'offsets', ['--sdc-method=topup'], data_dir, output_dir, working_dir
    )
    assert score['coreg_error']['truth'] == 'movement', 'scored against the recorded movement'
    _expect(score, ('coreg_error', 'rotation_deg'), hi=1.5)
    _expect(score, ('coreg_error', 'translation_mm'), hi=3.0)
    _expect(score, ('sdc', 'corr'), lo=0.95)
    _expect(score, ('sdc', 'slope'), 0.75, 1.15, 'TOPUP with the PA series moved')
    _expect(
        score,
        ('b0_corrected_vs_clean',),
        lo=score['b0_uncorrected_vs_clean'] + 0.05,
        note=f'uncorrected b0 scores {score["b0_uncorrected_vs_clean"]:.3f}',
    )


@pytest.mark.integration
@pytest.mark.trxscan_diffprep
def test_trxscan_diffprep(data_dir, output_dir, working_dir):
    """Score TORTOISE DIFFPREP motion/eddy correction plus DRBUDDI on the reverse-PE pair."""
    score = _trxscan_run(
        'trxscan_diffprep',
        'rpe',
        ['--hmc-method=tortoise', '--sdc-method=drbuddi'],
        data_dir,
        output_dir,
        working_dir,
    )
    _expect(score, ('sdc', 'corr'), lo=0.95, note='right pattern and sign')
    _expect(score, ('sdc', 'slope'), 0.8, 1.1)
    _expect(
        score,
        ('b0_corrected_vs_clean',),
        lo=score['b0_uncorrected_vs_clean'] + 0.15,
        note=f'uncorrected b0 scores {score["b0_uncorrected_vs_clean"]:.3f}',
    )
    _expect(score, ('coreg_error', 'rotation_deg'), hi=1.0)
    _expect(score, ('coreg_error', 'translation_mm'), hi=1.5)
    field_error, largest = _diffprep_field_error(os.path.join(working_dir, 'trxscan_diffprep'))
    _expect(
        {'diffprep_field_rel_rms': field_error},
        ('diffprep_field_rel_rms',),
        hi=1e-3,
        note=f"the worst volume's displacement field vs DIFFPREP's own resampling "
        f'(largest displacement {largest:.2f} mm)',
    )


def _diffprep_field_error(work_dir):
    """Return the worst relative RMS of the fields vs DIFFPREP, and their largest displacement.

    The output is resampled from DIFFPREP's input through displacement fields
    (``diffprep_warps``). Applied alone with ANTs, with DIFFPREP's cubic B-spline and its
    clamp at zero, each must reproduce DIFFPREP's own resampling of that volume
    (``split_outputs``), away from the edges of the grid.
    """
    import nibabel as nb
    import numpy as np
    from nipype.interfaces import ants

    warps = sorted(Path(work_dir).rglob('diffprep_warps/diffprep_warp_*.nii'))
    assert warps, f'No DIFFPREP displacement fields under {work_dir}'
    worst = largest = 0.0
    for warp in warps:
        vol = warp.stem.rsplit('_', 1)[1]
        source = warp.with_name(f'diffprep_input_{vol}.nii.gz')
        applied = ants.ApplyTransforms(
            dimension=3,
            input_image=str(source),
            reference_image=str(source),
            transforms=[str(warp)],
            interpolation='BSpline',
            interpolation_parameters=(3,),
            output_image=str(warp.with_name(f'check_{vol}.nii.gz')),
        ).run()
        ours = nb.load(applied.outputs.output_image).get_fdata()[3:-3, 3:-3, 3:-3]
        ours = np.clip(ours, 0, None)
        corrected = warp.parent.parent / 'split_outputs' / f'diffprep_vol_{vol}.nii.gz'
        theirs = nb.load(corrected).get_fdata()[3:-3, 3:-3, 3:-3]
        bright = theirs > np.percentile(theirs, 60)
        error = np.sqrt(np.mean((ours - theirs)[bright] ** 2)) / np.mean(theirs[bright])
        worst = max(worst, error)
        field = np.asanyarray(nb.load(warp).dataobj)
        largest = max(largest, float(np.linalg.norm(field, axis=-1).max()))
    return worst, largest


@pytest.mark.integration
@pytest.mark.trxscan_unpile
def test_trxscan_unpile(data_dir, output_dir, working_dir):
    """Score unpile against the T2w: one series, no fieldmap, the subject's T2w, after eddy.

    With ``--sdc-fieldmapless-method unpile --sdc-anat-reference t2w`` the T2w is placed on
    the motion-corrected b=0 (rotation search plus a masked rigid), and unpile fits the field
    and a rigid refinement of the T2w position together, on a 2 mm grid so that the T2w keeps
    its detail. The fixture simulates the non-brain head, so the T2w has scalp and eyes to
    match against as on real data. The corrected b=0 is required to beat the acquired one
    against the clean b=0.
    """
    score = _trxscan_run(
        'trxscan_unpile',
        'fieldmapless',
        ['--sdc-fieldmapless-method=unpile', '--sdc-anat-reference=t2w'],
        data_dir,
        output_dir,
        working_dir,
    )
    # Measured 0.81 / 0.69 / 3.5 of 5.2 mm, corrected b=0 0.72 vs acquired 0.63 (2026-10-12).
    _expect(score, ('sdc', 'corr'), lo=0.7, note='right pattern and sign')
    _expect(score, ('sdc', 'slope'), 0.5, 1.1, 'estimated / true PE displacement')
    _expect(
        score,
        ('b0_corrected_vs_clean',),
        lo=score['b0_uncorrected_vs_clean'],
        note=f'above the acquired b=0 ({score["b0_uncorrected_vs_clean"]:.3f}) vs the clean b=0',
    )
    _expect(score, ('fd_mean_mm',), hi=0.1, note='the object does not move')
    _expect(score, ('coreg_error', 'rotation_deg'), hi=1.0)
    _expect(score, ('coreg_error', 'translation_mm'), hi=2.0)


@pytest.mark.integration
@pytest.mark.trxscan_gre_unpile
@pytest.mark.skipif(
    not GRE_SEEDS_UNPILE,
    reason=(
        'GRE priors for unpile are disabled (fieldmap.base.GRE_SEEDS_UNPILE); '
        'this test is not in the CircleCI matrix until they are re-enabled'
    ),
)
def test_trxscan_gre_unpile(data_dir, output_dir, working_dir):
    """Score unpile refining a GRE fieldmap, on the moved-subject phasediff fixture.

    ``--force sdc-anat-reference`` keeps unpile in charge although a GRE fieldmap is present;
    the fieldmap is registered to the b=0 as usual (scored as ``fmap2ref`` against the offset
    the fixture gave it) and then handed to unpile as the prior of its fit against the T2w,
    which refines the fieldmap's position. Scored: the fieldmap-to-EPI registration, the
    field (the registered fieldmap alone reaches 0.99 / 0.98 of the true slope on this
    fixture, so the refinement must keep it; the shim term lowered the slope to 0.83 and
    is not enabled), the coregistration, and motion on a static object.
    """
    score = _trxscan_run(
        'trxscan_gre_unpile',
        'phasediff',
        [
            '--sdc-fieldmapless-method=unpile',
            '--sdc-anat-reference=t2w',
            '--force',
            'sdc-anat-reference',
        ],
        data_dir,
        output_dir,
        working_dir,
    )
    # The fieldmap is registered to the eddy-resampled b=0 here (the GRE-in-eddy path
    # registers it to the pre-eddy reference); under --sloppy that rigid lands within
    # 1.0-1.1 deg of the recorded movement.
    _expect(score, ('fmap2ref', 'rotation_deg'), hi=1.5)
    _expect(score, ('fmap2ref', 'translation_mm'), hi=1.0)
    _expect(score, ('coreg_error', 'rotation_deg'), hi=1.0)
    _expect(score, ('coreg_error', 'translation_mm'), hi=3.0)
    _expect(score, ('sdc', 'corr'), lo=0.9, note='the refined fieldmap keeps the measured field')
    _expect(score, ('sdc', 'slope'), 0.85, 1.15)
    _expect(score, ('fd_mean_mm',), hi=0.1, note='the object does not move')


@pytest.mark.integration
@pytest.mark.trxscan_synb0
def test_trxscan_synb0(data_dir, output_dir, working_dir):
    """Score the SynB0 + TOPUP fieldmap-less correction after DIFFPREP.

    One phase encoding, no fieldmap, ``--hmc-method tortoise`` and ``--sdc-anat-reference
    synb0`` (the default method once a reference is named). The U-Net
    copies part of the b=0's distortion into the synthetic b=0, so TOPUP recovers only part of
    the field (about half on this fixture): the slope bound is "a real fraction with the right
    sign", not "all of it".
    """
    score = _trxscan_run(
        'trxscan_synb0',
        'fieldmapless',
        ['--hmc-method=tortoise', '--sdc-anat-reference=synb0'],
        data_dir,
        output_dir,
        working_dir,
    )
    _expect(score, ('sdc', 'corr'), lo=0.5, note='right pattern and sign')
    _expect(score, ('sdc', 'slope'), 0.25, 1.0, 'estimated / true PE displacement')
    _expect(
        score,
        ('sdc', 'rms_residual'),
        hi=score['sdc']['rms_truth'],
        note=f'below the {score["sdc"]["rms_truth"]:.2f} mm rms true displacement',
    )
    _expect(score, ('fd_mean_mm',), hi=1.0, note='the object does not move')
    _expect(score, ('coreg_error', 'rotation_deg'), hi=1.0)


def _check_arg_specified(argname, arglist):
    for arg in arglist:
        if arg.startswith(argname):
            return True
    return False


def _update_resources(parameters):
    """Set the number of CPUs used for testing.

    We should use all the available CPUs for testing.

    Sometimes a test will set a specific amount of cpus. In that
    case, the number should be kept. Otherwise, try to read the
    env variable (specified in each job in config.yml). If
    this variable doesn't work, just set it to 4.
    """
    # CircleCI exports CIRCLE_CPUS (see .circleci/continue_config.yml); CIRCLECPUS is the old name
    nthreads = int(os.environ.get('CIRCLE_CPUS', os.environ.get('CIRCLECPUS', DEFAULT_NUM_CPUS)))
    if not _check_arg_specified('--nthreads', parameters):
        parameters.append(f'--nthreads={nthreads}')
    if not _check_arg_specified('--omp-nthreads', parameters):
        parameters.append(f'--omp-nthreads={nthreads}')
    return parameters


def _run_and_generate(test_name, parameters, test_main=False, check_outputs=True):
    from qsiprep import config

    # TODO: Add --clean-workdir param to CLI
    parameters.append('--stop-on-first-crash')
    parameters.append('--notrack')
    parameters.append('-vv')

    # Update resource parameters
    parameters = _update_resources(parameters)

    if test_main:
        # This runs, but for some reason doesn't count toward coverage.
        argv = ['qsiprep'] + parameters
        with patch.object(sys, 'argv', argv):
            with pytest.raises(SystemExit) as e:
                run.main()

            assert e.value.code == 0
    else:
        parse_args(parameters)
        config_file = config.execution.work_dir / f'config-{config.execution.run_uuid}.toml'
        config.loggers.cli.warning(f'Saving config file to {config_file}')
        config.to_filename(config_file)

        retval = build_workflow(config_file, retval={})
        qsiprep_wf = retval['workflow']
        build_boilerplate(str(config_file), qsiprep_wf)
        config.loggers.workflow.log(
            15,
            '\n'.join(['config:'] + [f'\t\t{s}' for s in config.dumps().splitlines()]),
        )

        qsiprep_wf.run(**config.nipype.get_plugin())

        boiler_file = config.execution.output_dir / 'logs' / 'CITATION.md'
        if boiler_file.exists():
            if config.environment.exec_env in (
                'apptainer',
                'singularity',
                'docker',
            ):
                boiler_file = Path('<OUTPUT_PATH>') / boiler_file.relative_to(
                    config.execution.output_dir
                )
            config.loggers.workflow.log(
                25,
                'Works derived from this QSIPrep execution should include the '
                f'boilerplate text found in {boiler_file}.',
            )

        write_derivative_description(config.execution.bids_dir, config.execution.output_dir)
        failed_reports = generate_reports(
            processing_list=config.execution.processing_list,
            subject_anatomical_reference=config.workflow.subject_anatomical_reference,
            report_output_level=config.execution.report_output_level,
            output_dir=config.execution.output_dir,
            run_uuid=config.execution.run_uuid,
        )
        assert not failed_reports
        write_derivative_description(
            config.execution.bids_dir,
            config.execution.output_dir,
            # dataset_links=config.execution.dataset_links,
        )
        write_bidsignore(config.execution.output_dir)

    if check_outputs:
        output_list_file = os.path.join(get_test_data_path(), f'{test_name}_outputs.txt')
        optional_outputs_list = os.path.join(
            get_test_data_path(), f'{test_name}_optional_outputs.txt'
        )
        if not os.path.isfile(optional_outputs_list):
            optional_outputs_list = None

        check_generated_files(config.execution.output_dir, output_list_file, optional_outputs_list)


def test_parser_help_formats():
    """``qsiprep --help`` must render.

    argparse applies %-formatting to every help string, so a literal percent
    sign in a help string must be written as ``%%``; a bare one raises
    ValueError only when the help text is rendered, which no other test does.
    """
    from qsiprep.cli.parser import _build_parser

    parser = _build_parser()
    help_text = parser.format_help()
    assert '--output-spaces' in help_text
    # --output-spaces has a default, so it is not a required argument
    (required,) = [group for group in parser._action_groups if group.title == 'Required arguments']
    assert '--output-spaces' not in {
        option for action in required._group_actions for option in action.option_strings
    }
    for action in parser._actions:
        if action.help and action.help is not argparse.SUPPRESS:
            parser._get_formatter()._expand_help(action)
