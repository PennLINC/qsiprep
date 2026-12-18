"""Tests for the command line interface."""

import pytest
from niworkflows.utils.testing import generate_bids_skeleton


@pytest.fixture(autouse=True)
def _reset_execution_config():
    """Drop the execution state that parse_args writes to the config singleton.

    The cached BIDSLayout must go so each test indexes its own dataset. The session
    filter must go too: ``config.from_dict`` skips None values, so a test that passes
    ``--session-label`` leaves the filter behind for every later parse_args call in the
    same worker, which then exits with "No DWI files found with session filter".
    """
    from qsiprep import config

    def reset():
        config.execution._layout = None
        config.execution.bids_database_dir = None
        config.execution.session_label = None

    reset()
    yield
    reset()


def gen_layout(bids_dir, database_dir=None):
    """Generate a BIDSLayout object."""
    import re

    from bids.layout import BIDSLayout, BIDSLayoutIndexer

    _indexer = BIDSLayoutIndexer(
        validate=False,
        ignore=(
            'code',
            'stimuli',
            'sourcedata',
            'models',
            'derivatives',
            re.compile(r'^\.'),
            re.compile(r'sub-[a-zA-Z0-9]+(/ses-[a-zA-Z0-9]+)?/(beh|eeg|ieeg|meg|micr|perf)'),
        ),
    )

    layout_kwargs = {'indexer': _indexer}

    if database_dir:
        layout_kwargs['database_path'] = database_dir

    layout = BIDSLayout(bids_dir, **layout_kwargs)
    return layout


long = {
    '01': [
        {
            'session': '01',
            'anat': [{'suffix': 'T1w', 'metadata': {'EchoTime': 1}}],
            'dwi': [
                {
                    'dir': 'AP',
                    'run': '01',
                    'suffix': 'dwi',
                    'metadata': {
                        'RepetitionTime': 0.8,
                        'TotalReadoutTime': 0.5,
                        'PhaseEncodingDirection': 'j',
                    },
                },
                {
                    'dir': 'PA',
                    'run': '01',
                    'suffix': 'dwi',
                    'metadata': {
                        'RepetitionTime': 0.8,
                        'TotalReadoutTime': 0.5,
                        'PhaseEncodingDirection': 'j',
                    },
                },
            ],
        },
        {
            'session': '02',
            'anat': [{'suffix': 'T1w', 'metadata': {'EchoTime': 1}}],
            'dwi': [
                {
                    'dir': 'AP',
                    'run': '01',
                    'suffix': 'dwi',
                    'metadata': {
                        'RepetitionTime': 0.8,
                        'TotalReadoutTime': 0.5,
                        'PhaseEncodingDirection': 'j',
                    },
                },
                {
                    'dir': 'PA',
                    'run': '01',
                    'suffix': 'dwi',
                    'metadata': {
                        'RepetitionTime': 0.8,
                        'TotalReadoutTime': 0.5,
                        'PhaseEncodingDirection': 'j',
                    },
                },
            ],
        },
    ],
}

long2 = {
    '01': [
        {
            'session': 'full',
            'anat': [{'suffix': 'T1w', 'metadata': {'EchoTime': 1}}],
            'dwi': [
                {
                    'dir': 'AP',
                    'run': '01',
                    'suffix': 'dwi',
                    'metadata': {
                        'RepetitionTime': 0.8,
                        'TotalReadoutTime': 0.5,
                        'PhaseEncodingDirection': 'j',
                    },
                },
                {
                    'dir': 'PA',
                    'run': '01',
                    'suffix': 'dwi',
                    'metadata': {
                        'RepetitionTime': 0.8,
                        'TotalReadoutTime': 0.5,
                        'PhaseEncodingDirection': 'j',
                    },
                },
            ],
        },
        {
            'session': 'diffonly',
            'dwi': [
                {
                    'dir': 'AP',
                    'run': '01',
                    'suffix': 'dwi',
                    'metadata': {
                        'RepetitionTime': 0.8,
                        'TotalReadoutTime': 0.5,
                        'PhaseEncodingDirection': 'j',
                    },
                },
                {
                    'dir': 'PA',
                    'run': '01',
                    'suffix': 'dwi',
                    'metadata': {
                        'RepetitionTime': 0.8,
                        'TotalReadoutTime': 0.5,
                        'PhaseEncodingDirection': 'j',
                    },
                },
            ],
        },
    ],
}


@pytest.mark.parametrize(
    ('reference', 'requested', 'expected'),
    [
        ('sessionwise', 'auto', 'session'),
        ('unbiased', 'auto', 'root'),
        ('first-lex', 'auto', 'root'),
        ('sessionwise', 'root', 'root'),
        ('unbiased', 'session', 'session'),
        ('unbiased', 'subject', 'subject'),
    ],
)
def test_report_output_level(tmpdir, reference, requested, expected):
    """Test that --report-output-level=auto is resolved from the anatomical reference."""
    from qsiprep import config
    from qsiprep.cli.parser import parse_args

    full_name = f'report_output_level_{reference}_{requested}'

    bids_dir = tmpdir / full_name
    generate_bids_skeleton(str(bids_dir), long)

    work_dir = tmpdir / f'work_{full_name}'
    config.from_dict({'bids_dir': str(bids_dir), 'work_dir': str(work_dir)}, init=True)

    parse_args(
        [
            str(bids_dir),
            str(tmpdir / f'out_{full_name}'),
            'participant',
            '--participant-label',
            '01',
            '--subject-anatomical-reference',
            reference,
            '--report-output-level',
            requested,
            '--output-spaces',
            'acpc:res-2mm',
            'MNI152NLin2009cAsym',
            '--work-dir',
            str(work_dir),
            '--skip-bids-validation',
        ],
    )
    assert config.execution.report_output_level == expected


@pytest.mark.parametrize(
    ('flags', 'expected'),
    [
        ([], True),
        (['--stop-on-first-crash'], True),
        (['--no-stop-on-first-crash'], False),
    ],
)
def test_stop_on_first_crash(tmp_path, flags, expected):
    """Test that runs stop on the first crash unless --no-stop-on-first-crash is given."""
    from qsiprep import config
    from qsiprep.cli.parser import parse_args

    bids_dir = tmp_path / 'bids'
    generate_bids_skeleton(str(bids_dir), long)

    work_dir = tmp_path / 'work'
    config.from_dict({'bids_dir': str(bids_dir), 'work_dir': str(work_dir)}, init=True)

    # Start from the opposite value, so the test sees what parse_args writes
    config.nipype.stop_on_first_crash = not expected
    parse_args(
        [
            str(bids_dir),
            str(tmp_path / 'out'),
            'participant',
            '--participant-label',
            '01',
            '--output-spaces',
            'acpc:res-2mm',
            'MNI152NLin2009cAsym',
            '--work-dir',
            str(work_dir),
            '--skip-bids-validation',
            *flags,
        ],
    )
    assert config.nipype.stop_on_first_crash is expected


@pytest.mark.parametrize(
    ('name', 'skeleton', 'reference', 'expected'),
    [
        ('long', long, 'sessionwise', [['01', ['01']], ['01', ['02']]]),
        ('long', long, 'unbiased', [['01', ['01', '02']]]),
        ('long', long, 'first-lex', [['01', ['01', '02']]]),
        ('long2', long2, 'sessionwise', [['01', ['diffonly']], ['01', ['full']]]),
        ('long2', long2, 'unbiased', [['01', ['diffonly', 'full']]]),
        ('long2', long2, 'first-lex', [['01', ['diffonly', 'full']]]),
    ],
)
def _test_processing_list(tmpdir, name, skeleton, reference, expected):
    """Test qsiprep.cli.parser.parse_args.

    Unfortunately, parse_args isn't overwriting all of the Config object
    each time, so bad layouts are lingering across tests.
    I will re-enable this once I figure it out.
    """
    from qsiprep import config
    from qsiprep.cli.parser import parse_args

    full_name = f'{name}_{reference}'

    bids_dir = tmpdir / full_name
    generate_bids_skeleton(str(bids_dir), skeleton)

    config.from_dict({'bids_dir': str(bids_dir)}, init=True)

    parse_args(
        [
            str(bids_dir),
            str(tmpdir / f'out_{full_name}'),
            'participant',
            '--participant-label',
            '01',
            '--subject-anatomical-reference',
            reference,
            '--output-spaces',
            'acpc:res-2mm',
            'MNI152NLin2009cAsym',
            '--skip-bids-validation',
        ],
    )
    assert config.execution.processing_list == expected, config


def test_session_filter_without_dwi_is_rejected(tmp_path, capsys):
    """Test that a session filter matching only anatomical data is an error."""
    from qsiprep import config
    from qsiprep.cli.parser import parse_args

    bids_dir = tmp_path / 'bids'
    anat_only_session = {
        'session': 'anatonly',
        'anat': [{'suffix': 'T1w', 'metadata': {'EchoTime': 1}}],
    }
    generate_bids_skeleton(str(bids_dir), {'01': [long['01'][0], anat_only_session]})

    work_dir = tmp_path / 'work'
    config.from_dict({'bids_dir': str(bids_dir), 'work_dir': str(work_dir)}, init=True)
    with pytest.raises(SystemExit):
        parse_args(
            [
                str(bids_dir),
                str(tmp_path / 'out'),
                'participant',
                '--participant-label',
                '01',
                '--session-label',
                'anatonly',
                '--output-spaces',
                'acpc:res-2mm',
                '--work-dir',
                str(work_dir),
                '--skip-bids-validation',
            ],
        )

    assert 'No DWI files found with session filter' in capsys.readouterr().err


@pytest.mark.parametrize(
    ('name', 'skeleton', 'sessions', 'n_anats'),
    [
        ('long', long, ['01', '02'], [1, 1, 2]),
        ('long2', long2, ['diffonly', 'full'], [0, 1, 1]),
    ],
)
def test_collect_data(tmpdir, name, skeleton, sessions, n_anats):
    """Test qsiprep.utils.bids.collect_data."""
    import pprint

    from qsiprep.utils.bids import collect_data

    bids_dir = tmpdir / name

    generate_bids_skeleton(str(bids_dir), skeleton)
    participant_label = '01'

    subj_data = collect_data(
        bids_dir=str(bids_dir),
        participant_label=participant_label,
        session_label=sessions[0],
        filters=None,
        bids_validate=False,
        ignore=[],
    )[0]
    assert len(subj_data['t1w']) == n_anats[0], pprint.pformat(subj_data)

    subj_data = collect_data(
        bids_dir=str(bids_dir),
        participant_label=participant_label,
        session_label=sessions[1],
        filters=None,
        bids_validate=False,
        ignore=[],
    )[0]
    assert len(subj_data['t1w']) == n_anats[1], pprint.pformat(subj_data)

    subj_data = collect_data(
        bids_dir=str(bids_dir),
        participant_label=participant_label,
        session_label=sessions,
        filters=None,
        bids_validate=False,
        ignore=['t2w'],
    )[0]
    assert len(subj_data['t1w']) == n_anats[2], pprint.pformat(subj_data)
    assert len(subj_data['t2w']) == 0, pprint.pformat(subj_data)


@pytest.fixture
def minimal_args(tmp_path):
    """Return the arguments every qsiprep call needs, for parser-level tests."""
    bids_dir = tmp_path / 'bids'
    bids_dir.mkdir()
    return [
        str(bids_dir),
        str(tmp_path / 'out'),
        'participant',
        '--output-spaces',
        'acpc:res-2mm',
        'MNI152NLin2009cAsym',
    ]


def _dest(option):
    """Turn an option string back into the namespace attribute it sets."""
    return option.lstrip('-').replace('-', '_')


# (deprecated flag, the option it enables, the value that option is set to)
FORWARDED_FLAGS = []


@pytest.mark.parametrize(('flag', 'option', 'value'), FORWARDED_FLAGS)
def test_forwarded_flag_warns_and_enables_its_replacement(
    minimal_args, capsys, flag, option, value
):
    """Test that a deprecated flag warns, names its replacement, and turns it on."""
    from qsiprep.cli.parser import _build_parser

    parser = _build_parser()
    opts = parser.parse_args([*minimal_args, flag])

    warning = capsys.readouterr().err
    assert flag in warning
    assert 'deprecated' in warning
    assert f'{option} {value}' in warning

    assert getattr(opts, _dest(option)) == value
    # The deprecated flag itself must not reach the config object
    assert not hasattr(opts, _dest(flag))


@pytest.mark.parametrize(('flag', 'option', 'value'), FORWARDED_FLAGS)
def test_forwarded_flag_agrees_with_an_explicit_replacement(minimal_args, flag, option, value):
    """Test that a forwarded flag agrees with an explicit replacement.

    Asking for the same thing twice is not a conflict, in either order.
    """
    from qsiprep.cli.parser import _build_parser

    for extra_args in ([flag, option, value], [option, value, flag]):
        opts = _build_parser().parse_args(minimal_args + extra_args)
        assert getattr(opts, _dest(option)) == value


@pytest.mark.parametrize(('flag', 'option', 'value'), FORWARDED_FLAGS)
def test_forwarded_flag_conflicting_with_its_replacement_is_an_error(
    minimal_args, capsys, flag, option, value
):
    """Test that a forwarded flag conflicting with its replacement is an error.

    Silently picking a winner would hide half of what the user asked for.
    """
    from qsiprep.cli.parser import _build_parser

    # A value the flag does not forward to
    other = {
        'anat_modality': 'T2w',
        'subject_anatomical_reference': 'sessionwise',
    }[_dest(option)]

    for extra_args in ([flag, option, other], [option, other, flag]):
        with pytest.raises(SystemExit):
            _build_parser().parse_args(minimal_args + extra_args)
        assert 'conflicts with' in capsys.readouterr().err


@pytest.mark.parametrize(('flag', 'option', 'value'), FORWARDED_FLAGS)
def test_replacement_option_is_not_deprecated(minimal_args, capsys, flag, option, value):
    """Test that the replacement option is silent and takes effect."""
    from qsiprep.cli.parser import _build_parser

    parser = _build_parser()
    opts = parser.parse_args([*minimal_args, option, value])

    assert capsys.readouterr().err == ''
    assert getattr(opts, _dest(option)) == value


def test_prefer_dedicated_fmaps_is_removed(minimal_args, capsys):
    """Test that the parser no longer accepts --prefer-dedicated-fmaps."""
    from qsiprep.cli.parser import _build_parser

    with pytest.raises(SystemExit):
        _build_parser().parse_args([*minimal_args, '--prefer-dedicated-fmaps'])

    assert 'unrecognized arguments: --prefer-dedicated-fmaps' in capsys.readouterr().err


def test_ignore_accepts_shims_and_fov(minimal_args):
    """Test that --ignore accepts 'shims' and 'fov'.

    The grouping honors both; they must be reachable from the CLI.
    """
    from qsiprep.cli.parser import _build_parser

    opts = _build_parser().parse_args([*minimal_args, '--ignore', 'shims', 'fov'])
    assert opts.ignore == ['shims', 'fov']


# --- The method axes (--hmc-method/--sdc-method) ---


def _parse(minimal_args, *extra):
    from qsiprep.cli.parser import _build_parser

    return _build_parser().parse_args([*minimal_args, *extra])


def test_method_axis_defaults(minimal_args, capsys):
    opts = _parse(minimal_args)
    assert capsys.readouterr().err == ''
    assert opts.hmc_method == 'eddy'
    assert opts.shoreline_model is None
    assert opts.shoreline_config is None
    assert opts.shoreline_iters is None
    assert opts.hmc_transform is None
    assert opts.sdc_method == 'topup'


def test_hmc_method_shoreline_gets_model_and_drbuddi(minimal_args):
    opts = _parse(minimal_args, '--hmc-method', 'shoreline')
    assert opts.shoreline_model == '3dshore'
    assert opts.shoreline_iters == 2
    assert opts.hmc_transform == 'Affine'
    assert opts.sdc_method == 'drbuddi'


def test_hmc_method_tortoise_auto_resolves_drbuddi(minimal_args):
    """Test that --hmc-method tortoise resolves the SDC method to DRBUDDI.

    The legacy TOPUP default never produced a working DIFFPREP run.
    """
    opts = _parse(minimal_args, '--hmc-method', 'tortoise')
    assert opts.sdc_method == 'drbuddi'


@pytest.mark.parametrize(
    ('flag', 'value'), [('--hmc-model', 'eddy'), ('--pepolar-method', 'TOPUP')]
)
def test_removed_method_flags_are_rejected(minimal_args, capsys, flag, value):
    with pytest.raises(SystemExit):
        _parse(minimal_args, flag, value)
    assert 'unrecognized arguments' in capsys.readouterr().err


@pytest.mark.parametrize('hmc_method', ['shoreline', 'tortoise'])
@pytest.mark.parametrize('sdc_method', ['topup', 'topup+drbuddi'])
def test_explicit_topup_requires_eddy(minimal_args, capsys, hmc_method, sdc_method):
    with pytest.raises(SystemExit):
        _parse(minimal_args, '--hmc-method', hmc_method, '--sdc-method', sdc_method)
    assert 'requires --hmc-method eddy' in capsys.readouterr().err


def _shoreline_json(tmp_path, name='shoreline.json', **settings):
    import json

    path = tmp_path / name
    path.write_text(json.dumps(settings))
    return str(path)


def test_shoreline_config_values_reach_the_namespace(minimal_args, tmp_path):
    from pathlib import Path

    cfg = _shoreline_json(tmp_path, model='tensor', iters=3, transform='Rigid')
    opts = _parse(minimal_args, '--hmc-method', 'shoreline', '--shoreline-config', cfg)
    assert opts.shoreline_config == Path(cfg).absolute()
    assert opts.shoreline_model == 'tensor'
    assert opts.shoreline_iters == 3
    assert opts.hmc_transform == 'Rigid'


@pytest.mark.parametrize(
    'method_args', [[], ['--hmc-method', 'eddy'], ['--hmc-method', 'tortoise']]
)
def test_shoreline_config_requires_shoreline_method(minimal_args, tmp_path, capsys, method_args):
    cfg = _shoreline_json(tmp_path, model='tensor')
    with pytest.raises(SystemExit):
        _parse(minimal_args, *method_args, '--shoreline-config', cfg)
    assert '--shoreline-config requires --hmc-method shoreline' in capsys.readouterr().err


def test_invalid_shoreline_config_is_a_parse_error(minimal_args, tmp_path, capsys):
    cfg = _shoreline_json(tmp_path, iter=3)
    with pytest.raises(SystemExit):
        _parse(minimal_args, '--hmc-method', 'shoreline', '--shoreline-config', cfg)
    assert 'unknown key' in capsys.readouterr().err


@pytest.mark.parametrize(
    ('flag', 'value'),
    [('--shoreline-model', 'tensor'), ('--shoreline-iters', '3'), ('--hmc-transform', 'Rigid')],
)
def test_removed_shoreline_flags_are_rejected(minimal_args, capsys, flag, value):
    with pytest.raises(SystemExit):
        _parse(minimal_args, '--hmc-method', 'shoreline', flag, value)
    assert 'unrecognized arguments' in capsys.readouterr().err


_SHORELINE_KEYS = ('shoreline_config', 'shoreline_model', 'shoreline_iters', 'hmc_transform')


@pytest.fixture
def restore_shoreline_config():
    """Yield qsiprep.config, restoring the SHORELine block that parse_args writes."""
    from qsiprep import config

    saved = {key: getattr(config.workflow, key) for key in _SHORELINE_KEYS}
    yield config
    for key, value in saved.items():
        setattr(config.workflow, key, value)


def test_shoreline_config_survives_a_config_round_trip(
    minimal_args, tmp_path, restore_shoreline_config
):
    """Test that the SHORELine config survives a config round trip.

    A Path must be written as a path string, not the literal "PosixPath('...')".
    """
    from pathlib import Path

    import toml

    config = restore_shoreline_config
    cfg = _shoreline_json(tmp_path, model='tensor')
    opts = _parse(minimal_args, '--hmc-method', 'shoreline', '--shoreline-config', cfg)
    config.workflow.load({'shoreline_config': opts.shoreline_config}, init=False)
    dumped = toml.dumps({'workflow': config.workflow.get()})
    assert 'PosixPath(' not in dumped
    config.workflow.shoreline_config = None
    config.workflow.load(toml.loads(dumped)['workflow'], init=False)
    assert config.workflow.shoreline_config == Path(cfg).absolute()


def _parse_with_config_file(tmp_path, toml_text, *extra):
    """Run the real parse_args, loading ``toml_text`` as a --config-file."""
    from qsiprep import config
    from qsiprep.cli.parser import parse_args

    bids_dir = tmp_path / 'bids'
    generate_bids_skeleton(str(bids_dir), long)
    work_dir = tmp_path / 'work'
    config_file = tmp_path / 'previous.toml'
    config_file.write_text(toml_text)
    config.from_dict({'bids_dir': str(bids_dir), 'work_dir': str(work_dir)}, init=True)
    parse_args(
        [
            str(bids_dir),
            str(tmp_path / 'out'),
            'participant',
            '--participant-label',
            '01',
            '--output-spaces',
            'acpc:res-2mm',
            '--work-dir',
            str(work_dir),
            '--skip-bids-validation',
            '--config-file',
            str(config_file),
            *extra,
        ]
    )
    return config


def test_config_file_reload_drops_stale_shoreline_settings(tmp_path, restore_shoreline_config):
    """Test that reloading a config file drops stale SHORELine settings.

    An old eddy config.toml carried hmc_transform/shoreline_iters; they must not survive.
    """
    config = _parse_with_config_file(
        tmp_path,
        '[workflow]\nhmc_model = "eddy"\nhmc_transform = "Affine"\nshoreline_iters = 2\n',
    )
    for key in _SHORELINE_KEYS:
        assert getattr(config.workflow, key) is None, key


def _previous_shoreline_toml(tmp_path):
    old_json = _shoreline_json(tmp_path, name='old.json', model='tensor', iters=5)
    return (
        '[workflow]\n'
        f'shoreline_config = "{old_json}"\n'
        'shoreline_model = "tensor"\n'
        'shoreline_iters = 5\n'
        'hmc_transform = "Rigid"\n'
    )


def test_config_file_reload_uses_command_line_shoreline_defaults(
    tmp_path, restore_shoreline_config
):
    config = _parse_with_config_file(
        tmp_path, _previous_shoreline_toml(tmp_path), '--hmc-method', 'shoreline'
    )
    assert config.workflow.shoreline_config is None
    assert config.workflow.shoreline_model == '3dshore'
    assert config.workflow.shoreline_iters == 2
    assert config.workflow.hmc_transform == 'Affine'


def test_config_file_reload_uses_command_line_shoreline_config(tmp_path, restore_shoreline_config):
    from pathlib import Path

    new_json = _shoreline_json(tmp_path, name='new.json', iters=3, transform='Rigid')
    config = _parse_with_config_file(
        tmp_path,
        _previous_shoreline_toml(tmp_path),
        '--hmc-method',
        'shoreline',
        '--shoreline-config',
        new_json,
    )
    assert config.workflow.shoreline_config == Path(new_json).absolute()
    assert config.workflow.shoreline_model == '3dshore'
    assert config.workflow.shoreline_iters == 3
    assert config.workflow.hmc_transform == 'Rigid'


def _dwidenoise2_json(tmp_path, name='dwidenoise2.json', **settings):
    import json

    path = tmp_path / name
    path.write_text(json.dumps(settings))
    return str(path)


def test_dwidenoise2_config_reaches_the_namespace(minimal_args, tmp_path):
    from pathlib import Path

    cfg = _dwidenoise2_json(tmp_path, decomposition='selfadjoint')
    opts = _parse(minimal_args, '--denoise-method', 'dwidenoise2', '--denoise-config', cfg)
    assert opts.denoise_method == 'dwidenoise2'
    assert opts.denoise_config == Path(cfg).absolute()


def test_dwidenoise2_config_defaults_to_none(minimal_args):
    assert _parse(minimal_args, '--denoise-method', 'dwidenoise2').denoise_config is None


def test_svht_methods_are_accepted(minimal_args):
    opts = _parse(minimal_args, '--denoise-method', 'svht', '--unringing-method', 'svht')
    assert opts.denoise_method == 'svht'
    assert opts.unringing_method == 'svht'


@pytest.mark.parametrize(
    'method_args',
    [
        [],
        ['--denoise-method', 'dwidenoise'],
        ['--denoise-method', 'patch2self'],
        ['--denoise-method', 'none'],
    ],
)
def test_denoise_config_requires_a_configurable_method(
    minimal_args, tmp_path, capsys, method_args
):
    cfg = _dwidenoise2_json(tmp_path)
    with pytest.raises(SystemExit):
        _parse(minimal_args, *method_args, '--denoise-config', cfg)
    assert '--denoise-config requires --denoise-method dwidenoise2 or svht' in (
        capsys.readouterr().err
    )


def test_svht_config_reaches_the_namespace(minimal_args, tmp_path):
    from pathlib import Path

    cfg = _dwidenoise2_json(tmp_path, name='svht.json', demean='none', shape='cube')
    opts = _parse(minimal_args, '--denoise-method', 'svht', '--denoise-config', cfg)
    assert opts.denoise_config == Path(cfg).absolute()


def test_denoise_config_is_checked_against_the_method(minimal_args, tmp_path, capsys):
    """Test that a file is read with the keys of the selected method, not the other one."""
    cfg = _dwidenoise2_json(tmp_path, decomposition='selfadjoint')
    with pytest.raises(SystemExit):
        _parse(minimal_args, '--denoise-method', 'svht', '--denoise-config', cfg)
    assert 'svht configuration file' in capsys.readouterr().err


def test_old_dwidenoise2_config_flag_is_removed(minimal_args, tmp_path, capsys):
    cfg = _dwidenoise2_json(tmp_path)
    with pytest.raises(SystemExit):
        _parse(minimal_args, '--denoise-method', 'dwidenoise2', '--dwidenoise2-config', cfg)
    assert 'unrecognized arguments' in capsys.readouterr().err


def test_invalid_dwidenoise2_config_is_a_parse_error(minimal_args, tmp_path, capsys):
    cfg = _dwidenoise2_json(tmp_path, schedule=[{'kernel': 'rank'}])
    with pytest.raises(SystemExit):
        _parse(minimal_args, '--denoise-method', 'dwidenoise2', '--denoise-config', cfg)
    assert 'first schedule row' in capsys.readouterr().err


@pytest.mark.parametrize(
    'spec', ['dwidenoise2;demodulate:apc', 'dwidenoise2;schedule:vlarge', 'dwidenoise;x:y']
)
def test_semicolon_denoise_parameters_are_rejected(minimal_args, capsys, spec):
    with pytest.raises(SystemExit):
        _parse(minimal_args, '--denoise-method', spec)
    assert 'invalid choice' in capsys.readouterr().err


@pytest.fixture
def restore_dwidenoise2_config():
    """Yield qsiprep.config, restoring the dwidenoise2 settings that parse_args writes."""
    from qsiprep import config

    saved = (config.workflow.denoise_method, config.workflow.denoise_config)
    yield config
    config.workflow.denoise_method, config.workflow.denoise_config = saved


def test_dwidenoise2_config_survives_a_config_round_trip(
    minimal_args, tmp_path, monkeypatch, restore_dwidenoise2_config
):
    """Test that the dwidenoise2 config survives a config round trip.

    A relative path is stored as an absolute path string, not "PosixPath('...')".
    """
    from pathlib import Path

    import toml

    config = restore_dwidenoise2_config
    _dwidenoise2_json(tmp_path)
    monkeypatch.chdir(tmp_path)
    opts = _parse(
        minimal_args, '--denoise-method', 'dwidenoise2', '--denoise-config', 'dwidenoise2.json'
    )
    config.workflow.load({'denoise_config': opts.denoise_config}, init=False)
    dumped = toml.dumps({'workflow': config.workflow.get()})
    assert 'PosixPath(' not in dumped
    config.workflow.denoise_config = None
    config.workflow.load(toml.loads(dumped)['workflow'], init=False)
    assert config.workflow.denoise_config == tmp_path / 'dwidenoise2.json'
    assert Path(config.workflow.denoise_config).is_absolute()


def test_config_file_reload_drops_stale_dwidenoise2_config(tmp_path, restore_dwidenoise2_config):
    """Test that reloading a config file drops a stale dwidenoise2 config.

    A --config-file must not supply a dwidenoise2 config the command line did not give.
    """
    old_json = _dwidenoise2_json(tmp_path, name='old.json', decomposition='selfadjoint')
    config = _parse_with_config_file(
        tmp_path,
        f'[workflow]\ndenoise_method = "dwidenoise2"\ndenoise_config = "{old_json}"\n',
        '--denoise-method',
        'dwidenoise2',
    )
    assert config.workflow.denoise_config is None


def test_sdc_anat_reference_parses(minimal_args):
    opts = _parse(minimal_args)
    assert opts.sdc_anat_reference == 'none'
    assert opts.sdc_fieldmapless_method == 'topup'
    opts = _parse(
        minimal_args,
        '--hmc-method',
        'tortoise',
        '--sdc-fieldmapless-method',
        'unpile',
        '--sdc-anat-reference',
        't2w',
    )
    assert opts.sdc_anat_reference == 't2w'
    assert opts.sdc_fieldmapless_method == 'unpile'
    assert opts.force_sdc_anat_reference is False


@pytest.mark.parametrize(
    ('method', 'reference'),
    [
        ('topup', 'synb0'),
        ('syn', 'synb0'),
        ('syn', 'invt1w'),
        ('unpile', 't2w'),
        ('unpile', 'synb0'),
    ],
)
def test_valid_fieldmapless_pairs_parse(minimal_args, method, reference):
    opts = _parse(
        minimal_args,
        '--hmc-method',
        'tortoise',
        '--sdc-fieldmapless-method',
        method,
        '--sdc-anat-reference',
        reference,
    )
    assert (opts.sdc_fieldmapless_method, opts.sdc_anat_reference) == (method, reference)


@pytest.mark.parametrize(
    ('method', 'reference', 'hint'),
    [
        ('topup', 'invt1w', '--sdc-fieldmapless-method syn'),
        ('topup', 't2w', '--sdc-fieldmapless-method unpile'),
        ('syn', 't2w', '--sdc-fieldmapless-method unpile'),
        ('unpile', 'invt1w', '--sdc-fieldmapless-method syn'),
    ],
)
def test_invalid_fieldmapless_pairs_are_rejected(minimal_args, capsys, method, reference, hint):
    with pytest.raises(SystemExit):
        _parse(
            minimal_args,
            '--hmc-method',
            'tortoise',
            '--sdc-fieldmapless-method',
            method,
            '--sdc-anat-reference',
            reference,
        )
    assert hint in capsys.readouterr().err


def test_auto_reference_is_gone(minimal_args):
    with pytest.raises(SystemExit):
        _parse(minimal_args, '--sdc-anat-reference', 'auto')


@pytest.mark.parametrize('hmc', ['eddy', 'shoreline', 'tortoise'])
def test_unpile_parses_with_every_hmc_method(minimal_args, hmc):
    opts = _parse(
        minimal_args,
        '--hmc-method',
        hmc,
        '--sdc-fieldmapless-method',
        'unpile',
        '--sdc-anat-reference',
        't2w',
    )
    assert (opts.sdc_fieldmapless_method, opts.sdc_anat_reference) == ('unpile', 't2w')


def test_force_one_pass_sdc_parses(minimal_args):
    assert _parse(minimal_args).two_pass_sdc is True
    assert _parse(minimal_args, '--force', 'one-pass-sdc').two_pass_sdc is False


def test_force_sdc_anat_reference_parses(minimal_args):
    assert _parse(minimal_args).force == []
    opts = _parse(minimal_args, '--sdc-anat-reference', 'synb0', '--force', 'sdc-anat-reference')
    assert opts.force == ['sdc-anat-reference']
    assert opts.force_sdc_anat_reference is True


def test_force_sdc_anat_reference_requires_a_reference(minimal_args, capsys):
    with pytest.raises(SystemExit):
        _parse(minimal_args, '--sdc-anat-reference', 'none', '--force', 'sdc-anat-reference')
    assert 'requires an anatomical SDC reference' in capsys.readouterr().err


@pytest.mark.parametrize(('method', 'reference'), [('topup', 'synb0'), ('syn', 'invt1w')])
@pytest.mark.parametrize('modality', ['T2w', 'none'])
def test_t1w_derived_references_require_t1w_modality(
    minimal_args, capsys, method, reference, modality
):
    """A T1w-derived reference needs the T1w; the error names the way out."""
    args = ['--anat-modality', modality]
    args += ['--sdc-fieldmapless-method', method, '--sdc-anat-reference', reference]
    with pytest.raises(SystemExit):
        _parse(minimal_args, *args)
    err = capsys.readouterr().err
    assert 'requires --anat-modality T1w' in err
    assert '--sdc-anat-reference none' in err

    assert (
        _parse(
            minimal_args, '--anat-modality', modality, '--sdc-anat-reference', 'none'
        ).sdc_anat_reference
        == 'none'
    )


def test_force_gre_sdc_after_eddy_is_off_and_warns_of_removal(minimal_args, capsys):
    assert 'gre-sdc-after-eddy' not in _parse(minimal_args).force
    capsys.readouterr()
    assert 'gre-sdc-after-eddy' in _parse(minimal_args, '--force', 'gre-sdc-after-eddy').force
    assert 'scheduled for removal' in capsys.readouterr().err


def test_force_gre_sdc_after_eddy_requires_eddy(minimal_args, capsys):
    with pytest.raises(SystemExit):
        _parse(minimal_args, '--hmc-method', 'tortoise', '--force', 'gre-sdc-after-eddy')
    assert '--force gre-sdc-after-eddy requires --hmc-method eddy' in capsys.readouterr().err


def test_shoreline_selection_warns_of_removal(minimal_args, capsys):
    _parse(minimal_args, '--hmc-method', 'shoreline')
    assert 'scheduled for removal' in capsys.readouterr().err


def test_parser_defaults_to_stable_mrtrix(tmp_path):
    """Test that the parser defaults to a released MRtrix3, so existing runs are unchanged."""
    from qsiprep.cli.parser import _build_parser

    parser = _build_parser()
    bids = tmp_path / 'bids'
    bids.mkdir()
    out = tmp_path / 'out'
    opts = parser.parse_args(
        [str(bids), str(out), 'participant', '--output-spaces', 'acpc:res-2mm']
    )
    assert opts.mrtrix_version == 'stable'


def test_parser_accepts_dev_mrtrix(tmp_path):
    """Test that the parser accepts ``dev`` as the MRtrix3 version.

    ``dev`` selects the development branch, which is what complex mrdegibbs needs.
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
            '--mrtrix-version',
            'dev',
            '--output-spaces',
            'acpc:res-2mm',
        ]
    )
    assert opts.mrtrix_version == 'dev'


def test_parser_rejects_unknown_mrtrix_version(tmp_path):
    """Test that version strings are rejected; the flag names installations, not releases."""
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
                '--mrtrix-version',
                '3.0.8',
                '--output-spaces',
                'acpc:res-2mm',
            ]
        )


def _cli_base(tmp_path):
    """Return minimal valid positional args for the parser.

    ``bids_dir`` goes through ``_path_exists`` (``qsiprep/cli/parser.py``), which
    calls ``parser.error`` when the directory is missing -- so both directories
    must exist, or a test asserting ``SystemExit`` passes because the path was
    invalid rather than because the option under test was removed.
    """
    bids_dir = tmp_path / 'bids'
    bids_dir.mkdir()
    out_dir = tmp_path / 'out'
    out_dir.mkdir()
    return [str(bids_dir), str(out_dir), 'participant', '--output-spaces', 'acpc:res-2mm']


def test_cli_base_is_itself_valid(tmp_path):
    """Test that the base CLI arguments are themselves valid.

    Guard the guard: every option test below is meaningless if this fails.
    """
    from qsiprep.cli.parser import _build_parser

    _build_parser().parse_args(_cli_base(tmp_path))


def test_dwi2anat_dof_replaces_b0_to_anat_transform(tmp_path):
    """Test that --dwi2anat-dof replaces --b0-to-anat-transform.

    The option changed name, type and spelling of its values.
    """
    from qsiprep.cli.parser import _build_parser

    parser = _build_parser()
    base = _cli_base(tmp_path)

    assert parser.parse_args([*base, '--dwi2anat-dof', '12']).dwi2anat_dof == 12
    assert parser.parse_args(base).dwi2anat_dof == 6

    # 9 is deliberately not offered: antsRegistration has no 9-DOF transform.
    for bad in (
        ['--dwi2anat-dof', '9'],
        ['--b0-to-anat-transform', 'Rigid'],
        ['--b0-to-t1w-transform', 'Rigid'],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args([*base, *bad])


def test_dwiref_construction_flags_replace_the_old_spellings(tmp_path):
    """Test that the dwiref construction flags replace the old spellings.

    The old spellings are gone; the new ones parse.
    """
    from qsiprep.cli.parser import _build_parser

    parser = _build_parser()
    base = _cli_base(tmp_path)

    args = parser.parse_args(
        [*base, '--dwiref-construction-iters', '3', '--dwiref-construction-transform', 'Affine']
    )
    assert args.dwiref_construction_iters == 3
    assert args.dwiref_construction_transform == 'Affine'

    defaults = parser.parse_args(base)
    # iters is a pure parameter now, defaulting to the value that reproduces the
    # previous behaviour; --dwiref-definition is what toggles the feature.
    assert defaults.dwiref_construction_iters == 2
    assert defaults.dwiref_construction_transform == 'BSplineSyN'

    for removed in (
        ['--intramodal-template-iters', '2'],
        ['--intramodal-template-transform', 'Affine'],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args([*base, *removed])


def test_dwiref_definition_parses(tmp_path):
    from qsiprep.cli.parser import _build_parser

    parser = _build_parser()
    base = _cli_base(tmp_path)

    assert parser.parse_args(base).dwiref_definition == 'distortion-group'
    subject = parser.parse_args([*base, '--dwiref-definition', 'subject'])
    assert subject.dwiref_definition == 'subject'

    # `session` is the deferred remainder of #1114.
    with pytest.raises(SystemExit):
        parser.parse_args([*base, '--dwiref-definition', 'session'])


def test_subject_dwiref_is_rejected_with_sessionwise_anatomy(tmp_path, capsys):
    """Test that a subject dwiref cannot be combined with sessionwise processing.

    A sessionwise workflow sees one session, so its "subject" dwiref would be a
    per-session reference under a subject-level name.
    """
    from qsiprep.cli.parser import parse_args

    with pytest.raises(SystemExit):
        parse_args(
            [
                *_cli_base(tmp_path),
                '--dwiref-definition',
                'subject',
                '--subject-anatomical-reference',
                'sessionwise',
            ]
        )
    assert 'incompatible with --subject-anatomical-reference sessionwise' in (
        capsys.readouterr().err
    )


def test_dwiref_construction_iters_defaults_to_two(tmp_path):
    from qsiprep.cli.parser import _build_parser

    assert _build_parser().parse_args(_cli_base(tmp_path)).dwiref_construction_iters == 2


@pytest.mark.parametrize('bad', ['0', '1', '-1'])
def test_dwiref_construction_iters_rejects_values_below_two(tmp_path, bad):
    """Test that --dwiref-construction-iters rejects values below two.

    The nonlinear branch passes iters straight to mvtc2 with no floor of its own.

    Only the linear branch clamps, so once iters stops being the feature toggle an
    unvalidated 0 or negative would reach antsMultivariateTemplateConstruction2.
    """
    from qsiprep.cli.parser import _build_parser

    with pytest.raises(SystemExit):
        _build_parser().parse_args([*_cli_base(tmp_path), '--dwiref-construction-iters', bad])
