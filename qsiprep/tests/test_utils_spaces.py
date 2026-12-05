"""Tests for the --output-spaces grammar."""

import pytest

from qsiprep.utils.spaces import (
    OutputSpacesError,
    parse_output_spaces,
    parse_space_token,
)


def test_acpc_isotropic_mm():
    (spec,) = parse_space_token('acpc:res-2mm')
    assert spec.space == 'acpc'
    assert spec.is_template is False
    assert spec.cohort is None
    assert spec.resolution.kind == 'mm'
    assert spec.resolution.zooms == (2.0, 2.0, 2.0)
    assert spec.resolution.label == '2mm'
    assert str(spec) == 'acpc:res-2mm'


def test_acpc_decimal_uses_p():
    (spec,) = parse_space_token('acpc:res-1p5mm')
    assert spec.resolution.zooms == (1.5, 1.5, 1.5)
    assert spec.resolution.label == '1p5mm'
    assert str(spec) == 'acpc:res-1p5mm'


@pytest.mark.parametrize('strategy', ['min', 'max'])
def test_acpc_native(strategy):
    (spec,) = parse_space_token(f'acpc:res-native{strategy}')
    assert spec.resolution.kind == 'native'
    assert spec.resolution.strategy == strategy
    assert spec.resolution.zooms is None
    assert spec.needs_native_resolution is True


def test_acpc_bare_number_is_rejected():
    with pytest.raises(OutputSpacesError, match='acpc:res-2mm'):
        parse_space_token('acpc:res-2')


@pytest.mark.parametrize('space', ['acpc', 'anat', 'dwiref'])
def test_dwi_space_accepts_an_anisotropic_size(space):
    """Test that every DWI space takes an anisotropic physical size."""
    (spec,) = parse_space_token(f'{space}:res-1p5x1p5x3mm')
    assert spec.resolution.kind == 'mm'
    assert spec.resolution.zooms == (1.5, 1.5, 3.0)
    assert spec.resolution.label == '1p5x1p5x3mm'


@pytest.mark.parametrize('space', ['acpc', 'anat', 'dwiref'])
def test_dwi_space_defaults_to_nativemin(space):
    """Test that a DWI space without a resolution gets res-nativemin."""
    (spec,) = parse_space_token(space)
    assert spec.resolution.kind == 'native'
    assert spec.resolution.strategy == 'min'
    assert spec.resolution.label == 'nativemin'
    assert str(spec) == f'{space}:res-nativemin'


def test_plain_native_is_per_axis():
    """Test that res-native parses as the runs' own voxel size, with no strategy."""
    (spec,) = parse_space_token('acpc:res-native')
    assert spec.resolution.kind == 'native'
    assert spec.resolution.strategy is None
    assert spec.resolution.label == 'native'


@pytest.mark.parametrize('token', ['anat:cohort-1', 'dwiref:res-2mm:cohort-1'])
def test_native_frames_reject_a_cohort(token):
    with pytest.raises(OutputSpacesError, match='does not accept a cohort'):
        parse_space_token(token)


def test_native_frames_reject_a_bare_number():
    with pytest.raises(OutputSpacesError, match='anat:res-2mm'):
        parse_space_token('anat:res-2')


@pytest.mark.parametrize(
    ('token', 'is_template', 'writes_dwi'),
    [
        ('acpc:res-2mm', False, True),
        ('anat:res-2mm', False, True),
        ('dwiref:res-native', False, True),
        ('MNI152NLin2009cAsym', True, False),
        ('MNI152NLin6Asym:res-2', True, False),
    ],
)
def test_space_kind_properties(token, is_template, writes_dwi):
    """Test that each space reports whether it is a template and whether it carries DWI."""
    (spec,) = parse_space_token(token)
    assert spec.is_template is is_template
    assert spec.writes_dwi is writes_dwi


def test_acpc_rejects_cohort():
    with pytest.raises(OutputSpacesError, match='cohort'):
        parse_space_token('acpc:res-2mm:cohort-1')


def test_standard_space_bare():
    (spec,) = parse_space_token('MNI152NLin2009cAsym')
    assert spec.is_template is True
    assert spec.resolution is None
    assert str(spec) == 'MNI152NLin2009cAsym'


def test_standard_space_templateflow_label():
    (spec,) = parse_space_token('MNI152NLin2009cAsym:res-2')
    assert spec.resolution.kind == 'label'
    assert spec.resolution.label == '2'


def test_standard_space_custom_mm():
    (spec,) = parse_space_token('MNI152NLin2009cAsym:res-1p5mm')
    assert spec.resolution.kind == 'mm'
    assert spec.resolution.zooms == (1.5, 1.5, 1.5)


def test_standard_space_anisotropic_allowed():
    (spec,) = parse_space_token('MNI152NLin2009cAsym:res-6x6x3mm')
    assert spec.resolution.zooms == (6.0, 6.0, 3.0)


def test_repeated_res_expands():
    specs = parse_space_token('MNI152NLin2009cAsym:res-1:res-3mm')
    assert [s.resolution.label for s in specs] == ['1', '3mm']


def test_unknown_resolution_label_is_rejected():
    with pytest.raises(OutputSpacesError, match='res-9'):
        parse_space_token('MNI152NLin2009cAsym:res-9')


@pytest.mark.parametrize('value', ['nativemax', 'native'])
def test_native_rejected_on_standard_space(value):
    with pytest.raises(OutputSpacesError, match='native'):
        parse_space_token(f'MNI152NLin2009cAsym:res-{value}')


def test_unknown_space_is_rejected():
    with pytest.raises(OutputSpacesError, match='NotATemplate'):
        parse_space_token('NotATemplate')


def test_unknown_key_is_rejected():
    with pytest.raises(OutputSpacesError, match='den'):
        parse_space_token('MNI152NLin2009cAsym:den-32k')


def test_cohort_template_requires_a_cohort():
    with pytest.raises(OutputSpacesError, match='cohort'):
        parse_space_token('MNIInfant')


def test_cohort_template_accepts_a_label():
    (spec,) = parse_space_token('MNIInfant:cohort-3')
    assert spec.cohort == '3'
    assert spec.fullname == 'MNIInfant+3'
    assert spec.needs_cohort_resolution is False


def test_cohort_auto_is_deferred():
    (spec,) = parse_space_token('MNIInfant:cohort-auto')
    assert spec.cohort == 'auto'
    assert spec.needs_cohort_resolution is True
    assert spec.fullname == 'MNIInfant'
    assert str(spec) == 'MNIInfant:cohort-auto'


def test_cohort_auto_rejected_without_an_age_table():
    with pytest.raises(OutputSpacesError, match='cohort-1'):
        parse_space_token('MNIPediatricAsym:cohort-auto')


def test_invalid_cohort_is_rejected():
    with pytest.raises(OutputSpacesError, match='cohort'):
        parse_space_token('MNIInfant:cohort-99')


def test_with_cohort_replaces_auto():
    (spec,) = parse_space_token('MNIInfant:cohort-auto')
    resolved = spec.with_cohort('3')
    assert resolved.cohort == '3'
    assert resolved.fullname == 'MNIInfant+3'
    assert spec.cohort == 'auto'  # original untouched


def test_parse_output_spaces_requires_a_dwi_space():
    with pytest.raises(OutputSpacesError, match='at least one DWI space'):
        parse_output_spaces(['MNI152NLin2009cAsym'])


def test_parse_output_spaces_accepts_a_native_frame_alone():
    specs = parse_output_spaces(['anat'])
    assert [str(s) for s in specs] == ['anat:res-nativemin']


def test_parse_output_spaces_allows_multiple_acpc():
    specs = parse_output_spaces(['acpc:res-2mm', 'acpc:res-1p5mm'])
    assert [s.resolution.label for s in specs] == ['2mm', '1p5mm']


def test_parse_output_spaces_deduplicates_preserving_order():
    specs = parse_output_spaces(['acpc:res-2mm', 'MNI152NLin2009cAsym', 'acpc:res-2mm'])
    assert [str(s) for s in specs] == ['acpc:res-2mm', 'MNI152NLin2009cAsym']


def _min_args(tmp_path, *extra):
    bids = tmp_path / 'bids'
    (bids / 'sub-01' / 'anat').mkdir(parents=True)
    (bids / 'dataset_description.json').write_text(
        '{"Name": "t", "BIDSVersion": "1.8.0", "DatasetType": "raw"}'
    )
    return [str(bids), str(tmp_path / 'out'), 'participant', *extra]


def test_parser_accepts_output_spaces(tmp_path):
    from qsiprep.cli.parser import _build_parser

    parser = _build_parser()
    opts = parser.parse_args(
        _min_args(tmp_path, '--output-spaces', 'acpc:res-2mm', 'MNI152NLin2009cAsym')
    )
    assert opts.output_spaces == ['acpc:res-2mm', 'MNI152NLin2009cAsym']


def test_parser_expands_repeated_res(tmp_path):
    from qsiprep.cli.parser import _build_parser

    parser = _build_parser()
    opts = parser.parse_args(
        _min_args(tmp_path, '--output-spaces', 'acpc:res-2mm', 'MNI152NLin2009cAsym:res-1:res-2')
    )
    assert opts.output_spaces == [
        'acpc:res-2mm',
        'MNI152NLin2009cAsym:res-1',
        'MNI152NLin2009cAsym:res-2',
    ]


def test_parser_rejects_a_bad_token(tmp_path, capsys):
    from qsiprep.cli.parser import _build_parser

    parser = _build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(_min_args(tmp_path, '--output-spaces', 'acpc:res-2'))
    assert 'acpc:res-2mm' in capsys.readouterr().err


def test_parser_accumulates_repeated_flags(tmp_path):
    from qsiprep.cli.parser import _build_parser

    parser = _build_parser()
    opts = parser.parse_args(
        _min_args(
            tmp_path,
            '--output-spaces',
            'acpc:res-2mm',
            '--output-spaces',
            'MNI152NLin2009cAsym',
        )
    )
    assert opts.output_spaces == ['acpc:res-2mm', 'MNI152NLin2009cAsym']


def _parse(tmp_path, *extra):
    from qsiprep.cli.parser import _build_parser

    return _build_parser().parse_args(_min_args(tmp_path, *extra))


def test_infant_adds_the_infant_template(tmp_path):
    from qsiprep.cli.parser import _finalize_output_spaces

    opts = _parse(tmp_path, '--output-spaces', 'acpc:res-2mm', '--infant')
    _finalize_output_spaces(opts)
    assert opts.output_spaces == ['acpc:res-2mm', 'MNIInfant:cohort-auto']


def test_infant_does_not_duplicate_an_explicit_infant_template(tmp_path):
    from qsiprep.cli.parser import _finalize_output_spaces

    opts = _parse(tmp_path, '--output-spaces', 'acpc:res-2mm', 'MNIInfant:cohort-3', '--infant')
    _finalize_output_spaces(opts)
    assert opts.output_spaces == ['acpc:res-2mm', 'MNIInfant:cohort-3']


def test_missing_dwi_space_is_an_error(tmp_path):
    from qsiprep.cli.parser import _finalize_output_spaces

    opts = _parse(tmp_path, '--output-spaces', 'MNI152NLin2009cAsym')
    with pytest.raises(SystemExit):
        _finalize_output_spaces(opts)


def test_nothing_given_defaults_to_acpc_nativemin_and_mni(tmp_path):
    """The default writes the template transforms QSIRecon needs for atlases."""
    from qsiprep.cli.parser import _finalize_output_spaces

    opts = _parse(tmp_path)
    _finalize_output_spaces(opts)
    assert opts.output_spaces == ['acpc:res-nativemin', 'MNI152NLin2009cAsym']


def test_infant_default_keeps_the_adult_template(tmp_path):
    """With --infant and no --output-spaces, MNIInfant is added beside the adult default."""
    from qsiprep.cli.parser import _finalize_output_spaces

    opts = _parse(tmp_path, '--infant')
    _finalize_output_spaces(opts)
    assert opts.output_spaces == [
        'acpc:res-nativemin',
        'MNI152NLin2009cAsym',
        'MNIInfant:cohort-auto',
    ]


def test_explicit_output_spaces_get_no_default_template(tmp_path):
    """A request that lists no template still writes none."""
    from qsiprep.cli.parser import _finalize_output_spaces

    opts = _parse(tmp_path, '--output-spaces', 'acpc:res-2mm')
    _finalize_output_spaces(opts)
    assert opts.output_spaces == ['acpc:res-2mm']


def test_a_bare_acpc_gets_nativemin(tmp_path):
    from qsiprep.cli.parser import _finalize_output_spaces

    opts = _parse(tmp_path, '--output-spaces', 'acpc', 'MNI152NLin2009cAsym')
    _finalize_output_spaces(opts)
    assert opts.output_spaces == ['acpc:res-nativemin', 'MNI152NLin2009cAsym']


def test_no_acpc_warns_that_qsirecon_needs_it(tmp_path, caplog):
    """Test that a run without acpc is allowed, with a warning naming QSIRecon."""
    from qsiprep.cli.parser import _finalize_output_spaces

    opts = _parse(tmp_path, '--output-spaces', 'anat:res-2mm')
    with caplog.at_level('WARNING', logger='cli'):
        _finalize_output_spaces(opts)
    assert opts.output_spaces == ['anat:res-2mm']
    assert 'QSIRecon' in caplog.text


def test_acpc_does_not_warn(tmp_path, caplog):
    from qsiprep.cli.parser import _finalize_output_spaces

    opts = _parse(tmp_path, '--output-spaces', 'acpc:res-2mm', 'anat:res-2mm')
    with caplog.at_level('WARNING', logger='cli'):
        _finalize_output_spaces(opts)
    assert 'QSIRecon' not in caplog.text


def test_config_defaults_to_acpc_nativemin_and_mni():
    from qsiprep import config

    config.workflow.output_spaces = None
    assert [str(s) for s in config.workflow.parsed_output_spaces()] == [
        'acpc:res-nativemin',
        'MNI152NLin2009cAsym',
    ]


def test_config_round_trips_output_spaces(tmp_path):
    from qsiprep import config

    config.workflow.output_spaces = ['acpc:res-2mm', 'MNIInfant:cohort-auto']
    out = tmp_path / 'config.toml'
    config.to_filename(out)
    assert 'acpc:res-2mm' in out.read_text()

    config.workflow.output_spaces = None
    config.load(out, init=False)
    assert config.workflow.output_spaces == ['acpc:res-2mm', 'MNIInfant:cohort-auto']

    specs = config.workflow.parsed_output_spaces()
    assert [s.space for s in specs] == ['acpc', 'MNIInfant']
    assert specs[1].needs_cohort_resolution is True


def test_init_spaces_is_gone():
    from qsiprep import config

    assert not hasattr(config, 'init_spaces')
    assert not hasattr(config.workflow, 'spaces')


def test_templateflow_kwargs():
    from qsiprep.utils.spaces import templateflow_kwargs

    (spec,) = parse_space_token('MNIInfant:cohort-3:res-2')
    assert templateflow_kwargs(spec) == {
        'template_name': 'MNIInfant',
        'cohort': '3',
        'resolution': '2',
    }

    (mm_spec,) = parse_space_token('MNI152NLin2009cAsym:res-1p5mm')
    assert templateflow_kwargs(mm_spec) == {'template_name': 'MNI152NLin2009cAsym'}


def test_templateflow_kwargs_omits_symbolic_cohort():
    """cohort-auto is symbolic and must never reach a TemplateFlow query."""
    from qsiprep.utils.spaces import templateflow_kwargs

    (spec,) = parse_space_token('MNIInfant:cohort-auto')
    assert templateflow_kwargs(spec) == {'template_name': 'MNIInfant'}


def test_select_acpc_anchor_defaults_to_2009c():
    from qsiprep.utils.spaces import select_acpc_anchor

    specs = parse_output_spaces(['acpc:res-2mm', 'MNI152NLin6Asym'])
    anchor = select_acpc_anchor(specs)
    assert anchor.space == 'MNI152NLin2009cAsym'


def test_select_acpc_anchor_prefers_an_infant_template():
    from qsiprep.utils.spaces import select_acpc_anchor

    specs = parse_output_spaces(['acpc:res-2mm', 'MNI152NLin6Asym', 'MNIInfant:cohort-3'])
    anchor = select_acpc_anchor(specs)
    assert anchor.space == 'MNIInfant'
    assert anchor.cohort == '3'


def test_resolve_output_spaces_fills_in_the_cohort(monkeypatch):
    from qsiprep.utils import spaces as spaces_mod

    monkeypatch.setattr(spaces_mod, '_age_in_months', lambda *a, **k: 7)
    specs = parse_output_spaces(['acpc:res-2mm', 'MNIInfant:cohort-auto'])
    resolved = spaces_mod.resolve_output_spaces(specs, 'bids', '01', None)
    assert resolved[1].cohort == '3'
    assert resolved[1].fullname == 'MNIInfant+3'


def test_resolve_output_spaces_errors_without_an_age(monkeypatch):
    from qsiprep.utils import spaces as spaces_mod

    monkeypatch.setattr(spaces_mod, '_age_in_months', lambda *a, **k: None)
    specs = parse_output_spaces(['acpc:res-2mm', 'MNIInfant:cohort-auto'])
    with pytest.raises(OutputSpacesError, match='MNIInfant'):
        spaces_mod.resolve_output_spaces(specs, 'bids', '01', None)


def test_resolve_output_spaces_reads_the_age_once(monkeypatch):
    from qsiprep.utils import spaces as spaces_mod

    calls = []

    def _fake(*args, **kwargs):
        calls.append(args)
        return 7

    monkeypatch.setattr(spaces_mod, '_age_in_months', _fake)
    specs = parse_output_spaces(['acpc:res-2mm', 'MNIInfant:cohort-auto', 'UNCInfant:cohort-auto'])
    spaces_mod.resolve_output_spaces(specs, 'bids', '01', None)
    assert len(calls) == 1


def test_resolve_output_spaces_errors_when_age_exceeds_all_cohorts(monkeypatch):
    from qsiprep.utils import spaces as spaces_mod

    monkeypatch.setattr(spaces_mod, '_age_in_months', lambda *a, **k: 61)
    specs = parse_output_spaces(['acpc:res-2mm', 'MNIInfant:cohort-auto'])
    with pytest.raises(OutputSpacesError, match='61'):
        spaces_mod.resolve_output_spaces(specs, 'bids', '01', None)


def test_select_acpc_anchor_is_order_independent():
    from qsiprep.utils.spaces import select_acpc_anchor

    forward = parse_output_spaces(['acpc:res-2mm', 'MNIInfant:cohort-3', 'UNCInfant:cohort-2'])
    reverse = parse_output_spaces(['acpc:res-2mm', 'UNCInfant:cohort-2', 'MNIInfant:cohort-3'])
    forward_anchor = select_acpc_anchor(forward).fullname
    reverse_anchor = select_acpc_anchor(reverse).fullname
    assert forward_anchor == reverse_anchor == 'MNIInfant+3'


def test_anchor_drops_the_resolution_label():
    """The anchor sets the ACPC grid; a res- label on it would silently move it."""
    from qsiprep.utils.spaces import parse_output_spaces, select_acpc_anchor

    specs = parse_output_spaces(['acpc:res-1mm', 'MNIInfant:cohort-auto:res-2'])
    anchor = select_acpc_anchor(specs)
    assert anchor.space == 'MNIInfant'
    assert anchor.cohort == 'auto'
    assert anchor.resolution is None


def test_anchor_is_independent_of_token_order():
    """Two resolutions of one infant template must not make the anchor order-dependent."""
    from qsiprep.utils.spaces import parse_output_spaces, select_acpc_anchor

    forward = select_acpc_anchor(
        parse_output_spaces(['acpc:res-2mm', 'MNIInfant:cohort-auto:res-1:res-2'])
    )
    reverse = select_acpc_anchor(
        parse_output_spaces(['acpc:res-2mm', 'MNIInfant:cohort-auto:res-2:res-1'])
    )
    assert forward == reverse


def test_infant_accepts_an_explicit_infant_template(tmp_path):
    """UNCInfant is an infant anchor, so --infant must not append MNIInfant too."""
    from qsiprep.cli.parser import _finalize_output_spaces

    opts = _parse(tmp_path, '--infant', '--output-spaces', 'acpc:res-2mm', 'UNCInfant:cohort-auto')
    _finalize_output_spaces(opts)
    assert not any(s.startswith('MNIInfant') for s in opts.output_spaces)


def test_mm_resolution_on_a_standard_space_is_rejected(tmp_path):
    """It writes no res- entity, so it would collide with the bare template."""
    import pytest

    from qsiprep.cli.parser import _finalize_output_spaces

    opts = _parse(tmp_path, '--output-spaces', 'acpc:res-2mm', 'MNI152NLin2009cAsym:res-2mm')
    with pytest.raises(SystemExit) as excinfo:
        _finalize_output_spaces(opts)
    assert 'MNI152NLin2009cAsym:res-2mm' in str(excinfo.value)


def test_multi_acpc_with_distortion_group_merge_is_allowed(tmp_path):
    """Test that each requested resolution gets its own merged output."""
    from qsiprep.cli.parser import _finalize_output_spaces

    opts = _parse(
        tmp_path,
        '--output-spaces',
        'acpc:res-2mm',
        'acpc:res-1p5mm',
        '--distortion-group-merge',
        'concat',
    )
    _finalize_output_spaces(opts)
    assert opts.output_spaces == ['acpc:res-2mm', 'acpc:res-1p5mm']


def test_single_acpc_with_distortion_group_merge_is_allowed(tmp_path):
    """One resolution merges fine; only the fan-out has nowhere to go."""
    from qsiprep.cli.parser import _finalize_output_spaces

    opts = _parse(
        tmp_path,
        '--output-spaces',
        'acpc:res-nativemin',
        '--distortion-group-merge',
        'concat',
    )
    _finalize_output_spaces(opts)
    assert opts.output_spaces == ['acpc:res-nativemin']


@pytest.mark.parametrize(
    'flag',
    [
        ('--output-resolution', '2'),
        ('--anatomical-template', 'MNI152NLin2009cAsym'),
        ('--skip-anat-based-spatial-normalization',),
    ],
)
def test_removed_output_space_flags_are_rejected(tmp_path, flag):
    """Test that the flags --output-spaces replaced are gone, not silently ignored."""
    with pytest.raises(SystemExit):
        _parse(tmp_path, '--output-spaces', 'acpc:res-2mm', *flag)


def test_resolve_output_spaces_dedupes_specs_that_resolve_to_one(monkeypatch):
    """cohort-auto next to the cohort it resolves to is one request, not two.

    Left as two, init_anat_derivatives_wf would build the same ``ds_t1_MNIInfant3_*``
    nodes twice and nipype would refuse the duplicate node names.
    """
    from qsiprep.utils import spaces as spaces_mod

    monkeypatch.setattr(spaces_mod, '_age_in_months', lambda *a, **k: 7)
    specs = parse_output_spaces(['acpc:res-2mm', 'MNIInfant:cohort-auto', 'MNIInfant:cohort-3'])
    assert len(specs) == 3
    resolved = spaces_mod.resolve_output_spaces(specs, 'bids', '01', None)
    assert [str(s) for s in resolved] == ['acpc:res-2mm', 'MNIInfant:cohort-3']


def test_anchor_prefers_the_age_matched_cohort_whatever_the_order(monkeypatch):
    """cohort-auto is the cohort closest to the data, so it anchors AC-PC alignment."""
    from qsiprep.utils import spaces as spaces_mod
    from qsiprep.utils.spaces import select_acpc_anchor

    monkeypatch.setattr(spaces_mod, '_age_in_months', lambda *a, **k: 7)
    specs = parse_output_spaces(['acpc:res-2mm', 'MNIInfant:cohort-2', 'MNIInfant:cohort-auto'])
    assert select_acpc_anchor(specs).cohort == 'auto'
    resolved = spaces_mod.resolve_output_spaces(specs, 'bids', '01', None)
    anchor = select_acpc_anchor(resolved)
    assert anchor.cohort == '3'
    assert anchor.cohort_from_age


def test_anchor_is_the_first_cohort_listed_otherwise():
    from qsiprep.utils.spaces import select_acpc_anchor

    forward = parse_output_spaces(['acpc:res-2mm', 'MNIInfant:cohort-2', 'MNIInfant:cohort-3'])
    reverse = parse_output_spaces(['acpc:res-2mm', 'MNIInfant:cohort-3', 'MNIInfant:cohort-2'])
    assert select_acpc_anchor(forward).cohort == '2'
    assert select_acpc_anchor(reverse).cohort == '3'
    assert not select_acpc_anchor(forward).cohort_from_age


def test_describe_acpc_anchor_names_the_choice(monkeypatch):
    from qsiprep.utils import spaces as spaces_mod
    from qsiprep.utils.spaces import describe_acpc_anchor, select_acpc_anchor

    plain = parse_output_spaces(['acpc:res-2mm', 'MNI152NLin6Asym'])
    assert describe_acpc_anchor(plain, select_acpc_anchor(plain)) == (
        'AC-PC alignment is anchored to MNI152NLin2009cAsym.'
    )

    listed = parse_output_spaces(['acpc:res-2mm', 'MNIInfant:cohort-2', 'MNIInfant:cohort-3'])
    assert describe_acpc_anchor(listed, select_acpc_anchor(listed)) == (
        'AC-PC alignment is anchored to MNIInfant+2, the first cohort listed in '
        '--output-spaces; MNIInfant cohort 3 was also requested and gets derivatives only.'
    )

    monkeypatch.setattr(spaces_mod, '_age_in_months', lambda *a, **k: 7)
    auto = spaces_mod.resolve_output_spaces(
        parse_output_spaces(['acpc:res-2mm', 'MNIInfant:cohort-2', 'MNIInfant:cohort-auto']),
        'bids',
        '01',
        None,
    )
    assert describe_acpc_anchor(auto, select_acpc_anchor(auto)) == (
        "AC-PC alignment is anchored to MNIInfant+3, the cohort chosen from the participant's "
        'age; MNIInfant cohort 2 was also requested and gets derivatives only.'
    )
