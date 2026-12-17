"""Tests for qsiprep.utils.misc."""

import json
import logging

import numpy as np
import pytest

from qsiprep.cli.parser import _build_parser
from qsiprep.utils.misc import (
    check_dwidenoise2_demodulation,
    check_svht_phase,
    describe_dwidenoise2,
    describe_svht,
    format_dwidenoise2_schedule,
    load_denoise_config,
    load_dwidenoise2_config,
    load_svht_config,
    safe_unit_vector,
    select_polarity,
)


def test_safe_unit_vector_zero_magnitude_substitutes_x_axis():
    result = safe_unit_vector(np.array([0.0, 0.0, 0.0]))
    assert np.array_equal(result, np.array([1.0, 0.0, 0.0]))


def test_safe_unit_vector_normalizes_nonzero_vector():
    result = safe_unit_vector(np.array([0.0, 3.0, 0.0]))
    assert np.allclose(result, np.array([0.0, 1.0, 0.0]))
    assert np.isclose(np.linalg.norm(result), 1.0)


def test_safe_unit_vector_no_nan_on_zero():
    result = safe_unit_vector(np.array([0.0, 0.0, 0.0]))
    assert not np.any(np.isnan(result))


def test_safe_unit_vector_warns_on_zero_magnitude(caplog):
    with caplog.at_level(logging.WARNING, logger='nipype.interface'):
        safe_unit_vector(np.array([0.0, 0.0, 0.0]))
    assert any('zero-magnitude' in record.message for record in caplog.records)


def test_average_bvec_no_nan_with_zero_magnitude_pair():
    from qsiprep.interfaces.dwi_merge import average_bvec

    # Antipodal vectors average to a zero-magnitude vector, which the old
    # normalization turned into NaN. The guard must keep the result finite.
    bvec1 = np.array([1.0, 0.0, 0.0])
    bvec2 = np.array([-1.0, 0.0, 0.0])
    averaged, _ = average_bvec(bvec1, bvec2)
    assert not np.any(np.isnan(averaged))


def test_angle_between_finite_for_zero_vector():
    from qsiprep.interfaces.dwi_merge import angle_between

    angle = angle_between(np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    assert np.isfinite(angle)


def test_dwidenoise2_config_keys_match_interface():
    """Test that every key a --denoise-config file may set is a trait on DWIDenoise2."""
    from qsiprep.interfaces.mrtrix import DWIDenoise2
    from qsiprep.utils.misc import _DWIDENOISE2_CONFIG_KEYS

    trait_names = set(DWIDenoise2.input_spec().trait_names())
    assert sorted(_DWIDENOISE2_CONFIG_KEYS - trait_names) == []


def test_describe_dwidenoise2_covers_defaults():
    """Test that the methods that run by default are described, not only requested parameters."""
    description = describe_dwidenoise2({}, complex_data=False)

    # The software, MP-PCA and the noise mapping paper are always applicable
    for citation in (
        '@dwidenoise2software',
        '@dwidenoise1',
        '@dwidenoise2',
        '@cordero2019complex',
    ):
        assert citation in description

    # ...as are the defaults: the mrm2023 estimator, Gaussian aggregation over overlapping
    # patches, and the nonlinear variance-stabilizing transform magnitude data require
    assert '@olesen2023' in description
    assert '@manjon2013' in description
    assert '@foi2011' in description
    assert '@ma2020' in description

    # Nothing that did not run should be cited
    for citation in ('@pizzolato2020', '@patron2024', '@gavish2014', '@zhu2022', '@koay2006'):
        assert citation not in description


def test_describe_dwidenoise2_demodulation_is_complex_only():
    """Test that phase demodulation is described only when there are phase data to demodulate."""
    parameters = {'demodulate': 'apc'}

    assert '@pizzolato2020' in describe_dwidenoise2(parameters, complex_data=True)
    assert '@pizzolato2020' not in describe_dwidenoise2(parameters, complex_data=False)

    # Complex data are Gaussian, so they need no nonlinear variance-stabilizing transform
    # and carry no noise-floor bias
    complex_description = describe_dwidenoise2(parameters, complex_data=True)
    assert '@foi2011' not in complex_description
    assert 'noise-floor bias' not in complex_description


@pytest.mark.parametrize(
    ('parameters', 'expected', 'unexpected'),
    [
        ({'demodulate': 'hann'}, '@patron2024', '@pizzolato2020'),
        ({'demodulate': 'linear'}, '@cordero2019complex', '@pizzolato2020'),
        ({'estimator': 'tbme2022'}, '@zhu2022', '@olesen2023'),
        ({'estimator': 'med'}, '@gavish2014', '@olesen2023'),
        ({'aggregator': 'exclusive'}, 'solely from the patch', '@manjon2013'),
    ],
)
def test_describe_dwidenoise2_conditional_citations(parameters, expected, unexpected):
    """Test that citations follow the conditions dwidenoise2 attaches to each in its own help."""
    description = describe_dwidenoise2(parameters, complex_data=True)

    assert expected in description
    assert unexpected not in description


def test_describe_dwidenoise2_filter_follows_fixed_rank():
    """Test that hard truncation is described when the rank is given rather than estimated."""
    description = describe_dwidenoise2({'fixed_rank': 12}, complex_data=True)

    assert 'hard truncation' in description
    assert 'signal rank was fixed at 12' in description
    # The rank was not estimated, so no estimator applies
    assert '@olesen2023' not in description


@pytest.mark.parametrize(
    ('denoise_method', 'window', 'expected'),
    [
        # dwidenoise2 has no kernel options at all, so a requested window silently does nothing
        ('dwidenoise2', 5, 'not used when --denoise-method=dwidenoise2'),
        ('none', 5, 'not used when --denoise-method=none'),
        # svht takes its patch size from "extent" in --denoise-config
        ('svht', 5, '"extent" in --denoise-config'),
        ('svht', 'auto', None),
        # dwidenoise is the only method that takes a window
        ('dwidenoise', 5, None),
        # 'auto' is the default, so an unused value is not a sign of a misunderstanding
        ('dwidenoise2', 'auto', None),
        ('patch2self', 'auto', None),
    ],
)
def test_check_denoise_window_warns_when_unused(caplog, denoise_method, window, expected):
    """Test that a warning is raised when --dwidenoise-window cannot affect the selected method."""
    from qsiprep.cli.parser import check_denoise_window

    with caplog.at_level(logging.WARNING, logger='cli'):
        check_denoise_window(denoise_method, window)

    messages = ' '.join(record.message for record in caplog.records)
    if expected is None:
        assert not messages
    else:
        assert expected in messages


@pytest.mark.parametrize(
    ('denoise_method', 'warns'),
    [
        ('patch2self', True),
        ('dwidenoise', False),
        ('dwidenoise2', False),
        ('svht', False),
        ('none', False),
    ],
)
def test_check_denoise_method_discourages_patch2self(caplog, denoise_method, warns):
    """Test that only patch2self draws the warning about misplaced trailing volumes (#1213)."""
    from qsiprep.cli.parser import check_denoise_method

    with caplog.at_level(logging.WARNING, logger='cli'):
        check_denoise_method(denoise_method)

    messages = ' '.join(record.message for record in caplog.records)
    assert ('not recommended' in messages) is warns
    if warns:
        assert 'issues/1213' in messages


def test_check_denoise_window_errors_for_patch2self(caplog):
    """Test that an explicit window is an error for patch2self, which never had a window."""
    from qsiprep.cli.parser import check_denoise_window

    with caplog.at_level(logging.ERROR, logger='cli'):
        check_denoise_window('patch2self', 5)

    assert any(record.levelname == 'ERROR' for record in caplog.records)


def test_denoise_window_help_mentions_dwidenoise2():
    """Test that the help text says dwidenoise2 ignores the window."""
    parser = _build_parser()
    action = next(a for a in parser._actions if '--dwidenoise-window' in a.option_strings)

    assert 'dwidenoise2' in action.help
    assert '--denoise-config' in action.help


def _dwidenoise2_json(tmp_path, text=None, **settings):
    """Write a --denoise-config file and return its path."""
    path = tmp_path / 'dwidenoise2.json'
    path.write_text(json.dumps(settings) if text is None else text)
    return str(path)


def test_load_dwidenoise2_config_accepts_empty_file(tmp_path):
    assert load_dwidenoise2_config(_dwidenoise2_json(tmp_path)) == {}


def test_load_dwidenoise2_config_full(tmp_path):
    rows = [
        {'spatial_subsample': 8, 'kernel': 'aspect=2.0', 'update_noise': True},
        {'spatial_subsample': [4, 4, 2], 'kernel': 'rmse=0.02', 'temporal_subsample': 0.5},
        {'spatial_subsample': 2, 'kernel': 'rank', 'update_noise': False, 'partitions': 2},
    ]
    path = _dwidenoise2_json(
        tmp_path,
        demodulate='linear',
        decomposition='selfadjoint',
        demod_axes=[0, 1],
        noise_dof=4,
        preserve_noise_bias=True,
        schedule=rows,
    )

    params = load_dwidenoise2_config(path)

    assert params == {
        'demodulate': 'linear',
        'decomposition': 'selfadjoint',
        'demod_axes': '0,1',
        'noise_dof': 4,
        'preserve_noise_bias': True,
        'schedule': [
            {'spatial_subsample': 8, 'kernel': 'aspect=2.0', 'update_noise': True},
            {'spatial_subsample': (4, 4, 2), 'kernel': 'rmse=0.02', 'temporal_subsample': 0.5},
            {'spatial_subsample': 2, 'kernel': 'rank', 'update_noise': False, 'partitions': 2},
        ],
    }


@pytest.mark.parametrize(
    'settings',
    [
        # A single estimating row
        {'schedule': [{'kernel': 'cuboid=1x', 'update_noise': True}]},
        # A single non-estimating row with a scalar noise level
        {'noise_in': 0.5, 'schedule': [{'spatial_subsample': 1}]},
        {'schedule': [{'update_noise': True, 'temporal_subsample': 1.0}]},
        {'schedule': [{'update_noise': True}, {'kernel': 'rmse=0.999'}]},
        {'fixed_rank': 12, 'schedule': [{'kernel': 'rank_fixed', 'update_noise': True}]},
        # dwidenoise2 supplies its bundled fixedrank schedule
        {'fixed_rank': 12},
        {'fixed_rank': 12, 'aggregator': 'exclusive'},
        # dwidenoise2 runs a single pass at subsample 1 for exclusive aggregation
        {'vst_method': 'none', 'aggregator': 'exclusive'},
        {'aggregator': 'exclusive', 'schedule': [{'update_noise': True, 'spatial_subsample': 1}]},
        {'schedule': [{'update_noise': True, 'max_partition_size': 'none', 'partitions': 3}]},
        {'schedule': [{'update_noise': True, 'max_partition_size': 384}]},
        {'schedule': [{'update_noise': True, 'kernel': 'voxels=1e2'}]},
        {'schedule': [{'update_noise': True, 'kernel': 'cuboid=5,5,3'}]},
        {'schedule': [{'update_noise': True, 'kernel': 'cuboid'}]},
        {'schedule': [{'update_noise': True, 'kernel': 'aspect_ratio=2'}]},
        {'schedule': [{'update_noise': True, 'kernel': 'radius=2.5'}]},
        # Schedules bundled with dwidenoise2
        {'schedule': 'default'},
        {'schedule': 'vlarge'},
        {'schedule': 'legacy', 'aggregator': 'exclusive', 'vst_method': 'none'},
    ],
)
def test_load_dwidenoise2_config_accepts_boundaries(tmp_path, settings):
    load_dwidenoise2_config(_dwidenoise2_json(tmp_path, **settings))


@pytest.mark.parametrize(
    ('settings', 'message'),
    [
        # Top-level keys and values
        ({'unknown': 1}, 'unknown key'),
        ({'grad_file': 'x'}, 'unknown key'),
        ({'schedule_name': 'vlarge'}, 'unknown key'),
        ({'decomposition': 'invalid'}, 'decomposition'),
        ({'estimator': 'MRM2023'}, 'estimator'),
        ({'preserve_noise_bias': 'true'}, 'preserve_noise_bias'),
        ({'fixed_rank': 0}, 'fixed_rank'),
        ({'fixed_rank': True}, 'fixed_rank'),
        ({'fixed_rank': 2.0}, 'fixed_rank'),
        ({'noise_dof': 0}, 'noise_dof'),
        ({'noise_in': -1}, 'noise_in'),
        ({'noise_in': 'noise.nii.gz'}, 'noise_in'),
        ({'noise_in': True}, 'noise_in'),
        ({'demod_axes': '0,1'}, 'demod_axes'),
        ({'demod_axes': []}, 'demod_axes'),
        ({'demod_axes': [0, -1]}, 'demod_axes'),
        ({'demod_axes': [0, True]}, 'demod_axes'),
        ({'fixed_rank': 3, 'noise_in': 1.0}, 'fixed_rank'),
        ({'fixed_rank': 3, 'estimator': 'exp2'}, 'estimator'),
        # Schedule structure
        ({'schedule': []}, 'non-empty list'),
        ({'schedule': 5}, 'non-empty list'),
        ({'schedule': 'huge'}, 'unknown schedule name'),
        ({'schedule': 'apriori'}, 'rankpermm_in'),
        ({'schedule': 'fixedrank'}, 'not supported'),
        ({'schedule': ['aspect=2.0']}, 'row 1'),
        ({'schedule': [{'update_noise': True, 'extent': 3}]}, 'unknown column'),
        # Schedule cell values
        ({'schedule': [{'update_noise': True, 'spatial_subsample': 0}]}, 'spatial_subsample'),
        ({'schedule': [{'update_noise': True, 'spatial_subsample': 2.0}]}, 'spatial_subsample'),
        ({'schedule': [{'update_noise': True, 'spatial_subsample': [2, 2]}]}, 'spatial_subsample'),
        (
            {'schedule': [{'update_noise': True, 'spatial_subsample': [1, True, 1]}]},
            'spatial_subsample',
        ),
        ({'schedule': [{'update_noise': 'true'}]}, 'update_noise'),
        ({'schedule': [{'update_noise': True, 'smooth_noise': 1}]}, 'smooth_noise'),
        ({'schedule': [{'update_noise': True, 'temporal_subsample': 0}]}, 'temporal_subsample'),
        ({'schedule': [{'update_noise': True, 'temporal_subsample': True}]}, 'temporal_subsample'),
        ({'schedule': [{'update_noise': True, 'partitions': 1.0}]}, 'partitions'),
        ({'schedule': [{'update_noise': True, 'max_partition_size': 0}]}, 'max_partition_size'),
        (
            {'schedule': [{'update_noise': True, 'max_partition_size': 'all'}]},
            'max_partition_size',
        ),
        ({'schedule': [{'update_noise': True, 'kernel': 'aspect=-1'}]}, 'kernel'),
        ({'schedule': [{'update_noise': True, 'kernel': 'aspect=nan'}]}, 'kernel'),
        ({'schedule': [{'update_noise': True, 'kernel': 'voxels=inf'}]}, 'kernel'),
        ({'schedule': [{'update_noise': True, 'kernel': 'radius=0'}]}, 'kernel'),
        ({'schedule': [{'update_noise': True, 'kernel': 'cuboid=0'}]}, 'kernel'),
        ({'schedule': [{'update_noise': True, 'kernel': 'cuboid=2,2'}]}, 'kernel'),
        ({'schedule': [{'update_noise': True, 'kernel': 'cuboid=2.5'}]}, 'kernel'),
        ({'schedule': [{'update_noise': True, 'kernel': 'cuboid=x'}]}, 'kernel'),
        ({'schedule': [{'update_noise': True, 'kernel': 'rank=2'}]}, 'kernel'),
        ({'schedule': [{'update_noise': True, 'kernel': 'sphere'}]}, 'kernel'),
        ({'schedule': [{'update_noise': True, 'kernel': 2}]}, 'kernel'),
        ({'schedule': [{'update_noise': True}, {'kernel': 'rmse=1'}]}, 'kernel'),
        # Rule 1: partitions and max_partition_size together
        (
            {'schedule': [{'update_noise': True, 'partitions': 2, 'max_partition_size': 10}]},
            'partitions',
        ),
        # Rule 2: smoothing a row that does not estimate
        (
            {'schedule': [{'smooth_noise': True, 'update_noise': False}, {}]},
            'smooth_noise',
        ),
        # Rule 3: the first row has no rank density yet
        ({'schedule': [{'kernel': 'rmse=0.02'}, {}]}, 'first'),
        ({'schedule': [{'kernel': 'rank'}, {}]}, 'first'),
        # Rule 4: a non-final row must estimate
        ({'schedule': [{'update_noise': False}, {'update_noise': True}]}, 'update_noise'),
        # Rule 5: the reconstruction row may not be smoothed
        ({'schedule': [{}, {'update_noise': True, 'smooth_noise': True}]}, 'smooth_noise'),
        # ...reported as such even when the row leaves update_noise to its default
        ({'schedule': [{}, {'smooth_noise': True}]}, 'last .*smooth_noise'),
        # Rule 7: the reconstruction row uses all volumes
        ({'schedule': [{}, {'temporal_subsample': 0.5}]}, 'row 2 .*temporal_subsample'),
        # Only ASCII digits, which dwidenoise2 can parse
        ({'schedule': [{'update_noise': True, 'kernel': 'aspect=٢'}]}, 'kernel'),
        ({'schedule': [{'update_noise': True, 'kernel': 'cuboid=²'}]}, 'kernel'),
        # Integers too large for a float
        ({'noise_in': 10**400}, 'noise_in'),
        ({'schedule': [{'update_noise': True, 'temporal_subsample': 10**400}]}, 'temporal'),
        # Rule 8: something must set the noise level
        ({'schedule': [{}]}, 'noise level'),
        ({'schedule': [{'update_noise': False}]}, 'noise level'),
        # Rule 9: fixed_rank and rank_fixed go together
        ({'fixed_rank': 3, 'schedule': [{'update_noise': True}]}, 'rank_fixed'),
        (
            {'fixed_rank': 3, 'schedule': [{'kernel': 'rank_fixed'}, {'kernel': 'rank_fixed'}]},
            'fixed_rank',
        ),
        (
            {'schedule': [{'update_noise': True}, {'kernel': 'rank_fixed'}]},
            'row 2 sets "kernel" "rank_fixed"',
        ),
        # Rule 10: no transform means no iterations and no noise seed
        ({'vst_method': 'none', 'schedule': [{}, {}]}, 'vst_method'),
        ({'vst_method': 'none', 'noise_in': 1.0}, 'vst_method'),
        # Rule 11: exclusive aggregation needs unit subsampling on the last row
        ({'aggregator': 'exclusive'}, 'exclusive'),
        (
            {'aggregator': 'exclusive', 'schedule': [{'update_noise': True}]},
            'exclusive',
        ),
        (
            {
                'aggregator': 'exclusive',
                'schedule': [{'update_noise': True, 'spatial_subsample': [1, 1, 2]}],
            },
            'exclusive',
        ),
    ],
)
def test_load_dwidenoise2_config_rejects(tmp_path, settings, message):
    path = _dwidenoise2_json(tmp_path, **settings)
    with pytest.raises(ValueError, match=message) as excinfo:
        load_dwidenoise2_config(path)
    assert path in str(excinfo.value)


@pytest.mark.parametrize(
    'text',
    [
        '{"decomposition": "bdcsvd", "decomposition": "selfadjoint"}',
        '{"schedule": [{"update_noise": true, "kernel": "rank", "kernel": "cuboid"}]}',
    ],
)
def test_load_dwidenoise2_config_rejects_duplicate_keys(tmp_path, text):
    with pytest.raises(ValueError, match='duplicate key'):
        load_dwidenoise2_config(_dwidenoise2_json(tmp_path, text=text))


@pytest.mark.parametrize(
    'text',
    [
        '{"noise_in": NaN}',
        '{"noise_in": Infinity}',
        '{"schedule": [{"update_noise": true, "temporal_subsample": NaN}]}',
    ],
)
def test_load_dwidenoise2_config_rejects_non_finite_numbers(tmp_path, text):
    with pytest.raises(ValueError, match='.'):
        load_dwidenoise2_config(_dwidenoise2_json(tmp_path, text=text))


@pytest.mark.parametrize('text', ['[]', '{', '"schedule"'])
def test_load_dwidenoise2_config_rejects_malformed_files(tmp_path, text):
    with pytest.raises(ValueError, match='dwidenoise2 configuration file'):
        load_dwidenoise2_config(_dwidenoise2_json(tmp_path, text=text))


def test_load_dwidenoise2_config_rejects_missing_file(tmp_path):
    with pytest.raises(ValueError, match='does not exist'):
        load_dwidenoise2_config(str(tmp_path / 'missing.json'))


def _schedule_table(text):
    """Split schedule file text into rows of cells, dropping comment lines."""
    return [line.split() for line in text.splitlines() if not line.startswith('#')]


def test_format_dwidenoise2_schedule_single_row():
    text = format_dwidenoise2_schedule([{'kernel': 'cuboid=1x', 'update_noise': True}])

    assert text.startswith('#')
    assert text.endswith('\n')
    assert _schedule_table(text) == [['kernel', 'update_noise'], ['cuboid=1x', 'true']]


def test_format_dwidenoise2_schedule_fills_omitted_cells():
    rows = [
        {'spatial_subsample': (4, 4, 2), 'kernel': 'aspect=2.0'},
        {'temporal_subsample': 0.333333, 'max_partition_size': 384},
        {'spatial_subsample': 2, 'kernel': 'rank'},
    ]

    assert _schedule_table(format_dwidenoise2_schedule(rows)) == [
        [
            'spatial_subsample',
            'kernel',
            'update_noise',
            'temporal_subsample',
            'max_partition_size',
        ],
        ['4,4,2', 'aspect=2.0', 'true', '1.0', 'none'],
        ['2', 'aspect=2.0', 'true', '0.333333', '384'],
        # dwidenoise2 resolves an omitted update_noise to false on the last row
        ['2', 'rank', 'false', '1.0', 'none'],
    ]


def test_format_dwidenoise2_schedule_empty_rows_keep_a_header():
    """Test that empty schedule rows keep a header.

    An empty header would make dwidenoise2 reject the file.
    """
    assert _schedule_table(format_dwidenoise2_schedule([{}, {}])) == [
        ['update_noise'],
        ['true'],
        ['false'],
    ]


def test_format_dwidenoise2_schedule_accepts_list_triplets():
    """Test that list triplets are accepted.

    nipype may hand the interface lists where the loader produced tuples.
    """
    text = format_dwidenoise2_schedule([{'spatial_subsample': [1, 1, 2], 'update_noise': True}])

    assert _schedule_table(text)[1] == ['1,1,2', 'true']


@pytest.mark.parametrize(
    ('parameters', 'expected'),
    [
        ({}, 'multi-resolution series of iterations following its default schedule'),
        (
            {'schedule': [{'update_noise': True}]},
            'in a single pass over the data following a custom 1-iteration schedule provided '
            'with `--denoise-config`',
        ),
        (
            {'schedule': [{}, {}, {'kernel': 'rank'}]},
            'iterations following a custom 3-iteration schedule provided with `--denoise-config`',
        ),
        # Without a schedule, dwidenoise2 reduces to one pass in these cases
        ({'fixed_rank': 5}, 'single pass over the data following its bundled "fixedrank"'),
        ({'vst_method': 'none'}, 'single pass over the data following a single-iteration'),
    ],
)
def test_describe_dwidenoise2_schedule(parameters, expected):
    assert expected in describe_dwidenoise2(parameters, complex_data=False)


@pytest.mark.parametrize('name', ['default', 'legacy', 'vlarge'])
def test_describe_dwidenoise2_named_schedule(tmp_path, name):
    """Test that a bundled schedule is named rather than called custom."""
    params = load_dwidenoise2_config(_dwidenoise2_json(tmp_path, schedule=name))

    assert f'its bundled "{name}" schedule' in describe_dwidenoise2(params, complex_data=False)


@pytest.mark.parametrize(
    ('parameters', 'expected'),
    [
        # A noise level only seeds the transform, and the default schedule re-estimates it
        (
            {'noise_in': 0.5},
            'an initial noise level of 0.5 seeded the variance-stabilizing transform, after '
            'which the noise level was estimated',
        ),
        # ...unless no row estimates the noise level
        (
            {'noise_in': 0.5, 'schedule': [{'spatial_subsample': 1}]},
            'a fixed noise level of 0.5 was used throughout',
        ),
    ],
)
def test_describe_dwidenoise2_noise_in(parameters, expected):
    description = describe_dwidenoise2(parameters, complex_data=False)

    assert expected in description
    assert 'noise map' not in description


@pytest.mark.parametrize('demodulate', ['linear', 'hann', 'apc'])
def test_check_dwidenoise2_demodulation(demodulate):
    """Test that phase demodulation of magnitude-only data is rejected.

    dwidenoise2 cannot demodulate magnitude-only data.
    """
    with pytest.raises(ValueError, match='magnitude-only data'):
        check_dwidenoise2_demodulation({'demodulate': demodulate}, use_phase=False)

    check_dwidenoise2_demodulation({'demodulate': demodulate}, use_phase=True)
    check_dwidenoise2_demodulation({'demodulate': 'none'}, use_phase=False)
    check_dwidenoise2_demodulation({}, use_phase=False)


def test_svht_config_keys_match_interface():
    """Test that every key an svht --denoise-config file may set is a trait on SVHTDenoise."""
    from qsiprep.interfaces.svht import SVHTDenoise
    from qsiprep.utils.misc import _SVHT_CONFIG_KEYS

    trait_names = set(SVHTDenoise.input_spec().trait_names())
    assert sorted(_SVHT_CONFIG_KEYS - trait_names) == []


def _svht_json(tmp_path, text=None, **settings):
    """Write an svht --denoise-config file and return its path."""
    path = tmp_path / 'svht.json'
    path.write_text(json.dumps(settings) if text is None else text)
    return str(path)


def test_load_svht_config_accepts_empty_file(tmp_path):
    assert load_svht_config(_svht_json(tmp_path)) == {}


def test_load_svht_config_full(tmp_path):
    path = _svht_json(
        tmp_path,
        demean='none',
        filter_method='optthresh',
        aggregator='gaussian',
        aggregator_fwhm=1.5,
        shape='cube',
        stride=1,
        extent=7,
        vst=True,
        noise_dof=4,
        preserve_noise_bias=True,
    )
    assert load_svht_config(path) == {
        # "none" and "shells" become the interface's boolean
        'demean': False,
        'filter_method': 'optthresh',
        'aggregator': 'gaussian',
        'aggregator_fwhm': 1.5,
        'shape': 'cube',
        'stride': 1,
        'extent': 7,
        'vst': True,
        'noise_dof': 4,
        'preserve_noise_bias': True,
    }
    assert load_svht_config(_svht_json(tmp_path, demean='shells')) == {'demean': True}


@pytest.mark.parametrize(
    ('settings', 'message'),
    [
        ({'decomposition': 'bdcsvd'}, 'unknown key'),
        ({'extent': 4}, 'must be an odd positive integer'),
        ({'extent': 0}, 'must be an odd positive integer'),
        ({'extent': 5.0}, 'must be an odd positive integer'),
        ({'demean': 'volume_groups'}, 'must be one of none, shells'),
        ({'demean': True}, 'must be one of none, shells'),
        ({'aggregator': 'invl0'}, 'must be one of'),
        ({'filter_method': 'svht'}, 'must be one of'),
        ({'shape': 'ball'}, 'must be one of'),
        ({'stride': 3}, 'must be 1 or 2'),
        ({'stride': True}, 'must be 1 or 2'),
        ({'noise_dof': 0}, 'from 1 to 64'),
        ({'noise_dof': 65}, 'from 1 to 64'),
        ({'aggregator_fwhm': 0}, 'must be a number > 0'),
        ({'vst': 'y'}, 'must be true or false'),
        ({'aggregator': 'uniform', 'aggregator_fwhm': 2}, 'needs "aggregator" "gaussian"'),
        ({'aggregator': 'exclusive', 'stride': 2}, 'needs a patch centered on every voxel'),
        ({'vst': False, 'noise_dof': 2}, 'with "vst" false'),
        ({'vst': False, 'preserve_noise_bias': True}, 'with "vst" false'),
    ],
)
def test_load_svht_config_rejects(tmp_path, settings, message):
    with pytest.raises(ValueError, match=message):
        load_svht_config(_svht_json(tmp_path, **settings))


def test_load_svht_config_rejects_malformed_files(tmp_path):
    with pytest.raises(ValueError, match='svht configuration file .* is not valid JSON'):
        load_svht_config(_svht_json(tmp_path, text='{'))


def test_load_denoise_config_reads_the_selected_method(tmp_path):
    path = _svht_json(tmp_path, aggregator='uniform')
    assert load_denoise_config(path, 'svht') == {'aggregator': 'uniform'}
    # dwidenoise2 accepts the same key, and validates it against its own choices
    assert load_denoise_config(path, 'dwidenoise2') == {'aggregator': 'uniform'}
    with pytest.raises(ValueError, match='only dwidenoise2 and svht read it'):
        load_denoise_config(path, 'dwidenoise')


@pytest.mark.parametrize(
    'params', [{'vst': True}, {'noise_dof': 2}, {'preserve_noise_bias': True}]
)
def test_check_svht_phase(params):
    """Test that settings describing the magnitude VST are rejected with phase data."""
    with pytest.raises(ValueError, match='rotated onto the real axis'):
        check_svht_phase(params, use_phase=True)

    check_svht_phase(params, use_phase=False)
    check_svht_phase({'vst': False, 'demean': True}, use_phase=True)


def test_describe_svht_defaults():
    description = describe_svht({}, real_axis=False)
    for citation in ('@svht_denoise', '@gavish2017', '@gavish2014', '@manjon2013', '@foi2011'):
        assert citation in description
    assert 'spherical patches' in description
    # Demeaning by shell is opt-in
    assert 'shell' not in description
    assert 'exact-unbiased' in description
    assert 'each *b*-value shell' in describe_svht({'demean': True}, real_axis=False)

    real = describe_svht({}, real_axis=True)
    assert '@nordic' in real
    assert '@foi2011' not in real
    assert 'absolute value' in real


def test_describe_svht_reflects_the_config():
    description = describe_svht(
        {
            'demean': False,
            'shape': 'cube',
            'filter_method': 'optthresh',
            'aggregator': 'exclusive',
            'vst': False,
        },
        real_axis=False,
    )
    assert 'cubic patches' in description
    assert 'hard threshold' in description
    assert 'patch centered on it' in description
    assert 'shell' not in description
    assert '@foi2011' not in description
    assert '@manjon2013' not in description


def test_effective_eddy_method_defaults_to_jac():
    from qsiprep.utils.eddy_config import effective_eddy_resampling_method

    assert effective_eddy_resampling_method({}) == 'jac'


def test_effective_eddy_method_reads_the_config():
    from qsiprep.utils.eddy_config import effective_eddy_resampling_method

    assert effective_eddy_resampling_method({'method': 'lsr'}) == 'lsr'


def test_eddy_modulates_distortion_only_for_jac():
    from qsiprep.utils.eddy_config import eddy_modulates_distortion

    assert eddy_modulates_distortion({'method': 'jac'})
    assert not eddy_modulates_distortion({'method': 'lsr'})


def test_shipped_default_config_modulates():
    """Test that the shipped eddy_params.json keeps jac, or the backend table lies."""
    import json

    from qsiprep.data import load as load_data
    from qsiprep.utils.eddy_config import eddy_modulates_distortion

    assert eddy_modulates_distortion(json.loads(load_data('eddy_params.json').read_text()))


def test_select_polarity_picks_by_index_and_keeps_empty_lists_empty():
    picked = select_polarity(
        [0, 2],
        dwi_files=['a', 'b', 'c'],
        bval_files=['a.bval', 'b.bval', 'c.bval'],
        bvec_files=['a.bvec', 'b.bvec', 'c.bvec'],
        raw_dwi_files=['ra', 'rb', 'rc'],
        # No denoising ran: the collectors emit empty lists, not placeholders.
        noise_images=[],
        denoising_confounds=[],
        validation_reports=['va', 'vb', 'vc'],
    )
    assert picked == (
        ['a', 'c'],
        ['a.bval', 'c.bval'],
        ['a.bvec', 'c.bvec'],
        ['ra', 'rc'],
        [],
        [],
        ['va', 'vc'],
    )


@pytest.mark.parametrize(
    ('shelled', 'requested', 'expected'),
    [
        # Unset: every series pools all volumes, never dwidenoise2's inferred shells
        (True, None, 'all'),
        (False, None, 'all'),
        (None, None, 'all'),
        # An explicit request that is valid for the sampling is passed through
        (True, 'shells', 'shells'),
        (True, 'all', 'all'),
        (True, 'none', 'none'),
        (False, 'all', 'all'),
        (False, 'none', 'none'),
        (None, 'none', 'none'),
        (False, 'volume_groups', 'volume_groups'),
    ],
)
def test_resolve_dwidenoise2_demean(shelled, requested, expected):
    """Test that -demean is always explicit and shell demeaning is opt-in."""
    from qsiprep.utils.misc import resolve_dwidenoise2_demean

    params = {} if requested is None else {'demean': requested}
    assert resolve_dwidenoise2_demean(params, shelled, 'sub-01_dwi.nii.gz') == expected


@pytest.mark.parametrize(('shelled', 'sampling'), [(False, 'non-shelled'), (None, 'unclassified')])
def test_resolve_dwidenoise2_demean_rejects_shells_without_shells(shelled, sampling):
    """Test that shell demeaning is refused for a series qsiplan did not call shelled.

    dwidenoise2 would infer pseudo-shells from a DSI or compressed-sensing grid: either none
    (it then silently pools all volumes) or some with unassigned volumes (it segfaults).
    """
    from qsiprep.utils.misc import resolve_dwidenoise2_demean

    with pytest.raises(ValueError, match=f'sub-01_acq-cs_dwi.nii.gz has {sampling}'):
        resolve_dwidenoise2_demean({'demean': 'shells'}, shelled, 'sub-01_acq-cs_dwi.nii.gz')


def test_resolve_dwidenoise2_demean_does_not_modify_params():
    """Test that resolving the mode leaves the loaded configuration untouched."""
    from qsiprep.utils.misc import resolve_dwidenoise2_demean

    params = {'demodulate': 'apc'}
    resolve_dwidenoise2_demean(params, False, 'sub-01_dwi.nii.gz')
    assert params == {'demodulate': 'apc'}
