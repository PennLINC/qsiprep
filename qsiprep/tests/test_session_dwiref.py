"""Tests for the session-level dwiref (``--dwiref-definition session``)."""

import os
from types import SimpleNamespace

import pytest

from qsiprep.tests.test_dwi_output_spaces import (
    _edges_into,
    _reset_execution_config,  # noqa: F401 (autouse fixture)
    _subject_wf,
)
from qsiprep.tests.test_multires_merge_integration import N_VOLUMES, _shelled_gradients

#: Session 1's two units, merged into one output, and session 2's single unit
SES1_UNITS = ('ses_1_acq_a', 'ses_1_acq_b')
SES2_UNIT = 'ses_2_acq_a'


def _write_two_session_dataset(root):
    """Write a subject with two DWI sessions and its anatomical in the first only.

    Session 1 has two AP/PA pairs with different readout times, which TORTOISE
    corrects as two units and the shared MultipartID merges into one output.
    Session 2 has a single AP/PA pair: one unit, so its dwiref is that unit's b=0.
    """
    from qsiprep.tests.utils import build_test_dataset

    def _pair(acq, readout, multipart_id):
        return [
            {
                'acq': acq,
                'dir': direction,
                'suffix': 'dwi',
                'metadata': {
                    'MultipartID': multipart_id,
                    'PhaseEncodingDirection': polarity,
                    'TotalReadoutTime': readout,
                },
            }
            for direction, polarity in (('AP', 'j-'), ('PA', 'j'))
        ]

    skeleton = {
        '01': [
            {
                'session': '1',
                'anat': [{'suffix': 'T1w', 'metadata': {'EchoTime': 1}}],
                'dwi': _pair('a', 0.05, 'combined') + _pair('b', 0.07, 'combined'),
            },
            {
                'session': '2',
                'dwi': _pair('a', 0.05, 'single'),
            },
        ],
    }
    gradients = _shelled_gradients()
    extra_files = {
        f'sub-01/ses-{session}/dwi/sub-01_ses-{session}_dwi.{ext}': gradients[
            f'sub-01/dwi/sub-01_dwi.{ext}'
        ]
        for session in ('1', '2')
        for ext in ('bval', 'bvec')
    }
    return build_test_dataset(root, skeleton, extra_files=extra_files, n_volumes=N_VOLUMES)


def _session_wf(tmp_path, *args):
    return _subject_wf(
        tmp_path,
        '--dwiref-definition',
        'session',
        '--distortion-group-merge',
        'concat',
        *args,
        dataset=_write_two_session_dataset(tmp_path / 'bids'),
    )


def _top_level_names(wf):
    return {name.split('.')[0] for name in wf.list_node_names()}


def _source_name(sink):
    """Return the file name a DerivativesDataSink names its outputs after."""
    (source_file,) = sink.inputs.source_file
    return os.path.basename(source_file)


def _unit(name, *sessions):
    return SimpleNamespace(
        output_name=name,
        dwi_records=tuple(SimpleNamespace(session=session) for session in sessions),
    )


def test_session_dwiref_with_sessionwise_anatomy(tmp_path):
    """Test that a sessionwise workflow builds its one session's dwiref.

    ``subject`` is rejected with sessionwise anatomy; ``session`` is its natural
    pairing.
    """
    from qsiprep import config
    from qsiprep.cli.parser import parse_args
    from qsiprep.workflows.base import init_single_subject_wf

    bids_dir = _write_two_session_dataset(tmp_path / 'bids')
    work_dir = tmp_path / 'work'
    config.from_dict({'bids_dir': str(bids_dir), 'work_dir': str(work_dir)}, init=True)
    parse_args(
        [
            str(bids_dir),
            str(tmp_path / 'out'),
            'participant',
            '--participant-label',
            '01',
            '--hmc-method',
            'tortoise',
            '--work-dir',
            str(work_dir),
            '--skip-bids-validation',
            '--output-spaces',
            'acpc:res-2mm',
            '--dwiref-definition',
            'session',
            '--subject-anatomical-reference',
            'sessionwise',
            '--session-label',
            '1',
        ]
    )
    assert config.workflow.dwiref_definition == 'session'

    wf = init_single_subject_wf('01', ['1'])
    dwiref_wfs = {
        name
        for name in _top_level_names(wf)
        if name.startswith('dwiref_') and name.endswith('_wf')
    }
    assert dwiref_wfs == {'dwiref_ses_1_wf'}
    sink = wf.get_node('ds_dwiref_ses_1')
    assert _source_name(sink) == 'sub-01_ses-1_T1w.nii.gz'


def test_dwiref_scopes_group_units_by_session():
    from qsiprep.workflows.dwi.dwiref import dwiref_scopes

    units = [_unit('b', '2'), _unit('a2', '1'), _unit('a1', '1')]
    assert dwiref_scopes('session', units, '01') == ('session', {'1': ['a1', 'a2'], '2': ['b']})
    assert dwiref_scopes('subject', units, '01') == ('subject', {None: ['a1', 'a2', 'b']})
    assert dwiref_scopes('distortion-group', units, '01') == ('distortiongroup', {})
    assert dwiref_scopes('session', [], '01') == ('distortiongroup', {})


def test_session_dwiref_falls_back_to_subject_without_sessions(caplog):
    from qsiprep.workflows.dwi.dwiref import dwiref_scopes

    units = [_unit('a', None), _unit('b', None)]
    assert dwiref_scopes('session', units, '01') == ('subject', {None: ['a', 'b']})
    assert 'sub-01 has DWI data without a session level' in caplog.text


def test_a_unit_never_spans_sessions():
    from qsiprep.workflows.dwi.dwiref import unit_session

    assert unit_session(_unit('a', '1', '1')) == '1'
    with pytest.raises(ValueError, match='spans sessions'):
        unit_session(_unit('a', '1', '2'))


def test_each_session_gets_its_own_dwiref(tmp_path):
    """Test that every unit feeds, and is coregistered through, its session's dwiref."""
    wf = _session_wf(tmp_path, '--output-spaces', 'acpc:res-2mm', 'dwiref:res-2mm')
    names = _top_level_names(wf)
    assert {'dwiref_ses_1_wf', 'dwiref_ses_2_wf'} <= names
    assert 'dwiref_wf' not in names

    for session, units in (('1', SES1_UNITS), ('2', (SES2_UNIT,))):
        dwiref_wf = f'dwiref_ses_{session}_wf'
        feeding = {src for src, _, _ in _edges_into(wf, dwiref_wf) if src.startswith('dwi_')}
        assert feeding == {f'dwi_preproc_{unit}_wf' for unit in units}
        for unit in units:
            edges = _edges_into(wf, f'dwi_finalize_{unit}_wf')
            sources = {src for src, _, dest in edges if 'dwiref' in dest}
            assert sources == {dwiref_wf}, unit


def test_session_dwiref_derivatives_carry_the_session(tmp_path):
    """Test that each session's dwiref is named after its own session.

    Session 2 has no anatomical of its own, so its name must not come from the
    anatomical files.
    """
    wf = _session_wf(tmp_path, '--output-spaces', 'acpc:res-2mm')
    for session in ('1', '2'):
        sink = wf.get_node(f'ds_dwiref_ses_{session}')
        assert sink.inputs.space == 'session'
        assert _source_name(sink) == f'sub-01_ses-{session}_T1w.nii.gz'
        assert wf.get_node(f'ds_dwiref_acpc_ses_{session}').inputs.desc == 'session'
        to_acpc = wf.get_node(f'ds_dwiref_to_acpc_ses_{session}').inputs
        assert (to_acpc.trait_get()['from'], to_acpc.to) == ('session', 'ACPC')
        from_acpc = wf.get_node(f'ds_acpc_to_dwiref_ses_{session}').inputs
        assert (from_acpc.trait_get()['from'], from_acpc.to) == ('ACPC', 'session')
        report = wf.get_node(f'dwiref_ses_{session}_wf').get_node('ds_report_imtcoreg')
        assert _source_name(report) == f'sub-01_ses-{session}_T1w.nii.gz'

    # The single-group session's transform into its dwiref is an identity affine
    unit_xfm = wf.get_node(f'ds_distortiongroup_to_dwiref_sub_01_{SES2_UNIT}').inputs
    assert (unit_xfm.trait_get()['from'], unit_xfm.to) == ('distortiongroup', 'session')
    # The per-unit distortion-group coregistration is not the operative one
    assert not any(name.startswith('ds_distortiongroup_to_ACPC') for name in _top_level_names(wf))


def test_session_dwiref_outputs_land_on_their_session_grid(tmp_path):
    wf = _session_wf(tmp_path, '--output-spaces', 'dwiref:res-2mm')

    # Session 1 is one merged output, resampled into session 1's frame
    merge_wf = 'sub_01_ses_1_final_merge_wf'
    sink = wf.get_node(merge_wf).get_node('dwi_derivatives_wf').get_node('ds_dwi_t1')
    assert sink.inputs.space == 'session'
    edges = _edges_into(wf, merge_wf)
    assert (
        'dwiref_ses_1_wf',
        'outputnode.dwiref_to_t1_affine',
        'inputnode.to_acpc_transform',
    ) in edges
    assert ('output_grid_ses_1_2mm', 'out_file', 'inputnode.dwi_sampling_grid') in edges

    # Session 2 is one unit, written by its finalize workflow
    sink = (
        wf.get_node(f'dwi_finalize_{SES2_UNIT}_wf')
        .get_node('dwi_derivatives_wf')
        .get_node('ds_dwi_t1')
    )
    assert sink.inputs.space == 'session'
    grid_edges = _edges_into(wf, f'dwi_sampling_grids_sub_01_{SES2_UNIT}')
    assert grid_edges == {('output_grid_ses_2_2mm', 'out_file', 'in1')}

    for session in ('1', '2'):
        grid_edges = _edges_into(wf, f'output_grid_ses_{session}_2mm')
        assert (f'dwiref_ses_{session}_wf', 'outputnode.dwiref', 'fixed_image') in grid_edges
        assert (f'acpc_mask_to_ses_{session}_dwiref', 'output_image', 'fov_mask') in grid_edges
        mask_edges = _edges_into(wf, f'acpc_mask_to_ses_{session}_dwiref')
        assert (
            f'dwiref_ses_{session}_wf',
            'outputnode.dwiref',
            'reference_image',
        ) in mask_edges


def test_single_group_dwiref_has_no_alignment_reportlet(tmp_path):
    """Test that a unit that is its own dwiref does not report its b=0 against itself.

    It would also have written sub-01_ses-2_desc-dwirefcoreg_dwi.svg, the name the
    session's template reportlet takes with --anat-modality none.
    """
    wf = _session_wf(tmp_path, '--output-spaces', 'acpc:res-2mm')
    for unit in SES1_UNITS:
        finalize_wf = wf.get_node(f'dwi_finalize_{unit}_wf')
        assert finalize_wf.get_node('ds_report_dwiref_coreg') is not None
    finalize_wf = wf.get_node(f'dwi_finalize_{SES2_UNIT}_wf')
    assert finalize_wf.get_node('ds_report_dwiref_coreg') is None


def test_session_dwiref_methods_name_the_session(tmp_path):
    wf = _session_wf(tmp_path, '--output-spaces', 'acpc:res-2mm')
    template = wf.get_node('dwiref_ses_1_wf').__desc__
    assert 'each DWI run in session 1' in template
    single = wf.get_node('dwiref_ses_2_wf').__desc__
    assert single.startswith('\n\nSession 2 had a single DWI distortion group')
    assert 'session-level reference' in single


def test_session_dwiref_without_sessions_is_subject_level(tmp_path):
    """Test that data without sessions get the subject-level dwiref and its names."""
    wf = _subject_wf(
        tmp_path,
        '--dwiref-definition',
        'session',
        '--distortion-group-merge',
        'concat',
        '--output-spaces',
        'dwiref:res-2mm',
    )
    names = _top_level_names(wf)
    assert 'dwiref_wf' in names
    assert not any('_ses_' in name for name in names if 'dwiref' in name)
    assert wf.get_node('ds_dwiref').inputs.space == 'subject'
    merge_wf = wf.get_node('sub_01_final_merge_wf')
    sink = merge_wf.get_node('dwi_derivatives_wf').get_node('ds_dwi_t1')
    assert sink.inputs.space == 'subject'
