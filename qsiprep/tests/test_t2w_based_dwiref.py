"""``--force t2w-based-dwiref`` places each DWI group by the T2w.

Where DRBUDDI includes a T2w, the group hands on the T2w as DRBUDDI's rigid
placed it (``structural_used.nii``) as an anchor, and DRBUDDI always runs its
multistart search for that rigid. The anchor is used only to estimate
transforms: the subject template and the registration to the anatomical. Every
image written or shown in a report stays b=0 data.
"""

from unittest import mock

import pytest
from nipype.interfaces.base import isdefined


def _parse(tmp_path, *extra):
    from qsiprep.cli.parser import _build_parser

    bids = tmp_path / 'bids'
    bids.mkdir(exist_ok=True)
    base = [str(bids), str(tmp_path / 'out'), 'participant', '--output-spaces', 'acpc:res-2mm']
    return _build_parser().parse_args([*base, *extra])


TORTOISE = ['--hmc-method', 'tortoise']


def test_parser_sets_force_t2w_based_dwiref(tmp_path):
    assert _parse(tmp_path, *TORTOISE).force_t2w_based_dwiref is False
    opts = _parse(tmp_path, *TORTOISE, '--force', 't2w-based-dwiref')
    assert opts.force == ['t2w-based-dwiref']
    assert opts.force_t2w_based_dwiref is True


@pytest.mark.parametrize(
    'extra',
    [
        [*TORTOISE, '--ignore', 't2w'],
        [*TORTOISE, '--ignore', 'sdc'],
        [*TORTOISE, '--anat-modality', 'none'],
        ['--hmc-method', 'eddy', '--sdc-method', 'topup'],
        ['--hmc-method', 'eddy'],  # TOPUP by default
    ],
)
def test_parser_rejects_combinations_without_a_drbuddi_t2w(tmp_path, extra):
    with pytest.raises(SystemExit):
        _parse(tmp_path, '--force', 't2w-based-dwiref', *extra)


@pytest.mark.parametrize(
    'extra',
    [
        TORTOISE,
        ['--hmc-method', 'shoreline'],
        ['--hmc-method', 'eddy', '--sdc-method', 'topup+drbuddi'],
    ],
)
def test_parser_accepts_drbuddi_methods(tmp_path, extra):
    assert _parse(tmp_path, '--force', 't2w-based-dwiref', *extra).force_t2w_based_dwiref


def _connect(wf, source, target):
    data = wf._graph.get_edge_data(wf.get_node(source), wf.get_node(target))
    return data['connect'] if data else []


def test_anchor_selection():
    from qsiprep.interfaces.tortoise import select_drbuddi_anchor

    assert select_drbuddi_anchor('b0.nii', 't2w.nii', False) == 'b0.nii'
    assert select_drbuddi_anchor('b0.nii', None, False) == 'b0.nii'
    assert select_drbuddi_anchor('b0.nii', 't2w.nii', True) == 't2w.nii'
    # Never fall back silently: that run would be anchored unlike the others
    with pytest.raises(RuntimeError, match='structural_used'):
        select_drbuddi_anchor('b0.nii', None, True)


def test_aggregate_keeps_b0_ref_on_the_corrected_b0(tmp_path):
    """``b0_ref`` feeds reports and outputs, so it is the b=0 even when anchored."""
    from qsiprep.interfaces.tortoise import DRBUDDIAggregateOutputs

    b0 = tmp_path / 'b0_corrected_final.nii'
    t2w = tmp_path / 'structural_used.nii'
    b0.write_text('')
    t2w.write_text('')
    agg = DRBUDDIAggregateOutputs(
        fieldmap_type='rpe_series',
        undistorted_reference=str(b0),
        structural_image=str(t2w),
        anchor_from_structural=True,
    )
    # Stop right after the two references are chosen: the rest needs real images
    with mock.patch(
        'qsiprep.interfaces.tortoise.isdefined', side_effect=[True, RuntimeError('stop')]
    ):
        with pytest.raises(RuntimeError, match='stop'):
            agg._run_interface(None)
    assert agg._results['b0_ref'] == str(b0)
    assert agg._results['dwiref_anchor'] == str(t2w)


def test_drbuddi_formats_the_structural_rigid_tolerance():
    from qsiprep.interfaces.tortoise import DRBUDDI

    drbuddi = DRBUDDI(fieldmap_type='rpe_series')
    name = 'structural_rigid_tolerance'
    arg = drbuddi._format_arg(name, drbuddi.inputs.trait(name), 0.0)
    assert arg == '--DRBUDDI_structural_rigid_tolerance 0'


def _drbuddi_wf(tmp_path, monkeypatch, force, t2w_sdc):
    from qsiprep.tests.test_workflows_native import _cfg, _rpe_unit
    from qsiprep.workflows.fieldmap import init_drbuddi_wf

    config = _cfg(hmc_method='tortoise', sdc_method='drbuddi')
    monkeypatch.setattr(config.workflow, 'force_t2w_based_dwiref', force)
    logger = mock.Mock()
    monkeypatch.setattr(config.loggers, 'workflow', logger)
    return init_drbuddi_wf(_rpe_unit(tmp_path), t2w_sdc=t2w_sdc), logger


def test_force_with_t2w_anchors_to_the_structural(tmp_path, monkeypatch):
    wf, logger = _drbuddi_wf(tmp_path, monkeypatch, force=True, t2w_sdc=True)
    assert wf.get_node('drbuddi').inputs.structural_rigid_tolerance == 0.0
    assert wf.get_node('aggregate_drbuddi').inputs.anchor_from_structural is True
    assert 'multistart search' in wf.__desc__
    logger.warning.assert_not_called()
    to_out = _connect(wf, 'aggregate_drbuddi', 'outputnode')
    assert ('b0_ref', 'b0_ref') in to_out
    assert ('dwiref_anchor', 'dwiref_anchor') in to_out


def test_default_keeps_the_corrected_b0(tmp_path, monkeypatch):
    wf, _ = _drbuddi_wf(tmp_path, monkeypatch, force=False, t2w_sdc=True)
    assert not isdefined(wf.get_node('drbuddi').inputs.structural_rigid_tolerance)
    assert wf.get_node('aggregate_drbuddi').inputs.anchor_from_structural is False
    assert 'multistart search' not in wf.__desc__


def test_force_without_t2w_changes_nothing_but_warns(tmp_path, monkeypatch):
    wf, logger = _drbuddi_wf(tmp_path, monkeypatch, force=True, t2w_sdc=False)
    assert not isdefined(wf.get_node('drbuddi').inputs.structural_rigid_tolerance)
    assert wf.get_node('aggregate_drbuddi').inputs.anchor_from_structural is False
    assert 'multistart search' not in wf.__desc__
    logger.warning.assert_called_once()
    assert 't2w-based-dwiref' in logger.warning.call_args.args[0]


# --- The registration to the anatomical: estimated from the anchor, shows the b=0


def _coreg_wf(anchored):
    from qsiprep import config
    from qsiprep.workflows.dwi.registration import init_b0_to_anat_registration_wf

    config.nipype.omp_nthreads = 1
    return init_b0_to_anat_registration_wf(
        write_report=True, transform_type='Rigid', anchored=anchored, name=f'coreg_{anchored}'
    )


def test_anchored_coreg_report_shows_the_b0():
    wf = _coreg_wf(anchored=True)
    # Estimated from the anchor (prepared like any moving image) ...
    assert _connect(wf, 'inputnode', 'moving_input_wf') == [('ref_b0_brain', 'inputnode.in_file')]
    assert ('outputnode.out_file', 'moving_image') in _connect(wf, 'moving_input_wf', 'b0_to_anat')
    # ... but the report's DWI panel is the b=0 moved by that estimate
    assert _connect(wf, 'b0_to_anat', 'coreg_rpt') == []
    assert _connect(wf, 'report_b0_to_anat', 'coreg_rpt') == [('output_image', 'after')]
    assert ('report_b0', 'input_image') in _connect(wf, 'inputnode', 'report_b0_to_anat')
    assert _connect(wf, 'b0_to_anat', 'report_b0_to_anat') == [
        ('forward_transforms', 'transforms')
    ]
    assert 'T2-weighted' in wf.__desc__


def test_default_coreg_report_is_unchanged():
    wf = _coreg_wf(anchored=False)
    assert _connect(wf, 'b0_to_anat', 'coreg_rpt') == [('warped_image', 'after')]
    assert wf.get_node('report_b0_to_anat') is None
    assert 'T2-weighted' not in wf.__desc__


# --- The subject template: aligned through the anchors, made of b=0s


def _dwiref_wf(transform, anchored, groups=('group_a', 'group_b')):
    from qsiprep import config
    from qsiprep.workflows.dwi.dwiref import init_dwiref_wf

    config.execution.sloppy = False
    config.nipype.omp_nthreads = 1
    config.workflow.dwi2anat_dof = 6
    return init_dwiref_wf(
        inputs_list=list(groups),
        t1w_source_file='/data/sub-01_T1w.nii.gz',
        transform=transform,
        anchored=anchored,
        name=f'dwiref_{transform}_{anchored}_{len(groups)}',
    )


@pytest.mark.parametrize('transform', ['Rigid', 'BSplineSyN'])
def test_anchored_template_is_built_from_anchors_and_written_from_b0s(transform):
    wf = _dwiref_wf(transform, anchored=True)
    estimator = 'dwiref_linear_template' if transform == 'Rigid' else 'ants_mvtc2'
    # The anchors, each prepared like any template input, are what the template is built from
    for num, group in enumerate(('group_a', 'group_b')):
        input_wf = f'template_input_{num:02d}_wf'
        assert _connect(wf, 'inputnode', input_wf) == [(f'{group}_anchor', 'inputnode.in_file')]
        assert _connect(wf, input_wf, 'merge_inputs') == [('outputnode.out_file', f'in{num + 1}')]
    to_b0s = _connect(wf, 'inputnode', 'merge_b0_refs')
    assert sorted(to_b0s) == [('group_a_b0_template', 'in1'), ('group_b_b0_template', 'in2')]

    # The b=0s follow the anchors' transforms onto the anchor template's grid
    xfm_edges = _connect(wf, estimator, 'b0_refs_to_template')
    assert any(dst == 'transforms' for _, dst in xfm_edges)
    assert any(dst == 'reference_image' for _, dst in xfm_edges)

    b0_template = 'b0_template_from_anchors'
    assert _connect(wf, b0_template, 'outputnode') == [('output_average_image', 'dwiref')]
    assert _connect(wf, b0_template, 'template_to_acpc') == [
        ('output_average_image', 'input_image')
    ]
    coreg = 'b0_anat_coreg'
    assert _connect(wf, b0_template, coreg) == [('output_average_image', 'inputnode.report_b0')]
    est_edges = _connect(wf, estimator, coreg)
    assert [dst for _, dst in est_edges] == ['inputnode.ref_b0_brain']
    # Nothing the template workflow writes comes from the anchor template
    assert _connect(wf, estimator, 'outputnode') == []
    assert _connect(wf, estimator, 'template_to_acpc') == []


def test_mvtc2_pairs_reach_ants_warp_first():
    from qsiprep.workflows.dwi.dwiref import _pairs_in_ants_order

    pairs = [['a0Affine.mat', 'a1Warp.nii.gz'], ['b0Affine.mat', 'b1Warp.nii.gz']]
    assert _pairs_in_ants_order(pairs) == [
        ['a1Warp.nii.gz', 'a0Affine.mat'],
        ['b1Warp.nii.gz', 'b0Affine.mat'],
    ]
    wf = _dwiref_wf('BSplineSyN', anchored=True)
    edges = _connect(wf, 'ants_mvtc2', 'b0_refs_to_template')
    (src,) = [src for src, dst in edges if dst == 'transforms']
    assert src[0] == 'forward_transforms'
    # nipype keeps a connection function as its source text
    assert 'def _pairs_in_ants_order' in src[1]
    # The groups' own transforms (outputnode) stay as stored
    assert ('forward_transforms', 'inlist') in _connect(wf, 'ants_mvtc2', 'split_outputs')


def test_anchored_linear_template_qc_judges_the_b0s():
    wf = _dwiref_wf('Rigid', anchored=True)
    assert _connect(wf, 'b0_template_from_anchors', 'template_qc') == [
        ('output_average_image', 'template')
    ]
    assert _connect(wf, 'b0_refs_to_template', 'template_qc') == [
        ('output_image', 'aligned_images')
    ]


def test_default_template_is_unchanged():
    wf = _dwiref_wf('Rigid', anchored=False)
    assert wf.get_node('b0_template_from_anchors') is None
    assert wf.get_node('b0_refs_to_template') is None
    assert ('outputnode.final_template', 'dwiref') in _connect(
        wf, 'dwiref_linear_template', 'outputnode'
    )
    assert ('outputnode.aligned_images', 'aligned_images') in _connect(
        wf, 'dwiref_linear_template', 'template_qc'
    )
    assert 'group_a_anchor' not in wf.get_node('inputnode').inputs.copyable_trait_names()


def test_anchored_single_group_registers_the_anchor_and_writes_the_b0():
    wf = _dwiref_wf('Rigid', anchored=True, groups=('group_a',))
    to_coreg = _connect(wf, 'inputnode', 'b0_anat_coreg')
    assert ('group_a_anchor', 'inputnode.ref_b0_brain') in to_coreg
    assert ('group_a_b0_template', 'inputnode.report_b0') in to_coreg
    assert ('group_a_b0_template', 'dwiref') in _connect(wf, 'inputnode', 'outputnode')
    assert ('group_a_b0_template', 'input_image') in _connect(wf, 'inputnode', 'template_to_acpc')


# --- One distortion group: registration from the anchor, reports and outputs from the b=0


def _preproc_wf(tmp_path, monkeypatch, force):
    from qsiprep.tests.test_workflows_native import SRC, _cfg, _rpe_unit, _StubLayout

    monkeypatch.setenv('FSLDIR', '/tmp/fakefsl')
    cfg = _cfg(hmc_method='tortoise', sdc_method='drbuddi', layout=_StubLayout())
    cfg.workflow.anat_modality = 't1w'
    cfg.workflow.dwi2anat_dof = 6
    cfg.workflow.hmc_transform = 'Affine'
    cfg.workflow.diffprep_config = None
    cfg.workflow.tortoise_gpu_cpu_ratio = None
    cfg.workflow.gpu = None
    cfg.workflow.impute_slice_threshold = 0
    monkeypatch.setattr(cfg.workflow, 'force_t2w_based_dwiref', force)
    from qsiprep.workflows.dwi.base import init_dwi_preproc_wf

    return init_dwi_preproc_wf(
        _rpe_unit(tmp_path), t2w_sdc=True, output_prefix='sub-01', source_file=SRC
    )


def test_anchored_group_registers_the_anchor_and_keeps_b0_outputs(tmp_path, monkeypatch):
    wf = _preproc_wf(tmp_path, monkeypatch, force=True)
    to_coreg = _connect(wf, 'hmc_sdc_wf', 'b0_anat_coreg')
    assert ('outputnode.dwiref_anchor', 'inputnode.ref_b0_brain') in to_coreg
    assert ('outputnode.b0_template', 'inputnode.report_b0') in to_coreg
    to_out = _connect(wf, 'hmc_sdc_wf', 'outputnode')
    assert ('outputnode.dwiref_anchor', 'dwiref_anchor_image') in to_out
    assert ('outputnode.b0_template', 'b0_ref_image') in to_out
    # The distortion-correction report shows the b=0
    to_report = _connect(wf, 'hmc_sdc_wf', 'extended_pepolar_report_wf')
    assert ('outputnode.b0_template', 'inputnode.b0_ref') in to_report
    assert 'outputnode.dwiref_anchor' not in [src for src, _ in to_report]


def test_default_group_is_placed_by_its_b0(tmp_path, monkeypatch):
    wf = _preproc_wf(tmp_path, monkeypatch, force=False)
    to_coreg = _connect(wf, 'hmc_sdc_wf', 'b0_anat_coreg')
    assert to_coreg == [('outputnode.b0_template', 'inputnode.ref_b0_brain')]
    to_out = _connect(wf, 'hmc_sdc_wf', 'outputnode')
    assert ('outputnode.b0_template', 'dwiref_anchor_image') in to_out
