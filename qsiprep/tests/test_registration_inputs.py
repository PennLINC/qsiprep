"""Every registration that moves a b=0 gets the same prepared input.

The inputs were prepared differently at each site: the b=0 entering the coregistration was
neither bias corrected nor masked, the skull-stripped T1w it met was cut from the image
before N4 when there was a single T1w, the within-run and cross-run b=0 templates used
unmasked metrics, and the cross-run template was bias corrected only on the mvtc2 path,
by mvtc2's own default. ``init_registration_input_wf`` is now the one place a b=0 is
prepared: N4 and a SynthStrip brain mask grown by ``B0_MASK_MARGIN_MM``.
"""

from pathlib import Path

import pytest


def _connect(wf, source, target):
    data = wf._graph.get_edge_data(wf.get_node(source), wf.get_node(target))
    return data['connect'] if data else []


def _config():
    from qsiprep import config

    config.execution.sloppy = False
    config.nipype.omp_nthreads = 1
    config.workflow.dwi2anat_dof = 6
    return config


# --- The shared preparation


@pytest.mark.parametrize('bias_correct', [True, False])
def test_registration_input_wf(bias_correct):
    from qsiprep.workflows.dwi.registration import (
        B0_MASK_MARGIN_MM,
        init_registration_input_wf,
    )

    _config()
    wf = init_registration_input_wf(bias_correct=bias_correct, name=f'prep_{bias_correct}')
    assert wf.get_node('grow_mask').inputs.margin_mm == B0_MASK_MARGIN_MM
    assert _connect(wf, 'synthstrip_wf', 'grow_mask') == [('outputnode.brain_mask', 'in_file')]
    assert _connect(wf, 'grow_mask', 'outputnode') == [('out_file', 'metric_mask')]
    if not bias_correct:
        assert wf.get_node('n4') is None
        assert ('in_file', 'out_file') in _connect(wf, 'inputnode', 'outputnode')
        return
    # N4 fits a clipped copy, weighted by the brain mask, and divides the original
    assert _connect(wf, 'truncate', 'n4') == [('out_file', 'input_image')]
    assert _connect(wf, 'synthstrip_wf', 'n4') == [('outputnode.brain_mask', 'weight_image')]
    assert _connect(wf, 'inputnode', 'apply_bias') == [('in_file', 'in_file')]
    assert _connect(wf, 'n4', 'apply_bias') == [('bias_image', 'secondary_file')]
    assert _connect(wf, 'apply_bias', 'outputnode') == [('out_file', 'out_file')]


def test_upright_mask_is_brought_back_to_the_input():
    """Test that SynthStrip sees an upright head and N4 and the metric get its mask back.

    SynthStrip cuts off part of a strongly turned brain, and the registration that then
    ignored the missing part ended up to 19 mm off.
    """
    from qsiprep.workflows.dwi.registration import init_registration_input_wf

    _config()
    wf = init_registration_input_wf(upright=True, name='prep_upright')
    assert _connect(wf, 'inputnode', 'synthstrip_wf') == []
    assert _connect(wf, 'to_upright', 'synthstrip_wf') == [
        ('output_image', 'inputnode.original_image')
    ]
    back = wf.get_node('from_upright').inputs
    assert back.invert_transform_flags == [True]
    assert back.interpolation == 'NearestNeighbor'
    assert dict(_connect(wf, 'inputnode', 'from_upright'))['in_file'] == 'reference_image'
    for target in ('grow_mask', 'n4', 'outputnode'):
        assert _connect(wf, 'from_upright', target)
        assert not _connect(wf, 'synthstrip_wf', target)


def test_empty_mask_does_not_restrict_the_metric(tmp_path, monkeypatch):
    import nibabel as nb
    import numpy as np

    from qsiprep.workflows.dwi.registration import _dilate_mask_mm

    monkeypatch.chdir(tmp_path)
    in_file = tmp_path / 'empty.nii.gz'
    nb.Nifti1Image(np.zeros((5, 5, 5), dtype='uint8'), np.eye(4)).to_filename(in_file)
    out = np.asanyarray(nb.load(_dilate_mask_mm(str(in_file), 10.0)).dataobj)
    assert out.all()


# --- b=0 to anatomical registrations


@pytest.mark.parametrize('anchored', [False, True])
def test_coregistration_moves_the_prepared_b0(anchored):
    from qsiprep.workflows.dwi.registration import init_b0_to_anat_registration_wf

    _config()
    wf = init_b0_to_anat_registration_wf(anchored=anchored, name=f'coreg_prep_{anchored}')
    assert sorted(_connect(wf, 'inputnode', 'moving_input_wf')) == [
        ('ref_b0_brain', 'inputnode.in_file'),
        ('t1_brain', 'inputnode.upright_reference'),
    ]
    assert sorted(_connect(wf, 'moving_input_wf', 'b0_to_anat')) == [
        ('outputnode.metric_mask', 'moving_image_masks'),
        ('outputnode.out_file', 'moving_image'),
    ]
    # The search runs first, on the b=0 as it came: the mask needs its result
    assert _connect(wf, 'moving_input_wf', 'rotation_search_wf') == []
    assert ('ref_b0_brain', 'inputnode.moving_image') in _connect(
        wf, 'inputnode', 'rotation_search_wf'
    )
    assert _connect(wf, 'rotation_search_wf', 'moving_input_wf') == [
        ('outputnode.initial_transform', 'inputnode.upright_transform')
    ]
    # Only the moving side is masked (#979); the raw b=0 no longer reaches the registration
    assert _connect(wf, 'inputnode', 'b0_to_anat') == [('t1_brain', 'fixed_image')]
    assert 'N4BiasFieldCorrection' in wf.__desc__


def test_direct_acpc_moves_the_prepared_b0():
    from qsiprep.workflows.dwi.registration import init_direct_b0_acpc_wf

    _config()
    wf = init_direct_b0_acpc_wf(write_report=False, name='direct_acpc_prep')
    assert sorted(_connect(wf, 'moving_input_wf', 'acpc_reg')) == [
        ('outputnode.metric_mask', 'moving_image_masks'),
        ('outputnode.out_file', 'moving_image'),
    ]
    # The search sees the b=0 as it came, and its result turns the head upright for the mask
    assert ('ref_b0_brain', 'inputnode.moving_image') in _connect(
        wf, 'inputnode', 'rotation_search_wf'
    )
    assert ('t1_brain', 'inputnode.upright_reference') in _connect(
        wf, 'inputnode', 'moving_input_wf'
    )
    assert _connect(wf, 'rotation_search_wf', 'moving_input_wf') == [
        ('outputnode.initial_transform', 'inputnode.upright_transform')
    ]
    to_reg = _connect(wf, 'inputnode', 'acpc_reg')
    assert [dst for _, dst in to_reg] == ['fixed_image', 'fixed_image_masks']


@pytest.mark.parametrize('target', ['invt1w', 'synb0'])
def test_syn_affine_moves_the_prepared_b0(target):
    """Test that only the affine gets the prepared b=0: SyN has to warp the image as it is."""
    from qsiprep.workflows.fieldmap.syn import init_syn_sdc_wf

    _config()
    wf = init_syn_sdc_wf(bold_pe='j', target=target)
    assert sorted(_connect(wf, 'moving_input_wf', 'ref_2_t1')) == [
        ('outputnode.metric_mask', 'moving_image_masks'),
        ('outputnode.out_file', 'moving_image'),
    ]
    assert _connect(wf, 'inputnode', 'ref_2_t1') == []
    assert _connect(wf, 'rotation_search_wf', 'moving_input_wf') == [
        ('outputnode.initial_transform', 'inputnode.upright_transform')
    ]
    assert ('bold_ref', 'moving_image') in _connect(wf, 'inputnode', 'syn')


# --- b=0 templates


def test_within_run_b0_template_is_masked():
    from qsiprep.workflows.dwi.hmc import init_dwi_hmc_wf

    config = _config()
    config.workflow.hmc_transform = 'Affine'
    config.workflow.shoreline_model = 'none'
    wf = init_dwi_hmc_wf(source_file='/data/sub-01_dwi.nii.gz', name='hmc_masked')
    mask_wf = wf.get_node('b0_mask_wf')
    # One run, one receive field: masked but not bias corrected
    assert mask_wf.get_node('n4') is None
    assert _connect(wf, 'b0_mask_wf', 'b0_hmc_wf') == [
        ('outputnode.metric_mask', 'inputnode.template_mask')
    ]
    b0_hmc_wf = wf.get_node('b0_hmc_wf')
    reg_nodes = [n for n in b0_hmc_wf._get_all_nodes() if n.name.startswith('reg_')]
    assert reg_nodes
    for node in reg_nodes:
        parent = b0_hmc_wf.get_node(node.fullname.split('.')[-2])
        to_reg = _connect(parent, 'inputnode', node.name)
        assert any(dst == 'fixed_image_masks' for _, dst in to_reg)


@pytest.mark.parametrize('transform', ['Rigid', 'BSplineSyN'])
def test_cross_run_template_inputs_are_prepared(transform):
    from qsiprep.workflows.dwi.dwiref import init_dwiref_wf

    _config()
    wf = init_dwiref_wf(
        inputs_list=['group_a', 'group_b'],
        t1w_source_file='/data/sub-01_T1w.nii.gz',
        transform=transform,
        name=f'dwiref_prep_{transform}',
    )
    for num, group in enumerate(('group_a', 'group_b')):
        input_wf = f'template_input_{num:02d}_wf'
        assert wf.get_node(input_wf).get_node('n4') is not None
        assert _connect(wf, 'inputnode', input_wf) == [
            (f'{group}_b0_template', 'inputnode.in_file')
        ]
    estimator = 'dwiref_linear_template' if transform == 'Rigid' else 'iterative_alignment_000'
    assert _connect(wf, 'template_input_00_wf', estimator) == [
        ('outputnode.metric_mask', 'inputnode.template_mask')
    ]
    if transform != 'Rigid':
        # Corrected once, upstream, on both paths
        assert wf.get_node('ants_mvtc2').inputs.n4_bias_correct is False


# --- The skull-stripped anatomicals are cut from the bias-corrected image


def test_t1w_brain_is_cut_from_the_bias_corrected_image():
    from qsiprep.utils.spaces import parse_output_spaces, select_acpc_anchor
    from qsiprep.workflows.anatomical.volume import init_anat_preproc_wf

    config = _config()
    config.execution.output_dir = Path('/tmp/qsiprep_test_out')
    config.workflow.output_spaces = ['acpc:res-2mm']
    config.workflow.anat_modality = 'T1w'
    config.workflow.anat_biascorrect = 'n4'
    config.workflow.subject_anatomical_reference = 'unbiased'
    config.workflow.force_nocsf_synthstrip = False
    specs = parse_output_spaces(config.workflow.output_spaces)
    wf = init_anat_preproc_wf(
        num_anat_images=1,
        num_additional_t2ws=0,
        has_rois=False,
        output_spaces=specs,
        acpc_anchor=select_acpc_anchor(specs),
        name='anat_n4_brain',
    )
    assert _connect(wf, 'anat_template_wf', 'synthstrip_anat_wf') == [
        ('outputnode.bias_corrected', 'inputnode.original_image')
    ]


def test_t2w_brain_is_cut_from_the_bias_corrected_image():
    from qsiprep.workflows.anatomical.volume import init_t2w_preproc_wf

    _config()
    wf = init_t2w_preproc_wf(num_t2ws=1, name='t2w_n4_brain')
    assert _connect(wf, 't2w_template_wf', 'synthstrip_anat_wf') == [
        ('outputnode.bias_corrected', 'inputnode.original_image')
    ]
