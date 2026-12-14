"""Inputs of the b=0 -> anatomical coregistration (#979)."""

import nibabel as nb
import numpy as np
import pytest

from qsiprep import config
from qsiprep.tests.test_workflows_native import SRC, _cfg, _rpe_unit, _StubLayout


def _coreg_wf(masked=True, name='b0_coreg_inputs', transform_type='Rigid'):
    from qsiprep.workflows.dwi.registration import init_b0_to_anat_registration_wf

    config.nipype.omp_nthreads = 1
    config.execution.sloppy = False
    return init_b0_to_anat_registration_wf(masked=masked, name=name, transform_type=transform_type)


def _edge(wf, source, target):
    """Return the (source field, target field) pairs from one node into another."""
    data = wf._graph.get_edge_data(wf.get_node(source), wf.get_node(target))
    return data['connect'] if data else []


def _sources(wf, target, field):
    """Return the (node name, field) pairs feeding one field of a top-level node."""
    return {
        (src.name, src_field)
        for src, dest, data in wf._graph.edges(data=True)
        if dest.name == target
        for src_field, dest_field in data['connect']
        if dest_field == field
    }


def test_the_moving_image_is_the_b0_divided_by_a_field_fitted_in_its_mask():
    """Test that N4 fits the clipped b=0 inside its SynthStrip mask and corrects the original."""
    wf = _coreg_wf()
    assert _sources(wf, 'b0_to_anat', 'moving_image') == {('unbias_b0', 'out_file')}
    assert ('ref_b0_brain', 'inputnode.original_image') in _edge(wf, 'inputnode', 'b0_mask_wf')

    assert _edge(wf, 'inputnode', 'clip_b0') == [('ref_b0_brain', 'in_file')]
    clip = wf.get_node('clip_b0').inputs
    assert (clip.operation, clip.secondary_arg) == ('TruncateImageIntensity', '0.01 0.999 256')

    assert _edge(wf, 'clip_b0', 'n4_b0') == [('out_file', 'input_image')]
    assert _edge(wf, 'b0_mask_wf', 'n4_b0') == [('outputnode.brain_mask', 'weight_image')]
    n4 = wf.get_node('n4_b0').inputs
    assert n4.save_bias
    assert (n4.shrink_factor, n4.bspline_fitting_distance, n4.bspline_order) == (2, 150.0, 3)
    assert n4.n_iterations == [50, 50, 50, 50]
    assert n4.convergence_threshold == 1e-7

    assert _edge(wf, 'inputnode', 'unbias_b0') == [('ref_b0_brain', 'in_file')]
    assert _edge(wf, 'n4_b0', 'unbias_b0') == [('bias_image', 'secondary_file')]
    assert wf.get_node('unbias_b0').inputs.operation == '/'


def test_the_fixed_image_is_the_bias_corrected_anatomical_cut_to_its_mask():
    """Test that the fixed image is ``t1_preproc`` masked, not ``t1_brain``."""
    wf = _coreg_wf(name='coreg_fixed')
    assert _sources(wf, 'b0_to_anat', 'fixed_image') == {('t1_brain_n4', 'output_product_image')}
    assert sorted(_edge(wf, 'inputnode', 't1_brain_n4')) == [
        ('t1_mask', 'second_input'),
        ('t1_preproc', 'first_input'),
    ]
    used = {
        src_field
        for _, _, data in wf._graph.out_edges(wf.get_node('inputnode'), data=True)
        for src_field, _ in data['connect']
    }
    assert 't1_brain' not in used


def test_only_the_b0_mask_grown_by_5mm_restricts_the_metric(tmp_path):
    from qsiprep.workflows.dwi.registration import COREG_MASK_MARGIN_MM

    wf = _coreg_wf(name='coreg_masks')
    assert COREG_MASK_MARGIN_MM == 5.0
    assert _sources(wf, 'b0_to_anat', 'moving_image_masks') == {('grow_b0_mask', 'out_file')}
    assert _edge(wf, 'b0_mask_wf', 'grow_b0_mask') == [('outputnode.brain_mask', 'in_file')]
    assert wf.get_node('grow_b0_mask').inputs.margin_mm == COREG_MASK_MARGIN_MM
    assert not _sources(wf, 'b0_to_anat', 'fixed_image_masks')

    # ANTs reads NULL as no mask
    registration = wf.get_node('b0_to_anat').interface
    for name in ('fixed', 'moving', 'mask'):
        (tmp_path / f'{name}.nii.gz').touch()
    registration.inputs.fixed_image = str(tmp_path / 'fixed.nii.gz')
    registration.inputs.moving_image = str(tmp_path / 'moving.nii.gz')
    registration.inputs.moving_image_masks = str(tmp_path / 'mask.nii.gz')
    assert f'--masks [ NULL, {tmp_path / "mask.nii.gz"} ]' in registration.cmdline


def test_the_rotation_search_sees_the_registered_pair():
    wf = _coreg_wf(name='coreg_search')
    assert _edge(wf, 't1_brain_n4', 'rotation_search_wf') == [
        ('output_product_image', 'inputnode.fixed_image')
    ]
    assert _edge(wf, 'unbias_b0', 'rotation_search_wf') == [('out_file', 'inputnode.moving_image')]
    assert _sources(wf, 'b0_to_anat', 'initial_moving_transform') == {
        ('rotation_search_wf', 'outputnode.initial_transform')
    }


def test_the_boilerplate_describes_how_the_images_were_prepared():
    text = _coreg_wf(name='coreg_desc').__desc__
    assert text.lstrip().startswith(
        'The *b*=0 reference was coregistered to the anatomical reference'
    )
    assert '[@n4]' in text
    assert '[@synthstrip]' in text
    assert 'intensity tails clipped' in text
    assert 'restricted to the *b*=0 brain mask dilated by 5 mm' in text


def test_the_unmasked_registration_keeps_its_inputs():
    """Test that ``masked=False`` registers ``ref_b0_brain`` to ``t1_brain`` as before."""
    wf = _coreg_wf(masked=False, name='coreg_unmasked')
    top_level = {name.split('.')[0] for name in wf.list_node_names()}
    assert not top_level & {
        'b0_mask_wf',
        'clip_b0',
        'n4_b0',
        'unbias_b0',
        't1_brain_n4',
        'grow_b0_mask',
    }
    assert sorted(_edge(wf, 'inputnode', 'b0_to_anat')) == [
        ('ref_b0_brain', 'moving_image'),
        ('t1_brain', 'fixed_image'),
    ]
    assert sorted(_edge(wf, 'b0_to_anat', 'outputnode')) == [
        ('forward_transforms', 'itk_b0_to_t1'),
        ('metric_value', 'coreg_metric'),
        ('reverse_transforms', 'itk_t1_to_b0'),
    ]
    assert not _sources(wf, 'b0_to_anat', 'moving_image_masks')
    assert 'N4BiasFieldCorrection' not in wf.__desc__


def test_masks_grow_by_the_same_distance_in_every_direction(tmp_path, monkeypatch):
    """Test that the margin is Euclidean and in millimetres, on anisotropic voxels."""
    from qsiprep.workflows.dwi.registration import _grow_mask_mm

    zooms = (2.0, 2.0, 3.0)
    centre = (10, 10, 7)
    data = np.zeros((21, 21, 15), dtype='uint8')
    data[centre] = 1
    mask = tmp_path / 'mask.nii.gz'
    nb.Nifti1Image(data, np.diag([*zooms, 1.0])).to_filename(mask)

    monkeypatch.chdir(tmp_path)
    grown = np.asanyarray(nb.load(_grow_mask_mm(str(mask), 5.0)).dataobj) > 0

    index = np.indices(data.shape)
    distance = np.sqrt(sum(((index[i] - centre[i]) * zooms[i]) ** 2 for i in range(3)))
    assert np.array_equal(grown, distance <= 5.0)
    # 4.1 mm along a diagonal is inside the margin; 6 mm along the through-plane axis is not
    assert grown[11, 11, 8]
    assert not grown[10, 10, 9]


def test_the_per_group_coregistration_gets_the_bias_corrected_anatomical(tmp_path, monkeypatch):
    monkeypatch.setenv('FSLDIR', '/tmp/fakefsl')
    cfg = _cfg(hmc_method='eddy', sdc_method='topup', layout=_StubLayout())
    cfg.workflow.anat_modality = 't1w'
    cfg.workflow.dwi2anat_dof = 6
    cfg.workflow.impute_slice_threshold = 0
    from qsiprep.workflows.dwi.base import init_dwi_preproc_wf

    wf = init_dwi_preproc_wf(
        _rpe_unit(tmp_path), t2w_sdc=False, output_prefix='sub-01', source_file=SRC
    )
    fields = dict(_edge(wf, 'inputnode', 'b0_anat_coreg'))
    assert fields['t1_preproc'] == 'inputnode.t1_preproc'
    assert fields['t1_mask'] == 'inputnode.t1_mask'
    assert 't1_brain' not in fields
    assert wf.get_node('b0_anat_coreg.n4_b0') is not None


@pytest.mark.parametrize('inputs_list', [['group_a'], ['group_a', 'group_b']])
def test_the_subject_dwiref_coregistration_gets_the_bias_corrected_anatomical(inputs_list):
    from qsiprep.workflows.dwi.dwiref import init_dwiref_wf

    config.nipype.omp_nthreads = 1
    config.execution.sloppy = False
    config.workflow.dwi2anat_dof = 6
    wf = init_dwiref_wf(
        inputs_list=inputs_list,
        t1w_source_file='/data/sub-01_T1w.nii.gz',
        transform='Rigid',
        name=f'dwiref_coreg_inputs_{len(inputs_list)}',
    )
    fields = dict(_edge(wf, 'inputnode', 'b0_anat_coreg'))
    assert fields['t1_preproc'] == 'inputnode.t1_preproc'
    assert fields['t1_mask'] == 'inputnode.t1_mask'
    assert 't1_brain' not in fields


def test_synb0_keeps_the_unmasked_alignment_of_the_distorted_b0(monkeypatch):
    """Test that SynB0 keeps the unmasked registration."""
    monkeypatch.delenv('SYNB0_ATLASES', raising=False)
    from qsiprep.workflows.fieldmap.synb0 import init_synb0_wf

    config.nipype.omp_nthreads = 1
    wf = init_synb0_wf(name='synb0_coreg_inputs')
    assert wf.get_node('distorted_b0_coreg_wf.n4_b0') is None
    edge = _edge(wf, 'inputnode', 'distorted_b0_coreg_wf')
    assert ('b0_ref_brain', 'inputnode.ref_b0_brain') in edge
    assert ('t1_brain', 'inputnode.t1_brain') in edge
