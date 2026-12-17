"""antsAI rotation-search initialization for inter-modality coregistrations.

The b=0 -> anat, b=0 -> template AC-PC, T2w -> T1w, GRE magnitude -> b=0 and SyN's
b=0 -> T1w registrations previously started from the headers or a center(-of-mass)
alignment only. A Mattes registration recovers
rotations of a few tens of degrees at most, so a subject positioned very
differently for the dMRI than for the anatomical (common in infant studies,
where the head can be rotated toward sideways between scans) converges to a
rotated local optimum. Each of these registrations now starts from the best
candidate of an ``antsAI`` grid search over rotations (+-81 degrees per axis,
so that a 20-degree grid point lands next to identity) run on 4 mm resamples
of the inputs.

The b=0 dwiref registrations are untouched: their inputs share a contrast.

The structural image handed to TORTOISE gets the same protection one layer
down: DRBUDDI rigidly registers its
structural input to the b=0 internally, but only from a center-of-mass
initialization, so the T2w is
pre-aligned into the b=0 frame with the antsAI search before TORTOISE sees it.
The synb0 structural target needs none of this: the synthetic b=0 is produced
on the native b=0 grid already.
"""

import pytest
from nipype.interfaces.base import isdefined


def _config(sloppy=False):
    from qsiprep import config

    config.execution.sloppy = sloppy
    config.nipype.omp_nthreads = 1
    config.workflow.anat_biascorrect = 'n4'
    config.workflow.subject_anatomical_reference = 'unbiased'
    return config


def _node(wf, name):
    return next(n for n in wf._get_all_nodes() if n.name == name)


def _incoming_fields(wf, dest_name):
    """Return the destination fields of every top-level connection into a named node."""
    fields = set()
    for _src, dest, meta in wf._graph.edges(data=True):
        if dest.name == dest_name:
            for _src_field, dest_field in meta['connect']:
                fields.add(dest_field)
    return fields


def test_b0_to_anat_coreg_is_initialized_by_rotation_search():
    from qsiprep.workflows.dwi.registration import init_b0_to_anat_registration_wf

    _config()
    wf = init_b0_to_anat_registration_wf(write_report=False, name='b0_coreg_search')

    search = _node(wf, 'rotation_search')
    assert search.inputs.transform[0] == 'Rigid'
    assert search.inputs.search_factor == (20.0, 0.45)
    assert 'initial_moving_transform' in _incoming_fields(wf, 'b0_to_anat')

    coreg = _node(wf, 'b0_to_anat')
    assert not isdefined(coreg.inputs.initial_moving_transform_com)


def test_direct_acpc_is_initialized_by_rotation_search():
    """Test that the direct AC-PC registration is initialized by rotation search.

    The AC-PC target is a template, so the search must also fit scale.
    """
    from qsiprep.workflows.dwi.registration import init_direct_b0_acpc_wf

    _config()
    wf = init_direct_b0_acpc_wf(write_report=False, name='b0_acpc_search')

    search = _node(wf, 'rotation_search')
    assert search.inputs.transform[0] == 'Similarity'
    assert 'initial_moving_transform' in _incoming_fields(wf, 'acpc_reg')

    acpc_reg = _node(wf, 'acpc_reg')
    assert not isdefined(acpc_reg.inputs.initial_moving_transform_com)


def test_t2w_coreg_is_initialized_by_rotation_search():
    from qsiprep.workflows.anatomical.volume import init_t2w_preproc_wf

    _config()
    wf = init_t2w_preproc_wf(num_t2ws=1, name='t2w_search')

    search = _node(wf, 'rotation_search')
    assert search.inputs.transform[0] == 'Rigid'
    assert 'initial_moving_transform' in _incoming_fields(wf, 't2_brain_to_t1_brain')

    coreg = _node(wf, 't2_brain_to_t1_brain')
    assert not isdefined(coreg.inputs.initial_moving_transform_com)


def test_sloppy_mode_narrows_the_search():
    """Test that sloppy (CI) runs get 8 candidate orientations instead of 729."""
    from qsiprep.workflows.dwi.registration import init_rotation_search_wf

    _config(sloppy=True)
    wf = init_rotation_search_wf(name='sloppy_search')
    search = _node(wf, 'rotation_search')
    assert search.inputs.search_factor == (20.0, 0.1)

    _config(sloppy=False)
    wf = init_rotation_search_wf(name='precise_search')
    search = _node(wf, 'rotation_search')
    assert search.inputs.search_factor == (20.0, 0.45)


def test_grid_has_a_start_next_to_identity():
    """Test that the rotation grid has a start next to identity.

    With arc 0.5 the 20-degree grid straddles zero (-10, +10); 0.45 lands at -1.

    Most studies roughly align head position, so the common case deserves a
    candidate next to the identity rather than 10 degrees off it.
    """
    import numpy as np

    from qsiprep.workflows.dwi.registration import init_rotation_search_wf

    _config()
    search = _node(init_rotation_search_wf(name='grid_search'), 'rotation_search')
    step, arc = search.inputs.search_factor
    angles = np.arange(-180 * arc, 180 * arc + 1e-6, step)
    assert np.abs(angles).min() < 2.0, angles


@pytest.mark.parametrize(
    ('ants_version', 'warns'),
    [('2.5.4', True), ('2.6.0', False), ('2.6.2', False), (None, False)],
)
def test_pre_2_6_0_ants_gets_a_warning(monkeypatch, ants_version, warns):
    """Test that ANTs older than 2.6.0 gets a warning.

    ANTs PR #1861 fixed multi-start state leaking between candidates.
    """
    from unittest import mock

    from nipype.interfaces.ants.base import Info

    from qsiprep.workflows.dwi.registration import init_rotation_search_wf

    config = _config()
    monkeypatch.setattr(Info, '_version', ants_version)
    logger = mock.Mock()
    monkeypatch.setattr(config.loggers, 'workflow', logger)
    init_rotation_search_wf(name=f'version_search_{warns}')
    assert logger.warning.called is warns


def test_search_runs_on_downsampled_images():
    """Test that the rotation search runs on downsampled images.

    A several-hundred-start search at full resolution would take hours.
    """
    from qsiprep.workflows.dwi.registration import init_rotation_search_wf

    _config()
    wf = init_rotation_search_wf(name='downsample_search')
    for name in ('res_fixed', 'res_moving'):
        node = _node(wf, name)
        assert node.inputs.zooms == (4.0, 4.0, 4.0)
        assert node.inputs.smooth is True
    assert 'fixed_image' in _incoming_fields(wf, 'rotation_search')
    assert 'moving_image' in _incoming_fields(wf, 'rotation_search')


def test_one_volume_4d_images_reach_the_search_as_3d(tmp_path, monkeypatch):
    """Test that a 4D file of one volume, like eddy's b=0 reference, is squeezed."""
    import nibabel as nb
    import numpy as np

    from qsiprep.workflows.dwi.registration import _as_3d, init_rotation_search_wf

    monkeypatch.chdir(tmp_path)
    for shape in ((4, 4, 4), (4, 4, 4, 1)):
        path = str(tmp_path / f'{len(shape)}d.nii.gz')
        nb.Nifti1Image(np.ones(shape, 'float32'), np.eye(4)).to_filename(path)
        assert nb.load(_as_3d(path)).shape == (4, 4, 4)

    _config()
    wf = init_rotation_search_wf(name='squeeze_search')
    for side in ('fixed', 'moving'):
        edge = wf._graph.get_edge_data(wf.get_node(f'{side}_3d'), wf.get_node(f'res_{side}'))
        assert edge['connect'] == [('out_file', 'in_file')]


def _search_edges(wf, registration):
    edges = {
        (src.name, dest.name): meta['connect'] for src, dest, meta in wf._graph.edges(data=True)
    }
    return edges[('inputnode', 'rotation_search_wf')], edges[('rotation_search_wf', registration)]


@pytest.mark.parametrize('two_pass', [True, False])
def test_gre_fieldmap_coreg_is_initialized_by_rotation_search(monkeypatch, two_pass):
    """Test that the first GRE registration starts from the search, two passes or one."""
    from qsiprep.workflows.fieldmap.unwarp import init_sdc_unwarp_wf

    config = _config()
    monkeypatch.setenv('FSLDIR', '/opt/fsl')
    monkeypatch.setattr(config.workflow, 'two_pass_sdc', two_pass)
    inputs, initial = _search_edges(init_sdc_unwarp_wf(name='gre_search'), 'fmap2ref_reg')
    assert dict(inputs) == {
        'in_reference': 'inputnode.fixed_image',
        'fmap_ref': 'inputnode.moving_image',
    }
    assert initial == [('outputnode.initial_transform', 'initial_moving_transform')]


@pytest.mark.parametrize('target', ['invt1w', 'synb0'])
def test_syn_affine_is_initialized_by_rotation_search(target):
    from qsiprep.workflows.fieldmap.syn import init_syn_sdc_wf

    _config()
    inputs, initial = _search_edges(init_syn_sdc_wf(bold_pe='j', target=target), 'ref_2_t1')
    assert dict(inputs) == {
        't1_brain': 'inputnode.fixed_image',
        'bold_ref': 'inputnode.moving_image',
    }
    assert initial == [('outputnode.initial_transform', 'initial_moving_transform')]


@pytest.mark.parametrize('settings', ['intermodal_ACPC.json', 'affine.json'])
def test_searched_settings_carry_no_initialization(settings):
    """Test that the settings of searched registrations carry no initialization.

    The com key would collide (xor) with the connected initial transform.
    """
    import json

    from qsiprep.data import load as load_data

    cfg = json.loads(load_data(settings).read_text())
    assert 'initial_moving_transform_com' not in cfg


def _connect_fields(wf, src, dst):
    edge = wf._graph.get_edge_data(wf.get_node(src), wf.get_node(dst))
    return [] if edge is None else list(edge['connect'])


def test_drbuddi_t2w_is_prealigned_to_the_b0(tmp_path):
    """Test that the raw ACPC T2w does not reach DRBUDDI, but the aligned copy does."""
    from qsiprep.tests.test_workflows_native import _cfg, _rpe_unit
    from qsiprep.workflows.fieldmap import init_drbuddi_wf

    _cfg(hmc_method='tortoise', sdc_method='drbuddi')
    wf = init_drbuddi_wf(_rpe_unit(tmp_path), t2w_sdc=True)

    assert wf.get_node('t2w_to_b0_wf') is not None
    assert ('outputnode.structural_aligned', 'structural_image') in _connect_fields(
        wf, 't2w_to_b0_wf', 'drbuddi'
    )
    assert ('t2w_unfatsat', 'structural_image') not in _connect_fields(wf, 'inputnode', 'drbuddi')
    # The alignment consumes the caller-provided b=0 reference
    assert ('b0_ref', 'inputnode.b0_ref') in _connect_fields(wf, 'inputnode', 't2w_to_b0_wf')


def test_drbuddi_without_t2w_builds_no_alignment(tmp_path):
    from qsiprep.tests.test_workflows_native import _cfg, _rpe_unit
    from qsiprep.workflows.fieldmap import init_drbuddi_wf

    _cfg(hmc_method='tortoise', sdc_method='drbuddi')
    wf = init_drbuddi_wf(_rpe_unit(tmp_path), t2w_sdc=False)
    assert wf.get_node('t2w_to_b0_wf') is None


def test_unpile_t2w_reference_is_prealigned_to_the_b0():
    """Test that unpile's T2w reference is pre-aligned to the b=0.

    unpile refines a rigid pose jointly with the field, within the capture range
    of the start it is given; the rotation search provides that start.
    """
    from qsiprep.tests.test_interfaces_diffprep import _base_config, _build, _make_unit

    _base_config()
    wf = _build(_make_unit('unpile'), t2w_sdc=True, name='dp_t2w_prealign')

    unpile_wf = wf.get_node('sdc_wf.unpile_sdc_wf')
    assert unpile_wf is not None
    assert unpile_wf.get_node('t2w_to_b0_wf') is not None
    assert ('outputnode.structural_aligned', 'reference') in _connect_fields(
        unpile_wf, 't2w_to_b0_wf', 'prepare_unpile'
    )
    # The alignment target is the motion-corrected b=0 reference of this run
    assert ('b0_ref', 'inputnode.b0_ref') in _connect_fields(
        unpile_wf, 'inputnode', 't2w_to_b0_wf'
    )
    assert ('b0_mask', 'inputnode.b0_mask') in _connect_fields(
        unpile_wf, 'inputnode', 't2w_to_b0_wf'
    )


def test_drbuddi_callers_supply_a_b0_reference_in_the_sdc_frame(tmp_path):
    """Test that every DRBUDDI caller feeds inputnode.b0_ref from a pre-SDC b=0.

    eddy: the pre-eddy b=0 reference; DIFFPREP: the corrected-series b=0
    average; SHORELine: the motion-corrected b=0 template.
    """
    from qsiprep.tests.test_interfaces_diffprep import _base_config, _build
    from qsiprep.tests.test_workflows_gradwarp import (
        _cfg_for_fsl,
        _cfg_for_shoreline,
        _fsl_wf,
        _rpe_unit,
        _shoreline_wf,
    )
    from qsiprep.tests.test_workflows_native import _rpe_unit as _native_rpe_unit

    _cfg_for_fsl(tmp_path, 'DRBUDDI')
    wf = _fsl_wf(tmp_path, _rpe_unit(tmp_path))
    assert ('outputnode.ref_image', 'inputnode.b0_ref') in _connect_fields(
        wf, 'pre_eddy_b0_ref_wf', 'drbuddi_sdc_wf'
    )

    _base_config()
    wf = _build(_native_rpe_unit(tmp_path), t2w_sdc=True, name='dp_drbuddi_b0ref')
    assert ('b0_average', 'inputnode.b0_ref') in _connect_fields(
        wf, 'extract_b0s', 'drbuddi_sdc_wf'
    )

    _cfg_for_shoreline(tmp_path)
    wf = _shoreline_wf(tmp_path, _rpe_unit(tmp_path))
    assert ('outputnode.final_template', 'inputnode.b0_ref') in _connect_fields(
        wf, 'dwi_hmc_wf', 'drbuddi_sdc_wf'
    )
