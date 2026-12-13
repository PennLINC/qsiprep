"""Construction tests for the gradwarp workflow and its wiring."""

import inspect
import json

import pytest

from qsiprep import config
from qsiprep.tests.gradient_fixtures import (
    write_dwi_with_gradients,
    write_itk_field,
    write_siemens_grad,
)
from qsiprep.tests.preproc_factory import make_preproc_unit

_AXIS_KEYS = ('hmc_method', 'sdc_method', 'shoreline_model')


@pytest.fixture(autouse=True)
def _reset_config():
    from qsiprep.workflows.dwi.gradwarp import _reset_plan_logging

    # resolve_gradwarp_plan suppresses exact repeats of a rendered log line, so
    # that memory has to be cleared between tests or one test can silence
    # another's expected message.
    _reset_plan_logging()
    config.workflow.gradient_file = None
    config.workflow.ignore = []
    config.workflow.force = []
    # Anything that runs the real parser leaves the method axes set, and a stray
    # sdc_method='topup' would silently compile a plan with no DRBUDDI stage.
    # Save them here, and restore below so this module does not pollute in turn.
    axis_keys = {key: getattr(config.workflow, key) for key in _AXIS_KEYS}
    config.workflow.sdc_method = None
    # The boilerplate branches on the HMC backend, so leaking this between
    # tests would silently change the text another test asserts on.
    config.workflow.hmc_method = 'shoreline'
    config.workflow.shoreline_model = '3dshore'
    # init_dwi_derivatives_wf reads shoreline_iters whenever the SHORELine model
    # is 3dshore, and the config default is None (unset), not the CLI's 2 -- so
    # without this the finalize tests only pass when some earlier test happens
    # to have left a number behind.
    config.workflow.shoreline_iters = 2
    # The finalize tests build DWIBiasCorrect, whose bzero_max rejects the
    # config default of None.
    config.workflow.b0_threshold = 100
    config.nipype.omp_nthreads = 1
    yield
    _reset_plan_logging()
    config.workflow.gradient_file = None
    config.workflow.ignore = []
    config.workflow.force = []
    for key, value in axis_keys.items():
        setattr(config.workflow, key, value)


def _unit(tmp_path, image_type=None):
    dwi = write_dwi_with_gradients(tmp_path / 'sub-01_dwi.nii.gz')
    metadata = {'Manufacturer': 'SIEMENS'}
    if image_type is not None:
        metadata['ImageType'] = image_type
    return make_preproc_unit([dwi], metadata=metadata)


def test_gradwarp_wf_is_none_without_a_coefficient_file(tmp_path):
    from qsiprep.workflows.dwi.gradwarp import init_gradwarp_wf

    assert init_gradwarp_wf(_unit(tmp_path)) is None


def test_gradwarp_wf_builds_field_and_mask_nodes(tmp_path):
    from qsiprep.workflows.dwi.gradwarp import init_gradwarp_wf

    config.workflow.gradient_file = str(write_siemens_grad(tmp_path / 'coeff.grad'))
    wf = init_gradwarp_wf(_unit(tmp_path))

    assert wf.get_node('make_field') is not None
    assert wf.get_node('mask_field') is not None
    assert wf.get_node('outputnode') is not None


def test_gradwarp_wf_masks_to_through_plane_for_dis2d(tmp_path):
    from qsiprep.workflows.dwi.gradwarp import init_gradwarp_wf

    config.workflow.gradient_file = str(write_siemens_grad(tmp_path / 'coeff.grad'))
    wf = init_gradwarp_wf(_unit(tmp_path, ['ORIGINAL', 'DIS2D']))

    assert wf.get_node('mask_field').inputs.warp_dim == '1D'
    assert wf.plan.warp_dim == '1D'


def test_gradwarp_wf_builds_no_field_for_dis3d(tmp_path):
    """Test that a DIS3D unit builds no field at all.

    Nothing consumes one: the scanner already corrected the geometry, so no
    resampling uses the field, and finalize's grad_dev node is fed the
    *coefficient* file rather than a field. Building one would invoke an
    external binary per unit and throw both of its outputs away.
    """
    from qsiprep.workflows.dwi.gradwarp import init_gradwarp_wf

    config.workflow.gradient_file = str(write_siemens_grad(tmp_path / 'coeff.grad'))
    wf = init_gradwarp_wf(_unit(tmp_path, ['ORIGINAL', 'DIS3D']))

    assert wf is not None
    assert wf.plan.warp_dim is None
    assert wf.get_node('make_field') is None
    assert wf.get_node('mask_field') is None
    assert list(wf._graph.nodes()) == []
    # The plan and the methods text still have to survive.
    assert wf.needs_reference is False


def test_gradwarp_wf_skips_make_field_for_a_displacement_field_input(tmp_path):
    """Test that make_field is skipped for a displacement-field input.

    A ``.nii`` --gradient-file is already a field.

    ``CreateNonlinearityDisplacementMap`` is the *coefficient expander* and
    does no extension dispatch of its own (TORTOISE branches on the extension
    before ever calling it), so handing it a binary NIfTI would feed a text
    parser -- either throwing, or silently yielding an all-zero field.
    """
    import nibabel as nb
    import numpy as np

    from qsiprep.workflows.dwi.gradwarp import init_gradwarp_wf

    field = tmp_path / 'gradwarp_field.nii.gz'
    nb.Nifti1Image(np.zeros((4, 4, 4, 1, 3), dtype='float32'), np.eye(4)).to_filename(str(field))
    config.workflow.gradient_file = str(field)
    wf = init_gradwarp_wf(_unit(tmp_path))

    assert wf.get_node('make_field') is None
    # The reference is still consumed: it is the reportlet's 'before' image.
    assert wf.needs_reference is True
    # The supplied field goes straight into the dimension mask.
    assert wf.get_node('mask_field').inputs.in_file == str(field)


def test_gradwarp_wf_builds_make_field_for_a_coefficient_input(tmp_path):
    """Test that make_field is built for a coefficient input.

    The other half of the dispatch: coefficients still need expanding.
    """
    from qsiprep.workflows.dwi.gradwarp import init_gradwarp_wf

    config.workflow.gradient_file = str(write_siemens_grad(tmp_path / 'coeff.grad'))
    wf = init_gradwarp_wf(_unit(tmp_path))

    assert wf.get_node('make_field') is not None
    assert wf.needs_reference is True


def test_gradwarp_wf_builds_the_before_after_reportlet(tmp_path):
    """Test that the gradwarp workflow builds the before/after reportlet.

    The figure is the only place the spatial correction is visible.

    The field is not written out, and the gradwarp warp is composed into the
    one transform chain that produces the final series, so the preprocessed
    output has no uncorrected counterpart to compare against.
    """
    from qsiprep.workflows.dwi.gradwarp import init_gradwarp_wf

    config.workflow.gradient_file = str(write_siemens_grad(tmp_path / 'coeff.grad'))
    wf = init_gradwarp_wf(_unit(tmp_path))

    reportlet = wf.get_node('gradwarp_reportlet')
    assert reportlet is not None
    assert reportlet.inputs.before_label == 'Distorted'
    assert reportlet.inputs.after_label == 'Corrected'

    datasink = wf.get_node('ds_report_gradwarp')
    assert datasink is not None
    assert datasink.inputs.datatype == 'figures'
    assert datasink.inputs.desc == 'gradunwarp'
    assert datasink.inputs.suffix == 'dwi'
    assert _connects(wf, 'gradwarp_reportlet', 'ds_report_gradwarp', 'out_report', 'in_file')


def test_gradwarp_reportlet_compares_the_reference_against_itself(tmp_path):
    """Test that the reportlet compares the reference against itself.

    Before and after differ by the field and by nothing else.

    The corrected image is resampled onto the reference's *own* grid, so any
    displacement seen in the figure is the gradwarp correction rather than a
    change of resolution, field of view or obliquity.
    """
    from qsiprep.workflows.dwi.gradwarp import init_gradwarp_wf

    config.workflow.gradient_file = str(write_siemens_grad(tmp_path / 'coeff.grad'))
    wf = init_gradwarp_wf(_unit(tmp_path))

    assert _connects(wf, 'inputnode', 'gradwarp_reportlet', 'ref_image', 'before')
    assert _connects(wf, 'corrected_ref', 'gradwarp_reportlet', 'output_image', 'after')
    assert _connects(wf, 'inputnode', 'corrected_ref', 'ref_image', 'input_image')
    assert _connects(wf, 'inputnode', 'corrected_ref', 'ref_image', 'reference_image')


def test_gradwarp_reportlet_shows_the_field_that_is_actually_applied(tmp_path):
    """Test that the reportlet shows the field that is actually applied.

    The transform comes from ``mask_field``, not from the raw field.

    A DIS2D unit is corrected through-plane only. Picturing the unmasked 3D
    field would advertise an in-plane correction the pipeline never applies.
    """
    from qsiprep.workflows.dwi.gradwarp import init_gradwarp_wf

    config.workflow.gradient_file = str(write_siemens_grad(tmp_path / 'coeff.grad'))
    wf = init_gradwarp_wf(_unit(tmp_path, ['ORIGINAL', 'DIS2D']))

    assert wf.get_node('mask_field').inputs.warp_dim == '1D'
    assert _connects(wf, 'mask_field', 'corrected_ref', 'out_file', 'transforms')
    assert not _connects(wf, 'make_field', 'corrected_ref', 'out_field', 'transforms')


def test_gradwarp_reportlet_is_built_for_a_supplied_displacement_field(tmp_path):
    """Test that a ready-made field still gets the figure; only the expander is skipped."""
    from qsiprep.workflows.dwi.gradwarp import init_gradwarp_wf

    config.workflow.gradient_file = str(write_itk_field(tmp_path / 'field.nii.gz'))
    wf = init_gradwarp_wf(_unit(tmp_path))

    assert wf.get_node('make_field') is None
    assert wf.get_node('gradwarp_reportlet') is not None
    assert _connects(wf, 'mask_field', 'corrected_ref', 'out_file', 'transforms')


def test_gradwarp_reportlet_resampling_honours_sloppy(tmp_path):
    """Test that the reportlet resampling honours --sloppy like every other resampling."""
    from qsiprep.workflows.dwi.gradwarp import init_gradwarp_wf

    config.workflow.gradient_file = str(write_siemens_grad(tmp_path / 'coeff.grad'))
    config.execution.sloppy = True
    try:
        wf = init_gradwarp_wf(_unit(tmp_path))
    finally:
        config.execution.sloppy = False

    assert wf.get_node('corrected_ref').inputs.interpolation == 'Linear'


def test_dis3d_builds_no_reportlet(tmp_path):
    """Test that a DIS3D unit builds no reportlet, since there is nothing to show."""
    from qsiprep.workflows.dwi.gradwarp import init_gradwarp_wf

    config.workflow.gradient_file = str(write_siemens_grad(tmp_path / 'coeff.grad'))
    wf = init_gradwarp_wf(_unit(tmp_path, ['ORIGINAL', 'DIS3D']))

    assert wf.get_node('gradwarp_reportlet') is None
    assert list(wf._graph.nodes()) == []


@pytest.mark.parametrize(
    ('gradient_file', 'expected'),
    [
        ('/opt/coeff.grad', False),
        ('/opt/coeff.dat', False),
        ('/opt/coeff.gc', False),
        ('/opt/field.nii', True),
        ('/opt/field.nii.gz', True),
    ],
)
def test_is_displacement_field_covers_every_accepted_extension(gradient_file, expected):
    """Test that every extension --gradient-file accepts lands on one branch."""
    from qsiprep.workflows.dwi.gradwarp import is_displacement_field

    assert is_displacement_field(gradient_file) is expected


# --- Backend-specific resampling boilerplate ---------------------------------
#
# eddy, and DIFFPREP under extra arguments that keep its corrected series as the
# output, write out motion/eddy-corrected volumes before qsiprep's final
# resampling, so the composed chain carries no HMC transform at all. Claiming a
# single raw-to-final interpolation there would be a methods-section error.


def _diffprep_config(tmp_path, monkeypatch, extra_args):
    path = tmp_path / 'diffprep.json'
    path.write_text(json.dumps({'extra_args': extra_args}))
    monkeypatch.setattr(config.workflow, 'diffprep_config', str(path))


@pytest.mark.parametrize('warp_dim', ['3D', '1D'])
@pytest.mark.parametrize(
    ('hmc_method', 'extra_args', 'backend'),
    [('eddy', [], '`eddy`'), ('tortoise', ['--s2v', '1'], 'DIFFPREP')],
)
def test_boilerplate_does_not_claim_single_resampling_for_preresampling_backends(
    tmp_path, monkeypatch, hmc_method, extra_args, backend, warp_dim
):
    from qsiprep.workflows.dwi.gradwarp import gradwarp_boilerplate

    config.workflow.hmc_method = hmc_method
    _diffprep_config(tmp_path, monkeypatch, extra_args)
    text = gradwarp_boilerplate(warp_dim)

    assert 'resampled only once' not in text
    assert backend in text
    assert 'in the final resampling' in text


@pytest.mark.parametrize('warp_dim', ['3D', '1D'])
@pytest.mark.parametrize('shoreline_model', ['3dshore', 'tensor', 'none'])
def test_boilerplate_claims_single_resampling_for_transform_preserving_backends(
    shoreline_model, warp_dim
):
    from qsiprep.workflows.dwi.gradwarp import gradwarp_boilerplate

    config.workflow.shoreline_model = shoreline_model
    text = gradwarp_boilerplate(warp_dim)

    assert 'resampled only once' in text
    assert '`eddy`' not in text
    assert 'DIFFPREP' not in text


@pytest.mark.parametrize('warp_dim', ['3D', '1D'])
def test_boilerplate_claims_single_resampling_when_diffprep_transforms_are_deferred(
    tmp_path, monkeypatch, warp_dim
):
    from qsiprep.workflows.dwi.gradwarp import gradwarp_boilerplate

    config.workflow.hmc_method = 'tortoise'
    _diffprep_config(tmp_path, monkeypatch, [])
    text = gradwarp_boilerplate(warp_dim)

    assert 'resampled only once' in text
    assert 'DIFFPREP' not in text


@pytest.mark.parametrize('hmc_method', ['eddy', 'tortoise', 'shoreline'])
def test_dis3d_boilerplate_makes_no_resampling_claim_on_any_backend(hmc_method):
    """Test that the DIS3D boilerplate makes no resampling claim on any backend.

    A DIS3D unit gets no field, so there is nothing to have been combined
    with anything -- on any backend.
    """
    from qsiprep.workflows.dwi.gradwarp import gradwarp_boilerplate

    config.workflow.hmc_method = hmc_method
    text = gradwarp_boilerplate(None)

    assert 'resampl' not in text
    assert 'displacement field' not in text


def test_forced_1d_boilerplate_does_not_attribute_the_correction_to_dis2d():
    """Test that forced 1D boilerplate does not attribute the correction to DIS2D.

    --force gradwarp1D never reads ImageType, so the methods text must not
    explain the missing in-plane component with a DIS2D tag it did not see.
    """
    from qsiprep.workflows.dwi.gradwarp import gradwarp_boilerplate

    config.workflow.shoreline_model = 'none'
    text = gradwarp_boilerplate('1D', 'forced')

    assert 'DIS2D' not in text
    assert 'through-plane' in text


def test_forced_3d_boilerplate_matches_the_metadata_text():
    """Test that the forced 3D text matches the metadata text.

    The 3D text makes no claim about ImageType, so forcing changes nothing.
    """
    from qsiprep.workflows.dwi.gradwarp import gradwarp_boilerplate

    config.workflow.shoreline_model = 'none'

    assert gradwarp_boilerplate('3D', 'forced') == gradwarp_boilerplate('3D')


# --- The GE coefficient-expansion guard --------------------------------------
#
# TORTOISE shifts the field's z origin after expanding GE coefficients, in
# TORTOISEProcess rather than in the standalone binary qsiprep calls, so
# qsiprep cannot reproduce the placement. resolve_gradwarp_plan refuses the
# combination. Each test below removes exactly one leg of that three-part
# condition, so dropping any leg from _guard_ge_field fails a test.


def _ge_unit(tmp_path, image_type=None):
    dwi = write_dwi_with_gradients(tmp_path / 'sub-01_dwi.nii.gz')
    metadata = {'Manufacturer': 'GE MEDICAL SYSTEMS'}
    if image_type is not None:
        metadata['ImageType'] = image_type
    return make_preproc_unit([dwi], metadata=metadata)


def test_ge_coefficients_are_refused(tmp_path):
    from qsiprep.workflows.dwi.gradwarp import resolve_gradwarp_plan

    config.workflow.gradient_file = str(write_siemens_grad(tmp_path / 'coeff.grad'))

    with pytest.raises(ValueError, match='not supported for GE data'):
        resolve_gradwarp_plan(_ge_unit(tmp_path))


@pytest.mark.parametrize('forced', ['gradwarp3D', 'gradwarp1D'])
def test_ge_coefficients_are_refused_when_forced(tmp_path, forced):
    """Test that GE coefficients are refused even when gradwarp is forced.

    --force gradwarp{1,3}D must not become a way around the guard: either
    one expands the coefficients into a field that cannot be placed.
    """
    from qsiprep.workflows.dwi.gradwarp import resolve_gradwarp_plan

    config.workflow.gradient_file = str(write_siemens_grad(tmp_path / 'coeff.grad'))
    config.workflow.force = [forced]

    with pytest.raises(ValueError, match='not supported for GE data'):
        resolve_gradwarp_plan(_ge_unit(tmp_path, ['ORIGINAL', 'DIS3D']))


def test_ge_dis3d_still_resolves_for_grad_dev(tmp_path):
    """Test that a GE DIS3D unit still resolves for grad_dev.

    No field is built for a DIS3D unit, and CreateGradientNonlinearityBMatrix
    does its own GE recentring, so grad_dev is unaffected and must survive.
    """
    from qsiprep.workflows.dwi.gradwarp import resolve_gradwarp_plan

    config.workflow.gradient_file = str(write_siemens_grad(tmp_path / 'coeff.grad'))

    plan = resolve_gradwarp_plan(_ge_unit(tmp_path, ['ORIGINAL', 'DIS3D']))

    assert plan is not None
    assert plan.warp_dim is None
    assert plan.is_ge is True


def test_ge_displacement_field_is_allowed(tmp_path):
    """Test that a GE displacement field is allowed.

    A ready-made field is used as given -- nothing is expanded, so the
    origin-shift defect cannot apply.
    """
    from qsiprep.workflows.dwi.gradwarp import resolve_gradwarp_plan

    config.workflow.gradient_file = str(write_itk_field(tmp_path / 'field.nii.gz'))

    plan = resolve_gradwarp_plan(_ge_unit(tmp_path))

    assert plan.warp_dim == '3D'
    assert plan.is_ge is True


def test_non_ge_coefficients_are_untouched_by_the_guard(tmp_path):
    from qsiprep.workflows.dwi.gradwarp import init_gradwarp_wf

    config.workflow.gradient_file = str(write_siemens_grad(tmp_path / 'coeff.grad'))

    wf = init_gradwarp_wf(_unit(tmp_path))

    assert wf.plan.is_ge is False
    assert wf.get_node('make_field').inputs.is_ge is False


@pytest.mark.parametrize(
    ('image_type', 'warp_dim'),
    [
        (None, '3D'),
        (['ORIGINAL', 'DIS2D'], '1D'),
        (['ORIGINAL', 'DIS3D'], None),
    ],
)
def test_gradwarp_wf_desc_matches_the_resolved_warp_dim(tmp_path, image_type, warp_dim):
    """Test that the workflow description matches the resolved warp dimension.

    workflow.__desc__ must be the boilerplate for the resolved plan,
    not just any entry -- report text that doesn't track the plan would be a
    methods-section error.
    """
    from qsiprep.workflows.dwi.gradwarp import gradwarp_boilerplate, init_gradwarp_wf

    config.workflow.gradient_file = str(write_siemens_grad(tmp_path / 'coeff.grad'))
    wf = init_gradwarp_wf(_unit(tmp_path, image_type))

    assert wf.plan.warp_dim == warp_dim
    assert wf.__desc__ == gradwarp_boilerplate(warp_dim)


def test_forced_gradwarp_wf_desc_matches_the_forced_plan(tmp_path):
    """Test that a forced unit gets the forced text, not the ImageType-based text."""
    from qsiprep.workflows.dwi.gradwarp import gradwarp_boilerplate, init_gradwarp_wf

    config.workflow.gradient_file = str(write_siemens_grad(tmp_path / 'coeff.grad'))
    config.workflow.force = ['gradwarp1D']
    wf = init_gradwarp_wf(_unit(tmp_path, ['ORIGINAL', 'DIS3D']))

    assert wf.plan.warp_dim == '1D'
    assert wf.plan.basis == 'forced'
    assert wf.__desc__ == gradwarp_boilerplate('1D', 'forced')


# --- Task 9: threading the field through resampling and base -----------------


def _trans_wf_gradwarp_sources(wf):
    """Return the names of nodes feeding compose_transforms.gradwarp, if any."""
    compose = wf.get_node('compose_transforms')
    return [
        edge[0].name
        for edge in wf._graph.in_edges(compose)
        if any(dest == 'gradwarp' for _, dest in wf._graph.get_edge_data(*edge)['connect'])
    ]


def _trans_wf(name='trans_wf'):
    from qsiprep.utils.spaces import parse_output_spaces
    from qsiprep.workflows.dwi.resampling import init_dwi_trans_wf

    (spec,) = parse_output_spaces(['acpc:res-1p2mm'])
    return init_dwi_trans_wf(
        source_file='sub-1_dwi.nii.gz',
        mem_gb=1,
        resolution=spec.resolution,
        name=name,
        use_compression=False,
    )


def test_dwi_trans_wf_exposes_a_gradwarp_field_input():
    wf = _trans_wf()
    assert 'gradwarp_field' in wf.get_node('inputnode').inputs.trait_get()


def test_dwi_trans_wf_connects_gradwarp_to_compose_transforms():
    wf = _trans_wf()
    assert _trans_wf_gradwarp_sources(wf) == ['inputnode']


def test_listify_wraps_a_single_value():
    from qsiprep.workflows.dwi.resampling import _listify

    assert _listify('a.nii.gz') == ['a.nii.gz']


def test_listify_passes_undefined_through():
    from nipype.interfaces.base import Undefined

    from qsiprep.workflows.dwi.resampling import _listify

    assert _listify(Undefined) is Undefined


def test_listify_rejects_a_list_input():
    """Test that ``_listify`` rejects a list input.

    A mis-wire that feeds ``_listify`` an already-listed value must fail loudly.

    ``ComposeTransforms.gradwarp`` silently drops a list whose length matches
    neither 1 nor the DWI count (unlike ``fieldwarps``, which warns), so a
    mis-wire here must not be allowed to vanish silently downstream.
    """
    from qsiprep.workflows.dwi.resampling import _listify

    with pytest.raises(AssertionError):
        _listify(['a.nii.gz', 'b.nii.gz'])


def _finalize_cfg(tmp_path, output_spaces=('acpc:res-1p2mm',)):
    config.execution.output_dir = str(tmp_path)
    config.execution.sloppy = False
    config.workflow.sdc_method = 'topup'
    config.workflow.output_spaces = list(output_spaces)
    config.workflow.dwiref_definition = 'distortion-group'
    # Read when the bias-correction node is built (do_biascorr=True paths);
    # set here so these tests do not depend on which module ran before them.
    config.workflow.b0_threshold = 100
    config.workflow.dwi2anat_dof = 6
    config.nipype.omp_nthreads = 1


def _finalize_wf(tmp_path, write_derivatives=False, output_spaces=('acpc:res-1p2mm',)):
    from qsiprep.utils.spaces import parse_output_spaces
    from qsiprep.workflows.dwi.finalize import init_dwi_finalize_wf

    _finalize_cfg(tmp_path, output_spaces=output_spaces)
    dwi = write_dwi_with_gradients(tmp_path / 'sub-01_dwi.nii.gz')
    unit = make_preproc_unit([dwi])
    specs = parse_output_spaces(config.workflow.output_spaces)
    return init_dwi_finalize_wf(
        unit=unit,
        name='dwi_finalize_wf',
        source_file=dwi,
        output_prefix='sub-01',
        dwi_specs=[s for s in specs if s.writes_dwi],
        # These tests are about gradwarp, not N4; building the bias-correction
        # node would need b0_threshold, which this fixture does not configure.
        do_biascorr=False,
        write_derivatives=write_derivatives,
    )


def test_dwi_finalize_wf_exposes_a_gradwarp_field_input(tmp_path):
    wf = _finalize_wf(tmp_path)
    assert 'gradwarp_field' in wf.get_node('inputnode').inputs.trait_get()


def test_dwi_finalize_wf_connects_gradwarp_field_to_trans_wf(tmp_path):
    wf = _finalize_wf(tmp_path)
    # One dwi_trans_wf is built per requested ACPC resolution; a single
    # resolution takes the unsuffixed name.
    trans_wf = wf.get_node('dwi_trans_wf')
    edge = wf._graph.get_edge_data(wf.get_node('inputnode'), trans_wf)
    assert edge is not None
    assert ('gradwarp_field', 'inputnode.gradwarp_field') in edge['connect']


class _StubFile:
    def get_entities(self):
        return {}


class _StubLayout:
    """Minimal layout stand-in -- see test_workflows_native.py's version."""

    def get_metadata(self, path):
        return {'PhaseEncodingDirection': 'j', 'TotalReadoutTime': 0.05}

    def get_entities(self, metadata=False):
        return {}

    def get_file(self, path):
        return _StubFile()

    def get(self, **query):
        return []


def _dwi_preproc_cfg(tmp_path):
    config.nipype.omp_nthreads = 1
    config.execution.sloppy = False
    config.execution.layout = _StubLayout()
    config.execution.output_dir = str(tmp_path)
    config.workflow.hmc_method = 'eddy'
    config.workflow.sdc_method = 'topup'
    config.workflow.b0_threshold = 100
    config.workflow.dwi_biascorrect = 'n4'
    config.workflow.eddy_config = None
    config.workflow.no_b0_harmonization = False
    config.workflow.denoise_method = 'dwidenoise'
    config.workflow.dwidenoise_window = 5
    config.workflow.shoreline_iters = 2
    config.workflow.anat_modality = 't1w'
    config.workflow.dwi2anat_dof = 6
    config.workflow.hmc_transform = 'Affine'


def _preproc_wf(tmp_path, image_type=None):
    from qsiprep.workflows.dwi.base import init_dwi_preproc_wf

    _dwi_preproc_cfg(tmp_path)
    config.workflow.gradient_file = str(write_siemens_grad(tmp_path / 'coeff.grad'))
    dwi = write_dwi_with_gradients(tmp_path / 'sub-01_dwi.nii.gz')
    metadata = {'Manufacturer': 'SIEMENS'}
    if image_type is not None:
        metadata['ImageType'] = image_type
    unit = make_preproc_unit([dwi], metadata=metadata)

    return init_dwi_preproc_wf(
        unit,
        t2w_sdc=False,
        output_prefix='sub-01',
        source_file=dwi,
    )


def test_dwi_preproc_wf_builds_gradwarp_and_feeds_pre_hmc_reference(tmp_path):
    """Test that a resolved plan builds gradwarp_wf and feeds it a 3D reference.

    CreateNonlinearityDisplacementMap's underlying tool reads its reference
    image as a 3D NIfTI, not the 4D series pre_hmc_wf.outputnode.dwi_file is,
    so pre_hmc_wf must NOT feed gradwarp_wf.inputnode.ref_image directly --
    an extraction node has to sit between them.
    """
    wf = _preproc_wf(tmp_path)

    gradwarp_wf = wf.get_node('gradwarp_wf')
    assert gradwarp_wf is not None

    pre_hmc_wf = wf.get_node('pre_hmc_wf')

    # No direct edge from pre_hmc_wf to gradwarp_wf -- that would be the 4D
    # merged series reaching a tool that requires a 3D reference.
    assert wf._graph.get_edge_data(pre_hmc_wf, gradwarp_wf) is None

    gradwarp_ref = wf.get_node('gradwarp_ref')
    assert gradwarp_ref is not None

    edge = wf._graph.get_edge_data(pre_hmc_wf, gradwarp_ref)
    assert edge is not None
    assert ('outputnode.dwi_file', 'in_file') in edge['connect']

    edge = wf._graph.get_edge_data(gradwarp_ref, gradwarp_wf)
    assert edge is not None
    assert ('out_file', 'inputnode.ref_image') in edge['connect']

    # No ImageType tags -> plan defaults to '3D' -> connected into outputnode.
    outputnode = wf.get_node('outputnode')
    edge = wf._graph.get_edge_data(gradwarp_wf, outputnode)
    assert edge is not None
    assert ('outputnode.gradwarp_field', 'gradwarp_field') in edge['connect']


def test_dwi_preproc_wf_dis3d_runs_nothing_and_wires_nothing(tmp_path):
    """Test that a DIS3D unit neither builds a field nor extracts a reference for one.

    Nothing downstream consumes either: no resampling uses the field, and
    finalize's grad_dev node takes the coefficient file. The previous wiring
    ran an external binary plus a nibabel node per unit and discarded both.
    """
    wf = _preproc_wf(tmp_path, image_type=['ORIGINAL', 'DIS3D'])

    gradwarp_wf = wf.get_node('gradwarp_wf')
    assert gradwarp_wf is not None
    assert gradwarp_wf.plan.warp_dim is None

    # No extraction node, so nothing feeds the (nonexistent) field builder.
    assert wf.get_node('gradwarp_ref') is None

    outputnode = wf.get_node('outputnode')
    assert wf._graph.get_edge_data(gradwarp_wf, outputnode) is None
    # ...and it contributes no runnable nodes to the flattened graph.
    flat = [node.name for node in wf._create_flat_graph().nodes()]
    assert not [name for name in flat if name.startswith('gradwarp')]


def test_dwi_preproc_wf_describes_gradwarp_after_head_motion_correction(tmp_path):
    """The gradwarp field feeds the HMC backend but is applied in the final resampling.

    Its text says it followed eddy's correction, so it must come after eddy's text.
    This unit has no fieldmap, so the text must also say no SDC was performed.
    """
    from qsiprep.workflows.fieldmap.base import NO_SDC_DESC

    desc = ' '.join(_preproc_wf(tmp_path).visit_desc().split())

    assert desc.index('corrected with `eddy`') < desc.index('Gradient nonlinearity')
    assert desc.count('Gradient nonlinearity was corrected') == 1
    assert 'introduces.FSL' not in desc
    assert NO_SDC_DESC.strip() in desc


def test_dwi_preproc_wf_dis3d_still_emits_the_dis3d_boilerplate(tmp_path):
    """Test that the DIS3D boilerplate is still emitted.

    The DIS3D methods text is not optional -- it is why the state exists.

    ``LiterateWorkflow.visit_desc`` walks the parent graph, so a gradwarp_wf
    that contributes no nodes still has to be *in* that graph.
    """
    from qsiprep.workflows.dwi.gradwarp import gradwarp_boilerplate

    wf = _preproc_wf(tmp_path, image_type=['ORIGINAL', 'DIS3D'])

    assert gradwarp_boilerplate(None) in wf.visit_desc()


def test_dwi_preproc_wf_dis3d_report_line_survives(tmp_path):
    """Test that the DIS3D report line survives.

    The report line is derived from ``gradwarp_wf.plan``, which must survive
    the workflow having no nodes.
    """
    wf = _preproc_wf(tmp_path, image_type=['ORIGINAL', 'DIS3D'])

    assert wf.get_node('summary').inputs.gradient_correction == 'b-matrix only (ImageType: DIS3D)'


def test_dwi_preproc_wf_extracts_a_reference_for_a_displacement_field(tmp_path):
    """Test that a supplied ITK field builds no expander, but still gets a reference.

    Nothing expands coefficients onto a grid here, so the extracted volume has
    exactly one consumer: the before/after reportlet, which cannot show what
    the field did without the image it was applied to.
    """
    import nibabel as nb
    import numpy as np

    from qsiprep.workflows.dwi.base import init_dwi_preproc_wf

    _dwi_preproc_cfg(tmp_path)
    field = tmp_path / 'gradwarp_field.nii.gz'
    nb.Nifti1Image(np.zeros((4, 4, 4, 1, 3), dtype='float32'), np.eye(4)).to_filename(str(field))
    config.workflow.gradient_file = str(field)
    dwi = write_dwi_with_gradients(tmp_path / 'sub-01_dwi.nii.gz')
    unit = make_preproc_unit([dwi], metadata={'Manufacturer': 'SIEMENS'})
    wf = init_dwi_preproc_wf(
        unit,
        t2w_sdc=False,
        output_prefix='sub-01',
        source_file=dwi,
    )

    gradwarp_ref = wf.get_node('gradwarp_ref')
    assert gradwarp_ref is not None
    gradwarp_wf = wf.get_node('gradwarp_wf')
    edge = wf._graph.get_edge_data(gradwarp_ref, gradwarp_wf)
    assert edge is not None
    assert ('out_file', 'inputnode.ref_image') in edge['connect']

    # The field is still wired into resampling: only the field *builder* went.
    edge = wf._graph.get_edge_data(gradwarp_wf, wf.get_node('outputnode'))
    assert edge is not None
    assert ('outputnode.gradwarp_field', 'gradwarp_field') in edge['connect']


def test_dwi_preproc_wf_fills_in_the_gradwarp_reportlet_datasink(tmp_path):
    """Test that the parent workflow fills in the gradwarp reportlet datasink.

    The datasink is named ``ds_report*`` so the parent fills it in.

    ``init_dwi_preproc_wf`` walks the whole graph setting ``source_file`` and
    ``base_directory`` on every ``ds_report*`` node, which is why the reportlet
    can live inside gradwarp_wf without threading the source file through
    ``init_gradwarp_wf``. Rename the node and the figure lands nowhere.
    """
    wf = _preproc_wf(tmp_path)

    datasink = wf.get_node('gradwarp_wf.ds_report_gradwarp')
    assert datasink is not None
    assert [str(f) for f in datasink.inputs.source_file] == [str(tmp_path / 'sub-01_dwi.nii.gz')]
    assert datasink.inputs.base_directory == str(tmp_path)


def test_gradunwarp_reportlet_desc_is_registered_in_the_report_spec():
    """Test that the gradunwarp reportlet desc is registered in the report spec.

    A desc absent from reports-spec.yml is written to disk but never shown.
    """
    import yaml

    from qsiprep.data import load as load_data

    spec = yaml.safe_load(load_data('reports-spec.yml').read_text())
    descs = set()
    for section in spec['sections']:
        for reportlet in section.get('reportlets', []):
            bids = reportlet.get('bids')
            if not isinstance(bids, dict):
                continue
            desc = bids.get('desc')
            descs.update(desc if isinstance(desc, list) else [desc])
    assert 'gradunwarp' in descs


def test_dwi_preproc_wf_without_gradient_file_has_no_gradwarp_wf(tmp_path):
    """Test that the default path (no --gradient-coils) has no gradwarp_wf."""
    from qsiprep.workflows.dwi.base import init_dwi_preproc_wf

    _dwi_preproc_cfg(tmp_path)
    dwi = write_dwi_with_gradients(tmp_path / 'sub-01_dwi.nii.gz')
    unit = make_preproc_unit([dwi], metadata={'Manufacturer': 'SIEMENS'})

    wf = init_dwi_preproc_wf(
        unit,
        t2w_sdc=False,
        output_prefix='sub-01',
        source_file=dwi,
    )

    assert wf.get_node('gradwarp_wf') is None
    assert 'gradwarp_field' in wf.get_node('outputnode').inputs.trait_get()


def test_extract_first_volume_returns_a_3d_image(tmp_path):
    """Test that the extraction node's function actually produces a 3D file.

    CreateNonlinearityDisplacementMap's underlying tool reads its reference
    with a 3D-only reader (readImageD<ImageType3D>), so a 4D DWI series would
    throw at runtime if fed to it directly.
    """
    import nibabel as nb

    from qsiprep.workflows.dwi.base import _extract_first_volume

    dwi = write_dwi_with_gradients(tmp_path / 'sub-01_dwi.nii.gz', nvols=6)
    out = _extract_first_volume(str(dwi), newpath=str(tmp_path))

    out_img = nb.load(out)
    assert out_img.ndim == 3
    # Same grid as the input series (the field only depends on the grid).
    in_img = nb.load(str(dwi))
    assert out_img.shape == in_img.shape[:3]
    assert (out_img.affine == in_img.affine).all()


def test_extract_first_volume_writes_into_the_working_directory(tmp_path, monkeypatch):
    """Test that the extracted volume is written into the working directory.

    A raw BIDS input lives on a read-only mount; the extract must not land beside it.
    """
    import nibabel as nb
    import numpy as np

    from qsiprep.workflows.dwi.base import _extract_first_volume

    bids = tmp_path / 'bids'
    bids.mkdir()
    path = bids / 'sub-01_dwi.nii.gz'
    nb.Nifti1Image(np.zeros((4, 4, 4, 3), dtype='float32'), np.eye(4)).to_filename(str(path))
    work = tmp_path / 'work'
    work.mkdir()
    monkeypatch.chdir(work)

    out = _extract_first_volume(str(path))

    assert out == str(work / 'sub-01_dwi_vol0.nii.gz')
    assert not (bids / 'sub-01_dwi_vol0.nii.gz').exists()


def test_extract_first_volume_passes_an_already_3d_image_through(tmp_path):
    import nibabel as nb
    import numpy as np

    from qsiprep.workflows.dwi.base import _extract_first_volume

    path = tmp_path / 'vol.nii.gz'
    nb.Nifti1Image(np.zeros((4, 4, 4), dtype='float32'), np.eye(4)).to_filename(str(path))

    assert _extract_first_volume(str(path)) == str(path)


def test_single_subject_wf_wires_gradwarp_field_to_finalize():
    """Test that the single-subject workflow wires gradwarp_field to finalize.

    ``dwi_preproc_wf`` and ``dwi_finalize_wf`` are siblings built side-by-side
    in ``init_single_subject_wf``; ``gradwarp_field`` must cross between them the
    same way ``fieldwarps`` does, in the connect block joining the two per-unit
    workflows (too heavy to build end-to-end in a unit test -- BIDS layout,
    anatomical workflow, etc. -- so this checks the wiring is textually present,
    matching the precedent in test_dwiref_transforms.py).
    """
    from qsiprep.workflows import base

    src = inspect.getsource(base.init_single_subject_wf)
    assert "('outputnode.gradwarp_field', 'inputnode.gradwarp_field')" in src


# --- Task 10: gradwarp-correcting the SDC estimation inputs ------------------


def _edge_pairs(wf, src_name, dst_name):
    """Return the ``(source_field, dest_field)`` pairs on the edge between two named nodes."""
    edge = wf._graph.get_edge_data(wf.get_node(src_name), wf.get_node(dst_name))
    return [] if edge is None else list(edge['connect'])


def _connects(wf, src_name, dst_name, source_field, dest_field):
    """Return True when ``src.source_field`` feeds ``dst.dest_field``.

    Sources wrapped in a helper function (``(('gradwarp_field', _listify), ...)``)
    are matched on the field name alone.
    """
    for source, dest in _edge_pairs(wf, src_name, dst_name):
        name = source[0] if isinstance(source, tuple) else source
        if name == source_field and dest == dest_field:
            return True
    return False


def _rpe_unit(tmp_path, image_type=None, minus_first=False):
    from qsiplan.models import CorrectionMethod

    main = write_dwi_with_gradients(tmp_path / 'sub-01_dir-AP_dwi.nii.gz')
    partner = write_dwi_with_gradients(tmp_path / 'sub-01_dir-PA_dwi.nii.gz')
    metadata = {'Manufacturer': 'SIEMENS'}
    if image_type is not None:
        metadata['ImageType'] = image_type
    return make_preproc_unit(
        [main, partner],
        method=CorrectionMethod.PEPOLAR,
        pe_dirs={main: 'j-', partner: 'j'} if minus_first else {main: 'j', partner: 'j-'},
        metadata=metadata,
    )


def _syn_unit(tmp_path):
    from qsiplan.models import CorrectionMethod

    dwi = write_dwi_with_gradients(tmp_path / 'sub-01_dwi.nii.gz')
    return make_preproc_unit(
        [dwi],
        method=CorrectionMethod.NIPREPS_SYN,
        estimation_sources=[str(tmp_path / 'sub-01_T1w.nii.gz')],
        metadata={'Manufacturer': 'SIEMENS'},
    )


def _cfg_for_fsl(tmp_path, sdc_method):
    config.workflow.gradient_file = str(write_siemens_grad(tmp_path / 'coeff.grad'))
    config.workflow.hmc_method = 'eddy'
    config.workflow.sdc_method = sdc_method
    config.workflow.b0_threshold = 100
    config.workflow.eddy_config = None
    config.workflow.denoise_method = 'dwidenoise'
    config.execution.sloppy = False
    config.nipype.omp_nthreads = 1


def _fsl_wf(tmp_path, unit):
    from qsiprep.workflows.dwi.fsl import init_fsl_hmc_wf

    return init_fsl_hmc_wf(unit, source_file='/data/x_dwi.nii.gz', t2w_sdc=False)


def test_fsl_hmc_wf_exposes_a_gradwarp_field_input(tmp_path):
    _cfg_for_fsl(tmp_path, 'drbuddi')
    wf = _fsl_wf(tmp_path, _rpe_unit(tmp_path))
    assert 'gradwarp_field' in wf.get_node('inputnode').inputs.trait_get()


def test_topup_branch_does_not_gradwarp_sdc_inputs(tmp_path):
    """Test that the TOPUP branch does not gradwarp the SDC inputs.

    eddy applies the TOPUP field to raw data, so the field must be estimated
    on raw data too -- it is baked in upstream of ``ComposeTransforms``.
    """
    _cfg_for_fsl(tmp_path, 'topup')
    wf = _fsl_wf(tmp_path, _rpe_unit(tmp_path))
    assert wf.get_node('gradwarp_sdc_inputs') is None
    # Positively: topup still estimates from the raw b=0 series, with nothing
    # interposed under any name.
    assert _connects(wf, 'gather_inputs', 'topup', 'topup_imain', 'in_file')


def test_drbuddi_branch_gradwarps_sdc_inputs(tmp_path):
    """Test that the DRBUDDI branch gradwarps the SDC inputs.

    DRBUDDI's warp is applied downstream of gradwarp, so its inputs must be
    corrected first -- matching ``DRBUDDI::Step0_CreateImages``.
    """
    _cfg_for_fsl(tmp_path, 'drbuddi')
    wf = _fsl_wf(tmp_path, _rpe_unit(tmp_path))

    assert wf.get_node('gradwarp_sdc_inputs') is not None
    # The field actually reaches the resampling node...
    assert _connects(wf, 'inputnode', 'gradwarp_sdc_inputs', 'gradwarp_field', 'transforms')
    # ...the corrected volumes actually reach DRBUDDI...
    assert _connects(
        wf, 'gradwarp_sdc_inputs', 'drbuddi_sdc_wf', 'output_image', 'inputnode.dwi_files'
    )
    # ...and the raw volumes no longer do.
    assert not _connects(
        wf, 'split_eddy_lps', 'drbuddi_sdc_wf', 'dwi_files', 'inputnode.dwi_files'
    )


def test_drbuddi_plus_topup_still_gradwarps_the_drbuddi_inputs(tmp_path):
    """Test that DRBUDDI plus TOPUP still gradwarps the DRBUDDI inputs.

    The rule is per SDC node, not per workflow.

    In the mixed method eddy bakes the TOPUP field into its output, but
    DRBUDDI then runs on that output and its warp still lands in
    ``to_dwi_ref_warps`` -- downstream of gradwarp.
    """
    _cfg_for_fsl(tmp_path, 'drbuddi+topup')
    wf = _fsl_wf(tmp_path, _rpe_unit(tmp_path))

    assert wf.get_node('topup') is not None
    assert _connects(
        wf, 'gradwarp_sdc_inputs', 'drbuddi_sdc_wf', 'output_image', 'inputnode.dwi_files'
    )


def test_fsl_syn_branch_gradwarps_the_sdc_reference(tmp_path):
    """Test that the SyN branch gradwarps the SDC reference.

    SyN's warp stays in ``to_dwi_ref_warps``, so estimate it on corrected b0s.
    """
    _cfg_for_fsl(tmp_path, 'drbuddi')
    wf = _fsl_wf(tmp_path, _syn_unit(tmp_path))

    assert _connects(wf, 'gradwarp_sdc_inputs', 'sdc_wf', 'output_image', 'inputnode.b0_ref')
    assert _connects(
        wf, 'gradwarp_sdc_inputs_brain', 'sdc_wf', 'output_image', 'inputnode.b0_ref_brain'
    )
    assert _connects(wf, 'gradwarp_sdc_inputs_mask', 'sdc_wf', 'output_image', 'inputnode.b0_mask')
    assert not _connects(
        wf, 'b0_ref_for_coreg', 'sdc_wf', 'outputnode.ref_image', 'inputnode.b0_ref'
    )
    # A binary mask must not be sinc-interpolated.
    assert wf.get_node('gradwarp_sdc_inputs_mask').inputs.interpolation == 'NearestNeighbor'


def test_gradwarp_sdc_resampling_nodes_write_float(tmp_path):
    """Test that the gradwarp SDC resampling nodes write float.

    ``gradwarp_sdc_inputs`` is a MapNode over every volume in the series.

    Every adjacent resampling node in the codebase sets ``float=True``
    (``resampling.py``, ``diffprep.py``); without it these would be the only
    double-precision per-volume nodes in the pipeline.
    """
    _cfg_for_fsl(tmp_path, 'drbuddi')
    wf = _fsl_wf(tmp_path, _syn_unit(tmp_path))

    for name in ('gradwarp_sdc_inputs', 'gradwarp_sdc_inputs_brain', 'gradwarp_sdc_inputs_mask'):
        assert wf.get_node(name).inputs.float is True, name


def test_gradwarp_sdc_resampling_honours_sloppy(tmp_path):
    """Test that the gradwarp SDC resampling honours --sloppy.

    This matches the adjacent per-volume ApplyTransforms in hmc_sdc.py.
    """
    _cfg_for_fsl(tmp_path, 'drbuddi')
    config.execution.sloppy = True
    try:
        wf = _fsl_wf(tmp_path, _syn_unit(tmp_path))
        assert wf.get_node('gradwarp_sdc_inputs').inputs.interpolation == 'Linear'
    finally:
        config.execution.sloppy = False


def test_no_gradwarp_node_without_a_coefficient_file(tmp_path):
    _cfg_for_fsl(tmp_path, 'drbuddi')
    config.workflow.gradient_file = None
    wf = _fsl_wf(tmp_path, _rpe_unit(tmp_path))
    assert wf.get_node('gradwarp_sdc_inputs') is None


def test_dis3d_does_not_gradwarp_sdc_inputs(tmp_path):
    """Test that a DIS3D unit does not gradwarp the SDC inputs.

    No spatial correction means nothing to apply before SDC estimation.
    """
    _cfg_for_fsl(tmp_path, 'drbuddi')
    wf = _fsl_wf(tmp_path, _rpe_unit(tmp_path, ['ORIGINAL', 'DIS3D']))
    assert wf.get_node('gradwarp_sdc_inputs') is None


def _cfg_for_diffprep(tmp_path):
    config.workflow.gradient_file = str(write_siemens_grad(tmp_path / 'coeff.grad'))
    config.workflow.hmc_method = 'tortoise'
    config.workflow.diffprep_config = None
    config.workflow.b0_threshold = 100
    config.workflow.sdc_method = 'drbuddi'
    config.workflow.gpu = None
    config.execution.sloppy = False
    config.nipype.omp_nthreads = 1


def _diffprep_wf(tmp_path, unit):
    from qsiprep.workflows.dwi.diffprep import init_diffprep_hmc_wf

    return init_diffprep_hmc_wf(unit, source_file='/data/x_dwi.nii.gz', t2w_sdc=False)


def test_diffprep_hmc_wf_exposes_a_gradwarp_field_input(tmp_path):
    _cfg_for_diffprep(tmp_path)
    wf = _diffprep_wf(tmp_path, _rpe_unit(tmp_path))
    assert 'gradwarp_field' in wf.get_node('inputnode').inputs.trait_get()


def test_diffprep_drbuddi_branch_gradwarps_sdc_inputs(tmp_path):
    _cfg_for_diffprep(tmp_path)
    wf = _diffprep_wf(tmp_path, _rpe_unit(tmp_path))

    assert _connects(wf, 'inputnode', 'gradwarp_sdc_inputs', 'gradwarp_field', 'transforms')
    assert _connects(
        wf, 'gradwarp_sdc_inputs', 'drbuddi_sdc_wf', 'output_image', 'inputnode.dwi_files'
    )
    assert not _connects(wf, 'split_outputs', 'drbuddi_sdc_wf', 'dwi_files', 'inputnode.dwi_files')


def test_diffprep_dis3d_does_not_gradwarp_sdc_inputs(tmp_path):
    _cfg_for_diffprep(tmp_path)
    wf = _diffprep_wf(tmp_path, _rpe_unit(tmp_path, ['ORIGINAL', 'DIS3D']))
    assert wf.get_node('gradwarp_sdc_inputs') is None


def _rpe_unit_with_gre_candidate(tmp_path, minus_first=False):
    """Build a PEPOLAR unit whose AP series also has a GRE fieldmap candidate.

    A PEPOLAR unit whose AP series also has a phasediff GRE fieldmap kept as a
    non-applied candidate, which seeds DRBUDDI. ``minus_first`` gives the first
    series (AP) the minus polarity, as dir-AP/dir-PA data usually has.
    """
    import dataclasses

    import nibabel as nb
    import numpy as np
    from qsiplan.models import (
        CorrectionMethod,
        DistortionSignature,
        FieldmapEstimation,
        FileRecord,
        Provenance,
    )

    unit = _rpe_unit(tmp_path, minus_first=minus_first)
    ap = unit.dwi_files[0]
    pd = str(tmp_path / 'sub-01_phasediff.nii.gz')
    mag = str(tmp_path / 'sub-01_magnitude1.nii.gz')
    for path in (pd, mag):
        nb.Nifti1Image(np.zeros((4, 4, 4), 'float32'), np.eye(4)).to_filename(path)

    def _fmap_record(path, suffix):
        return FileRecord(
            path=path,
            datatype='fmap',
            suffix=suffix,
            session=None,
            signature=DistortionSignature(pe_dir='j', readout_time=0.05),
            metadata={'PhaseEncodingDirection': 'j', 'EchoTime1': 0.004, 'EchoTime2': 0.006},
        )

    gre = FieldmapEstimation(
        b0field_id='gre',
        method=CorrectionMethod.PHASEDIFF,
        sources=tuple(sorted((mag, pd))),
        provenance=Provenance.CURATED,
    )
    grouping = dataclasses.replace(
        unit.grouping,
        files={
            **unit.grouping.files,
            pd: _fmap_record(pd, 'phasediff'),
            mag: _fmap_record(mag, 'magnitude1'),
        },
        estimations={**unit.grouping.estimations, 'gre': gre},
        application_candidates={ap: (unit.estimation.b0field_id, 'gre')},
    )
    return dataclasses.replace(unit, grouping=grouping)


def _enable_gre_seeding(monkeypatch):
    """Turn on GRE seeding of DRBUDDI, which is disabled by default."""
    from qsiprep.workflows.fieldmap import drbuddi

    monkeypatch.setattr(drbuddi, 'GRE_SEEDS_DRBUDDI', True)


@pytest.mark.parametrize('builder', ['diffprep', 'shoreline', 'eddy'])
def test_gre_candidate_does_not_seed_drbuddi_by_default(tmp_path, monkeypatch, builder):
    """Test that a GRE candidate leaves DRBUDDI unseeded while seeding is disabled.

    GRE seeding of DRBUDDI is switched off, so a PEPOLAR unit that a GRE
    fieldmap also lists gets the stock DRBUDDI correction on every HMC path.
    """
    from qsiprep.workflows.fieldmap.drbuddi import seeds_from_gre

    monkeypatch.setenv('FSLDIR', '/tmp/fakefsl')
    if builder == 'diffprep':
        _cfg_for_diffprep(tmp_path)
    elif builder == 'shoreline':
        _cfg_for_shoreline(tmp_path)
    else:
        _cfg_for_fsl(tmp_path, 'drbuddi')

    config.workflow.gradient_file = None
    unit = _rpe_unit_with_gre_candidate(tmp_path)
    assert unit.gre_init_estimation is not None
    assert not seeds_from_gre(unit)
    build = {'diffprep': _diffprep_wf, 'shoreline': _shoreline_wf, 'eddy': _fsl_wf}[builder]
    wf = build(tmp_path, unit)

    assert wf.get_node('drbuddi_sdc_wf') is not None
    assert wf.get_node('drbuddi_gre_seed_wf') is None
    assert wf.get_node('drbuddi_sdc_wf.negate_initial_field') is None
    assert 'initialized with the field map' not in wf.visit_desc()
    assert 'GRE-initialized' not in wf.get_node('drbuddi_sdc_wf.outputnode').inputs.method


def test_diffprep_drbuddi_seeded_by_gre_candidate(tmp_path, monkeypatch):
    """Test that a GRE candidate seeds DIFFPREP's DRBUDDI.

    A PEPOLAR unit that also carries a GRE fieldmap seeds DRBUDDI's initial
    field from a GRE warp built on the pre-SDC b=0.
    """
    _enable_gre_seeding(monkeypatch)
    monkeypatch.setenv('FSLDIR', '/tmp/fakefsl')
    _cfg_for_diffprep(tmp_path)
    config.workflow.gradient_file = None
    unit = _rpe_unit_with_gre_candidate(tmp_path)
    assert unit.gre_init_estimation is not None
    wf = _diffprep_wf(tmp_path, unit)

    assert wf.get_node('drbuddi_gre_seed_wf') is not None
    assert _connects(
        wf,
        'drbuddi_gre_seed_wf',
        'drbuddi_sdc_wf',
        'outputnode.out_warp',
        'inputnode.initial_field',
    )
    desc = ' '.join(wf.visit_desc().split())
    assert 'initialized with the field map-derived deformation described above' in desc
    assert desc.index('Susceptibility distortion was corrected with a') < desc.index(
        'DRBUDDI [@drbuddi]'
    )
    assert 'unwarped with the estimated field' not in desc


@pytest.mark.parametrize('minus_first', [False, True])
def test_diffprep_drbuddi_seed_is_built_for_the_up_series(tmp_path, monkeypatch, minus_first):
    """Test that the DRBUDDI GRE seed is built for the up series.

    The GRE warp is DRBUDDI's initial up field, so it must be built for the
    up (plus) series' phase encoding even when the minus series comes first.
    """
    _enable_gre_seeding(monkeypatch)
    monkeypatch.setenv('FSLDIR', '/tmp/fakefsl')
    _cfg_for_diffprep(tmp_path)
    config.workflow.gradient_file = None
    unit = _rpe_unit_with_gre_candidate(tmp_path, minus_first=minus_first)
    wf = _diffprep_wf(tmp_path, unit)

    seed_metadata = wf.get_node(
        'drbuddi_gre_seed_wf.sdc_wf.sdc_unwarp_wf.inputnode'
    ).inputs.metadata
    assert seed_metadata['PhaseEncodingDirection'] == unit.pe_dir == 'j'
    assert wf.get_node('drbuddi_sdc_wf.gather_drbuddi_inputs').inputs.dwi_series_pedir == 'j'


@pytest.mark.parametrize(
    ('builder', 'b0_node', 'b0_field'),
    [
        ('shoreline', 'dwi_hmc_wf', 'outputnode.final_template'),
        ('eddy', 'extract_b0_series', 'b0_average'),
    ],
)
def test_gre_seeds_drbuddi_after_shoreline_and_eddy(
    tmp_path, monkeypatch, builder, b0_node, b0_field
):
    """Test that the GRE fieldmap seeds DRBUDDI after SHORELine and eddy.

    DRBUDDI starts from the GRE candidate on every HMC path, with the warp built
    on the b=0 average of the volumes DRBUDDI corrects.
    """
    _enable_gre_seeding(monkeypatch)
    monkeypatch.setenv('FSLDIR', '/tmp/fakefsl')
    if builder == 'shoreline':
        _cfg_for_shoreline(tmp_path)
    else:
        _cfg_for_fsl(tmp_path, 'drbuddi')
    config.workflow.gradient_file = None
    unit = _rpe_unit_with_gre_candidate(tmp_path)
    wf = (_shoreline_wf if builder == 'shoreline' else _fsl_wf)(tmp_path, unit)

    assert _connects(wf, b0_node, 'drbuddi_gre_seed_wf', b0_field, 'inputnode.b0_template')
    assert _connects(
        wf,
        'drbuddi_gre_seed_wf',
        'drbuddi_sdc_wf',
        'outputnode.out_warp',
        'inputnode.initial_field',
    )
    assert wf.get_node('drbuddi_sdc_wf.drbuddi').inputs.keep_initial_transform_fixed is True
    desc = ' '.join(wf.visit_desc().split())
    assert desc.index('Susceptibility distortion was corrected with a') < desc.index(
        'initialized with the field map-derived deformation described above'
    )


def test_gre_does_not_seed_drbuddi_after_topup(tmp_path, monkeypatch):
    """Test that the GRE fieldmap does not seed DRBUDDI after TOPUP.

    After TOPUP, DRBUDDI only refines TOPUP's correction; starting it from the
    full GRE warp would correct twice.
    """
    _enable_gre_seeding(monkeypatch)
    monkeypatch.setenv('FSLDIR', '/tmp/fakefsl')
    _cfg_for_fsl(tmp_path, 'topup+drbuddi')
    config.workflow.gradient_file = None
    unit = _rpe_unit_with_gre_candidate(tmp_path)
    assert unit.gre_init_estimation is not None
    wf = _fsl_wf(tmp_path, unit)

    assert wf.get_node('drbuddi_sdc_wf') is not None
    assert wf.get_node('drbuddi_gre_seed_wf') is None
    assert wf.get_node('drbuddi_sdc_wf.negate_initial_field') is None


def test_diffprep_drbuddi_unseeded_without_a_gre_candidate(tmp_path, monkeypatch):
    """Test that DRBUDDI starts unseeded without a GRE candidate.

    With no GRE fieldmap listing the series (none acquired, or --ignore
    fieldmaps dropped fmap/), DRBUDDI starts from identity.
    """
    monkeypatch.setenv('FSLDIR', '/tmp/fakefsl')
    _cfg_for_diffprep(tmp_path)
    config.workflow.gradient_file = None
    unit = _rpe_unit(tmp_path)
    assert unit.gre_init_estimation is None
    wf = _diffprep_wf(tmp_path, unit)
    assert wf.get_node('drbuddi_gre_seed_wf') is None
    assert wf.get_node('drbuddi_sdc_wf').get_node('negate_initial_field') is None
    assert 'initialized with the field map' not in wf.visit_desc()


def test_diffprep_drbuddi_gre_seed_transports_with_gradwarp(tmp_path, monkeypatch):
    """Test that the DRBUDDI GRE seed is transported with gradwarp.

    With a --gradient-file the DRBUDDI GRE seed is built in the gradwarp-corrected
    frame (transport) and fed the gradwarp field, matching the corrected up/down
    volumes -- not skipped.
    """
    _enable_gre_seeding(monkeypatch)
    monkeypatch.setenv('FSLDIR', '/tmp/fakefsl')
    _cfg_for_diffprep(tmp_path)  # sets gradient_file -> has_gradwarp
    wf = _diffprep_wf(tmp_path, _rpe_unit_with_gre_candidate(tmp_path))
    assert wf.get_node('drbuddi_gre_seed_wf') is not None
    assert wf.get_node('drbuddi_gre_seed_wf.sdc_wf').gradwarp_mode == 'transport'
    assert _connects(
        wf,
        'drbuddi_gre_seed_wf',
        'drbuddi_sdc_wf',
        'outputnode.out_warp',
        'inputnode.initial_field',
    )
    # transport composes the warp with the gradwarp field inside the seed's sdc wf
    assert _connects(
        wf, 'inputnode', 'drbuddi_gre_seed_wf', 'gradwarp_field', 'inputnode.gradwarp_field'
    )
    seed_wf = wf.get_node('drbuddi_gre_seed_wf')
    assert _connects(seed_wf, 'inputnode', 'sdc_wf', 'gradwarp_field', 'inputnode.gradwarp_field')


def test_diffprep_syn_branch_gradwarps_the_sdc_reference(tmp_path):
    _cfg_for_diffprep(tmp_path)
    wf = _diffprep_wf(tmp_path, _syn_unit(tmp_path))

    assert _connects(wf, 'gradwarp_sdc_inputs', 'sdc_wf', 'output_image', 'inputnode.b0_ref')
    assert not _connects(
        wf, 'b0_ref_for_coreg', 'sdc_wf', 'outputnode.ref_image', 'inputnode.b0_ref'
    )


# --- The coregistration reference ---------------------------------------------
#
# ComposeTransforms applies the b0->T1w affine after gradwarp, so the b=0 that
# affine is estimated from must be gradwarp-corrected too. The DRBUDDI and
# GRE/SyN branches get that for free from their SDC correction; these are the
# branches that need it wired explicitly.


def _plain_unit(tmp_path, image_type=None):
    dwi = write_dwi_with_gradients(tmp_path / 'sub-01_dwi.nii.gz')
    metadata = {'Manufacturer': 'SIEMENS'}
    if image_type is not None:
        metadata['ImageType'] = image_type
    return make_preproc_unit([dwi], metadata=metadata)


def test_topup_only_branch_gradwarps_the_coregistration_reference(tmp_path):
    """Test that the TOPUP-only branch gradwarps the coregistration reference.

    eddy has already applied TOPUP's field to this image, so gradwarp is the
    only transform still missing before coregistration. Correcting it does not
    touch TOPUP, whose own inputs stay raw (asserted separately above).
    """
    _cfg_for_fsl(tmp_path, 'topup')
    wf = _fsl_wf(tmp_path, _rpe_unit(tmp_path))

    assert _connects(wf, 'gradwarp_coreg_ref', 'outputnode', 'output_image', 'b0_template')
    assert not _connects(
        wf, 'b0_ref_for_coreg', 'outputnode', 'outputnode.ref_image', 'b0_template'
    )
    assert _connects(wf, 'inputnode', 'gradwarp_coreg_ref', 'gradwarp_field', 'transforms')


def test_fsl_no_fieldmap_branch_gradwarps_the_coregistration_reference(tmp_path):
    _cfg_for_fsl(tmp_path, 'topup')
    wf = _fsl_wf(tmp_path, _plain_unit(tmp_path))

    assert _connects(wf, 'gradwarp_coreg_ref', 'outputnode', 'output_image', 'b0_template')
    assert not _connects(
        wf, 'b0_ref_for_coreg', 'outputnode', 'outputnode.ref_image', 'b0_template'
    )


@pytest.mark.parametrize('unit_factory', [_rpe_unit, _plain_unit])
def test_fsl_dis3d_leaves_the_coregistration_reference_raw(tmp_path, unit_factory):
    """Test that FSL DIS3D leaves the coregistration reference raw.

    No field means nothing to apply -- the node must not be built.
    """
    _cfg_for_fsl(tmp_path, 'topup')
    wf = _fsl_wf(tmp_path, unit_factory(tmp_path, ['ORIGINAL', 'DIS3D']))

    assert wf.get_node('gradwarp_coreg_ref') is None
    assert _connects(wf, 'b0_ref_for_coreg', 'outputnode', 'outputnode.ref_image', 'b0_template')


def test_diffprep_no_fieldmap_branch_gradwarps_the_coregistration_reference(tmp_path):
    _cfg_for_diffprep(tmp_path)
    wf = _diffprep_wf(tmp_path, _plain_unit(tmp_path))

    assert _connects(wf, 'gradwarp_coreg_ref', 'outputnode', 'output_image', 'b0_template')
    assert not _connects(
        wf, 'b0_ref_for_coreg', 'outputnode', 'outputnode.ref_image', 'b0_template'
    )


def _unpile_unit(tmp_path):
    """Build a fieldmap-less unit with an explicit unpile estimation against the T2w."""
    from qsiplan.models import CorrectionMethod

    dwi = write_dwi_with_gradients(tmp_path / 'sub-01_dwi.nii.gz')
    t2w = ['/data/sub-01_T2w.nii.gz']
    return make_preproc_unit(
        [dwi],
        method=CorrectionMethod.UNPILE,
        metadata={'Manufacturer': 'SIEMENS'},
        estimation_sources=t2w,
        anat_files=t2w,
    )


def _diffprep_unpile_wf(tmp_path, unit):
    from qsiprep.workflows.dwi.diffprep import init_diffprep_hmc_wf

    return init_diffprep_hmc_wf(unit, source_file='/data/x_dwi.nii.gz', t2w_sdc=True)


def test_diffprep_unpile_branch_gradwarps_the_sdc_reference(tmp_path):
    """Test that unpile's reference is gradwarp-corrected, like SyN's.

    unpile's warp is applied downstream of gradwarp, so the b=0 it fits is
    resampled through the gradwarp field first, and coregistration sees the
    reference init_sdc_wf unwarped.
    """
    _cfg_for_diffprep(tmp_path)
    wf = _diffprep_unpile_wf(tmp_path, _unpile_unit(tmp_path))

    assert _connects(wf, 'gradwarp_sdc_inputs', 'sdc_wf', 'output_image', 'inputnode.b0_ref')
    assert not _connects(
        wf, 'b0_ref_for_coreg', 'sdc_wf', 'outputnode.ref_image', 'inputnode.b0_ref'
    )
    assert wf.get_node('gradwarp_coreg_ref') is None
    assert _connects(wf, 'sdc_wf', 'outputnode', 'outputnode.b0_ref', 'b0_template')


def test_diffprep_unpile_without_gradwarp_fits_the_raw_reference(tmp_path):
    _cfg_for_diffprep(tmp_path)
    config.workflow.gradient_file = None
    wf = _diffprep_unpile_wf(tmp_path, _unpile_unit(tmp_path))

    assert wf.get_node('gradwarp_sdc_inputs') is None
    assert _connects(wf, 'b0_ref_for_coreg', 'sdc_wf', 'outputnode.ref_image', 'inputnode.b0_ref')


def _cfg_for_shoreline(tmp_path):
    config.workflow.gradient_file = str(write_siemens_grad(tmp_path / 'coeff.grad'))
    config.workflow.hmc_method = 'shoreline'
    config.workflow.shoreline_model = '3dshore'
    config.workflow.hmc_transform = 'Affine'
    config.workflow.shoreline_iters = 2
    config.workflow.b0_threshold = 100
    config.workflow.sdc_method = 'drbuddi'
    config.execution.sloppy = False
    config.nipype.omp_nthreads = 1


def _shoreline_wf(tmp_path, unit):
    from qsiprep.workflows.dwi.hmc_sdc import init_qsiprep_hmcsdc_wf

    return init_qsiprep_hmcsdc_wf(
        unit,
        source_file='/data/x_dwi.nii.gz',
        t2w_sdc=False,
    )


def test_hmcsdc_wf_exposes_a_gradwarp_field_input(tmp_path):
    _cfg_for_shoreline(tmp_path)
    wf = _shoreline_wf(tmp_path, _rpe_unit(tmp_path))
    assert 'gradwarp_field' in wf.get_node('inputnode').inputs.trait_get()


def test_shoreline_drbuddi_branch_gradwarps_sdc_inputs(tmp_path):
    _cfg_for_shoreline(tmp_path)
    wf = _shoreline_wf(tmp_path, _rpe_unit(tmp_path))

    assert _connects(wf, 'inputnode', 'gradwarp_sdc_inputs', 'gradwarp_field', 'transforms')
    assert _connects(
        wf, 'gradwarp_sdc_inputs', 'drbuddi_sdc_wf', 'output_image', 'inputnode.dwi_files'
    )
    assert not _connects(
        wf, 'uncorrect_model_images', 'drbuddi_sdc_wf', 'output_image', 'inputnode.dwi_files'
    )


def test_shoreline_dis3d_does_not_gradwarp_sdc_inputs(tmp_path):
    _cfg_for_shoreline(tmp_path)
    wf = _shoreline_wf(tmp_path, _rpe_unit(tmp_path, ['ORIGINAL', 'DIS3D']))
    assert wf.get_node('gradwarp_sdc_inputs') is None


def test_shoreline_syn_branch_gradwarps_the_sdc_reference(tmp_path):
    _cfg_for_shoreline(tmp_path)
    wf = _shoreline_wf(tmp_path, _syn_unit(tmp_path))

    assert _connects(wf, 'gradwarp_sdc_inputs', 'sdc_wf', 'output_image', 'inputnode.b0_ref')
    assert _connects(wf, 'gradwarp_sdc_inputs_mask', 'sdc_wf', 'output_image', 'inputnode.b0_mask')
    assert not _connects(
        wf, 'dwi_hmc_wf', 'sdc_wf', 'outputnode.final_template', 'inputnode.b0_ref'
    )


def test_shoreline_without_a_fieldmap_gradwarps_the_bypass_reference(tmp_path):
    """Test that SHORELine without a fieldmap gradwarps the bypass reference.

    No fieldmap means ``init_sdc_wf`` is a pure pass-through, so there is no
    susceptibility field to estimate -- but the bypass forwards ``b0_ref``
    straight to ``outputnode.b0_template``, the DWI/T1w coregistration
    reference, and the coregistration affine is applied after gradwarp. So the
    reference must be corrected even though no SDC is happening.
    """
    _cfg_for_shoreline(tmp_path)
    dwi = write_dwi_with_gradients(tmp_path / 'sub-01_dwi.nii.gz')
    unit = make_preproc_unit([dwi], metadata={'Manufacturer': 'SIEMENS'})
    wf = _shoreline_wf(tmp_path, unit)

    assert unit.method is None
    assert wf.get_node('sdc_bypass_wf') is not None
    assert _connects(
        wf, 'gradwarp_sdc_inputs', 'sdc_bypass_wf', 'output_image', 'inputnode.b0_ref'
    )
    assert not _connects(
        wf, 'dwi_hmc_wf', 'sdc_bypass_wf', 'outputnode.final_template', 'inputnode.b0_ref'
    )


def test_shoreline_dis3d_without_a_fieldmap_leaves_the_bypass_reference_raw(tmp_path):
    """Test that a DIS3D unit without a fieldmap leaves the bypass reference raw.

    A DIS3D unit has no field to apply, so the reference stays raw and the
    correction nodes are not built at all.
    """
    _cfg_for_shoreline(tmp_path)
    dwi = write_dwi_with_gradients(tmp_path / 'sub-01_dwi.nii.gz')
    unit = make_preproc_unit(
        [dwi], metadata={'Manufacturer': 'SIEMENS', 'ImageType': ['ORIGINAL', 'DIS3D']}
    )
    wf = _shoreline_wf(tmp_path, unit)

    assert wf.get_node('gradwarp_sdc_inputs') is None
    assert _connects(
        wf, 'dwi_hmc_wf', 'sdc_bypass_wf', 'outputnode.final_template', 'inputnode.b0_ref'
    )


def test_dwi_preproc_wf_connects_gradwarp_field_to_the_hmc_workflow(tmp_path):
    """Test that the gradwarp field is connected to the HMC workflow.

    Without this edge every ``gradwarp_sdc_inputs`` node above is dead code.
    """
    wf = _preproc_wf(tmp_path)

    gradwarp_wf = wf.get_node('gradwarp_wf')
    hmc_wf = wf.get_node('hmc_sdc_wf')
    edge = wf._graph.get_edge_data(gradwarp_wf, hmc_wf)
    assert edge is not None
    assert ('outputnode.gradwarp_field', 'inputnode.gradwarp_field') in edge['connect']


def test_dwi_preproc_wf_dis3d_does_not_feed_gradwarp_field_to_the_hmc_workflow(tmp_path):
    """Test that a DIS3D unit does not feed the gradwarp field to the HMC workflow.

    A DIS3D unit applies no spatial correction anywhere, SDC estimation included.
    """
    wf = _preproc_wf(tmp_path, image_type=['ORIGINAL', 'DIS3D'])

    edge = wf._graph.get_edge_data(wf.get_node('gradwarp_wf'), wf.get_node('hmc_sdc_wf'))
    assert edge is None


# --- Task 11: the grad_dev derivative ----------------------------------------


def test_io_spec_has_a_graddev_pattern():
    """Test that io_spec has a graddev pattern.

    grad_dev is neither a spatial transform nor a tissue map: it needs its
    own suffix rather than xfm or dwimap.
    """
    import json

    from qsiprep.data import load as load_data

    with open(load_data('io_spec.json')) as handle:
        spec = json.load(handle)

    assert any('graddev' in pattern for pattern in spec['default_path_patterns'])


def test_graddev_filename_renders_with_space_entity(tmp_path):
    import gzip

    from qsiprep.interfaces import DerivativesDataSink

    # niworkflows' DerivativesDataSink _copy_any opens a ".gz"-suffixed source
    # with gzip.open regardless of the extension= kwarg below (it reads the
    # actual extension off in_file), so the payload must be real gzip content,
    # not just a byte with a .nii.gz name -- otherwise the run() raises
    # BadGzipFile before ever reaching the filename this test checks.
    payload = tmp_path / 'graddev.nii.gz'
    with gzip.open(payload, 'wb') as handle:
        handle.write(b'\x00')
    sink = DerivativesDataSink(
        base_directory=str(tmp_path / 'out'),
        source_file='/data/sub-01/dwi/sub-01_dwi.nii.gz',
        space='ACPC',
        suffix='graddev',
        extension='.nii.gz',
        in_file=str(payload),
    ).run()

    out = sink.outputs.out_file
    out = out[0] if isinstance(out, list) else out
    assert out.endswith('sub-01_space-ACPC_graddev.nii.gz')


def _finalize_wf_with_gradients(
    tmp_path,
    image_type=None,
    write_derivatives=True,
    output_spaces=('acpc:res-1p2mm',),
):
    """Build a finalize_wf with a resolved gradwarp plan, for the grad_dev tests."""
    from qsiprep.utils.spaces import parse_output_spaces
    from qsiprep.workflows.dwi.finalize import init_dwi_finalize_wf

    _finalize_cfg(tmp_path, output_spaces=output_spaces)
    config.workflow.gradient_file = str(write_siemens_grad(tmp_path / 'coeff.grad'))
    dwi = write_dwi_with_gradients(tmp_path / 'sub-01_dwi.nii.gz')
    metadata = {'Manufacturer': 'SIEMENS'}
    if image_type is not None:
        metadata['ImageType'] = image_type
    unit = make_preproc_unit([dwi], metadata=metadata)
    specs = parse_output_spaces(config.workflow.output_spaces)
    return init_dwi_finalize_wf(
        unit=unit,
        name='dwi_finalize_wf',
        source_file=dwi,
        output_prefix='sub-01',
        dwi_specs=[s for s in specs if s.writes_dwi],
        write_derivatives=write_derivatives,
    )


def test_dwi_finalize_wf_has_no_grad_dev_without_a_coefficient_file(tmp_path):
    wf = _finalize_wf(tmp_path, write_derivatives=True)
    assert wf.get_node('grad_dev') is None
    assert wf.get_node('ds_grad_dev') is None


def test_dwi_finalize_wf_builds_grad_dev_when_a_plan_resolves(tmp_path):
    wf = _finalize_wf_with_gradients(tmp_path)

    assert wf.get_node('grad_dev') is not None
    assert wf.get_node('ds_grad_dev') is not None
    qc = wf.get_node('series_qc')
    from_grad_dev = wf._graph.get_edge_data(wf.get_node('grad_dev'), qc)['connect']
    assert ('grad_dev', 'grad_dev_file') in from_grad_dev
    from_inputnode = wf._graph.get_edge_data(wf.get_node('inputnode'), qc)['connect']
    assert ('gradwarp_field', 'gradwarp_field') in from_inputnode
    assert ('dwi_mask', 'gradwarp_mask_file') in from_inputnode


def test_grad_dev_sink_runs_in_a_worker(tmp_path):
    """Test that the 4D grad_dev map is written off nipype's main thread."""
    wf = _finalize_wf_with_gradients(tmp_path)
    assert not wf.get_node('ds_grad_dev').run_without_submitting


def test_dwi_finalize_wf_builds_grad_dev_for_dis3d(tmp_path):
    """Test that the finalize workflow builds grad_dev for a DIS3D unit.

    No spatial correction happens for a DIS3D unit, but grad_dev is still
    produced -- no scanner can correct the diffusion encoding itself.
    """
    wf = _finalize_wf_with_gradients(tmp_path, image_type=['ORIGINAL', 'DIS3D'])

    grad_dev = wf.get_node('grad_dev')
    assert grad_dev is not None
    assert wf.get_node('ds_grad_dev') is not None
    # No applied field for DIS3D, so image_qc.tsv gets only the rotation columns.
    qc = wf.get_node('series_qc')
    assert ('grad_dev', 'grad_dev_file') in wf._graph.get_edge_data(grad_dev, qc)['connect']
    from_inputnode = wf._graph.get_edge_data(wf.get_node('inputnode'), qc)['connect']
    assert not any(field == 'gradwarp_field' for field, _ in from_inputnode)


def test_dwi_finalize_wf_grad_dev_initial_image_is_extracted_not_the_raw_4d_series(tmp_path):
    """Test that grad_dev's initial image is extracted, not the raw 4D series.

    CreateGradientNonlinearityBMatrix's ``-i`` is read as a 3D NIfTI
    (TORTOISE's ``main`` calls ``readImageD<ImageType3D>`` for both ``-f`` and
    ``-i``); ``raw_concatenated`` is the raw series in a single 4D file, so it
    must never reach ``initial_image`` directly -- it needs an extraction node
    in between, same as ``gradwarp_ref`` in base.py.
    """
    wf = _finalize_wf_with_gradients(tmp_path)

    inputnode = wf.get_node('inputnode')
    grad_dev = wf.get_node('grad_dev')

    # No direct edge -- that would be the 4D raw series reaching a 3D-only tool.
    edge = wf._graph.get_edge_data(inputnode, grad_dev)
    assert edge is None or ('raw_concatenated', 'initial_image') not in edge['connect']

    # An extraction node sits between them instead.
    extractor = wf.get_node('grad_dev_initial_ref')
    assert extractor is not None

    in_edge = wf._graph.get_edge_data(inputnode, extractor)
    assert in_edge is not None
    assert ('raw_concatenated', 'in_file') in in_edge['connect']

    out_edge = wf._graph.get_edge_data(extractor, grad_dev)
    assert out_edge is not None
    assert ('out_file', 'initial_image') in out_edge['connect']


def test_dwi_finalize_wf_grad_dev_final_image_is_the_final_b0_reference(tmp_path):
    """Test that grad_dev's final image is the final b0 reference.

    The final b0 ref (``init_dwi_reference_wf``'s ``ref_image``) is already a
    single volume, so ``-f`` needs no extraction -- unlike ``-i``.

    It is taken from this resolution's ``final_denoise_wf`` rather than from
    ``outputnode``, which only ever carries the first requested resolution.
    """
    wf = _finalize_wf_with_gradients(tmp_path)

    denoise_wf = wf.get_node('final_denoise_wf')
    grad_dev = wf.get_node('grad_dev')
    edge = wf._graph.get_edge_data(denoise_wf, grad_dev)
    assert edge is not None
    assert ('outputnode.t1_b0_ref', 'final_image') in edge['connect']


def test_dwi_finalize_wf_grad_dev_sidecar_records_coefficient_basename_only(tmp_path):
    """Test that the grad_dev sidecar never leaks the host path of the coefficient file."""
    wf = _finalize_wf_with_gradients(tmp_path)

    ds_grad_dev = wf.get_node('ds_grad_dev')
    meta = ds_grad_dev.inputs.meta_dict
    assert meta['GradientCoefficientFile'] == 'coeff.grad'
    assert '/' not in meta['GradientCoefficientFile']
    assert str(tmp_path) not in meta['GradientCoefficientFile']


def test_dwi_finalize_wf_grad_dev_sidecar_records_what_orients_it(tmp_path):
    """Test that the grad_dev sidecar names the transforms that orient the L matrix.

    Maps written before the transforms were passed were oriented by a
    registration TORTOISE estimated itself, so a reader needs the sidecar to
    tell which kind a file is.
    """
    wf = _finalize_wf_with_gradients(tmp_path)

    meta = wf.get_node('ds_grad_dev').inputs.meta_dict
    note = meta['GradientDeviationOrientation']

    assert 'transforms QSIPrep resampled the data with' in note
    assert 'ACPC grid' in note


def test_grad_dev_is_given_the_chain_of_its_own_resolution(tmp_path):
    """Test that each grad_dev node gets the transform chain of its own output grid.

    Without the chain the tool registers the two b=0 images itself, which can
    drift off silently; a cross-wired chain would place the L matrix on the
    wrong grid.
    """
    wf = _finalize_wf_with_gradients(tmp_path, output_spaces=MULTI_ACPC)

    for suffix in ('_res2mm', '_res1p5mm'):
        trans_wf = wf.get_node(f'dwi_trans_wf{suffix}')
        edge = wf._graph.get_edge_data(trans_wf, wf.get_node(f'grad_dev{suffix}'))
        assert edge is not None
        assert ('outputnode.sdc_warp_transforms', 'transforms') in edge['connect']


def test_dwi_trans_wf_exposes_the_corrected_frame_chain(tmp_path):
    """Test that the resampling workflow exposes its chain without an SDC warp to write.

    grad_dev needs it whenever a gradient file is given, which does not depend
    on whether a susceptibility displacement derivative is written.
    """
    from qsiprep.utils.spaces import parse_output_spaces
    from qsiprep.workflows.dwi.resampling import init_dwi_trans_wf

    _finalize_cfg(tmp_path)
    (spec,) = parse_output_spaces(['acpc:res-2mm'])
    wf = init_dwi_trans_wf(
        source_file='/data/sub-01_dwi.nii.gz', mem_gb=1, resolution=spec.resolution
    )
    edge = wf._graph.get_edge_data(wf.get_node('compose_transforms'), wf.get_node('outputnode'))
    assert ('sdc_warp_transforms', 'sdc_warp_transforms') in edge['connect']


# ---------------------------------------------------------------------------
# grad_dev under more than one requested ACPC resolution. The L matrix is
# voxelwise, so it belongs to an output grid, not to the unit.
# ---------------------------------------------------------------------------

MULTI_ACPC = ('acpc:res-2mm', 'acpc:res-1p5mm')


def test_grad_dev_is_built_for_every_acpc_resolution(tmp_path):
    """Test that grad_dev is built for every ACPC resolution.

    Each requested grid gets its own L map: a 2mm L map does not describe a
    1.5mm volume.
    """
    wf = _finalize_wf_with_gradients(tmp_path, output_spaces=MULTI_ACPC)

    assert wf.get_node('grad_dev_res2mm') is not None
    assert wf.get_node('grad_dev_res1p5mm') is not None
    # The unsuffixed name is the single-resolution one and must not appear.
    assert wf.get_node('grad_dev') is None


def test_grad_dev_takes_the_b0_reference_of_its_own_resolution(tmp_path):
    """A cross-wired final_image would orient the L matrix off the wrong grid."""
    wf = _finalize_wf_with_gradients(tmp_path, output_spaces=MULTI_ACPC)

    for suffix in ('_res2mm', '_res1p5mm'):
        denoise_wf = wf.get_node(f'final_denoise_wf{suffix}')
        edge = wf._graph.get_edge_data(denoise_wf, wf.get_node(f'grad_dev{suffix}'))
        assert edge is not None
        assert ('outputnode.t1_b0_ref', 'final_image') in edge['connect']


def test_grad_dev_initial_reference_is_extracted_once(tmp_path):
    """``-i`` is the raw native b=0, which does not depend on the output grid."""
    wf = _finalize_wf_with_gradients(tmp_path, output_spaces=MULTI_ACPC)

    initial_ref = wf.get_node('grad_dev_initial_ref')
    assert initial_ref is not None
    assert wf.get_node('grad_dev_initial_ref_res2mm') is None

    fed = [
        node.name
        for _, node in wf._graph.out_edges(initial_ref)
        if node.name.startswith('grad_dev')
    ]
    assert sorted(fed) == ['grad_dev_res1p5mm', 'grad_dev_res2mm']


def test_graddev_paths_do_not_collide_across_acpc_resolutions(tmp_path):
    """Test that graddev paths do not collide across ACPC resolutions.

    Distinct entities are not enough -- io_spec.json decides what survives
    into the filename, so render the paths and check they differ.
    """
    from qsiprep.tests.test_output_spaces_naming import (
        assert_no_collisions,
        render_datasink_paths,
    )

    wf = _finalize_wf_with_gradients(tmp_path, output_spaces=MULTI_ACPC)

    found = {}
    for name in ('ds_grad_dev_res2mm', 'ds_grad_dev_res1p5mm'):
        node = wf.get_node(name)
        assert node is not None
        found[name] = {
            'space': node.inputs.space,
            'suffix': node.inputs.suffix,
            'extension': node.inputs.extension,
            'res': node.inputs.res,
        }

    paths = render_datasink_paths(found, {'subject': '01', 'datatype': 'dwi'})
    assert_no_collisions(paths)
    assert paths['ds_grad_dev_res2mm'].endswith('sub-01_space-ACPC_res-2mm_graddev.nii.gz')
    assert paths['ds_grad_dev_res1p5mm'].endswith('sub-01_space-ACPC_res-1p5mm_graddev.nii.gz')


def test_gradient_warp_dimensions_is_written_for_every_resolution(tmp_path):
    """Every resolution writes its own preproc sidecar, so each needs the key."""
    wf = _finalize_wf_with_gradients(tmp_path, output_spaces=MULTI_ACPC)

    for suffix in ('_res2mm', '_res1p5mm'):
        sidecar = wf.get_node(f'merged_sidecar{suffix}')
        assert sidecar is not None
        assert sidecar.inputs.sidecar_data['GradientWarpDimensions'] == '3D'


def test_dwi_finalize_wf_adds_gradient_warp_dimensions_to_the_main_sidecar(tmp_path):
    wf = _finalize_wf_with_gradients(tmp_path, image_type=['ORIGINAL', 'DIS3D'])

    merged_sidecar = wf.get_node('merged_sidecar')
    assert merged_sidecar.inputs.sidecar_data['GradientWarpDimensions'] == 'none'


def test_dwi_finalize_wf_main_sidecar_has_no_gradient_warp_dimensions_without_a_plan(tmp_path):
    wf = _finalize_wf(tmp_path, write_derivatives=True)

    merged_sidecar = wf.get_node('merged_sidecar')
    assert 'GradientWarpDimensions' not in merged_sidecar.inputs.sidecar_data


def test_dwi_finalize_wf_grad_dev_sidecar_records_is_ge_as_a_boolean(tmp_path):
    """Test that the grad_dev sidecar records is_ge as a boolean.

    The flag resolved is whether TORTOISE's GE code path was taken.

    A key named ``...Manufacturer`` implies a real DICOM Manufacturer value,
    and ``'non-GE'`` is not one. This ships into derivative sidecars that
    downstream readers parse, so the name has to be honest.
    """
    wf = _finalize_wf_with_gradients(tmp_path)

    meta = wf.get_node('ds_grad_dev').inputs.meta_dict
    assert meta['GradientCoefficientIsGE'] is False
    assert 'GradientCoefficientManufacturer' not in meta


def test_dwi_finalize_wf_grad_dev_initial_image_is_the_first_b0(tmp_path):
    """Test that grad_dev's initial image is the first b=0.

    ``-i`` is the native-space counterpart of ``-f``, a b=0 in ACPC space.

    Volume 0 of the raw series is not guaranteed to be a b=0; if it is
    diffusion-weighted, whatever transform the tool derives between the two is
    cross-contrast, and a bad one gives a silently wrong L map. Picking the
    first b=0 costs nothing -- same grid, same affine.
    """
    wf = _finalize_wf_with_gradients(tmp_path)

    extractor = wf.get_node('grad_dev_initial_ref')
    edge = wf._graph.get_edge_data(wf.get_node('inputnode'), extractor)
    assert ('b0_indices', 'b0_indices') in edge['connect']


def test_extract_first_b0_picks_the_named_volume(tmp_path):
    import nibabel as nb
    import numpy as np

    from qsiprep.workflows.dwi.finalize import _extract_first_b0

    data = np.zeros((4, 4, 4, 5), dtype='float32')
    for volume in range(5):
        data[..., volume] = volume
    path = tmp_path / 'raw.nii.gz'
    nb.Nifti1Image(data, np.eye(4)).to_filename(str(path))

    out = _extract_first_b0(str(path), [3, 4], newpath=str(tmp_path))
    out_img = nb.load(out)
    assert out_img.ndim == 3
    assert np.allclose(np.asanyarray(out_img.dataobj), 3)


def test_extract_first_b0_falls_back_to_volume_zero(tmp_path):
    """Test that an empty or unconnected ``b0_indices`` does not crash the node."""
    import nibabel as nb
    import numpy as np
    from nipype.interfaces.base import Undefined

    from qsiprep.workflows.dwi.finalize import _extract_first_b0

    data = np.zeros((4, 4, 4, 3), dtype='float32')
    data[..., 0] = 7
    path = tmp_path / 'raw.nii.gz'
    nb.Nifti1Image(data, np.eye(4)).to_filename(str(path))

    for indices in ([], Undefined):
        out = _extract_first_b0(str(path), indices, newpath=str(tmp_path))
        assert np.allclose(np.asanyarray(nb.load(out).dataobj), 7)


def test_extract_first_b0_passes_an_already_3d_image_through(tmp_path):
    import nibabel as nb
    import numpy as np

    from qsiprep.workflows.dwi.finalize import _extract_first_b0

    path = tmp_path / 'vol.nii.gz'
    nb.Nifti1Image(np.zeros((4, 4, 4), dtype='float32'), np.eye(4)).to_filename(str(path))

    assert _extract_first_b0(str(path), [2]) == str(path)


def test_dwi_finalize_wf_warns_when_graddev_will_not_be_written(tmp_path, caplog):
    """Test that the finalize workflow warns when grad_dev will not be written.

    --distortion-group-merge writes its outputs from a workflow with no
    grad_dev node. Silence is the one unacceptable option.
    """
    with caplog.at_level('WARNING', logger='nipype.workflow'):
        _finalize_wf_with_gradients(tmp_path, write_derivatives=False)

    assert 'graddev' in caplog.text
    assert 'distortion-group-merge' in caplog.text


def test_dwi_finalize_wf_does_not_warn_when_graddev_is_written(tmp_path, caplog):
    with caplog.at_level('WARNING', logger='nipype.workflow'):
        _finalize_wf_with_gradients(tmp_path, write_derivatives=True)

    assert 'graddev' not in caplog.text


def test_shoreline_iters_sets_the_model_iteration_count(tmp_path):
    """Test that --shoreline-iters sets the model iteration count.

    Regression: --shoreline-iters never reached init_dwi_hmc_wf (always 2).
    """
    _cfg_for_shoreline(tmp_path)
    config.workflow.shoreline_iters = 3
    wf = _shoreline_wf(tmp_path, _rpe_unit(tmp_path))
    model_wf = wf.get_node('dwi_hmc_wf.dwi_model_hmc_wf')
    assert model_wf.get_node('shoreline_iteration002') is not None
    assert model_wf.get_node('shoreline_iteration003') is None
    assert model_wf.get_node('summarize_iterations') is not None
    assert 'SHORELine ran 3 iterations' in model_wf.__desc__


def test_single_shoreline_iteration_skips_the_iteration_summary(tmp_path):
    _cfg_for_shoreline(tmp_path)
    config.workflow.shoreline_iters = 1
    wf = _shoreline_wf(tmp_path, _rpe_unit(tmp_path))
    model_wf = wf.get_node('dwi_hmc_wf.dwi_model_hmc_wf')
    assert model_wf.get_node('initial_model_iteration') is not None
    assert model_wf.get_node('shoreline_iteration001') is None
    assert model_wf.get_node('summarize_iterations') is None
    assert 'SHORELine ran 1 iteration with' in model_wf.__desc__


@pytest.mark.parametrize(
    ('shoreline_model', 'expected', 'unexpected'),
    [
        ('tensor', 'in turn, a tensor model was fit', '3dSHORE'),
        ('3dshore', 'in turn, 3dSHORE [@merlet3dshore] was fit', 'tensor model'),
    ],
)
def test_shoreline_methods_text_names_the_model_and_transform(
    tmp_path, shoreline_model, expected, unexpected
):
    from qsiprep.workflows.dwi.hmc import init_dwi_model_hmc_wf

    _cfg_for_shoreline(tmp_path)
    config.workflow.shoreline_model = shoreline_model
    config.workflow.hmc_transform = 'Rigid'
    wf = init_dwi_model_hmc_wf(num_iters=2)
    assert expected in wf.__desc__
    assert unexpected not in wf.__desc__
    assert 'with a rigid transform' in wf.__desc__


def test_eddy_summary_leaves_hmc_transform_undefined(tmp_path):
    """Test that a stale hmc_transform does not reach an eddy summary.

    A stale hmc_transform can come, for example, from a reloaded config.
    """
    from nipype.interfaces.base import isdefined

    wf = _preproc_wf(tmp_path)
    # _dwi_preproc_cfg sets this, standing in for a stale value.
    assert config.workflow.hmc_transform == 'Affine'
    assert not isdefined(wf.get_node('summary').inputs.hmc_transform)


# --- GRE fieldmap -> eddy --field (movement-by-susceptibility) ---------------


def _phasediff_unit():
    from qsiplan.models import CorrectionMethod

    dwi = '/data/sub-01_dwi.nii.gz'
    return make_preproc_unit(
        [dwi],
        method=CorrectionMethod.PHASEDIFF,
        pe_dir='j',
        estimation_sources=[
            '/data/sub-01_phasediff.nii.gz',
            '/data/sub-01_magnitude1.nii.gz',
        ],
    )


def _cfg_gre(after_eddy=False):
    config.workflow.hmc_method = 'eddy'
    config.workflow.sdc_method = 'topup'
    config.workflow.b0_threshold = 100
    config.workflow.eddy_config = None
    config.workflow.denoise_method = 'dwidenoise'
    config.workflow.output_spaces = ['acpc:res-2mm', 'MNI152NLin2009cAsym']
    config.workflow.gradient_file = None  # no gradient unwarping
    config.workflow.force = ['gre-sdc-after-eddy'] if after_eddy else []
    config.execution.sloppy = False
    config.nipype.omp_nthreads = 1


def _incoming(wf, dst_name):
    return {
        dest
        for _s, d, meta in wf._graph.edges(data=True)
        if d.name == dst_name
        for _src, dest in meta['connect']
    }


def test_gre_fieldmap_goes_into_eddy(tmp_path, monkeypatch):
    """Test that the GRE fieldmap goes to eddy --field, like TOPUP's field."""
    from nipype.interfaces.base import isdefined

    monkeypatch.setenv('FSLDIR', '/tmp/fakefsl')
    _cfg_gre()
    wf = _fsl_wf(tmp_path, _phasediff_unit())
    eddy = next(n for n in wf._get_all_nodes() if n.name == 'eddy')

    assert {'field', 'field_mat'} <= _incoming(wf, 'eddy')
    assert any(n.name == 'gre_to_eddy_reg' for n in wf._get_all_nodes())
    # --field_mat comes from registering the distorted reference the field sits on to
    # eddy's first volume, not the unwarped reference (a rigid fit between an unwarped
    # and a distorted b=0 absorbs part of the distortion).
    assert _connects(
        wf, 'pre_eddy_b0_ref_wf', 'gre_to_eddy_reg', 'outputnode.ref_image', 'in_file'
    )
    assert not _connects(wf, 'sdc_wf', 'gre_to_eddy_reg', 'outputnode.b0_ref', 'in_file')
    assert _connects(wf, 'gather_inputs', 'gre_to_eddy_reg', 'eddy_first', 'reference')
    # eddy bakes in the SDC: the field must NOT also be applied after eddy.
    assert not _connects(wf, 'sdc_wf', 'outputnode', 'outputnode.out_warp', 'to_dwi_ref_warps')
    assert _connects(wf, 'gather_inputs', 'outputnode', 'forward_warps', 'to_dwi_ref_warps')
    # The field eddy applied, on eddy's grid, feeds the displacement map.
    assert _connects(wf, 'gre_field_to_eddy', 'outputnode', 'out_file', 'fieldmap_hz')
    # Movement-by-susceptibility is left to --eddy-config.
    assert not isdefined(eddy.inputs.estimate_move_by_susceptibility)
    desc = ' '.join(wf.visit_desc().split())
    assert 'was passed to `eddy`' in desc
    assert '[@eddysus]' not in desc
    assert 'unwarped with the estimated field' not in desc


def test_eddy_config_turns_on_movement_by_susceptibility_for_a_gre_field(tmp_path, monkeypatch):
    import json

    from qsiprep.data import load as load_data

    monkeypatch.setenv('FSLDIR', '/tmp/fakefsl')
    _cfg_gre()
    eddy_params = json.loads(load_data('eddy_params.json').read_text())
    eddy_params['estimate_move_by_susceptibility'] = True
    eddy_config = tmp_path / 'eddy_params.json'
    eddy_config.write_text(json.dumps(eddy_params))
    config.workflow.eddy_config = str(eddy_config)
    wf = _fsl_wf(tmp_path, _phasediff_unit())
    eddy = next(n for n in wf._get_all_nodes() if n.name == 'eddy')

    assert eddy.inputs.estimate_move_by_susceptibility is True
    assert '[@eddysus]' in wf.visit_desc()


def test_finalize_rebuilds_the_displacement_map_from_a_gre_field_eddy_applied(tmp_path):
    """Test that the displacement map of a GRE field eddy applied is rebuilt from the field.

    The SDC displacement map of a GRE fieldmap eddy applied is rebuilt from the
    field, as TOPUP's is; no TOPUP-only fieldmap derivative is added.
    """
    from qsiplan.models import CorrectionMethod

    from qsiprep.utils.spaces import parse_output_spaces
    from qsiprep.workflows.dwi.finalize import init_dwi_finalize_wf

    _finalize_cfg(tmp_path)
    config.workflow.hmc_method = 'eddy'
    dwi = write_dwi_with_gradients(tmp_path / 'sub-01_dwi.nii.gz')
    unit = make_preproc_unit(
        [dwi],
        method=CorrectionMethod.PHASEDIFF,
        estimation_sources=['/data/sub-01_phasediff.nii.gz', '/data/sub-01_magnitude1.nii.gz'],
    )
    wf = init_dwi_finalize_wf(
        unit=unit,
        name='dwi_finalize_wf',
        source_file=dwi,
        output_prefix='sub-01',
        dwi_specs=parse_output_spaces(config.workflow.output_spaces),
        do_biascorr=False,
        write_derivatives=False,
    )

    trans_wf = wf.get_node('dwi_trans_wf')
    assert _connects(wf, 'inputnode', 'dwi_trans_wf', 'fieldmap_hz', 'inputnode.fieldmap_hz')
    assert trans_wf.get_node('hz_to_warp') is not None
    assert trans_wf.get_node('fieldmap_hz_tfm') is None


def test_gre_field_sent_to_eddy_is_the_registered_hz_map(tmp_path, monkeypatch):
    """Test that eddy ``--field`` gets the registered fieldmap in Hz with no rescaling.

    ``fmap2ref_apply`` already yields Hz on the reference grid, so any unit
    conversion between it and ``out_hz`` changes the correction strength.
    """
    monkeypatch.setenv('FSLDIR', '/tmp/fakefsl')
    monkeypatch.setattr(config.workflow, 'two_pass_sdc', True)
    _cfg_gre()
    wf = _fsl_wf(tmp_path, _phasediff_unit())
    unwarp = wf.get_node('sdc_wf.sdc_unwarp_wf')

    assert _connects(unwarp, 'choose_pass', 'outputnode', 'out_hz', 'out_hz')
    for name in ('fmap_apply_pass1_wf', 'fmap_apply_pass2_wf'):
        apply_wf = unwarp.get_node(name)
        assert _connects(apply_wf, 'fmap2ref_apply', 'outputnode', 'output_image', 'out_hz')
    assert 'tohz' not in {node.name for node in unwarp._get_all_nodes()}
    assert _connects(wf, 'sdc_wf', 'eddy', 'outputnode.fieldmap_hz', 'field')


def test_gre_sdc_after_eddy_applies_the_field_after_eddy(tmp_path, monkeypatch):
    """Test that the deprecated legacy path applies the warp after eddy."""
    from nipype.interfaces.base import isdefined

    monkeypatch.setenv('FSLDIR', '/tmp/fakefsl')
    _cfg_gre(after_eddy=True)
    wf = _fsl_wf(tmp_path, _phasediff_unit())
    eddy = next(n for n in wf._get_all_nodes() if n.name == 'eddy')

    assert _connects(wf, 'sdc_wf', 'outputnode', 'outputnode.out_warp', 'to_dwi_ref_warps')
    assert 'field' not in _incoming(wf, 'eddy')
    assert not isdefined(eddy.inputs.field)
    assert not any(n.name == 'gre_to_eddy_reg' for n in wf._get_all_nodes())


def test_gre_into_eddy_with_gradwarp(tmp_path, monkeypatch):
    """Test that a GRE fieldmap goes into eddy untransported when gradwarp is used.

    eddy applies the field in the raw, gradient-distorted frame (exactly like
    TOPUP's field) and gradient unwarping is composed downstream; only the
    coregistration reference is gradwarp-corrected, mirroring the TOPUP-only
    branch. Nothing may transport the field.
    """
    monkeypatch.setenv('FSLDIR', '/tmp/fakefsl')
    _cfg_gre()
    config.workflow.gradient_file = str(write_siemens_grad(tmp_path / 'coeff.grad'))
    wf = _fsl_wf(tmp_path, _phasediff_unit())

    assert {'field', 'field_mat'} <= _incoming(wf, 'eddy')
    assert _connects(wf, 'sdc_wf', 'eddy', 'outputnode.fieldmap_hz', 'field')
    assert wf.get_node('sdc_wf').gradwarp_mode == 'reference'
    assert 'transport_warp' not in {n.name for n in wf._get_all_nodes()}
    assert any(n.name == 'gre_to_eddy_reg' for n in wf._get_all_nodes())
    # No double SDC: the field is not also applied after eddy.
    assert not _connects(wf, 'sdc_wf', 'outputnode', 'outputnode.out_warp', 'to_dwi_ref_warps')
    # The coregistration reference is gradwarp-corrected (TOPUP-branch style).
    assert any(n.name == 'gradwarp_coreg_ref' for n in wf._get_all_nodes())


# --- GRE fieldmaps applied after HMC under gradient unwarping ----------------
#
# The composed chain applies the fieldmap warp before gradwarp, so a GRE warp is
# estimated on the raw b=0 and transported: composed with the gradwarp field and
# its inverse.


def _gre_sdc_wf(gradwarp=True):
    from qsiprep.workflows.fieldmap.base import init_sdc_wf

    config.execution.sloppy = False
    return init_sdc_wf(_phasediff_unit(), gradwarp=gradwarp)


def test_sdc_wf_without_gradwarp_uses_the_warp_as_estimated(tmp_path, monkeypatch):
    """Test that no node depends on a gradwarp field that will never be connected."""
    monkeypatch.setenv('FSLDIR', '/tmp/fakefsl')
    wf = _gre_sdc_wf(gradwarp=False)
    assert 'gradwarp_field' in wf.get_node('inputnode').inputs.trait_get()
    assert wf.gradwarp_mode == 'reference'
    assert not {'transport_warp', 'invert_gradwarp'} & {n.name for n in wf._graph.nodes}
    assert _connects(wf, 'phdiff_wf', 'sdc_unwarp_wf', 'outputnode.fmap', 'inputnode.fmap')
    assert _connects(wf, 'sdc_unwarp_wf', 'outputnode', 'outputnode.out_warp', 'out_warp')


def test_sdc_wf_transport_mode_composes_gradwarp_raw_warp_inverse(tmp_path, monkeypatch):
    monkeypatch.setenv('FSLDIR', '/tmp/fakefsl')
    wf = _gre_sdc_wf()

    assert wf.gradwarp_mode == 'transport'
    # The fieldmap goes in raw.
    assert _connects(wf, 'phdiff_wf', 'sdc_unwarp_wf', 'outputnode.fmap', 'inputnode.fmap')
    # Order matters: antsApplyTransforms applies the first listed first.
    assert _connects(wf, 'inputnode', 'transport_stack', 'gradwarp_field', 'in1')
    assert _connects(wf, 'sdc_unwarp_wf', 'transport_stack', 'outputnode.out_warp', 'in2')
    assert _connects(wf, 'invert_gradwarp', 'transport_stack', 'out_file', 'in3')
    assert _connects(wf, 'inputnode', 'invert_gradwarp', 'gradwarp_field', 'in_file')
    assert _connects(wf, 'transport_stack', 'transport_warp', 'out', 'transforms')
    transport = wf.get_node('transport_warp')
    assert transport.inputs.print_out_composite_warp_file is True
    assert transport.inputs.output_image == 'transported_sdc_warp.nii.gz'
    # Only the transported warp reaches the chain.
    assert _connects(wf, 'transport_warp', 'outputnode', 'output_image', 'out_warp')
    assert not _connects(wf, 'sdc_unwarp_wf', 'outputnode', 'outputnode.out_warp', 'out_warp')
    # The coregistration reference is gradwarp-corrected after unwarping.
    assert _connects(
        wf, 'sdc_unwarp_wf', 'gradwarp_unwarped_ref', 'outputnode.out_reference', 'input_image'
    )
    assert _connects(wf, 'gradwarp_unwarped_ref', 'outputnode', 'output_image', 'b0_ref')
    assert not _connects(wf, 'sdc_unwarp_wf', 'outputnode', 'outputnode.out_reference', 'b0_ref')


def test_transport_warp_cmdline_lists_the_transforms_in_stack_order(tmp_path):
    """Test that the list a Merge(3) hands ants survives to the command line in stack order."""
    from nipype.interfaces import ants

    paths = {}
    for name in ('b0.nii.gz', 'gradwarp.nii', 'raw_warp.nii.gz', 'gradwarp_inv.nii'):
        paths[name] = str(tmp_path / name)
        (tmp_path / name).write_bytes(b'')
    node = ants.ApplyTransforms(
        dimension=3,
        interpolation='Linear',
        float=True,
        print_out_composite_warp_file=True,
        output_image='transported_sdc_warp.nii.gz',
        input_image=paths['b0.nii.gz'],
        reference_image=paths['b0.nii.gz'],
        transforms=[paths['gradwarp.nii'], paths['raw_warp.nii.gz'], paths['gradwarp_inv.nii']],
    )
    cmd = node.cmdline
    assert '--output [ transported_sdc_warp.nii.gz, 1 ]' in cmd
    assert (
        cmd.index(paths['gradwarp.nii'])
        < cmd.index(paths['raw_warp.nii.gz'])
        < cmd.index(paths['gradwarp_inv.nii'])
    )


@pytest.mark.parametrize('builder', ['diffprep', 'shoreline', 'fsl'])
def test_gre_warp_is_transported_from_raw_references(tmp_path, monkeypatch, builder):
    monkeypatch.setenv('FSLDIR', '/tmp/fakefsl')
    if builder == 'diffprep':
        _cfg_for_diffprep(tmp_path)
        wf = _diffprep_wf(tmp_path, _phasediff_unit())
        source, fields = (
            'b0_ref_for_coreg',
            ('outputnode.ref_image', 'outputnode.ref_image_brain', 'outputnode.dwi_mask'),
        )
    elif builder == 'shoreline':
        _cfg_for_shoreline(tmp_path)
        wf = _shoreline_wf(tmp_path, _phasediff_unit())
        source, fields = (
            'dwi_hmc_wf',
            (
                'outputnode.final_template',
                'outputnode.final_template_brain',
                'outputnode.final_template_mask',
            ),
        )
    else:
        _cfg_for_fsl(tmp_path, 'drbuddi')
        config.workflow.force = ['gre-sdc-after-eddy']
        wf = _fsl_wf(tmp_path, _phasediff_unit())
        source, fields = (
            'b0_ref_for_coreg',
            ('outputnode.ref_image', 'outputnode.ref_image_brain', 'outputnode.dwi_mask'),
        )

    sdc = wf.get_node('sdc_wf')
    assert sdc.gradwarp_mode == 'transport'
    dests = ('inputnode.b0_ref', 'inputnode.b0_ref_brain', 'inputnode.b0_mask')
    for field, dest in zip(fields, dests, strict=True):
        assert _connects(wf, source, 'sdc_wf', field, dest)
    assert 'gradwarp_sdc_inputs' not in {n.name for n in wf._graph.nodes}
    assert _connects(wf, 'inputnode', 'sdc_wf', 'gradwarp_field', 'inputnode.gradwarp_field')
    assert _connects(wf, 'sdc_wf', 'outputnode', 'outputnode.out_warp', 'to_dwi_ref_warps')


def test_invert_displacement_field_round_trips(tmp_path, monkeypatch):
    """Test that phi^-1(phi(x)) == x to well under 0.1 voxel for a gradwarp-sized field."""
    import nibabel as nb
    import numpy as np
    from scipy.ndimage import map_coordinates

    from qsiprep.interfaces.gradunwarp import InvertDisplacementField

    shape = (24, 20, 22)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [-24.0, -20.0, -22.0]
    grid = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing='ij'), -1)
    xyz = grid @ affine[:3, :3].T + affine[:3, 3]
    # A smooth cubic-ish field of a couple of millimetres, like real gradwarp.
    disp = np.zeros(shape + (1, 3), dtype='float32')
    for c in range(3):
        disp[..., 0, c] = 2.0e-4 * xyz[..., c] ** 2 * np.sign(xyz[..., c]) + 0.3 * np.sin(
            xyz[..., (c + 1) % 3] / 15.0
        )
    field = tmp_path / 'field.nii'
    nb.Nifti1Image(disp, affine).to_filename(str(field))

    # The interface writes into the working directory.
    monkeypatch.chdir(tmp_path)
    result = InvertDisplacementField(in_file=str(field)).run()
    inv = nb.load(result.outputs.out_file)
    assert inv.shape == disp.shape
    assert np.allclose(inv.affine, affine)
    inv_data = np.asarray(inv.dataobj)[..., 0, :]

    # Check on interior points only: outside its own grid the field is zero.
    inner = (slice(4, -4),) * 3
    lps = np.array([-1.0, -1.0, 1.0])
    forward = xyz + disp[..., 0, :] * lps  # phi(x) in RAS
    probe = (
        np.linalg.inv(affine)[:3, :3] @ forward.reshape(-1, 3).T + np.linalg.inv(affine)[:3, 3:4]
    )
    back = (
        np.stack(
            [map_coordinates(inv_data[..., c], probe, order=1) for c in range(3)], -1
        ).reshape(shape + (3,))
        * lps
    )
    residual = np.linalg.norm(forward + back - xyz, axis=-1)[inner]
    assert residual.max() < 0.05


# --- unpile: a GRE candidate becomes the prior of the fit ----------------------


def _forced_anat_unit_with_gre(method):
    """Build the unit --force sdc-anat-reference leaves alongside a GRE fieldmap.

    What --force sdc-anat-reference leaves when a phasediff GRE fieldmap also
    lists the series: the anatomical estimation is applied and the GRE fieldmap
    stays an application candidate.
    """
    import dataclasses

    from qsiplan.models import CorrectionMethod, Provenance

    gre_unit = _phasediff_unit()
    dwi = gre_unit.dwi_files[0]
    anat = (
        '/data/sub-01_T2w.nii.gz'
        if method is CorrectionMethod.UNPILE
        else '/data/sub-01_T1w.nii.gz'
    )
    unit = make_preproc_unit(
        [dwi],
        method=method,
        estimation_sources=[anat],
        anat_files=[anat],
        provenance=Provenance.FORCED,
        b0field_id='auto+anat',
    )
    gre = gre_unit.estimation
    grouping = dataclasses.replace(
        unit.grouping,
        files={**gre_unit.grouping.files, **unit.grouping.files},
        estimations={**unit.grouping.estimations, gre.b0field_id: gre},
        application_candidates={dwi: (unit.estimation.b0field_id, gre.b0field_id)},
    )
    return dataclasses.replace(unit, grouping=grouping)


def test_forced_t2w_reference_refines_the_gre_fieldmap(tmp_path, monkeypatch):
    """Test that a forced T2w reference takes the GRE fieldmap as unpile's prior.

    --force sdc-anat-reference over a GRE fieldmap: unpile runs against the T2w
    with the GRE field as its prior, and the GRE warp is not also applied after HMC.
    """
    from qsiplan.models import CorrectionMethod

    from qsiprep.workflows.fieldmap import base as fmap_base

    monkeypatch.setattr(fmap_base, 'GRE_SEEDS_UNPILE', True)
    monkeypatch.setenv('FSLDIR', '/tmp/fakefsl')
    _cfg_for_diffprep(tmp_path)
    unit = _forced_anat_unit_with_gre(CorrectionMethod.UNPILE)
    assert unit.run.stage_with('unpile').structural_target == 't2w'
    wf = _diffprep_unpile_wf(tmp_path, unit)

    sdc_wf = wf.get_node('sdc_wf')
    assert sdc_wf is not None
    seed_wf = sdc_wf.get_node('unpile_gre_seed_wf')
    assert seed_wf is not None
    # The GRE field, in Hz on the fitted b=0's grid, is the prior of the fit.
    assert _connects(
        sdc_wf,
        'unpile_gre_seed_wf',
        'unpile_sdc_wf',
        'outputnode.fieldmap_hz',
        'inputnode.fieldmap_hz',
    )
    assert _connects(sdc_wf, 'inputnode', 'unpile_gre_seed_wf', 'b0_ref', 'inputnode.b0_template')
    unpile_wf = sdc_wf.get_node('unpile_sdc_wf')
    assert _connects(unpile_wf, 'inputnode', 'prepare_unpile', 'fieldmap_hz', 'fieldmap')
    assert _connects(unpile_wf, 'prepare_unpile', 'unpile_fit', 'fieldmap', 'fieldmap')
    assert unpile_wf.get_node('unpile_fit').inputs.fieldmap_refine == 'pose'
    # The GRE field is estimated against the gradwarp-corrected reference unpile fits,
    # not transported from the raw frame.
    assert seed_wf.get_node('sdc_wf').gradwarp_mode == 'reference'
    assert sdc_wf.get_node('outputnode').inputs.method == 'unpile (T2w, GRE-refined)'
    desc = ' '.join(wf.visit_desc().split())
    assert desc.count('given to *unpile* as the prior of its fit') == 1


def test_forced_t2w_reference_ignores_the_gre_fieldmap_by_default(tmp_path, monkeypatch):
    """Test that unpile takes no GRE prior while GRE seeding of unpile is disabled.

    --force sdc-anat-reference over a GRE fieldmap runs unpile against the T2w
    without a prior, and the GRE fieldmap goes unused.
    """
    from qsiplan.models import CorrectionMethod

    from qsiprep.workflows.fieldmap.base import unpile_has_gre_prior

    monkeypatch.setenv('FSLDIR', '/tmp/fakefsl')
    _cfg_for_diffprep(tmp_path)
    unit = _forced_anat_unit_with_gre(CorrectionMethod.UNPILE)
    assert unit.gre_init_estimation is not None
    assert not unpile_has_gre_prior(unit)
    wf = _diffprep_unpile_wf(tmp_path, unit)

    sdc_wf = wf.get_node('sdc_wf')
    assert sdc_wf.get_node('unpile_gre_seed_wf') is None
    assert sdc_wf.get_node('outputnode').inputs.method == 'unpile (T2w)'
    assert not sdc_wf.get_node('unpile_sdc_wf').get_node('unpile_fit').inputs.fieldmap_refine
    assert 'given to *unpile*' not in wf.visit_desc()


def test_forced_synb0_reference_over_a_gre_fieldmap_runs_topup(tmp_path, monkeypatch):
    """Test that a forced SynB0 reference over a GRE fieldmap runs TOPUP after DIFFPREP.

    TOPUP takes no initial field, so the GRE fieldmap does not seed it.
    """
    from qsiplan.models import CorrectionMethod

    from qsiprep.workflows.dwi.diffprep import init_diffprep_hmc_wf

    monkeypatch.setenv('FSLDIR', '/tmp/fakefsl')
    _cfg_for_diffprep(tmp_path)
    config.workflow.gradient_file = None
    unit = _forced_anat_unit_with_gre(CorrectionMethod.SYNB0)
    assert unit.run.stage_with('topup').structural_target == 'synb0'
    wf = init_diffprep_hmc_wf(unit, source_file='/data/x_dwi.nii.gz', t2w_sdc=False)

    assert wf.get_node('synb0_topup_wf') is not None
    assert wf.get_node('sdc_wf') is None
    assert wf.get_node('outputnode').inputs.sdc_method == 'TOPUP (SynB0)'


def test_synb0_topup_is_estimated_on_the_gradwarp_corrected_b0(tmp_path, monkeypatch):
    """Test that SynB0 TOPUP estimates from, and applies in, the gradwarp-corrected frame."""
    from qsiplan.models import CorrectionMethod

    from qsiprep.workflows.dwi.diffprep import init_diffprep_hmc_wf

    monkeypatch.setenv('FSLDIR', '/tmp/fakefsl')
    _cfg_for_diffprep(tmp_path)
    unit = _forced_anat_unit_with_gre(CorrectionMethod.SYNB0)
    wf = init_diffprep_hmc_wf(unit, source_file='/data/x_dwi.nii.gz', t2w_sdc=False)

    assert _connects(wf, 'extract_b0s', 'gradwarp_topup_b0', 'b0_average', 'input_image')
    assert _connects(
        wf, 'gradwarp_topup_b0', 'synb0_topup_wf', 'output_image', 'inputnode.b0_template'
    )
    assert _connects(wf, 'synb0_topup_wf', 'sdc_then_gradwarp', 'outputnode.out_warp', 'in1')
    assert _connects(wf, 'inputnode', 'sdc_then_gradwarp', 'gradwarp_field', 'in2')


def test_unpile_without_a_gre_candidate_has_no_prior(tmp_path, monkeypatch):
    monkeypatch.setenv('FSLDIR', '/tmp/fakefsl')
    _cfg_for_diffprep(tmp_path)
    wf = _diffprep_unpile_wf(tmp_path, _unpile_unit(tmp_path))

    sdc_wf = wf.get_node('sdc_wf')
    assert sdc_wf.get_node('unpile_gre_seed_wf') is None
    assert sdc_wf.get_node('outputnode').inputs.method == 'unpile (T2w)'
    fit = sdc_wf.get_node('unpile_sdc_wf').get_node('unpile_fit')
    assert not fit.inputs.fieldmap_refine


def test_gre_with_t2w_stays_on_the_fieldmap_path_by_default(tmp_path, monkeypatch):
    monkeypatch.setenv('FSLDIR', '/tmp/fakefsl')
    _cfg_for_diffprep(tmp_path)
    wf = _diffprep_unpile_wf(tmp_path, _phasediff_unit())

    assert wf.get_node('sdc_wf').get_node('unpile_sdc_wf') is None
    assert _connects(wf, 'sdc_wf', 'outputnode', 'outputnode.out_warp', 'to_dwi_ref_warps')


# --- Jacobian-modulation boilerplate -----------------------------------------


def test_boilerplate_states_modulation_when_enabled():
    from qsiprep.workflows.dwi.gradwarp import gradwarp_boilerplate

    config.workflow.ignore = []
    text = gradwarp_boilerplate('3D', 'metadata')
    assert 'Jacobian' in text


def test_boilerplate_states_the_absence_when_disabled():
    from qsiprep.workflows.dwi.gradwarp import gradwarp_boilerplate

    config.workflow.ignore = ['jacobian']
    text = gradwarp_boilerplate('3D', 'metadata')
    assert 'without Jacobian' in text or 'no Jacobian' in text


def test_dis3d_boilerplate_makes_no_jacobian_claim():
    """Test that a DIS3D unit, which has no field, makes no Jacobian-modulation claim."""
    from qsiprep.workflows.dwi.gradwarp import gradwarp_boilerplate

    config.workflow.ignore = []
    assert 'Jacobian' not in gradwarp_boilerplate(None)


def test_eddy_boilerplate_flags_lsr_as_unmodulated():
    # Lives in qsiprep/interfaces/eddy.py, not qsiprep/workflows/dwi/fsl.py --
    # fsl.py only calls it.
    from qsiprep.interfaces.eddy import boilerplate_from_eddy_config

    text = boilerplate_from_eddy_config(
        {'method': 'lsr', 'flm': 'quadratic', 'slm': 'linear'}, 'epi', pepolar_method='topup'
    )
    assert 'does not Jacobian-modulate' in text


def test_eddy_boilerplate_states_modulation_for_the_jac_default():
    from qsiprep.interfaces.eddy import boilerplate_from_eddy_config

    text = boilerplate_from_eddy_config(
        {'method': 'jac', 'flm': 'quadratic', 'slm': 'linear'}, 'epi', pepolar_method='topup'
    )
    assert 'which Jacobian-modulates' in text
