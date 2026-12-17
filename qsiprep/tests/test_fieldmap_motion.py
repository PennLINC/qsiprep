"""Head movement between a fieldmap and the DWI reaches the QC table, log and report.

Registering a fieldmap aligns it with the b=0 but does not update the field, which was
measured with the head in another position. A large movement therefore has to be visible to
automated checks (``desc-image_qc.tsv``), not only in the HTML report.
"""

import shutil

import nibabel as nb
import numpy as np
import pandas as pd
import pytest

from qsiprep.tests.test_workflows_fmap2ref import _sources


def _measure(tmp_path, rotation=(0.0, 0.0, 0.0), shift=(0.0, 0.0, 0.0)):
    import SimpleITK as sitk

    from qsiprep.interfaces.itk import FieldmapMotion

    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [-40, -30, 10]
    data = np.zeros((40, 40, 40), dtype='uint8')
    data[10:30, 10:30, 10:30] = 1
    mask = tmp_path / 'mask.nii.gz'
    nb.Nifti1Image(data, affine).to_filename(mask)
    center = nb.affines.apply_affine(affine, [19.5] * 3) * [-1, -1, 1]
    transform = sitk.Euler3DTransform(center.tolist(), *np.radians(rotation).tolist(), shift)
    path = tmp_path / 'transform.txt'
    sitk.WriteTransform(transform, str(path))
    result = FieldmapMotion(transform=str(path), brain_mask=str(mask)).run(cwd=str(tmp_path))
    return result.outputs.motion


def test_no_movement(tmp_path):
    motion = _measure(tmp_path)
    assert motion['rotation_deg'] == pytest.approx(0, abs=1e-4)
    assert motion['displacement_mm'] == pytest.approx(0, abs=1e-4)
    assert motion['large_motion'] is False


@pytest.mark.parametrize(
    ('rotation', 'shift', 'large'),
    [((0, 0, 4), (0, 0, 0), False), ((0, 0, 30), (0, 0, 0), True), ((0, 0, 0), (0, 6, 8.5), True)],
)
def test_movement_is_measured_at_the_brain(tmp_path, rotation, shift, large):
    """Test that a turn about the brain is not reported as a large displacement, or vice versa."""
    motion = _measure(tmp_path, rotation, shift)
    assert motion['rotation_deg'] == pytest.approx(max(rotation), abs=1e-3)
    if not any(rotation):
        assert motion['displacement_mm'] == pytest.approx(np.linalg.norm(shift), abs=1e-3)
    assert motion['large_motion'] is large


def _series_qc(tmp_path, monkeypatch, motion=None):
    from qsiprep.interfaces import reports

    monkeypatch.setattr(reports, 'calculate_motion_summary', lambda _: {'mean_fd': [0.1]})
    raw = tmp_path / 'raw.csv'
    pd.DataFrame({'ndc': [0.9]}).to_csv(raw, index=False)
    confounds = tmp_path / 'confounds.tsv'
    confounds.touch()
    node = reports.SeriesQC(
        pre_qc=str(raw), confounds_file=str(confounds), output_file_name='sub-01_dwi'
    )
    if motion is not None:
        node.inputs.fieldmap_motion = motion
    outputs = node.run(cwd=str(tmp_path)).outputs
    return pd.read_csv(outputs.series_qc_file, sep='\t'), outputs.qc_warnings_report


SMALL = {'rotation_deg': 1.0, 'displacement_mm': 2.0, 'large_motion': False}
LARGE = {'rotation_deg': 40.0, 'displacement_mm': 1.0, 'large_motion': True}


def test_qc_table_without_a_gre_fieldmap(tmp_path, monkeypatch):
    from nipype.interfaces.base import isdefined

    table, report = _series_qc(tmp_path, monkeypatch)
    assert not [column for column in table if column.startswith('fieldmap_')]
    assert not isdefined(report)


def test_small_movement_is_recorded_without_a_warning(tmp_path, monkeypatch):
    from nipype.interfaces.base import isdefined

    table, report = _series_qc(tmp_path, monkeypatch, SMALL)
    assert table['fieldmap_rotation_deg'][0] == 1.0
    assert table['fieldmap_displacement_mm'][0] == 2.0
    assert not table['fieldmap_large_motion'][0]
    assert not isdefined(report)


def test_merged_output_reports_its_worst_group(tmp_path, monkeypatch):
    table, report = _series_qc(tmp_path, monkeypatch, [SMALL, LARGE])
    assert table['fieldmap_rotation_deg'][0] == 40.0
    assert table['fieldmap_displacement_mm'][0] == 2.0
    assert table['fieldmap_large_motion'][0]
    with open(report) as fobj:
        assert 'fieldmap_large_motion' in fobj.read()


@pytest.mark.parametrize(
    ('two_pass', 'source'),
    [
        (True, ('guard_refinement', 'out_transform')),
        (False, ('fmap2ref_reg', 'composite_transform')),
    ],
)
def test_the_transform_that_was_used_is_measured(monkeypatch, two_pass, source):
    from qsiprep.tests.test_workflows_fmap2ref import _build

    wf = _build(monkeypatch, two_pass=two_pass)
    assert _sources(wf, 'fieldmap_motion')['transform'] == source
    assert _sources(wf, 'outputnode')['fieldmap_motion'] == ('fieldmap_motion', 'motion')


def test_movement_survives_the_saved_result(tmp_path):
    """Test that a downstream node reads the same values back from the saved result."""
    import SimpleITK as sitk
    from nipype.pipeline import engine as pe
    from nipype.pipeline.engine.utils import load_resultfile

    from qsiprep.interfaces.itk import FieldmapMotion
    from qsiprep.interfaces.reports import SeriesQC

    mask = tmp_path / 'mask.nii.gz'
    nb.Nifti1Image(np.ones((4, 4, 4), dtype='uint8'), np.eye(4)).to_filename(mask)
    transform = tmp_path / 'transform.txt'
    sitk.WriteTransform(sitk.TranslationTransform(3, (0.0, 0.0, 12.0)), str(transform))
    node = pe.Node(
        FieldmapMotion(transform=str(transform), brain_mask=str(mask)),
        name='fieldmap_motion',
        base_dir=str(tmp_path),
    )
    node.run()
    saved = load_resultfile(tmp_path / 'fieldmap_motion' / 'result_fieldmap_motion.pklz')
    motion = saved.outputs.motion
    assert motion['displacement_mm'] == pytest.approx(12)
    assert motion['large_motion'] is True
    assert SeriesQC(fieldmap_motion=motion).inputs.fieldmap_motion == [motion]


@pytest.mark.parametrize('backend', ['eddy', 'diffprep', 'shoreline'])
@pytest.mark.parametrize('use', ['applied', 'drbuddi_seed'])
def test_every_backend_hands_out_the_movement(tmp_path, monkeypatch, backend, use):
    from qsiprep.tests import test_workflows_gradwarp as helpers

    monkeypatch.setenv('FSLDIR', '/tmp/fakefsl')
    configure, build = {
        'eddy': (
            helpers._cfg_gre
            if use == 'applied'
            else lambda: helpers._cfg_for_fsl(tmp_path, 'drbuddi'),
            helpers._fsl_wf,
        ),
        'diffprep': (lambda: helpers._cfg_for_diffprep(tmp_path), helpers._diffprep_wf),
        'shoreline': (lambda: helpers._cfg_for_shoreline(tmp_path), helpers._shoreline_wf),
    }[backend]
    if use == 'drbuddi_seed':
        helpers._enable_gre_seeding(monkeypatch)
    configure()
    unit = (
        helpers._phasediff_unit()
        if use == 'applied'
        else helpers._rpe_unit_with_gre_candidate(tmp_path)
    )
    wf = build(tmp_path, unit)
    name, field = _sources(wf, 'outputnode')['fieldmap_motion']
    assert field == 'outputnode.fieldmap_motion'
    inner = wf.get_node(name)
    assert any(node.name == 'fieldmap_motion' for node in inner._get_all_nodes())


# --- Reverse phase-encoded fieldmaps


def _epi_unit(tmp_path, epi_dirs=('j',)):
    """Build a ``j-`` DWI corrected with one epi fieldmap per direction in ``epi_dirs``."""
    from qsiplan.models import CorrectionMethod

    from qsiprep.tests.gradient_fixtures import write_dwi_with_gradients
    from qsiprep.tests.preproc_factory import make_preproc_unit

    dwi = write_dwi_with_gradients(tmp_path / 'sub-01_dir-AP_dwi.nii.gz')
    epis = [str(tmp_path / f'sub-01_run-{i}_epi.nii.gz') for i in range(len(epi_dirs))]
    for path in epis:
        nb.Nifti1Image(np.ones((4, 4, 4), 'float32'), np.eye(4)).to_filename(path)
    return (
        make_preproc_unit(
            [dwi],
            method=CorrectionMethod.PEPOLAR,
            pe_dirs={dwi: 'j-', **dict(zip(epis, epi_dirs, strict=True))},
            estimation_sources=[dwi, *epis],
        ),
        epis,
    )


def test_files_are_split_by_phase_encoding(tmp_path):
    from qsiprep.tests import test_workflows_gradwarp as helpers
    from qsiprep.workflows.fieldmap.pepolar import pepolar_files_by_polarity

    # The epi with the DWI's own polarity only stands in for a DWI without a b=0
    unit, epis = _epi_unit(tmp_path, ('j-', 'j'))
    assert pepolar_files_by_polarity(unit) == ([unit.dwi_files[0], epis[0]], [epis[1]])
    unit = helpers._rpe_unit(tmp_path)
    assert pepolar_files_by_polarity(unit) == ([unit.dwi_files[0]], [unit.dwi_files[1]])
    assert pepolar_files_by_polarity(helpers._phasediff_unit()) == ([], [])


def _turned_head(path, angle=0.0, shift=(0.0, 0.0, 0.0), volumes=None):
    """Write an asymmetric head, rotated about x and shifted inside a fixed grid.

    The head moves in the voxels, not in the header: FLIRT ignores the header's position.
    """
    angle = np.radians(angle)
    rotation = np.eye(3)
    rotation[1:, 1:] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    grid = np.stack(np.meshgrid(*[np.arange(64) - 31.5] * 3, indexing='ij'), -1) * 4.0
    grid = (grid - shift) @ rotation
    data = (np.linalg.norm(grid / [60, 80, 65], axis=-1) < 1).astype('float32')
    data += 2 * (np.linalg.norm((grid - [0, 30, 20]) / [25, 15, 20], axis=-1) < 1)
    data += 3 * (np.linalg.norm((grid - [20, -40, -10]) / [12, 20, 15], axis=-1) < 1)
    affine = np.diag([4.0, 4.0, 4.0, 1.0])
    affine[:3, 3] = -31.5 * 4
    if volumes:
        data = data[..., None] * np.asarray(volumes, dtype='float32')
    nb.Nifti1Image(data, affine).to_filename(path)
    return str(path)


@pytest.mark.parametrize(
    'use_flirt',
    [
        False,
        pytest.param(
            True, marks=pytest.mark.skipif(not shutil.which('flirt'), reason='needs FLIRT')
        ),
    ],
)
def test_reverse_pe_movement_is_measured(tmp_path, use_flirt):
    from qsiprep.interfaces.itk import ReversePEMotion

    moves = [(0, (0, 0, 0)), (15, (0, 0, 0)), (0, (0, 0, 20))]
    files = [
        _turned_head(tmp_path / f'sub-01_run-{i}_epi.nii.gz', *move)
        for i, move in enumerate(moves)
    ]
    dwi = _turned_head(tmp_path / 'sub-01_dwi.nii.gz')
    still, turned, shifted = (
        ReversePEMotion(forward_files=dwi, reverse_files=files, use_flirt=use_flirt)
        .run(cwd=str(tmp_path))
        .outputs.motion
    )
    assert still['rotation_deg'] < 1
    assert still['displacement_mm'] < 1
    assert not still['large_motion']
    assert turned['rotation_deg'] == pytest.approx(15, abs=1.5)
    assert turned['large_motion']
    assert shifted['displacement_mm'] == pytest.approx(20, abs=1.5)
    assert shifted['rotation_deg'] < 1
    assert shifted['large_motion']


def test_first_b0_is_taken_from_the_gradient_table(tmp_path):
    from qsiprep.interfaces.itk import _first_b0

    dwi = _turned_head(tmp_path / 'sub-01_dwi.nii.gz', volumes=(1, 10, 100))
    (tmp_path / 'sub-01_dwi.bval').write_text('1000 5 0\n')
    reference = _first_b0(_turned_head(tmp_path / 'sub-02_epi.nii.gz'), 100)
    np.testing.assert_allclose(
        _first_b0(dwi, 100).get_fdata(), reference.get_fdata() * 10, rtol=1e-3
    )


def _shell(path, bvals, **kwargs):
    """Write a series of the head with one volume per b-value."""
    out_file = _turned_head(path, volumes=[1.0] * len(bvals), **kwargs)
    bval_file = path.with_name(path.name.replace('.nii.gz', '.bval'))
    bval_file.write_text(' '.join(map(str, bvals)))
    return out_file


def test_files_without_a_b0_do_not_stop_the_measurement(tmp_path):
    """Test a scan split by shell, whose high-b files have no b=0 of their own."""
    from qsiprep.interfaces.itk import ReversePEMotion

    high_ap = _shell(tmp_path / 'sub-01_acq-b2000_dir-AP_dwi.nii.gz', [2000, 2000], angle=40)
    low_ap = _shell(tmp_path / 'sub-01_acq-b1000_dir-AP_dwi.nii.gz', [0, 1000])
    high_pa = _shell(tmp_path / 'sub-01_acq-b2000_dir-PA_dwi.nii.gz', [2000, 2000], angle=40)
    low_pa = _shell(tmp_path / 'sub-01_acq-b1000_dir-PA_dwi.nii.gz', [0, 1000])
    blank = str(tmp_path / 'sub-01_dir-PA_epi.nii.gz')
    nb.Nifti1Image(np.zeros((8, 8, 8), 'float32'), np.eye(4)).to_filename(blank)

    def measure(forward, reverse):
        node = ReversePEMotion(forward_files=forward, reverse_files=reverse)
        return node.run(cwd=str(tmp_path)).outputs.motion

    (motion,) = measure([high_ap, low_ap], [high_pa, blank, low_pa])
    assert motion['rotation_deg'] < 1
    assert measure([high_ap], [low_pa]) == []
    assert measure([low_ap], [high_pa]) == []


def test_movement_is_a_number_without_a_brain_mask(tmp_path):
    import SimpleITK as sitk

    from qsiprep.interfaces.itk import FieldmapMotion

    mask = tmp_path / 'mask.nii.gz'
    nb.Nifti1Image(np.zeros((4, 4, 4), dtype='uint8'), np.eye(4)).to_filename(mask)
    transform = tmp_path / 'transform.txt'
    sitk.WriteTransform(sitk.TranslationTransform(3, (0.0, 0.0, 12.0)), str(transform))
    node = FieldmapMotion(transform=str(transform), brain_mask=str(mask))
    motion = node.run(cwd=str(tmp_path)).outputs.motion
    assert motion['displacement_mm'] == pytest.approx(12)
    assert motion['large_motion'] is True


@pytest.mark.parametrize(
    'register',
    [
        '_register_with_dipy',
        pytest.param(
            '_register_with_flirt',
            marks=pytest.mark.skipif(not shutil.which('flirt'), reason='needs FLIRT'),
        ),
    ],
)
def test_both_registrations_map_fixed_points_to_moving_ones(tmp_path, register):
    from qsiprep.interfaces import itk

    fixed = nb.load(_turned_head(tmp_path / 'fixed.nii.gz'))
    moving = nb.load(_turned_head(tmp_path / 'moving.nii.gz', angle=20, shift=(5, 12, -8)))
    matrix = getattr(itk, register)(fixed, moving, str(tmp_path))
    angle = np.degrees(np.arctan2(matrix[2, 1], matrix[1, 1]))
    assert angle == pytest.approx(20, abs=1.5)
    np.testing.assert_allclose(matrix[:3, 3], (5, 12, -8), atol=1.5)


@pytest.mark.parametrize(('tool', 'use_flirt'), [('eddy', True), ('tortoise', False)])
def test_flirt_is_only_used_with_eddy(tmp_path, monkeypatch, tool, use_flirt):
    from qsiprep.tests import test_workflows_gradwarp as helpers
    from qsiprep.workflows.dwi.base import init_dwi_preproc_wf

    monkeypatch.setenv('FSLDIR', '/tmp/fakefsl')
    helpers._dwi_preproc_cfg(tmp_path)
    if tool == 'eddy':
        helpers._cfg_for_fsl(tmp_path, 'topup')
    else:
        helpers._cfg_for_diffprep(tmp_path)
    unit = helpers._rpe_unit(tmp_path)
    wf = init_dwi_preproc_wf(
        unit, t2w_sdc=False, output_prefix='sub-01', source_file=unit.dwi_files[0]
    )
    assert wf.get_node('reverse_pe_motion').inputs.use_flirt is use_flirt


def test_no_fieldmap_leaves_the_qc_table_alone(tmp_path, monkeypatch):
    """Test the empty list that an output without a fieldmap hands to SeriesQC."""
    table, _ = _series_qc(tmp_path, monkeypatch, [])
    assert not [column for column in table if column.startswith('fieldmap_')]
