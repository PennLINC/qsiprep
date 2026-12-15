"""Head movement between a GRE fieldmap and the DWI reaches the QC table, log and report.

Registering a fieldmap aligns it with the b=0 but does not update the field, which was
measured with the head in another position. A large movement therefore has to be visible to
automated checks (``desc-image_qc.tsv``), not only in the HTML report.
"""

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
