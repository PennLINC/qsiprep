"""Tests for the qsiprep.interfaces.gradients module."""

import os
import shutil

import nibabel as nb
import numpy as np
import pytest
import SimpleITK as sitk

from qsiprep.interfaces.gradients import get_fsl_motion_params, get_ras_motion_params


def test_get_ras_motion_params_no_axis_flip(tmp_path):
    """Test that RAS export recovers applied motion with correct sign on a radiological grid.

    On a grid with a negative x on the affine diagonal, the FSL/LPS conventions
    flip x; ``get_ras_motion_params`` must report the applied RAS motion with no
    flip.
    """
    # radiological reference (negative x-diagonal, det < 0)
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])
    ref_file = os.path.join(tmp_path, 'ref.nii.gz')
    nb.Nifti1Image(np.zeros((10, 10, 10), dtype=np.float32), affine=affine).to_filename(ref_file)

    conv = np.diag([-1.0, -1.0, 1.0, 1.0])  # RAS <-> LPS
    itk_file = os.path.join(tmp_path, 'xfm.mat')

    def ras_to_itk(m_ras):
        m_lps = conv @ m_ras @ conv
        aff = sitk.AffineTransform(3)
        aff.SetMatrix(m_lps[:3, :3].ravel().tolist())
        aff.SetTranslation(m_lps[:3, 3].tolist())
        sitk.WriteTransform(aff, itk_file)

    # pure +3 mm translation along RAS x -> +3, not -3
    m = np.eye(4)
    m[0, 3] = 3.0
    ras_to_itk(m)
    params = get_ras_motion_params(itk_file, ref_file)
    assert params.shape == (12,)
    np.testing.assert_allclose(params[9:12], [3.0, 0.0, 0.0], atol=1e-6)

    # pure +5 deg rotation about RAS x -> rotvec x = +5 deg, not -5
    th = np.deg2rad(5.0)
    rx = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])
    m = np.eye(4)
    m[:3, :3] = rx
    ras_to_itk(m)
    params = get_ras_motion_params(itk_file, ref_file)
    np.testing.assert_allclose(params[6:9], [th, 0.0, 0.0], atol=1e-6)


def test_get_fsl_motion_params_identity_transform(tmp_path):
    """Test end-to-end motion parameter extraction using c3d_affine_tool."""
    if shutil.which('c3d_affine_tool') is None:
        pytest.skip('c3d_affine_tool is required for this test')
    ref_file = os.path.join(tmp_path, 'ref.nii.gz')
    itk_file = os.path.join(tmp_path, 'transform0GenericAffine.mat')

    # Small reference image is enough to exercise center/offset math.
    ref_img = nb.Nifti1Image(np.zeros((5, 5, 5), dtype=np.float32), affine=np.eye(4))
    ref_img.to_filename(ref_file)

    # Write an identity ITK affine transform.
    sitk.WriteTransform(sitk.AffineTransform(3), itk_file)

    motion_params = get_fsl_motion_params(itk_file, ref_file, str(tmp_path))

    assert motion_params.shape == (12,)
    np.testing.assert_allclose(motion_params[:3], [1.0, 1.0, 1.0], atol=1e-8)  # scales
    np.testing.assert_allclose(motion_params[3:], np.zeros(9), atol=1e-8)  # shear/rot/trans


def test_compose_transforms_places_gradwarp_between_hmc_and_sdc():
    """Test that gradwarp is placed between hmc and SDC.

    TORTOISE composes motion/eddy, then gradwarp, then SDC.

    transform_order is native-to-target and reversed for ANTs, so gradwarp must
    sit immediately after hmc in the list.
    """
    from qsiprep.interfaces.gradients import ComposeTransforms

    order = ComposeTransforms._transform_order_names()
    assert order.index('gradwarp') == order.index('hmc') + 1
    assert order.index('gradwarp') < order.index('fieldwarp')


def test_compose_transforms_stage_names_match_the_runtime_lookup():
    """Test that every stage name has an entry in _run_interface's by_name dict.

    A stage present in _TRANSFORM_STAGES but missing from that dict raises
    KeyError at runtime, long after the graph is built.
    """
    import inspect

    from qsiprep.interfaces.gradients import ComposeTransforms

    source = inspect.getsource(ComposeTransforms._run_interface)
    for stage in ComposeTransforms._TRANSFORM_STAGES:
        assert f"'{stage}':" in source, stage


def _oblique_affine(axcodes):
    """Build an oblique voxel-to-RAS affine with anisotropic voxels and the given axis codes."""
    from scipy.spatial.transform import Rotation

    flips = np.array([1.0 if code in 'RAS' else -1.0 for code in axcodes])
    rotation = Rotation.from_euler('xyz', [12, -7, 20], degrees=True).as_matrix()
    affine = np.eye(4)
    affine[:3, :3] = rotation @ np.diag(flips * np.array([2.0, 2.0, 2.5]))
    affine[:3, 3] = [-30.0, 25.0, -10.0]
    return affine


def _gradients(nvols=7, seed=0):
    rng = np.random.default_rng(seed)
    bvecs = rng.normal(size=(nvols, 3))
    bvecs /= np.linalg.norm(bvecs, axis=1, keepdims=True)
    bvecs[0] = 0
    bvals = np.full(nvols, 1000)
    bvals[0] = 0
    return bvals, bvecs


def _write_series(path, affine, bvals, bvecs):
    nb.Nifti1Image(np.zeros((5, 6, 4, len(bvals)), dtype=np.float32), affine).to_filename(path)
    stem = str(path).split('.nii')[0]
    np.savetxt(f'{stem}.bval', bvals[None, :], fmt='%d')
    np.savetxt(f'{stem}.bvec', bvecs.T, fmt='%.8f')
    return str(path), f'{stem}.bval', f'{stem}.bvec'


def test_lps_grid_bvecs_unchanged():
    """Test that b-vectors along the axes of an axis-aligned LPS+ image are unchanged."""
    from qsiprep.interfaces.gradients import voxel_bvecs_to_lps_world

    _, bvecs = _gradients()
    world = voxel_bvecs_to_lps_world(bvecs, np.diag([-2.0, -2.0, 2.5, 1.0]))
    assert np.allclose(world, bvecs)


def test_lps_world_bvecs_orientation_invariant(tmp_path):
    """Test that a series stored LAS+ and the same series conformed to LPS+ agree.

    eddy's acquired b-vectors are along the axes of an LAS+ image, while every
    backend's output b-vectors come from an LPS+ one; the conversion must remove
    that difference, or the acquired panel of the sampling scheme would be
    mirrored against the preprocessed one.
    """
    from qsiprep.interfaces.gradients import BVecsToLPSWorld
    from qsiprep.interfaces.images import ConformDwi

    bvals, bvecs = _gradients()
    dwi, bval, bvec = _write_series(tmp_path / 'las.nii.gz', _oblique_affine('LAS'), bvals, bvecs)
    conform_dir = tmp_path / 'conform'
    conform_dir.mkdir()
    conformed = ConformDwi(
        dwi_file=dwi,
        bval_file=bval,
        bvec_file=bvec,
        orientation='LPS',
    ).run(cwd=str(conform_dir))
    assert nb.aff2axcodes(nb.load(conformed.outputs.dwi_file).affine) == ('L', 'P', 'S')

    results = []
    for name, (image, gradients) in {
        'las': (dwi, bvec),
        'lps': (conformed.outputs.dwi_file, conformed.outputs.bvec_file),
    }.items():
        workdir = tmp_path / name
        workdir.mkdir()
        result = BVecsToLPSWorld(dwi_file=image, bvec_file=gradients).run(cwd=str(workdir))
        results.append(np.loadtxt(result.outputs.bvec_file).T)

    assert results[0].shape == (len(bvals), 3)
    assert np.allclose(results[0], results[1], atol=1e-6)
    assert np.allclose(np.linalg.norm(results[0][1:], axis=1), 1)
    assert np.allclose(results[0][0], 0)


@pytest.mark.skipif(shutil.which('mrinfo') is None, reason='MRtrix3 mrinfo not installed')
def test_lps_world_bvecs_match_mrtrix(tmp_path):
    """Test that the conversion matches split_bvals_bvecs(deoblique=True).

    That is how every HMC backend writes its output b-vectors, so the acquired
    and the preprocessed panels of the sampling scheme are in one frame.
    """
    from qsiprep.interfaces.gradients import voxel_bvecs_to_lps_world
    from qsiprep.interfaces.images import _split_4d_to_3d, split_bvals_bvecs

    bvals, bvecs = _gradients()
    affine = _oblique_affine('LPS')
    dwi, bval, bvec = _write_series(tmp_path / 'lps.nii.gz', affine, bvals, bvecs)
    volumes = _split_4d_to_3d(dwi, str(tmp_path))
    _, bvec_files = split_bvals_bvecs(bval, bvec, volumes, True, str(tmp_path))
    mrtrix = np.vstack([np.loadtxt(path) for path in bvec_files])

    assert np.allclose(voxel_bvecs_to_lps_world(bvecs, affine), mrtrix, atol=1e-4)
