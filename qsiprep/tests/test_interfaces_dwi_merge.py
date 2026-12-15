"""Tests for the acquired b-vectors that qsiprep.interfaces.dwi_merge carries for reports."""

import nibabel as nb
import numpy as np

from qsiprep.interfaces.dwi_merge import MergeDWIs, acquired_for_pairs, find_image_pairs


def test_average_pairs_acquired_bvecs(tmp_path):
    """Test that each averaged volume gets the acquired b-vector of its own pair.

    The two polarities are interleaved, so the pairs' first members are not the
    first half of the volumes.
    """
    bvals = np.array([1000.0, 1000.0, 2000.0, 2000.0])
    original = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 0]], dtype=float)
    pairs, _ = find_image_pairs(original, bvals, [1, 2, 1, 2])

    acquired = np.array([[1, 0.99, 0, 0.01], [0, 0.01, 1, 0.99], [0, 0, 0, 0]])
    acquired_file = tmp_path / 'acquired.bvec'
    np.savetxt(acquired_file, acquired)
    sources = ['dir-AP_dwi.nii.gz', 'dir-PA_dwi.nii.gz'] * 2

    vectors, images = acquired_for_pairs([str(acquired_file)], sources, pairs)

    assert np.array_equal(vectors, acquired[:, [0, 2]])
    assert images == ['dir-AP_dwi.nii.gz', 'dir-AP_dwi.nii.gz']


def test_concat_acquired_bvecs(tmp_path):
    """Test that concatenated series keep one acquired b-vector and source per volume."""
    dwi_files, bval_files, bvec_files, acquired_files, sources = [], [], [], [], []
    rng = np.random.default_rng(0)
    for name, nvols in (('dir-AP', 3), ('dir-PA', 2)):
        dwi = tmp_path / f'{name}_dwi.nii.gz'
        nb.Nifti1Image(
            rng.uniform(1, 2, size=(3, 3, 3, nvols)).astype(np.float32),
            np.eye(4),
        ).to_filename(dwi)
        bvals = np.array([0] + [1000] * (nvols - 1))
        np.savetxt(tmp_path / f'{name}.bval', bvals[None], fmt='%d')
        np.savetxt(tmp_path / f'{name}.bvec', np.zeros((3, nvols)))
        np.savetxt(tmp_path / f'{name}_acquired.bvec', rng.normal(size=(3, nvols)))
        dwi_files.append(str(dwi))
        bval_files.append(str(tmp_path / f'{name}.bval'))
        bvec_files.append(str(tmp_path / f'{name}.bvec'))
        acquired_files.append(str(tmp_path / f'{name}_acquired.bvec'))
        sources += [f'{name}_source.nii.gz'] * nvols

    workdir = tmp_path / 'merge'
    workdir.mkdir()
    result = MergeDWIs(
        dwi_files=dwi_files,
        bids_dwi_files=sources,
        bval_files=bval_files,
        bvec_files=bvec_files,
        acquired_bvec_files=acquired_files,
        harmonize_b0_intensities=False,
    ).run(cwd=str(workdir))

    expected = np.column_stack([np.loadtxt(path) for path in acquired_files])
    assert np.allclose(np.loadtxt(result.outputs.acquired_bvec), expected)
    assert result.outputs.acquired_original_images == sources
    assert nb.load(result.outputs.out_dwi).shape[3] == expected.shape[1]
