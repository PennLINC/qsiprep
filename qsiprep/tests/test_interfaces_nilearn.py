"""Tests for the qsiprep.interfaces.nilearn module."""

import nibabel as nb
import numpy as np
import pytest

from qsiprep.interfaces.nilearn import (
    MaskWithinDWIFieldOfView,
    Merge,
    _grid_info,
    concat_imgs_on_first_grid,
)

# The PE+ affine from a reported raw_rpe_concat crash, and the PE- affine, which differs
# from it only by float round-off in two rotation entries (largest difference 5.4e-8).
REF_AFFINE = np.array(
    [
        [-1.69622529e00, 1.12663135e-01, 1.12777678e-02, 1.17360825e02],
        [1.13213494e-01, 1.69011879e00, 1.43811643e-01, -1.21094513e02],
        [1.68148463e-03, -1.44243374e-01, 1.69386888e00, -4.14808731e01],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
ROUNDED_AFFINE = REF_AFFINE.copy()
ROUNDED_AFFINE[0, 2] = 1.12778209e-02
ROUNDED_AFFINE[2, 0] = 1.68153888e-03

# Origin jitter that qsiplan still calls 'match' (its bound is 0.05 mm)
JITTERED_AFFINE = REF_AFFINE.copy()
JITTERED_AFFINE[0, 3] += 0.03

SHIFTED_AFFINE = REF_AFFINE.copy()
SHIFTED_AFFINE[0, 3] += 1.0

_ANGLE = np.deg2rad(2.0)
ROTATED_AFFINE = REF_AFFINE.copy()
ROTATED_AFFINE[:3, :3] = (
    np.array(
        [
            [np.cos(_ANGLE), -np.sin(_ANGLE), 0.0],
            [np.sin(_ANGLE), np.cos(_ANGLE), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    @ REF_AFFINE[:3, :3]
)

SHAPE = (6, 6, 4)


def _write(path, affine, n_volumes, value, shape=SHAPE):
    data = np.full((*shape, n_volumes), value, dtype=np.float32)
    nb.Nifti1Image(data, affine).to_filename(path)
    return str(path)


def _relation(first, second):
    return _grid_info(nb.load(first)).compare(_grid_info(nb.load(second)))


def test_rounding_affines_fail_nilearn_tolerance():
    """Test that the reported affines are a pair np.allclose rejects."""
    assert not np.allclose(REF_AFFINE, ROUNDED_AFFINE)


@pytest.mark.parametrize(
    ('affine', 'relation'),
    [
        (ROUNDED_AFFINE, 'match'),
        (JITTERED_AFFINE, 'match'),
        (SHIFTED_AFFINE, 'shifted'),
        (ROTATED_AFFINE, 'oblique'),
    ],
    ids=['rounding', 'jitter', 'shifted', 'oblique'],
)
def test_merge_stacks_without_resampling(tmp_path, affine, relation):
    """Test that every series the plan allows on the first grid is stacked as is.

    Each takes the first series' affine and none is interpolated, so a field-of-view
    offset (shifted, or oblique under --ignore fov) is left to head-motion correction.
    """
    plus = _write(tmp_path / 'plus.nii.gz', REF_AFFINE, 2, 1.0)
    minus = _write(tmp_path / 'minus.nii.gz', affine, 3, 2.0)
    assert _relation(plus, minus) == relation
    # Still a mismatch for nilearn after the float32 round trip through the header
    assert not np.allclose(nb.load(plus).affine, nb.load(minus).affine)

    result = Merge(in_files=[plus, minus]).run(cwd=str(tmp_path))

    merged = nb.load(result.outputs.out_file)
    assert merged.shape == (*SHAPE, 5)
    np.testing.assert_allclose(merged.affine, nb.load(plus).affine)
    data = merged.get_fdata()
    np.testing.assert_array_equal(data[..., :2], 1.0)
    np.testing.assert_array_equal(data[..., 2:], 2.0)


def test_merge_rejects_a_different_voxel_grid(tmp_path):
    """Test that series on different matrices are an error, as they are when planning."""
    plus = _write(tmp_path / 'plus.nii.gz', REF_AFFINE, 2, 1.0)
    minus = _write(tmp_path / 'minus.nii.gz', REF_AFFINE, 2, 2.0, shape=(6, 6, 5))
    assert _relation(plus, minus) == 'grid'

    with pytest.raises(ValueError, match='minus.nii.gz .* cannot be stacked'):
        Merge(in_files=[plus, minus]).run(cwd=str(tmp_path))


def test_concat_names_in_memory_images():
    """Test that in-memory images (as MergeDWIs passes) are named by position."""
    first = nb.Nifti1Image(np.zeros((*SHAPE, 1), dtype=np.float32), REF_AFFINE)
    second = nb.Nifti1Image(np.zeros((6, 6, 5, 1), dtype=np.float32), REF_AFFINE)

    with pytest.raises(ValueError, match=r'image #1 .* grid of image #0'):
        concat_imgs_on_first_grid([first, second])


def test_merge_writes_the_requested_dtype(tmp_path):
    """Test that a float64 input does not make the merged series float64.

    nilearn copies the first input's header, whose dtype nibabel then writes with.
    """
    files = []
    for index in range(2):
        path = tmp_path / f'vol{index}.nii.gz'
        nb.Nifti1Image(np.full((*SHAPE, 1), 1.5, dtype='float64'), REF_AFFINE).to_filename(path)
        files.append(str(path))

    result = Merge(in_files=files).run(cwd=str(tmp_path))

    merged = nb.load(result.outputs.out_file)
    assert merged.get_data_dtype() == np.float32
    np.testing.assert_array_equal(merged.get_fdata(), 1.5)


def _write_mask_and_b0(tmp_path, mask_data, b0_data):
    mask_file = tmp_path / 'mask.nii.gz'
    b0_file = tmp_path / 'b0.nii.gz'
    nb.Nifti1Image(mask_data.astype(np.uint8), np.eye(4)).to_filename(mask_file)
    nb.Nifti1Image(b0_data.astype(np.float32), np.eye(4)).to_filename(b0_file)
    return str(mask_file), str(b0_file)


def _refine(tmp_path, mask_data, b0_data, **kwargs):
    mask_file, b0_file = _write_mask_and_b0(tmp_path, mask_data, b0_data)
    result = MaskWithinDWIFieldOfView(in_mask=mask_file, b0_image=b0_file, **kwargs).run(
        cwd=str(tmp_path),
    )
    out_img = nb.load(result.outputs.out_mask)
    assert out_img.get_data_dtype() == np.uint8
    return np.asanyarray(out_img.dataobj)


def test_mask_within_fov_removes_voxels_without_b0_signal(tmp_path):
    """Test that mask voxels outside the field of view (b=0 of zero) are removed.

    This is the SynthStrip leak from #1072: brain predicted below the lowest
    acquired slice, where AMICO later divides by a zero b=0.
    """
    mask = np.zeros((4, 4, 4), dtype=bool)
    mask[1:3, 1:3, :] = True
    b0 = np.full((4, 4, 4), 1000.0)
    b0[:, :, 0] = 0.0  # slice outside the acquired field of view

    refined = _refine(tmp_path, mask, b0)

    assert not refined[:, :, 0].any()
    np.testing.assert_array_equal(refined[:, :, 1:], mask[:, :, 1:])


def test_mask_within_fov_applies_the_b0_threshold(tmp_path):
    """Test that voxels at or below b0_threshold are removed and low signal is kept."""
    mask = np.zeros((4, 4, 4), dtype=bool)
    mask[1:3, 1:3, 1:3] = True
    b0 = np.full((4, 4, 4), 1000.0)
    b0[1, 1, 1] = 1e-7  # below the default 1e-6
    b0[2, 2, 2] = 0.5  # low, but above the default

    refined = _refine(tmp_path, mask, b0)

    assert refined[1, 1, 1] == 0
    assert refined[2, 2, 2] == 1
    assert refined.sum() == mask.sum() - 1

    refined = _refine(tmp_path, mask, b0, b0_threshold=1.0)

    assert refined[1, 1, 1] == 0
    assert refined[2, 2, 2] == 0
    assert refined.sum() == mask.sum() - 2


def test_mask_within_fov_removes_nonfinite_and_negative_b0(tmp_path):
    """Test that NaN and negative b=0 voxels are removed and outside voxels stay out."""
    mask = np.zeros((4, 4, 4), dtype=bool)
    mask[1:3, 1:3, 1:3] = True
    b0 = np.full((4, 4, 4), 1000.0)
    b0[1, 1, 1] = np.nan
    b0[2, 2, 2] = -20.0

    refined = _refine(tmp_path, mask, b0)

    assert refined[1, 1, 1] == 0
    assert refined[2, 2, 2] == 0
    assert refined.sum() == mask.sum() - 2
    assert not refined[~mask].any()


def test_mask_within_fov_averages_4d_b0(tmp_path):
    """Test that a 4D b=0 image is averaged over volumes."""
    mask = np.zeros((2, 2, 2), dtype=bool)
    mask[0, 0, :] = True
    b0 = np.zeros((2, 2, 2, 2))
    b0[0, 0, 0, :] = [100.0, 120.0]
    b0[0, 0, 1, :] = [0.0, 0.0]

    refined = _refine(tmp_path, mask, b0)

    assert refined[0, 0, 0] == 1
    assert refined[0, 0, 1] == 0


@pytest.mark.parametrize(
    ('shape', 'affine'),
    [
        ((4, 4, 4), np.eye(4)),  # different shape
        (
            (3, 3, 3),
            np.array(
                [
                    [1.0, 0.0, 0.0, 2.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            ),
        ),  # shifted origin
        ((3, 3, 3), np.diag([2.0, 2.0, 2.0, 1.0])),  # different voxel size
    ],
)
def test_mask_within_fov_rejects_a_different_grid(tmp_path, shape, affine):
    """Test that a b=0 image on a different voxel grid from the mask is an error.

    Same-shaped images with different affines would otherwise be intersected
    voxel for voxel at different physical locations.
    """
    mask_file, _ = _write_mask_and_b0(tmp_path, np.ones((3, 3, 3)), np.ones((3, 3, 3)))
    b0_file = tmp_path / 'b0_other.nii.gz'
    nb.Nifti1Image(np.ones(shape, dtype=np.float32), affine).to_filename(b0_file)

    with pytest.raises(ValueError, match='same voxel grid'):
        MaskWithinDWIFieldOfView(in_mask=mask_file, b0_image=str(b0_file)).run(
            cwd=str(tmp_path),
        )


def test_mask_within_fov_accepts_affine_round_off(tmp_path):
    """Test that float round-off in the affine, as ANTs writes it, is not a mismatch."""
    mask_file, _ = _write_mask_and_b0(tmp_path, np.ones((3, 3, 3)), np.ones((3, 3, 3)))
    affine = np.eye(4)
    affine[0, 3] += 1e-5
    b0_file = tmp_path / 'b0_roundoff.nii.gz'
    nb.Nifti1Image(np.full((3, 3, 3), 100.0, dtype=np.float32), affine).to_filename(b0_file)

    result = MaskWithinDWIFieldOfView(in_mask=mask_file, b0_image=str(b0_file)).run(
        cwd=str(tmp_path),
    )

    assert np.asanyarray(nb.load(result.outputs.out_mask).dataobj).all()


def test_dwi_reference_mask_comes_from_fov_refinement():
    """Test that init_dwi_reference_wf's mask and report use the refined mask."""
    from qsiprep import config
    from qsiprep.workflows.dwi.util import init_dwi_reference_wf

    config.execution.sloppy = False
    config.nipype.omp_nthreads = 1
    wf = init_dwi_reference_wf(gen_report=True, source_file='/data/sub-01_dwi.nii.gz')

    def sources(dest_name, field):
        dest = wf.get_node(dest_name)
        return [
            (src.name, src_field)
            for src, _, data in wf._graph.in_edges(dest, data=True)
            for src_field, dest_field in data['connect']
            if dest_field == field
        ]

    assert sources('outputnode', 'dwi_mask') == [('mask_to_fov', 'out_mask')]
    assert sources('b0ref_reportlet', 'wm_seg') == [('mask_to_fov', 'out_mask')]
    assert sources('mask_to_fov', 'in_mask') == [('synthstrip_wf', 'outputnode.brain_mask')]
    assert sources('mask_to_fov', 'b0_image') == [('inputnode', 'b0_template')]
