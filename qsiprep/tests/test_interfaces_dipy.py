"""Tests for the qsiprep.interfaces.dipy module."""

import logging
import os
from types import SimpleNamespace

import nibabel as nb
import numpy as np
import pytest

from qsiprep.interfaces import dipy


@pytest.mark.parametrize(('n_volumes', 'n_misplaced'), [(10, 0), (13, 3)])
def test_patch2self_warns_about_misplaced_volumes(
    tmp_path,
    monkeypatch,
    caplog,
    n_volumes,
    n_misplaced,
):
    """A volume count that is not a multiple of 5 triggers the DIPY bug, so it is reported."""
    import dipy.denoise.patch2self as dipy_patch2self

    # The warning depends on the series length only, so the denoiser itself is skipped
    monkeypatch.setattr(dipy_patch2self, 'patch2self', lambda data, **kwargs: data)

    in_file = tmp_path / 'dwi.nii.gz'
    bval_file = tmp_path / 'dwi.bval'
    data = np.random.default_rng(0).uniform(1, 2, size=(4, 4, 4, n_volumes))
    nb.Nifti1Image(data.astype(np.float32), np.eye(4)).to_filename(in_file)
    np.savetxt(bval_file, np.array([0] + [1000] * (n_volumes - 1))[None, :], fmt='%d')

    interface = dipy.Patch2Self(in_file=str(in_file), bval_file=str(bval_file))
    with caplog.at_level(logging.WARNING, logger='nipype.interface'):
        interface._run_interface(SimpleNamespace(cwd=str(tmp_path)))

    messages = ' '.join(record.getMessage() for record in caplog.records)
    assert ('not recommended' in messages) is bool(n_misplaced)
    if n_misplaced:
        assert f'its last {n_misplaced} volume(s)' in messages


def test_patch2self(datasets, tmp_path_factory):
    """Test qsiprep.interfaces.dipy.Patch2Self."""
    tmpdir = tmp_path_factory.mktemp('test_patch2self')

    in_dir = datasets['forrest_gump']
    in_file = os.path.join(in_dir, 'sub-01/ses-forrestgump/dwi/sub-01_ses-forrestgump_dwi.nii.gz')
    bval_file = os.path.join(in_dir, 'sub-01/ses-forrestgump/dwi/sub-01_ses-forrestgump_dwi.bval')
    in_img = nb.load(in_file)

    interface = dipy.Patch2Self(
        in_file=in_file,
        bval_file=bval_file,
    )
    results = interface.run(cwd=tmpdir)

    assert os.path.isfile(results.outputs.out_file)
    denoised_img = nb.load(results.outputs.out_file)
    assert denoised_img.shape == in_img.shape

    assert os.path.isfile(results.outputs.noise_image)
    noise_img = nb.load(results.outputs.noise_image)
    assert noise_img.shape == in_img.shape[:3]
    assert noise_img.ndim == 3

    assert os.path.isfile(results.outputs.out_report)
    assert os.path.isfile(results.outputs.nmse_text)
