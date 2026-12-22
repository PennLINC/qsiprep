"""Tests for the validation of the input dataset by qsiprep.utils.bids."""

import hashlib
import json
import os
import shutil

import nibabel as nb
import numpy as np
import pytest

from qsiprep.utils import bids
from qsiprep.utils.bids import _link_participants, validate_input_dir

DWI_BVALS = (0, 1000, 1000, 2000)
# A reverse phase-encoded series with one diffusion-weighted volume
EPI_BVALS = (0, 0, 2000)


def _write_image(path, n_volumes=1):
    """Write an image whose header the validator can read."""
    shape = (2, 2, 2) if n_volumes == 1 else (2, 2, 2, n_volumes)
    img = nb.Nifti1Image(np.zeros(shape, dtype=np.int16), np.diag([2.0, 2.0, 2.0, 1.0]))
    img.header.set_xyzt_units('mm', 'sec')
    path.parent.mkdir(parents=True, exist_ok=True)
    img.to_filename(path)


def _write_series(stem, bvals, metadata):
    """Write a 4D image with its ``.bval``, ``.bvec`` and ``.json`` files."""
    _write_image(stem.with_name(f'{stem.name}.nii.gz'), n_volumes=len(bvals))
    stem.with_name(f'{stem.name}.bval').write_text(' '.join(str(b) for b in bvals) + '\n')
    bvecs = [' '.join(str(int(axis == 0 and b > 0)) for b in bvals) for axis in range(3)]
    stem.with_name(f'{stem.name}.bvec').write_text('\n'.join(bvecs) + '\n')
    stem.with_name(f'{stem.name}.json').write_text(json.dumps(metadata))


def _write_participant(root, label):
    """Write a T1w, a DWI series and a reverse phase-encoded field map with gradients."""
    sub_dir = root / f'sub-{label}'
    _write_image(sub_dir / 'anat' / f'sub-{label}_T1w.nii.gz')
    _write_series(
        sub_dir / 'dwi' / f'sub-{label}_dir-AP_dwi',
        DWI_BVALS,
        {'PhaseEncodingDirection': 'j-', 'TotalReadoutTime': 0.05},
    )
    _write_series(
        sub_dir / 'fmap' / f'sub-{label}_dir-PA_epi',
        EPI_BVALS,
        {
            'PhaseEncodingDirection': 'j',
            'TotalReadoutTime': 0.05,
            'IntendedFor': [f'dwi/sub-{label}_dir-AP_dwi.nii.gz'],
        },
    )


def _misname_dwi(root, label):
    """Add a file whose suffix is not in the BIDS specification."""
    dwi_dir = root / f'sub-{label}' / 'dwi'
    misnamed = dwi_dir / f'sub-{label}_dir-AP_diffusion.nii.gz'
    shutil.copy(dwi_dir / f'sub-{label}_dir-AP_dwi.nii.gz', misnamed)
    return misnamed


def _annex(root):
    """Replace each image with a link into ``.git/annex/objects``, as git-annex does."""
    for image in sorted(root.glob('sub-*/**/*.nii.gz')):
        data = image.read_bytes()
        checksum = hashlib.md5(data, usedforsecurity=False).hexdigest()
        key = f'MD5E-s{len(data)}--{checksum}.nii.gz'
        key_hash = hashlib.md5(key.encode(), usedforsecurity=False).hexdigest()
        annexed = root / '.git' / 'annex' / 'objects' / key_hash[:3] / key_hash[3:6] / key / key
        # Files with the same content share a key
        annexed.parent.mkdir(parents=True, exist_ok=True)
        annexed.write_bytes(data)
        image.unlink()
        image.symlink_to(os.path.relpath(annexed, image.parent))


def _files(root):
    return sorted(str(path.relative_to(root)) for path in root.rglob('*'))


@pytest.fixture
def bids_dir(tmp_path):
    """Write a valid dataset with two participants."""
    root = tmp_path / 'bids'
    root.mkdir()
    (root / 'dataset_description.json').write_text(
        json.dumps({'Name': 'Test dataset', 'BIDSVersion': '1.10.0', 'DatasetType': 'raw'})
    )
    (root / 'README').write_text('A dataset for testing.\n')
    (root / 'participants.tsv').write_text('participant_id\nsub-01\nsub-02\n')
    for label in ('01', '02'):
        _write_participant(root, label)
    return root


def test_fieldmap_gradients_pass_validation(bids_dir, capfd):
    """Test that b-values and b-vectors beside an EPI field map are valid."""
    fmap_dir = bids_dir / 'sub-01' / 'fmap'
    assert (fmap_dir / 'sub-01_dir-PA_epi.bval').exists()
    assert (fmap_dir / 'sub-01_dir-PA_epi.bvec').exists()

    validate_input_dir('local', bids_dir, None)

    assert 'NOT_INCLUDED' not in capfd.readouterr().out


def test_misnamed_file_fails_validation(bids_dir, capfd):
    """Test that a file the BIDS specification does not name stops the run."""
    misnamed = _misname_dwi(bids_dir, '01')

    with pytest.raises(RuntimeError, match='BIDS validator found errors'):
        validate_input_dir('local', bids_dir, None)

    report = capfd.readouterr().out
    assert 'NOT_INCLUDED' in report
    assert misnamed.name in report


@pytest.mark.parametrize('label', ['01', 'sub-01'])
def test_other_participants_are_not_validated(bids_dir, capfd, label):
    """Test that an error in a participant that was not requested is not reported."""
    _misname_dwi(bids_dir, '02')
    files_before = _files(bids_dir)

    validate_input_dir('local', bids_dir, [label])

    assert 'sub-02' not in capfd.readouterr().out
    assert _files(bids_dir) == files_before


@pytest.mark.parametrize('participant_label', [['02'], ['01', '02'], None])
def test_requested_participants_are_validated(bids_dir, participant_label):
    """Test that an error in a requested participant stops the run."""
    _misname_dwi(bids_dir, '02')

    with pytest.raises(RuntimeError, match='BIDS validator found errors'):
        validate_input_dir('local', bids_dir, participant_label)


def _remove_dataset_description(root):
    (root / 'dataset_description.json').unlink()


def _remove_participant_from_table(root):
    (root / 'participants.tsv').write_text('participant_id\nsub-02\n')


def _write_scans_table(root):
    (root / 'sub-01' / 'sub-01_scans.tsv').write_text(
        'filename\tacq_time\tnotes\nanat/sub-01_T1w.nii.gz\tNA\t\n'
    )


def _write_task_without_name(root):
    func_dir = root / 'sub-01' / 'func'
    _write_image(func_dir / 'sub-01_task-nback_bold.nii.gz', n_volumes=4)
    (func_dir / 'sub-01_task-nback_bold.json').write_text(json.dumps({'RepetitionTime': 1.0}))
    (func_dir / 'sub-01_task-nback_events.tsv').write_text('trial_type\ntarget\n')


@pytest.mark.parametrize(
    'change',
    [
        _remove_dataset_description,
        _remove_participant_from_table,
        _write_scans_table,
        _write_task_without_name,
    ],
)
def test_issues_that_do_not_affect_qsiprep_pass_validation(bids_dir, change):
    """Test that problems in files QSIPrep does not read do not stop the run."""
    change(bids_dir)

    validate_input_dir('local', bids_dir, ['01'])


def test_annexed_files_of_requested_participants_are_read(bids_dir, capfd):
    """Test that git-annex links still resolve when participants are requested."""
    _annex(bids_dir)

    validate_input_dir('local', bids_dir, ['01'])

    assert 'NIFTI_HEADER_UNREADABLE' not in capfd.readouterr().out


def test_link_participants(bids_dir, tmp_path):
    """Test that the validated directory leaves out only the other participants."""
    (bids_dir / '.git').mkdir()
    (bids_dir / '.bidsignore').write_text('extra/\n')
    (bids_dir / 'sub-02_notes.txt').write_text('A stray file.\n')
    view_dir = tmp_path / 'view'
    view_dir.mkdir()

    links = _link_participants(bids_dir, view_dir, {'01'})

    assert sorted(link.name for link in links) == [
        '.bidsignore',
        '.git',
        'README',
        'dataset_description.json',
        'participants.tsv',
        'sub-01',
        'sub-02_notes.txt',
    ]
    assert all(link.is_symlink() for link in links)
    assert (view_dir / 'sub-01' / 'dwi' / 'sub-01_dir-AP_dwi.bval').is_file()


@pytest.mark.parametrize('exec_env', ['local', 'docker', 'singularity', 'apptainer'])
def test_missing_participant(bids_dir, exec_env):
    """Test that a requested participant with no data stops the run."""
    with pytest.raises(RuntimeError, match='Could not find data for participant.*: 03'):
        validate_input_dir(exec_env, bids_dir, ['01', '03'])


def test_missing_validator(bids_dir, monkeypatch, capsys):
    """Test that a missing validator is reported and does not stop the run."""
    _misname_dwi(bids_dir, '01')
    monkeypatch.setattr(bids, '_find_bids_validator', lambda: None)

    validate_input_dir('local', bids_dir, ['01'])

    assert 'bids-validator-deno does not appear to be installed' in capsys.readouterr().err


def test_validator_that_does_not_finish(bids_dir, tmp_path, monkeypatch):
    """Test that a validator that stops early is not mistaken for a valid dataset."""
    broken_validator = tmp_path / 'bids-validator-deno'
    broken_validator.write_text('#!/bin/sh\nexit 3\n')
    broken_validator.chmod(0o755)
    monkeypatch.setattr(bids, '_find_bids_validator', lambda: str(broken_validator))

    with pytest.raises(RuntimeError, match='stopped with exit status 3'):
        validate_input_dir('local', bids_dir, ['01'])
