"""Reuse of an sMRIPrep-style anatomical reference (``--derivatives``)."""

import json
import shutil
from pathlib import Path

import nibabel as nb
import numpy as np
import pytest

SMRIPREP_DESCRIPTION = {
    'Name': 'sMRIPrep output',
    'BIDSVersion': '1.9.0',
    'DatasetType': 'derivative',
    'GeneratedBy': [{'Name': 'sMRIPrep', 'Version': '0.21.0'}],
}


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('')
    return path


def _smriprep(root, prefix='sub-01', templates=('MNI152NLin2009cAsym',), mask=True):
    """Write an empty sMRIPrep-like anatomical tree for one reference."""
    root.mkdir(parents=True, exist_ok=True)
    (root / 'dataset_description.json').write_text(json.dumps(SMRIPREP_DESCRIPTION))
    subject = prefix.split('_')[0]
    anat = root / subject / 'anat'
    if '_ses-' in prefix:
        anat = root / subject / prefix.split('_')[1] / 'anat'
    _touch(anat / f'{prefix}_desc-preproc_T1w.nii.gz')
    _touch(anat / f'{prefix}_desc-preproc_T1w.json')
    _touch(anat / f'{prefix}_dseg.nii.gz')
    _touch(anat / f'{prefix}_space-MNI152NLin2009cAsym_desc-preproc_T1w.nii.gz')
    if mask:
        _touch(anat / f'{prefix}_desc-brain_mask.nii.gz')
    for template in templates:
        _touch(anat / f'{prefix}_from-T1w_to-{template}_mode-image_xfm.h5')
        _touch(anat / f'{prefix}_from-{template}_to-T1w_mode-image_xfm.h5')
    return anat


def test_collects_reference_mask_and_template_transforms(tmp_path):
    from qsiprep.utils.bids import collect_anatomical_derivatives

    anat = _smriprep(tmp_path / 'smriprep', templates=('MNI152NLin2009cAsym', 'MNIInfant+1'))
    # A forward transform without its inverse is not usable
    _touch(anat / 'sub-01_from-T1w_to-MNI152NLin6Asym_mode-image_xfm.h5')

    found = collect_anatomical_derivatives(
        {'smriprep': tmp_path / 'smriprep'},
        '01',
        anat_images=['/bids/sub-01/anat/sub-01_T1w.nii.gz'],
    )
    assert found['dataset'] == 'smriprep'
    assert found['generated_by'] == 'sMRIPrep 0.21.0'
    assert found['anat_preproc'] == str(anat / 'sub-01_desc-preproc_T1w.nii.gz')
    assert found['anat_mask'] == str(anat / 'sub-01_desc-brain_mask.nii.gz')
    assert sorted(found['transforms']) == ['MNI152NLin2009cAsym', 'MNIInfant+1']
    assert found['transforms']['MNIInfant+1'] == {
        'forward': str(anat / 'sub-01_from-T1w_to-MNIInfant+1_mode-image_xfm.h5'),
        'reverse': str(anat / 'sub-01_from-MNIInfant+1_to-T1w_mode-image_xfm.h5'),
    }
    # One input image is the reference itself
    assert len(found['template_transforms']) == 1
    assert found['template_transforms'][0].endswith('itkIdentityTransform.txt')
    # The tissue classes, and no FreeSurfer segmentation
    assert found['anat_dseg'] == str(anat / 'sub-01_dseg.nii.gz')
    assert found['anat_aseg'] is None


def _fmriprep_config(root, run, workflow, subdir='sub-01'):
    """Write fMRIPrep's run configuration with the given ``[workflow]`` settings."""
    lines = ['[workflow]'] + [f'{key} = {json.dumps(value)}' for key, value in workflow.items()]
    path = root / subdir / 'log' / run / 'fmriprep.toml'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n')
    return path


@pytest.mark.parametrize(
    ('runs', 'expected'),
    [
        ({}, None),
        ({'run1': {'subject_anatomical_reference': 'unbiased'}}, 'unbiased'),
        # Older releases record --longitudinal instead
        ({'run1': {'longitudinal': True}}, 'unbiased'),
        ({'run1': {'longitudinal': False}}, 'first-lex'),
        # The newer setting wins over the deprecated flag
        (
            {'run1': {'longitudinal': False, 'subject_anatomical_reference': 'sessionwise'}},
            'sessionwise',
        ),
        # Runs that agree, and runs that do not
        (
            {
                'run1': {'subject_anatomical_reference': 'first-lex'},
                'run2': {'subject_anatomical_reference': 'first-lex'},
            },
            'first-lex',
        ),
        (
            {
                'run1': {'subject_anatomical_reference': 'first-lex'},
                'run2': {'subject_anatomical_reference': 'unbiased'},
            },
            None,
        ),
    ],
)
def test_reads_the_anatomical_reference_setting(tmp_path, runs, expected):
    from qsiprep.utils.bids import collect_anatomical_derivatives

    _smriprep(tmp_path / 'fmriprep')
    for run, workflow in runs.items():
        _fmriprep_config(tmp_path / 'fmriprep', run, workflow)

    found = collect_anatomical_derivatives(
        {'fmriprep': tmp_path / 'fmriprep'},
        '01',
        anat_images=['/bids/sub-01/anat/sub-01_T1w.nii.gz'],
    )
    assert found['subject_anatomical_reference'] == expected


def test_reads_a_sessionwise_run_configuration(tmp_path):
    from qsiprep.utils.bids import collect_anatomical_derivatives

    _smriprep(tmp_path / 'fmriprep', prefix='sub-01_ses-1')
    _fmriprep_config(
        tmp_path / 'fmriprep',
        'run1',
        {'subject_anatomical_reference': 'sessionwise'},
        subdir='sub-01/ses-1',
    )
    found = collect_anatomical_derivatives(
        {'fmriprep': tmp_path / 'fmriprep'},
        '01',
        anat_images=['/bids/sub-01/ses-1/anat/sub-01_ses-1_T1w.nii.gz'],
        session_id='1',
    )
    assert found['subject_anatomical_reference'] == 'sessionwise'


@pytest.mark.parametrize(
    ('used', 'requested', 'session', 'warns'),
    [
        ('first-lex', 'first-lex', None, False),
        ('unbiased', 'unbiased', None, False),
        ('first-lex', 'unbiased', None, True),
        ('unbiased', 'first-lex', None, True),
        ('sessionwise', 'sessionwise', '1', False),
        ('sessionwise', 'first-lex', '1', True),
        # Not recorded: only an explicit request for an unbiased reference is flagged
        (None, 'first-lex', None, False),
        (None, 'unbiased', None, True),
        # Sessionwise only needs the reference's session entity
        (None, 'sessionwise', '1', False),
        ('first-lex', 'sessionwise', None, 'session'),
        (None, 'sessionwise', None, 'session'),
    ],
)
def test_anatomical_reference_mismatch(used, requested, session, warns):
    from qsiprep.utils.bids import anatomical_reference_mismatch

    precomputed = {
        'dataset': 'fmriprep',
        'generated_by': 'fMRIPrep 25.2.4',
        'subject_anatomical_reference': used,
        'session': session,
    }
    message = anatomical_reference_mismatch(precomputed, requested)
    if not warns:
        assert message is None
        return

    assert 'fMRIPrep 25.2.4' in message
    assert '"fmriprep"' in message
    assert requested in message
    if warns == 'session':
        assert 'no session entity' in message
    elif used is not None:
        assert f'with "{used}"' in message


def test_collects_freesurfer_aseg_not_aparcaseg(tmp_path):
    from qsiprep.utils.bids import collect_anatomical_derivatives

    anat = _smriprep(tmp_path / 'fmriprep')
    _touch(anat / 'sub-01_desc-aseg_dseg.nii.gz')
    _touch(anat / 'sub-01_desc-aparcaseg_dseg.nii.gz')
    # Not on the reference's grid
    _touch(anat / 'sub-01_space-MNI152NLin2009cAsym_dseg.nii.gz')
    _touch(anat / 'sub-01_space-MNI152NLin2009cAsym_desc-aseg_dseg.nii.gz')

    found = collect_anatomical_derivatives(
        {'fmriprep': tmp_path / 'fmriprep'},
        '01',
        anat_images=['/bids/sub-01/anat/sub-01_T1w.nii.gz'],
    )
    assert found['anat_aseg'] == str(anat / 'sub-01_desc-aseg_dseg.nii.gz')
    assert found['anat_dseg'] == str(anat / 'sub-01_dseg.nii.gz')


def test_relabel_tissue_dseg(tmp_path, monkeypatch):
    import nibabel as nb
    import numpy as np

    from qsiprep.workflows.anatomical.volume import _relabel_tissue_dseg

    # fMRIPrep: 1 GM, 2 WM, 3 CSF
    labels = np.array([0, 1, 2, 3], dtype=np.int16).reshape(4, 1, 1)
    derivatives = tmp_path / 'derivatives'
    derivatives.mkdir()
    in_file = derivatives / 'dseg.nii.gz'
    nb.Nifti1Image(labels, np.eye(4)).to_filename(in_file)

    # Written to the working directory, not into the derivatives
    work = tmp_path / 'work'
    work.mkdir()
    monkeypatch.chdir(work)
    out_file = Path(_relabel_tissue_dseg(str(in_file)))
    assert out_file.parent == work
    assert sorted(path.name for path in derivatives.iterdir()) == ['dseg.nii.gz']

    # QSIPrep: 1 CSF, 2 GM, 3 WM
    assert np.asanyarray(nb.load(out_file).dataobj).ravel().tolist() == [0, 2, 3, 1]


def test_no_reference_for_the_subject_returns_none(tmp_path):
    from qsiprep.utils.bids import collect_anatomical_derivatives

    _smriprep(tmp_path / 'smriprep')
    assert (
        collect_anatomical_derivatives(
            {'smriprep': tmp_path / 'smriprep'},
            '02',
            anat_images=['sub-02_T1w.nii.gz'],
        )
        is None
    )


def test_several_images_take_their_from_orig_transforms(tmp_path):
    from qsiprep.utils.bids import collect_anatomical_derivatives

    anat = _smriprep(tmp_path / 'smriprep')
    xfms = [
        _touch(anat / f'sub-01_ses-{ses}_run-1_from-orig_to-T1w_mode-image_xfm.txt')
        for ses in ('a', 'b')
    ]
    images = [f'/bids/sub-01/ses-{ses}/anat/sub-01_ses-{ses}_run-1_T1w.nii.gz' for ses in 'ab']

    found = collect_anatomical_derivatives({'smriprep': tmp_path / 'smriprep'}, '01', images)
    assert found['template_transforms'] == [str(x) for x in xfms]
    assert found['anat_images'] == images
    assert found['dropped_images'] == []

    # An image the derivatives have no transform for (e.g. dropped for its
    # resolution) is left out of the reference, as TemplateDimensions does
    xfms[1].unlink()
    found = collect_anatomical_derivatives({'smriprep': tmp_path / 'smriprep'}, '01', images)
    assert found['template_transforms'] == [str(xfms[0])]
    assert found['anat_images'] == images[:1]
    assert found['dropped_images'] == images[1:]

    # With several images and no transforms at all, nothing can be matched
    xfms[0].unlink()
    with pytest.raises(FileNotFoundError, match='no from-orig_to-T1w transforms'):
        collect_anatomical_derivatives({'smriprep': tmp_path / 'smriprep'}, '01', images)


def test_single_image_identity_only_without_any_transforms(tmp_path):
    from qsiprep.utils.bids import collect_anatomical_derivatives

    anat = _smriprep(tmp_path / 'smriprep')
    images = ['/bids/sub-01/anat/sub-01_acq-c_T1w.nii.gz']

    # The reference was built from other images: an identity would be wrong
    for acq in ('a', 'b'):
        _touch(anat / f'sub-01_acq-{acq}_from-orig_to-T1w_mode-image_xfm.txt')

    with pytest.raises(FileNotFoundError, match='computed from other images'):
        collect_anatomical_derivatives({'smriprep': tmp_path / 'smriprep'}, '01', images)

    # A matching transform is used as it is
    xfm = _touch(anat / 'sub-01_acq-c_from-orig_to-T1w_mode-image_xfm.txt')
    found = collect_anatomical_derivatives({'smriprep': tmp_path / 'smriprep'}, '01', images)
    assert found['template_transforms'] == [str(xfm)]


def test_reference_from_an_unprocessed_session_is_not_used(tmp_path):
    from qsiprep.utils.bids import collect_anatomical_derivatives

    root = tmp_path / 'smriprep'
    _smriprep(root, prefix='sub-01_ses-01')
    ses02 = ['/bids/sub-01/ses-02/anat/sub-01_ses-02_T1w.nii.gz']
    assert collect_anatomical_derivatives({'s': root}, '01', ses02) is None

    # The reference of a processed session stands in for a subject-level one
    ses01 = ['/bids/sub-01/ses-01/anat/sub-01_ses-01_T1w.nii.gz']
    found = collect_anatomical_derivatives({'s': root}, '01', ses01)
    assert found['session'] == '01'


def test_session_references_use_only_their_own_transforms(tmp_path):
    from qsiprep.utils.bids import collect_anatomical_derivatives

    root = tmp_path / 'smriprep'
    ses1 = _smriprep(root, prefix='sub-01_ses-1')
    ses2 = _smriprep(root, prefix='sub-01_ses-2')
    xfm = _touch(ses1 / 'sub-01_ses-1_run-1_from-orig_to-T1w_mode-image_xfm.txt')
    _touch(ses2 / 'sub-01_ses-2_run-1_from-orig_to-T1w_mode-image_xfm.txt')
    images = ['/bids/sub-01/ses-1/anat/sub-01_ses-1_run-1_T1w.nii.gz']

    found = collect_anatomical_derivatives({'s': root}, '01', images, session_id='1')
    assert found['template_transforms'] == [str(xfm)]
    assert found['dropped_images'] == []


def test_sessionwise_prefers_the_session_reference(tmp_path):
    from qsiprep.utils.bids import collect_anatomical_derivatives

    root = tmp_path / 'smriprep'
    _smriprep(root, prefix='sub-01_ses-1')
    ses2 = _smriprep(root, prefix='sub-01_ses-2')
    images = ['sub-01_ses-2_T1w.nii.gz']

    found = collect_anatomical_derivatives({'s': root}, '01', images, session_id='2')
    assert found['anat_preproc'] == str(ses2 / 'sub-01_ses-2_desc-preproc_T1w.nii.gz')

    # Without a session to pick, the references of two processed sessions are ambiguous
    both = ['sub-01_ses-1_T1w.nii.gz', *images]
    with pytest.raises(ValueError, match='more than one preprocessed T1w'):
        collect_anatomical_derivatives({'s': root}, '01', both)


def test_missing_mask_and_two_datasets_are_errors(tmp_path):
    from qsiprep.utils.bids import collect_anatomical_derivatives

    images = ['sub-01_T1w.nii.gz']
    _smriprep(tmp_path / 'nomask', mask=False)
    with pytest.raises(FileNotFoundError, match='no brain mask'):
        collect_anatomical_derivatives({'nomask': tmp_path / 'nomask'}, '01', images)

    _smriprep(tmp_path / 'a')
    _smriprep(tmp_path / 'b')
    with pytest.raises(ValueError, match='More than one derivatives dataset'):
        collect_anatomical_derivatives({'a': tmp_path / 'a', 'b': tmp_path / 'b'}, '01', images)


def test_unreadable_files_are_reported(tmp_path):
    from qsiprep.utils.bids import collect_anatomical_derivatives

    anat = _smriprep(tmp_path / 'smriprep')
    # An unfetched git-annex file is a dangling symlink
    target = anat / 'sub-01_from-T1w_to-MNI152NLin2009cAsym_mode-image_xfm.h5'
    target.unlink()
    try:
        target.symlink_to(tmp_path / 'annex-object-not-present')
    except OSError:
        pytest.skip('symlinks are not available')
    with pytest.raises(FileNotFoundError, match='datalad get'):
        collect_anatomical_derivatives({'s': tmp_path / 'smriprep'}, '01', ['sub-01_T1w.nii.gz'])


def test_parser_collects_named_and_bare_derivatives(tmp_path):
    from qsiprep.cli.parser import _build_parser

    bids = tmp_path / 'bids'
    bids.mkdir()
    (tmp_path / 'smriprep').mkdir()
    (tmp_path / 'other').mkdir()
    base = [str(bids), str(tmp_path / 'out'), 'participant']
    args = [*base, '--derivatives', f'anat={tmp_path / "smriprep"}', str(tmp_path / 'other')]
    opts = _build_parser().parse_args(args)
    assert opts.derivatives == {'anat': tmp_path / 'smriprep', 'other': tmp_path / 'other'}

    with pytest.raises(SystemExit):
        _build_parser().parse_args([*base, '--derivatives', str(tmp_path / 'missing')])


def test_assemble_composite_reverses_the_antsapplytransforms_order(tmp_path, monkeypatch):
    """The queue is the reverse of the antsApplyTransforms list, composites expanded in place."""
    import subprocess

    from qsiprep.interfaces import itk

    files = {}
    for name in ('rigid.mat', 'forward.h5', 'reverse.h5'):
        files[name] = str(_touch(tmp_path / name))

    def fake_queue(transform_file, cwd, prefix):
        stem = Path(transform_file).stem
        order = ('affine', 'warp') if stem == 'forward' else ('invwarp', 'invaffine')
        return [f'{stem}:{part}' for part in order]

    commands = []
    real_run = subprocess.run

    def fake_run(cmd, **kwargs):
        # Nipype also runs subprocesses (e.g. uname) while the interface runs
        if cmd[0] != 'CompositeTransformUtil':
            return real_run(cmd, **kwargs)
        commands.append(cmd)
        Path(cmd[2]).write_text('')
        return subprocess.CompletedProcess(cmd, 0, b'', b'')

    monkeypatch.setattr(itk, 'disassemble_transform_queue', fake_queue)
    monkeypatch.setattr(itk.subprocess, 'run', fake_run)
    monkeypatch.chdir(tmp_path)

    itk.AssembleCompositeTransform(
        transforms=[files['forward.h5'], files['rigid.mat']],
        out_file='fwd.h5',
    ).run()
    itk.AssembleCompositeTransform(
        transforms=[files['rigid.mat'], files['reverse.h5']],
        out_file='rev.h5',
    ).run()

    assert commands[0][3:] == [files['rigid.mat'], 'forward:affine', 'forward:warp']
    assert commands[1][3:] == ['reverse:invwarp', 'reverse:invaffine', files['rigid.mat']]


def _write_displacement_field(path, shape=(12, 12, 12), spacing=2.0):
    import SimpleITK as sitk

    rng = np.random.default_rng(0)
    field = rng.normal(scale=1.5, size=(*shape, 3))
    for axis in range(3):
        field = (field + np.roll(field, 1, axis=axis) + np.roll(field, -1, axis=axis)) / 3
    image = sitk.GetImageFromArray(field, isVector=True)
    image.SetSpacing((spacing,) * 3)
    image.SetOrigin((-spacing * shape[0] / 2,) * 3)
    sitk.WriteImage(image, str(path))
    return str(path)


def test_assembled_composite_matches_the_transform_list(tmp_path):
    """Resampling through the assembled composite equals resampling through the list."""
    for tool in ('antsApplyTransforms', 'CompositeTransformUtil'):
        if shutil.which(tool) is None:
            pytest.skip(f'{tool} required for this test')

    import subprocess

    import SimpleITK as sitk
    from nipype.interfaces import ants

    from qsiprep.interfaces.itk import AssembleCompositeTransform

    # A precomputed registration in sMRIPrep's layout: an affine, then a warp
    affine = sitk.AffineTransform(3)
    affine.SetMatrix((1.05, 0.04, 0.0, -0.03, 0.97, 0.02, 0.0, 0.01, 1.02))
    affine.SetTranslation((2.0, -1.0, 1.5))
    sitk.WriteTransform(affine, str(tmp_path / 'affine.mat'))
    warp = _write_displacement_field(tmp_path / 'warp.nii.gz')
    registration = str(tmp_path / 'registration.h5')
    subprocess.run(
        ['CompositeTransformUtil', '--assemble', registration, str(tmp_path / 'affine.mat'), warp],
        check=True,
    )

    # The AC-PC rigid
    euler = sitk.Euler3DTransform((1.0, -2.0, 3.0), 0.12, -0.08, 0.2, (3.0, -4.0, 5.0))
    sitk.WriteTransform(euler, str(tmp_path / 'rigid.mat'))

    data = np.zeros((20, 20, 20), dtype=np.float32)
    data[5:14, 7:12, 4:16] = 1.0
    data[8:10, 3:17, 9:11] = 2.0
    image = str(tmp_path / 'image.nii.gz')
    nb.Nifti1Image(data, np.diag([1.5, 1.5, 1.5, 1.0])).to_filename(image)

    def resample(transforms, name):
        out = str(tmp_path / f'{name}.nii.gz')
        ants.ApplyTransforms(
            input_image=image,
            reference_image=image,
            transforms=transforms,
            interpolation='Linear',
            output_image=out,
        ).run()
        return nb.load(out).get_fdata()

    forward = [registration, str(tmp_path / 'rigid.mat')]
    for name, chain in {
        'forward': forward,
        'reverse': [str(tmp_path / 'rigid.mat'), registration],
    }.items():
        workdir = tmp_path / name
        workdir.mkdir()
        result = AssembleCompositeTransform(transforms=chain).run(cwd=str(workdir))
        expected = resample(chain, f'{name}_list')
        assembled = resample([result.outputs.out_file], f'{name}_assembled')
        assert np.abs(expected).sum() > 0
        np.testing.assert_allclose(assembled, expected, atol=1e-4)

    # Appending the rigid instead of prepending it is detectably different, so the
    # comparison above discriminates
    wrong = str(tmp_path / 'wrong.h5')
    subprocess.run(
        [
            'CompositeTransformUtil',
            '--assemble',
            wrong,
            str(tmp_path / 'affine.mat'),
            warp,
            str(tmp_path / 'rigid.mat'),
        ],
        check=True,
    )
    assert np.abs(resample([wrong], 'wrong') - resample(forward, 'forward_again')).max() > 0.1


# Workflow construction


def _config(output_spaces):
    from qsiprep import config

    config.execution.sloppy = False
    config.execution.output_dir = Path('/tmp/qsiprep_test_out')
    config.workflow.output_spaces = output_spaces
    config.nipype.omp_nthreads = 1
    config.workflow.anat_modality = 'T1w'
    config.workflow.anat_biascorrect = 'n4'
    config.workflow.subject_anatomical_reference = 'first-lex'
    config.workflow.force_nocsf_synthstrip = False
    config.workflow.sdc_anat_reference = 'none'
    return config


def _precomputed(templates, anat_aseg=None, anat_dseg=None):
    return {
        'dataset': 'smriprep',
        'generated_by': 'sMRIPrep 0.21.0',
        'anat_preproc': '/d/sub-01_desc-preproc_T1w.nii.gz',
        'anat_mask': '/d/sub-01_desc-brain_mask.nii.gz',
        'anat_aseg': anat_aseg,
        'anat_dseg': anat_dseg,
        'template_transforms': ['/d/identity.txt'],
        'transforms': {
            t: {'forward': f'/d/to-{t}.h5', 'reverse': f'/d/from-{t}.h5'} for t in templates
        },
    }


def _build(output_spaces, templates, name, anat_aseg=None, anat_dseg=None):
    from qsiprep.utils.spaces import parse_output_spaces, select_acpc_anchor
    from qsiprep.workflows.anatomical.volume import init_anat_preproc_wf

    config = _config(output_spaces)
    specs = parse_output_spaces(config.workflow.output_spaces)
    return init_anat_preproc_wf(
        num_anat_images=1,
        num_additional_t2ws=0,
        has_rois=False,
        output_spaces=specs,
        acpc_anchor=select_acpc_anchor(specs),
        precomputed=_precomputed(templates, anat_aseg=anat_aseg, anat_dseg=anat_dseg),
        name=name,
    )


def test_precomputed_anchor_skips_merge_skullstrip_and_registration():
    wf = _build(
        ['acpc:res-2mm', 'MNI152NLin2009cAsym'],
        ['MNI152NLin2009cAsym'],
        'precomputed_anchor',
    )
    assert wf.get_node('anat_template_wf') is None
    assert wf.get_node('synthstrip_anat_wf') is None
    assert wf.get_node('precomputed_anat_wf') is not None
    # Still segmented with SynthSeg
    assert wf.get_node('synthseg_wf') is not None

    norm = wf.get_node('anat_normalization_wf')
    assert norm.get_node('acpc_reg') is None
    assert norm.get_node('anat_nlin_normalization') is None
    assert norm.get_node('disassemble_transform') is not None
    assert norm.get_node('compose_forward') is not None
    files = norm.get_node('precomputed_files')
    assert files.inputs.forward == '/d/to-MNI152NLin2009cAsym.h5'
    assert files.inputs.reverse == '/d/from-MNI152NLin2009cAsym.h5'
    assert 'sMRIPrep 0.21.0' in wf.__desc__
    assert 'SynthStrip' not in wf.__postdesc__


def test_precomputed_segmentation_replaces_synthseg():
    wf = _build(
        ['acpc:res-2mm', 'MNI152NLin2009cAsym'],
        ['MNI152NLin2009cAsym'],
        'precomputed_aseg',
        anat_aseg='/d/sub-01_desc-aseg_dseg.nii.gz',
        anat_dseg='/d/sub-01_dseg.nii.gz',
    )
    assert wf.get_node('synthseg_wf') is None
    precomputed = wf.get_node('precomputed_anat_wf')
    files = precomputed.get_node('precomputed_files')
    assert files.inputs.anat_aseg == '/d/sub-01_desc-aseg_dseg.nii.gz'
    assert files.inputs.anat_dseg == '/d/sub-01_dseg.nii.gz'
    # The aseg and the tissue classes are resampled; the dseg is not rebuilt from the aseg
    targets = {dst.name for dst in wf._graph.successors(precomputed)}
    assert {
        'rigid_acpc_resample_aseg',
        'written_acpc_aseg',
        'rigid_acpc_resample_dseg',
        'written_acpc_dseg',
    } <= targets
    assert wf.get_node('acpc_aseg_to_dseg') is None
    # Nothing needs the padded reference
    assert wf.get_node('dl_prep_wf') is None
    assert 'SynthSeg' not in wf.__postdesc__


def test_precomputed_dseg_with_synthseg_aseg():
    wf = _build(
        ['acpc:res-2mm', 'MNI152NLin2009cAsym'],
        ['MNI152NLin2009cAsym'],
        'precomputed_dseg_only',
        anat_dseg='/d/sub-01_dseg.nii.gz',
    )
    # SynthSeg still makes the aseg, but the dseg comes from the derivatives
    assert wf.get_node('synthseg_wf') is not None
    assert wf.get_node('acpc_aseg_to_dseg') is None
    assert wf.get_node('rigid_acpc_resample_dseg') is not None


def test_template_without_precomputed_transform_is_registered():
    wf = _build(
        ['acpc:res-2mm', 'MNI152NLin2009cAsym', 'MNI152NLin6Asym'],
        ['MNI152NLin6Asym'],
        'precomputed_partial',
    )
    # The anchor is registered here, from the precomputed reference
    into_reg = wf.get_node('anat_normalization_wf')
    assert into_reg.get_node('acpc_reg') is not None
    assert into_reg.get_node('anat_nlin_normalization') is not None
    sources = {src.name for src in wf._graph.predecessors(into_reg)}
    assert 'precomputed_anat_wf' in sources

    # The covered template chains its transforms after the anchor's AC-PC transform
    other = wf.get_node('anat_normalization_MNI152NLin6Asym_wf')
    assert other.get_node('disassemble_transform') is None
    assert other.get_node('compose_forward') is not None
    edges = wf._graph.get_edge_data(into_reg, other)['connect']
    assert ('outputnode.to_template_rigid_transform', 'inputnode.acpc_transform') in edges
    assert ('outputnode.from_template_rigid_transform', 'inputnode.acpc_inv_transform') in edges


def test_precomputed_requires_t1w_modality():
    from qsiprep import config

    config.workflow.anat_modality = 'T2w'
    try:
        from qsiprep.utils.spaces import parse_output_spaces, select_acpc_anchor
        from qsiprep.workflows.anatomical.volume import init_anat_preproc_wf

        specs = parse_output_spaces(['acpc:res-2mm'])
        with pytest.raises(ValueError, match='--anat-modality T1w'):
            init_anat_preproc_wf(
                num_anat_images=1,
                num_additional_t2ws=0,
                has_rois=False,
                output_spaces=specs,
                acpc_anchor=select_acpc_anchor(specs),
                precomputed=_precomputed([]),
            )
    finally:
        config.workflow.anat_modality = 'T1w'


def test_precomputed_anchor_without_template_output_space():
    # Only the AC-PC transform is needed, but the parent still connects the
    # normalization workflow's inputs
    wf = _build(['acpc:res-2mm'], ['MNI152NLin2009cAsym'], 'precomputed_acpc_only')
    norm = wf.get_node('anat_normalization_wf')
    assert norm.get_node('inputnode') is not None
    assert norm.get_node('compose_forward') is None
    assert norm.get_node('disassemble_transform').inputs.single_affine is True


def test_precomputed_valid_list_is_the_matched_images():
    from qsiprep.workflows.anatomical.volume import init_precomputed_anat_wf

    precomputed = _precomputed([])
    precomputed['anat_images'] = ['/bids/sub-01/anat/sub-01_run-1_T1w.nii.gz']
    wf = init_precomputed_anat_wf(precomputed)
    assert wf.get_node('outputnode').inputs.valid_list == precomputed['anat_images']
    # The raw images are still accepted, like init_anat_template_wf's
    assert wf.get_node('inputnode') is not None


@pytest.mark.parametrize(('affines', 'fails'), [(1, False), (2, True)])
def test_disassemble_requires_a_single_affine(tmp_path, monkeypatch, affines, fails):
    import subprocess

    from qsiprep.interfaces import itk

    class _Proc:
        returncode = 0

        def __init__(self, cmd, cwd, **kwargs):
            for index in range(affines):
                (Path(cwd) / f'{index:02d}_disassemble_AffineTransform.mat').write_text('')

            (
                Path(cwd) / f'{affines:02d}_disassemble_DisplacementFieldTransform.nii.gz'
            ).write_text('')

        def communicate(self):
            return b'', b''

    monkeypatch.setattr(subprocess, 'Popen', _Proc)
    if fails:
        with pytest.raises(ValueError, match='2 affine transforms'):
            itk.disassemble_transform('in.h5', str(tmp_path), single_affine=True)
        return

    parts = itk.disassemble_transform('in.h5', str(tmp_path), single_affine=True)
    assert [Path(part).name for part in parts] == [
        '00_disassemble_AffineTransform.mat',
        '01_disassemble_DisplacementFieldTransform.nii.gz',
    ]
