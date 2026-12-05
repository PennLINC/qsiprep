"""Tests for the TORTOISE DIFFPREP HMC + SDC backend.

Pure-Python behaviour -- command-line construction, Okan transform parsing and
workflow wiring -- is tested unconditionally.

Tests that exercise the real TORTOISE binaries are guarded with
``shutil.which`` and skip when those binaries are absent. They are *not*
permanently offline: CircleCI's ``unit_tests`` job runs pytest inside the
``pennlinc/qsiprep:test`` image, which ships the TORTOISE tools, so these
assertions run for real in CI. Full end-to-end runs of the backend live in
``test_cli.py`` behind the ``diffprep``/``diffprep_drbuddi`` integration markers.
"""

import os
import shutil

import numpy as np
import pytest
from nipype.interfaces.base import isdefined


def _require(*binaries):
    """Skip unless every named TORTOISE binary is on PATH."""
    missing = [b for b in binaries if shutil.which(b) is None]
    if missing:
        pytest.skip(f'{", ".join(missing)} required for this test')


def _write_dummy_nii(path, nvols=6):
    import nibabel as nb

    img = nb.Nifti1Image(np.zeros((4, 4, 4, nvols), dtype='float32'), np.eye(4))
    img.to_filename(str(path))


def _write_fsl_gradients(tmp_path, bvals, bvecs, stem='grad'):
    """Write FSL-style .bval/.bvec files and return their paths."""
    bval_file = tmp_path / f'{stem}.bval'
    bvec_file = tmp_path / f'{stem}.bvec'
    bval_file.write_text(' '.join(str(b) for b in bvals) + '\n')
    bvec_file.write_text('\n'.join(' '.join(f'{v:.8f}' for v in row) for row in bvecs) + '\n')
    return bval_file, bvec_file


def _diffprep_siblings(tmp_path):
    dwi = tmp_path / 'dwi.nii'
    _write_dummy_nii(dwi)
    (tmp_path / 'dwi.bmtxt').write_text('0 0 0 0 0 0\n1000 0 0 0 0 0\n')
    (tmp_path / 'dwi.json').write_text('{"PhaseEncodingDirection": "j"}')
    return dwi, tmp_path / 'dwi.bmtxt', tmp_path / 'dwi.json'


def test_diffprep_motion_mode_loads_the_rigid_settings(tmp_path):
    """TORTOISE has no motion.mec; "-c motion" silently runs quadratic correction."""
    from qsiprep.interfaces.tortoise import DIFFPREP

    dwi, bmtxt, json_file = _diffprep_siblings(tmp_path)
    cmd = DIFFPREP(
        dwi_file=str(dwi),
        bmtxt_file=str(bmtxt),
        json_file=str(json_file),
        correction_mode='motion',
    ).cmdline
    assert '-c rigid' in cmd
    assert '-c motion' not in cmd


def test_diffprep_cmdline_off(tmp_path):
    """Test the DIFFPREP command line.

    DIFFPREP drives TORTOISEProcess from --step import with all extra stages
    (including EPI) disabled.
    """
    from qsiprep.interfaces.tortoise import DIFFPREP

    dwi, bmtxt, json_file = _diffprep_siblings(tmp_path)
    iface = DIFFPREP(
        dwi_file=str(dwi),
        bmtxt_file=str(bmtxt),
        json_file=str(json_file),
        correction_mode='quadratic',
    )
    cmd = iface.cmdline
    assert cmd.startswith('TORTOISEProcess')
    assert '-u ' in cmd
    assert str(dwi) in cmd
    assert '-c quadratic' in cmd
    assert '--step import' in cmd
    assert '--denoising off' in cmd
    assert '--gibbs 0' in cmd
    assert '--drift off' in cmd
    assert '--epi off' in cmd
    # The bmtxt/json siblings are found by stem, never passed as argstrs.
    assert 'dwi.bmtxt' not in cmd
    assert 'dwi.json' not in cmd


def test_tortoise_use_cuda_swaps_the_binary(tmp_path):
    """Test that use_cuda swaps in the CUDA build of the binary.

    use_cuda picks the <cmd>_cuda build, mirroring ExtendedEddy._use_cuda.

    TORTOISE ships fixed ``_cuda`` suffixes, so unlike FSL (eddy_cuda11.0) no
    PATH scan is needed. Default must stay on CPU.
    """
    from qsiprep.interfaces.tortoise import DIFFPREP, DRBUDDI

    dwi, bmtxt, json_file = _diffprep_siblings(tmp_path)
    common = {'dwi_file': str(dwi), 'bmtxt_file': str(bmtxt), 'json_file': str(json_file)}

    assert DIFFPREP(**common).cmd == 'TORTOISEProcess'
    assert DIFFPREP(use_cuda=False, **common).cmd == 'TORTOISEProcess'
    assert DIFFPREP(use_cuda=True, **common).cmd == 'TORTOISEProcess_cuda'

    assert DRBUDDI().cmd == 'DRBUDDI'
    assert DRBUDDI(use_cuda=False).cmd == 'DRBUDDI'
    assert DRBUDDI(use_cuda=True).cmd == 'DRBUDDI_cuda'


def test_use_cuda_is_not_passed_on_the_command_line(tmp_path):
    """Test that use_cuda is not passed on the command line.

    use_cuda selects the executable; it is not a TORTOISEProcess flag.
    """
    from qsiprep.interfaces.tortoise import DIFFPREP

    dwi, bmtxt, json_file = _diffprep_siblings(tmp_path)
    cmd = DIFFPREP(
        dwi_file=str(dwi),
        bmtxt_file=str(bmtxt),
        json_file=str(json_file),
        correction_mode='quadratic',
        use_cuda=True,
    ).cmdline
    assert cmd.startswith('TORTOISEProcess_cuda')
    # Not `'use_cuda' not in cmd` -- pytest's tmp_path embeds the test name.
    assert '--use_cuda' not in cmd
    assert not any(tok == 'use_cuda' for tok in cmd.split())


def test_diffprep_config_use_cuda_default_and_override(tmp_path):
    """Test the default and override of ``use_cuda`` in the DIFFPREP config.

    ``use_cuda`` gets no default: only a user-set value counts as intent.

    The shipped diffprep_params.json sets it to False, a user file may set it
    either way, and a user file without the key must leave it absent so
    gpu_enabled() does not mistake a default for a choice.
    """
    import json as _json

    from qsiprep.utils.diffprep_config import load_diffprep_config

    assert load_diffprep_config(None)['use_cuda'] is False

    cfg = tmp_path / 'cuda_cfg.json'
    cfg.write_text(_json.dumps({'use_cuda': True}))
    assert load_diffprep_config(str(cfg))['use_cuda'] is True

    cfg_absent = tmp_path / 'no_cuda_key.json'
    cfg_absent.write_text(_json.dumps({'b0_id': 0}))
    assert 'use_cuda' not in load_diffprep_config(str(cfg_absent))


def test_diffprep_wf_honours_use_cuda(tmp_path):
    """Test that a --diffprep-config asking for CUDA reaches the DIFFPREP node."""
    import json as _json

    config = _base_config()
    cfg = tmp_path / 'wf_cuda_cfg.json'
    cfg.write_text(_json.dumps({'use_cuda': True}))
    orig = config.workflow.diffprep_config
    try:
        config.workflow.diffprep_config = str(cfg)
        wf = _build(_make_unit(), t2w_sdc=False, name='cuda_on')
        assert wf.get_node('diffprep').interface.cmd == 'TORTOISEProcess_cuda'

        config.workflow.diffprep_config = None
        wf_cpu = _build(_make_unit(), t2w_sdc=False, name='cuda_off')
        assert wf_cpu.get_node('diffprep').interface.cmd == 'TORTOISEProcess'
    finally:
        config.workflow.diffprep_config = orig


def test_diffprep_correction_mode_defaults_to_quadratic():
    """Test that ``correction_mode`` defaults to quadratic.

    ``correction_mode`` is a --diffprep-config key, defaulting to quadratic.

    The CLI exposes one ``--hmc-method tortoise`` rather than a value per mode,
    so the config JSON is the only way to reach ``motion`` or ``cubic``.
    """
    from qsiprep.utils.diffprep_config import load_diffprep_config

    assert load_diffprep_config(None)['correction_mode'] == 'quadratic'


def test_diffprep_wf_honours_correction_mode(tmp_path):
    """Test that a correction_mode in --diffprep-config reaches the DIFFPREP node."""
    import json as _json

    config = _base_config()
    cfg = tmp_path / 'cubic_cfg.json'
    cfg.write_text(_json.dumps({'correction_mode': 'cubic'}))
    orig = config.workflow.diffprep_config
    try:
        config.workflow.diffprep_config = str(cfg)
        wf = _build(_make_unit(), t2w_sdc=False, name='mode_cubic')
        assert wf.get_node('diffprep').inputs.correction_mode == 'cubic'

        config.workflow.diffprep_config = None
        wf_default = _build(_make_unit(), t2w_sdc=False, name='mode_default')
        assert wf_default.get_node('diffprep').inputs.correction_mode == 'quadratic'
    finally:
        config.workflow.diffprep_config = orig


def test_diffprep_boilerplate_describes_the_configured_mode(tmp_path):
    """Test that the methods boilerplate describes the configured mode.

    The methods section must describe the mode that actually ran.

    ``correction_mode`` is selectable through --diffprep-config, so boilerplate
    that hardcodes "quadratic eddy currents" would misreport a motion-only or
    cubic run.
    """
    import json as _json

    config = _base_config()
    cfg = tmp_path / 'boilerplate_cfg.json'
    cfg.write_text(_json.dumps({'correction_mode': 'motion'}))
    orig = config.workflow.diffprep_config
    try:
        config.workflow.diffprep_config = str(cfg)
        wf = _build(_make_unit(), t2w_sdc=False, name='boiler_motion')
        assert 'rigid head motion only' in wf.__desc__
        assert 'quadratic eddy' not in wf.__desc__

        config.workflow.diffprep_config = None
        wf_quad = _build(_make_unit(), t2w_sdc=False, name='boiler_quad')
        assert 'linear and quadratic eddy-current distortions' in wf_quad.__desc__
        assert 'The transform had 14 estimated parameters' in wf_quad.__desc__
    finally:
        config.workflow.diffprep_config = orig


def _stage_diffprep_outputs(tmp_path):
    """Recreate the file tree TORTOISEProcess leaves behind in a node's cwd.

    The motion+eddy step writes ``<stem>_temp_proc/<stem>_proc_moteddy.*``.
    """
    dwi, bmtxt, json_file = _diffprep_siblings(tmp_path)
    temp_proc = tmp_path / 'dwi_temp_proc'
    temp_proc.mkdir()
    _write_dummy_nii(temp_proc / 'dwi_proc_moteddy.nii')
    (temp_proc / 'dwi_proc_moteddy.bmtxt').write_text('0 0 0 0 0 0\n1000 0 0 0 0 0\n')
    (temp_proc / 'dwi_proc_moteddy_transformations.txt').write_text('')
    return dwi, bmtxt, json_file


def test_diffprep_outputs_use_moteddy(tmp_path, monkeypatch):
    """Test that both the image and the bmatrix come from motion+eddy."""
    from qsiprep.interfaces.tortoise import DIFFPREP

    dwi, bmtxt, json_file = _stage_diffprep_outputs(tmp_path)
    monkeypatch.chdir(tmp_path)

    outputs = DIFFPREP(
        dwi_file=str(dwi),
        bmtxt_file=str(bmtxt),
        json_file=str(json_file),
    )._list_outputs()

    assert outputs['corrected_dwi_file'].endswith('dwi_temp_proc/dwi_proc_moteddy.nii')
    assert outputs['corrected_bmtxt_file'].endswith('dwi_temp_proc/dwi_proc_moteddy.bmtxt')
    assert outputs['uncorrected_dwi_file'].endswith('dwi_temp_proc/dwi_proc.nii')


@pytest.mark.parametrize(
    ('written', 'uncorrected'),
    [
        # Outliers replaced, no s2v: DIFFPREP resampled the replaced copy
        (['native_inclusion', 'native_repol'], 'dwi_proc_native_repol.nii'),
        # s2v grids from scattered points, so the output falls back; nothing to check
        (['native_inclusion', 's2v_transformations'], 'dwi_proc.nii'),
        # An older TORTOISE: outliers replaced, but not the series it resampled
        (['native_inclusion'], None),
    ],
)
def test_diffprep_uncorrected_series_keeps_its_outlier_replacements(
    tmp_path, monkeypatch, written, uncorrected
):
    """Test that the output is never resampled from volumes whose outliers were replaced."""
    from qsiprep.interfaces.tortoise import DIFFPREP

    dwi, bmtxt, json_file = _stage_diffprep_outputs(tmp_path)
    for name in written:
        ext = '.txt' if name == 's2v_transformations' else '.nii'
        (tmp_path / 'dwi_temp_proc' / f'dwi_proc_{name}{ext}').write_text('')
    monkeypatch.chdir(tmp_path)
    diffprep = DIFFPREP(dwi_file=str(dwi), bmtxt_file=str(bmtxt), json_file=str(json_file))

    if uncorrected is None:
        with pytest.raises(RuntimeError, match='did not write .*_native_repol.nii'):
            diffprep._list_outputs()
    else:
        assert diffprep._list_outputs()['uncorrected_dwi_file'].endswith(uncorrected)


def test_diffprep_emits_no_warp(tmp_path, monkeypatch):
    """Test that DIFFPREP hands no displacement field downstream: SDC is qsiprep's."""
    from qsiprep.interfaces.tortoise import DIFFPREP

    dwi, bmtxt, json_file = _stage_diffprep_outputs(tmp_path)
    monkeypatch.chdir(tmp_path)

    outputs = DIFFPREP(
        dwi_file=str(dwi),
        bmtxt_file=str(bmtxt),
        json_file=str(json_file),
    )._list_outputs()

    assert outputs['corrected_dwi_file'].endswith('dwi_proc_moteddy.nii')
    assert 'sdc_warp' not in outputs


def test_diffprep_motion_params_basic(tmp_path):
    """Test ``DIFFPREPMotionParams`` on a basic transformations file.

    ``DIFFPREPMotionParams`` slices cols 0-5 from a 24-col TORTOISE
    transformations file, converts them from LPS to RAS+ (negating the x/y
    translation and rotation components), and writes them as a
    whitespace-separated SPM file.
    """
    from qsiprep.interfaces.tortoise import DIFFPREPMotionParams

    n_volumes = 4
    rng = np.random.default_rng(0)
    full = rng.standard_normal((n_volumes, 24))
    # Use the bracket / comma serialization VNL VariableLengthVector emits.
    txt = '\n'.join('[' + ', '.join(f'{v:.6f}' for v in row) + ']' for row in full) + '\n'
    transforms_file = tmp_path / 'sub-1_dwi_moteddy_transformations.txt'
    transforms_file.write_text(txt)

    iface = DIFFPREPMotionParams(transformations_file=str(transforms_file))
    res = iface.run(cwd=str(tmp_path))

    spm = np.loadtxt(res.outputs.spm_motion_file)
    assert spm.shape == (n_volumes, 6)
    expected = full[:, :6].copy()
    expected[:, [0, 1, 3, 4]] *= -1.0
    np.testing.assert_allclose(spm, expected, atol=1e-5)


def test_diffprep_motion_params_writes_the_eddy_current_columns(tmp_path):
    """Test that the 18 non-rigid parameters become diffprep_ec_00..17, unconverted."""
    import pandas as pd

    from qsiprep.interfaces.tortoise import DIFFPREPMotionParams

    full = np.random.default_rng(1).standard_normal((3, 24))
    transforms_file = tmp_path / 'sub-1_dwi_moteddy_transformations.txt'
    transforms_file.write_text('\n'.join(' '.join(f'{v:.6f}' for v in row) for row in full))

    res = DIFFPREPMotionParams(transformations_file=str(transforms_file)).run(cwd=str(tmp_path))

    ec = pd.read_csv(res.outputs.diffprep_ec_file, sep='\t')
    assert list(ec.columns) == [f'diffprep_ec_{i:02d}' for i in range(18)]
    np.testing.assert_allclose(ec.to_numpy(), full[:, 6:], atol=1e-5)


def test_diffprep_motion_params_plain_whitespace(tmp_path):
    """Test that motion parameters parse from plain whitespace-separated values.

    Some VNL serializers omit brackets and just space-separate values.
    """
    from qsiprep.interfaces.tortoise import DIFFPREPMotionParams

    full = np.arange(24, dtype=float).reshape(1, 24)
    txt = ' '.join(f'{v}' for v in full[0]) + '\n'
    transforms_file = tmp_path / 'plain.txt'
    transforms_file.write_text(txt)

    iface = DIFFPREPMotionParams(transformations_file=str(transforms_file))
    res = iface.run(cwd=str(tmp_path))

    spm = np.loadtxt(res.outputs.spm_motion_file)
    assert spm.shape == (6,)
    expected = full[0, :6].copy()
    expected[[0, 1, 3, 4]] *= -1.0
    np.testing.assert_allclose(spm, expected)


def test_diffprep_motion_params_rejects_short_rows(tmp_path):
    """Test that a transforms file with fewer than 24 columns is rejected."""
    from qsiprep.interfaces.tortoise import DIFFPREPMotionParams

    transforms_file = tmp_path / 'short.txt'
    transforms_file.write_text('0 0 0 0 0 0\n')
    iface = DIFFPREPMotionParams(transformations_file=str(transforms_file))
    with pytest.raises(ValueError, match='24 columns'):
        iface.run(cwd=str(tmp_path))


def test_bmtxt_fsl_roundtrip(tmp_path):
    """Test that FSL gradients -> TORTOISE bmtxt -> FSL gradients round-trips.

    This is the assertion the DIFFPREP backend depends on: ``DIFFPREPSplitOutputs``
    recovers bvals/bvecs from TORTOISE's rotated b-matrix via
    ``TORTOISEBmatrixToFSLBVecs``. Exercising both real binaries is what makes
    the gradient recovery trustworthy.
    """
    _require('FSLBVecsToTORTOISEBmatrix', 'TORTOISEBmatrixToFSLBVecs')
    from qsiprep.interfaces.tortoise import bmtxt_to_fsl, make_bmat_file

    bvals = [0, 1000, 1000, 2000]
    bvecs = [
        [0.0, 1.0, 0.0, np.sqrt(0.5)],  # x
        [0.0, 0.0, 1.0, np.sqrt(0.5)],  # y
        [0.0, 0.0, 0.0, 0.0],  # z
    ]
    bval_file, bvec_file = _write_fsl_gradients(tmp_path, bvals, bvecs)

    bmtxt = make_bmat_file(str(bval_file), str(bvec_file))
    assert os.path.exists(bmtxt)

    out_bval, out_bvec = bmtxt_to_fsl(bmtxt, str(tmp_path))
    rt_bvals = np.loadtxt(out_bval).reshape(-1)
    rt_bvecs = np.atleast_2d(np.loadtxt(out_bvec))
    # Accept either FSL layout (3 x N) or its transpose, so this asserts the
    # gradient values rather than the tool's row/column convention.
    if rt_bvecs.shape[0] != 3:
        rt_bvecs = rt_bvecs.T
    assert rt_bvecs.shape == (3, len(bvals))

    np.testing.assert_allclose(rt_bvals, bvals, atol=1.0)
    # Gradient sign is arbitrary; compare absolute directions.
    np.testing.assert_allclose(np.abs(rt_bvecs), np.abs(np.array(bvecs)), atol=1e-3)


def test_tortoise_convert_colocates_bmtxt(tmp_path):
    """Test that TORTOISEConvert co-locates a same-stemmed .bmtxt beside the DWI.

    TORTOISEConvert renames the DWI into cwd and co-locates a same-stemmed
    .bmtxt beside it, so TORTOISEProcess can pair them by basename.
    """
    _require('FSLBVecsToTORTOISEBmatrix')
    from qsiprep.interfaces.tortoise import TORTOISEConvert

    # The DWI stem deliberately differs from the gradient stem -- that mismatch
    # is exactly what the co-location fix addresses.
    dwi = tmp_path / 'sub-1_desc-preproc_dwi.nii.gz'
    _write_dummy_nii(dwi, nvols=2)
    bval_file, bvec_file = _write_fsl_gradients(
        tmp_path, [0, 1000], [[0.0, 1.0], [0.0, 0.0], [0.0, 0.0]]
    )

    run_dir = tmp_path / 'node'
    run_dir.mkdir()
    iface = TORTOISEConvert(dwi_file=str(dwi), bval_file=str(bval_file), bvec_file=str(bvec_file))
    res = iface.run(cwd=str(run_dir))

    out_dwi = res.outputs.dwi_file
    out_bmtxt = res.outputs.bmtxt_file
    assert out_dwi.endswith('.nii')
    assert os.path.splitext(out_dwi)[0] + '.bmtxt' == out_bmtxt
    assert os.path.exists(out_bmtxt)
    # One bmtxt row per volume
    assert len(np.loadtxt(out_bmtxt, ndmin=2)) == 2


def test_diffprep_split_outputs(tmp_path):
    """Test ``DIFFPREPSplitOutputs``.

    ``DIFFPREPSplitOutputs`` splits the corrected 4D DWI + bmtxt into
    per-volume triples, finds the b=0s, and emits identity ITK affines.
    """
    # deoblique=True routes the gradients through mrtrix's mrinfo -dwgrad.
    _require('FSLBVecsToTORTOISEBmatrix', 'TORTOISEBmatrixToFSLBVecs', 'mrinfo')
    from qsiprep.interfaces.tortoise import DIFFPREPSplitOutputs, make_bmat_file

    bvals = [0, 1000, 1000]
    bvecs = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]
    bval_file, bvec_file = _write_fsl_gradients(tmp_path, bvals, bvecs)
    bmtxt = make_bmat_file(str(bval_file), str(bvec_file))

    corrected = tmp_path / 'corrected.nii'
    _write_dummy_nii(corrected, nvols=3)

    run_dir = tmp_path / 'split'
    run_dir.mkdir()
    iface = DIFFPREPSplitOutputs(
        corrected_dwi_file=str(corrected),
        corrected_bmtxt_file=str(bmtxt),
        b0_threshold=100,
    )
    res = iface.run(cwd=str(run_dir))

    assert len(res.outputs.dwi_files) == 3
    assert len(res.outputs.bval_files) == 3
    assert len(res.outputs.bvec_files) == 3
    assert res.outputs.b0_indices == [0]
    # DIFFPREP bakes the correction into the voxels, so downstream transforms
    # must be no-ops.
    assert len(res.outputs.forward_transforms) == 3
    for xfm in res.outputs.forward_transforms:
        text = open(xfm).read()
        assert 'Parameters: 1 0 0 0 1 0 0 0 1 0 0 0' in text


def test_diffprep_split_outputs_deobliques_gradients(tmp_path):
    """Test that gradients go through qsiprep's mrtrix RAS+ conversion, not raw FSL bvecs.

    ``TORTOISEBmatrixToFSLBVecs`` emits FSL-convention (voxel-frame) bvecs, which
    depend on the image's orientation and obliquity. ``split_bvals_bvecs`` with
    ``deoblique=True`` runs them through ``mrinfo -dwgrad -fslgrad`` -- the same
    tested conversion ``SplitDWIsFSL(deoblique_bvecs=True)`` gives the eddy
    backend.

    Assert the interface's output matches that conversion rather than the raw
    bvecs. On an oblique grid the two differ, so flipping the flag back fails
    here; DIFFPREP's own grid is normally axis-aligned (TORTOISE resamples onto
    the ACPC structural), which is why such a regression would otherwise be
    invisible.
    """
    import nibabel as nb

    _require('FSLBVecsToTORTOISEBmatrix', 'TORTOISEBmatrixToFSLBVecs', 'mrinfo')
    from qsiprep.interfaces.images import split_bvals_bvecs
    from qsiprep.interfaces.tortoise import DIFFPREPSplitOutputs, bmtxt_to_fsl, make_bmat_file

    bvals = [0, 1000, 1000]
    bvecs = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    bval_file, bvec_file = _write_fsl_gradients(tmp_path, bvals, bvecs)
    bmtxt = make_bmat_file(str(bval_file), str(bvec_file))

    # A deliberately oblique grid (~10 degrees about z), where the two differ.
    theta = np.deg2rad(10.0)
    affine = np.eye(4)
    affine[:3, :3] = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    corrected = tmp_path / 'oblique.nii'
    nb.Nifti1Image(np.zeros((4, 4, 4, 3), dtype='float32'), affine).to_filename(str(corrected))

    run_dir = tmp_path / 'split_oblique'
    run_dir.mkdir()
    res = DIFFPREPSplitOutputs(
        corrected_dwi_file=str(corrected),
        corrected_bmtxt_file=str(bmtxt),
        b0_threshold=100,
    ).run(cwd=str(run_dir))
    emitted = np.array([np.loadtxt(f) for f in res.outputs.bvec_files])

    # Reproduce both candidate conversions from the same bmatrix, against the
    # per-volume images the interface itself wrote.
    ref_dir = tmp_path / 'reference'
    (ref_dir / 'on').mkdir(parents=True)
    (ref_dir / 'off').mkdir(parents=True)
    ref_bval, ref_bvec = bmtxt_to_fsl(str(bmtxt), str(ref_dir))
    imgs = list(res.outputs.dwi_files)
    _, deob_files = split_bvals_bvecs(
        ref_bval, ref_bvec, imgs, deoblique=True, working_dir=str(ref_dir / 'on')
    )
    _, raw_files = split_bvals_bvecs(
        ref_bval, ref_bvec, imgs, deoblique=False, working_dir=str(ref_dir / 'off')
    )
    deobliqued = np.array([np.loadtxt(f) for f in deob_files])
    raw = np.array([np.loadtxt(f) for f in raw_files])

    assert np.allclose(emitted, deobliqued, atol=1e-5), (
        f'gradients are not the mrtrix RAS+ ones:\n{emitted}\nvs\n{deobliqued}'
    )
    # And on this grid that is a real difference, so the assertion has teeth.
    assert not np.allclose(deobliqued, raw, atol=1e-3), (
        'oblique fixture failed to distinguish the two conversions'
    )


def _make_original_with_sidecar(tmp_path, name, pe_dir):
    """Write a tiny original nii + BIDS sidecar for get_distortion_grouping."""
    import json as _json

    import nibabel as nb

    nii = tmp_path / f'{name}.nii.gz'
    nb.Nifti1Image(np.zeros((2, 2, 2), dtype='float32'), np.eye(4)).to_filename(str(nii))
    (tmp_path / f'{name}.json').write_text(
        _json.dumps({'PhaseEncodingDirection': pe_dir, 'TotalReadoutTime': 0.05})
    )
    return str(nii)


def _make_4d(path, values):
    """Write a 4D nii where volume i is a constant image of ``values[i]``."""
    import nibabel as nb

    data = np.zeros((2, 2, 2, len(values)), dtype='float32')
    for i, val in enumerate(values):
        data[..., i] = val
    nb.Nifti1Image(data, np.eye(4)).to_filename(str(path))


def test_split_dwis_by_distortion_group(tmp_path):
    """Test ``SplitDWIsByDistortionGroup``.

    SplitDWIsByDistortionGroup partitions the merged series by PE group,
    labels the first-appearing group '+' and the second '-', and preserves
    per-volume order within each group.
    """
    import nibabel as nb

    from qsiprep.interfaces.tortoise import SplitDWIsByDistortionGroup

    ap = _make_original_with_sidecar(tmp_path, 'sub-01_dir-AP_dwi', 'j')
    pa = _make_original_with_sidecar(tmp_path, 'sub-01_dir-PA_dwi', 'j-')
    # Volume 0 is AP -> AP is group 1 ("+"); PA is group 2 ("-").
    original_files = [ap, ap, ap, pa, pa, pa]

    merged = tmp_path / 'merged.nii.gz'
    _make_4d(merged, [0, 1, 2, 3, 4, 5])
    bval_file, bvec_file = _write_fsl_gradients(
        tmp_path,
        [0, 1000, 2000, 0, 1000, 2000],
        [[0, 1, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1], [0, 0, 0, 0, 0, 0]],
    )

    run_dir = tmp_path / 'split'
    run_dir.mkdir()
    res = SplitDWIsByDistortionGroup(
        dwi_file=str(merged),
        bval_file=str(bval_file),
        bvec_file=str(bvec_file),
        original_files=original_files,
        pe_axis='j',
    ).run(cwd=str(run_dir))

    assert res.outputs.group_assignments == [1, 1, 1, 2, 2, 2]
    assert res.outputs.group1_pe_dir == 'j'
    assert res.outputs.group2_pe_dir == 'j-'

    g1 = nb.load(res.outputs.group1_dwi_file)
    g2 = nb.load(res.outputs.group2_dwi_file)
    assert g1.shape[3] == 3
    assert g2.shape[3] == 3
    np.testing.assert_array_equal([g1.dataobj[0, 0, 0, i] for i in range(3)], [0, 1, 2])
    np.testing.assert_array_equal([g2.dataobj[0, 0, 0, i] for i in range(3)], [3, 4, 5])

    np.testing.assert_array_equal(np.loadtxt(res.outputs.group1_bval_file), [0, 1000, 2000])
    np.testing.assert_array_equal(np.loadtxt(res.outputs.group2_bval_file), [0, 1000, 2000])


def test_split_dwis_by_distortion_group_rejects_single_group(tmp_path):
    """Test that a series with only one PE group is rejected.

    A series with only one PE group is not a reverse-PE series.
    """
    from qsiprep.interfaces.tortoise import SplitDWIsByDistortionGroup

    ap = _make_original_with_sidecar(tmp_path, 'sub-01_dir-AP_dwi', 'j')
    merged = tmp_path / 'merged.nii.gz'
    _make_4d(merged, [0, 1])
    bval_file, bvec_file = _write_fsl_gradients(tmp_path, [0, 1000], [[0, 1], [0, 0], [0, 0]])

    run_dir = tmp_path / 'split'
    run_dir.mkdir()
    with pytest.raises(ValueError, match='exactly two'):
        SplitDWIsByDistortionGroup(
            dwi_file=str(merged),
            bval_file=str(bval_file),
            bvec_file=str(bvec_file),
            original_files=[ap, ap],
            pe_axis='j',
        ).run(cwd=str(run_dir))


def test_concatenate_diffprep_groups_preserves_original_order(tmp_path):
    """Test that ``ConcatenateDIFFPREPGroups`` preserves the original order.

    ConcatenateDIFFPREPGroups reconstructs the original (merged) volume order
    from two per-direction DIFFPREP outputs, even when groups interleave.
    """
    import nibabel as nb

    from qsiprep.interfaces.tortoise import ConcatenateDIFFPREPGroups

    g1 = tmp_path / 'g1.nii.gz'
    g2 = tmp_path / 'g2.nii.gz'
    _make_4d(g1, [10, 11, 12])
    _make_4d(g2, [20, 21])
    _make_4d(tmp_path / 'g1_raw.nii', [-10, -11, -12])
    _make_4d(tmp_path / 'g2_raw.nii', [-20, -21])

    (tmp_path / 'g1.bmtxt').write_text('\n'.join(f'{b} 0 0 0 0 0' for b in (0, 1000, 2000)) + '\n')
    (tmp_path / 'g2.bmtxt').write_text('\n'.join(f'{b} 0 0 0 0 0' for b in (0, 1000)) + '\n')

    def _xf(path, n, base):
        rows = [' '.join(str(base + i * 100 + j) for j in range(24)) for i in range(n)]
        path.write_text('\n'.join(rows) + '\n')

    _xf(tmp_path / 'g1_xf.txt', 3, 0)
    _xf(tmp_path / 'g2_xf.txt', 2, 10000)

    # Interleaved: positions 0,1,3 -> g1[0,1,2]; positions 2,4 -> g2[0,1].
    assignments = [1, 1, 2, 1, 2]

    run_dir = tmp_path / 'recombine'
    run_dir.mkdir()
    res = ConcatenateDIFFPREPGroups(
        group1_dwi_file=str(g1),
        group1_bmtxt_file=str(tmp_path / 'g1.bmtxt'),
        group1_transformations_file=str(tmp_path / 'g1_xf.txt'),
        group2_dwi_file=str(g2),
        group2_bmtxt_file=str(tmp_path / 'g2.bmtxt'),
        group2_transformations_file=str(tmp_path / 'g2_xf.txt'),
        group1_uncorrected_dwi_file=str(tmp_path / 'g1_raw.nii'),
        group2_uncorrected_dwi_file=str(tmp_path / 'g2_raw.nii'),
        group_assignments=assignments,
    ).run(cwd=str(run_dir))

    out = nb.load(res.outputs.corrected_dwi_file)
    assert out.shape[3] == 5
    np.testing.assert_array_equal(
        [out.dataobj[0, 0, 0, i] for i in range(5)], [10, 11, 20, 12, 21]
    )
    raw = nb.load(res.outputs.uncorrected_dwi_file)
    np.testing.assert_array_equal(raw.dataobj[0, 0, 0], [-10, -11, -20, -12, -21])

    bmat = np.atleast_2d(np.loadtxt(res.outputs.corrected_bmtxt_file))
    assert bmat.shape == (5, 6)
    np.testing.assert_array_equal(bmat[:, 0], [0, 1000, 0, 2000, 1000])

    xf = np.atleast_2d(np.loadtxt(res.outputs.transformations_file))
    assert xf.shape == (5, 24)
    np.testing.assert_array_equal(xf[:, 0], [0, 100, 10000, 200, 10100])


def test_concatenate_diffprep_groups_rejects_count_mismatch(tmp_path):
    """Test that ``ConcatenateDIFFPREPGroups`` rejects a volume-count mismatch.

    A per-group output whose volume count disagrees with the assignments is
    a wiring bug and must fail loudly rather than silently drop volumes.
    """
    from qsiprep.interfaces.tortoise import ConcatenateDIFFPREPGroups

    g1 = tmp_path / 'g1.nii.gz'
    g2 = tmp_path / 'g2.nii.gz'
    _make_4d(g1, [10, 11, 12])
    _make_4d(g2, [20, 21])
    (tmp_path / 'g1.bmtxt').write_text('\n'.join('0 0 0 0 0 0' for _ in range(3)) + '\n')
    (tmp_path / 'g2.bmtxt').write_text('\n'.join('0 0 0 0 0 0' for _ in range(2)) + '\n')
    (tmp_path / 'g1_xf.txt').write_text('\n'.join(' '.join(['0'] * 24) for _ in range(3)) + '\n')
    (tmp_path / 'g2_xf.txt').write_text('\n'.join(' '.join(['0'] * 24) for _ in range(2)) + '\n')

    run_dir = tmp_path / 'recombine'
    run_dir.mkdir()
    with pytest.raises(ValueError, match='volume count'):
        ConcatenateDIFFPREPGroups(
            group1_dwi_file=str(g1),
            group1_bmtxt_file=str(tmp_path / 'g1.bmtxt'),
            group1_transformations_file=str(tmp_path / 'g1_xf.txt'),
            group2_dwi_file=str(g2),
            group2_bmtxt_file=str(tmp_path / 'g2.bmtxt'),
            group2_transformations_file=str(tmp_path / 'g2_xf.txt'),
            # Only 4 assignments for a 5-volume pair.
            group_assignments=[1, 1, 1, 2],
        ).run(cwd=str(run_dir))


@pytest.fixture
def t2w_gate_config():
    """Pin every config knob _t2w_available_for_sdc reads, and restore after."""
    from qsiprep import config

    saved = {
        k: getattr(config.workflow, k, None) for k in ('anat_modality', 'sdc_method', 'hmc_method')
    }
    config.workflow.anat_modality = 't1w'
    config.workflow.sdc_method = 'topup'
    config.workflow.hmc_method = 'eddy'
    try:
        yield config
    finally:
        for k, v in saved.items():
            setattr(config.workflow, k, v)


T2W_SUBJECT = {'t2w': ['/data/sub-01_T2w.nii.gz']}


def test_t2w_available_for_sdc_requires_anat_processing(t2w_gate_config):
    """Test that T2w SDC requires anatomical processing.

    With --anat-modality none there is no anatomical workflow, so t2w_unfatsat
    is never produced; requesting T2w SDC then leaves the DRBUDDI structural / the
    extended report's t2w_n4 with an empty input (the CI failure).
    """
    from qsiplan.methods import selection_for_config
    from qsiplan.models import GroupingPolicy

    from qsiprep.utils.sdc import t2w_available_for_sdc

    policy = GroupingPolicy()
    selection = selection_for_config('eddy', 'drbuddi')
    assert t2w_available_for_sdc(T2W_SUBJECT, selection, policy, 't1w') is True
    assert t2w_available_for_sdc({}, selection, policy, 't1w') is False
    assert t2w_available_for_sdc(T2W_SUBJECT, selection, policy, 'none') is False


def test_t2w_available_for_sdc_requires_a_consuming_method(t2w_gate_config):
    """Test that T2w SDC requires a selected method with a consuming stage.

    t2w_unfatsat only exists when a selected method has a consuming stage.

    ``additional_t2ws`` -- the only thing that makes init_anat_preproc_wf build its
    T2w branch -- is gated on a consumer: DRBUDDI among the PEPOLAR tools, or
    the fieldmap-less unpile fit against the T2w, which runs with every head
    motion method.
    """
    from qsiplan.methods import selection_for_config
    from qsiplan.models import GroupingPolicy

    from qsiprep.utils.sdc import t2w_available_for_sdc, t2w_sdc_enabled

    default = GroupingPolicy()
    unpile_t2w = GroupingPolicy(fieldmapless_method='unpile', sdc_anat_reference='t2w')

    # eddy + TOPUP: nothing consumes a T2w, so do not claim T2w SDC.
    selection = selection_for_config('eddy', 'topup')
    assert t2w_sdc_enabled(selection, default) is False
    assert t2w_available_for_sdc(T2W_SUBJECT, selection, default, 't1w') is False

    # DRBUDDI consumes it as its multimodal --structural.
    selection = selection_for_config('eddy', 'topup+drbuddi')
    assert t2w_sdc_enabled(selection, default) is True
    assert t2w_available_for_sdc(T2W_SUBJECT, selection, default, 't1w') is True

    # unpile against the synthetic b=0 consumes no T2w; a T2w consumer needs DRBUDDI.
    selection = selection_for_config('eddy', 'topup')
    assert t2w_sdc_enabled(selection, GroupingPolicy(fieldmapless_method='unpile')) is False

    # unpile against the T2w consumes it with any head motion method.
    for hmc, sdc in (('eddy', 'topup'), ('shoreline', 'drbuddi'), ('tortoise', 'drbuddi')):
        selection = selection_for_config(hmc, sdc)
        assert t2w_sdc_enabled(selection, unpile_t2w) is True, hmc
        assert t2w_available_for_sdc(T2W_SUBJECT, selection, unpile_t2w, 't1w') is True, hmc


def test_extended_pepolar_report_t2w_n4_gets_input():
    """Test that the extended PEPOLAR report's t2w_n4 gets an input.

    The node that failed in CI: with a T2w, the report's t2w_n4 must be fed
    from inputnode.t2w_image; without one it uses the t1w-seg branch instead.
    """
    _base_config()
    from qsiprep.workflows.fieldmap.pepolar import init_extended_pepolar_report_wf

    wf = init_extended_pepolar_report_wf(segment_t2w=True)
    t2w_n4 = wf.get_node('t2w_n4')
    assert t2w_n4 is not None
    edge = wf._graph.get_edge_data(wf.get_node('inputnode'), t2w_n4)
    assert edge is not None
    assert ('t2w_image', 'input_image') in edge['connect']

    wf_no_t2w = init_extended_pepolar_report_wf(segment_t2w=False)
    assert wf_no_t2w.get_node('t2w_n4') is None
    assert wf_no_t2w.get_node('map_seg') is not None


def _base_config():
    from qsiprep import config

    config.nipype.omp_nthreads = 1
    config.workflow.diffprep_config = None
    config.workflow.b0_threshold = 100
    config.workflow.sdc_method = 'drbuddi'
    config.workflow.shoreline_model = None
    config.workflow.output_spaces = ['acpc:res-2mm', 'MNI152NLin2009cAsym']
    config.workflow.gpu = None  # --gpu not given, so legacy use_cuda keys apply
    config.execution.sloppy = False
    return config


def _make_unit(suffix=None, **extra):
    """Build the PreprocUnit for a DIFFPREP test case.

    ``suffix`` mirrors the old scan-group vocabulary: ``None`` fieldmap-less,
    ``'rpe_series'`` a reverse-PE partner series, ``'epi'`` a dedicated epi
    fieldmap, a GRE suffix (``'phasediff'``/``'fieldmap'``), or ``'unpile'``
    for unpile against the T2w (``--sdc-fieldmapless-method unpile``).
    """
    from qsiplan.models import CorrectionMethod

    from qsiprep.tests.preproc_factory import make_preproc_unit

    dwi = '/data/sub-01_dwi.nii.gz'
    if suffix == 'rpe_series':
        partners = list(extra['rpe_series'])
        return make_preproc_unit(
            [dwi, *partners],
            method=CorrectionMethod.PEPOLAR,
            pe_dirs={dwi: 'j', **dict.fromkeys(partners, 'j-')},
        )
    if suffix == 'epi':
        return make_preproc_unit(
            [dwi],
            method=CorrectionMethod.PEPOLAR,
            pe_dir='j',
            estimation_sources=[dwi, *extra['epi']],
        )
    if suffix in ('phasediff', 'fieldmap'):
        return make_preproc_unit(
            [dwi],
            method=CorrectionMethod.PHASEDIFF
            if suffix == 'phasediff'
            else CorrectionMethod.DIRECT,
            pe_dir='j',
            estimation_sources=list(extra.get('sources', [])),
        )
    if suffix == 'unpile':
        t2w = ['/data/sub-01_T2w.nii.gz']
        return make_preproc_unit(
            [dwi],
            method=CorrectionMethod.UNPILE,
            pe_dir='j',
            estimation_sources=t2w,
            anat_files=t2w,
        )
    # None (or the retired 'syn'): fieldmap-less.
    return make_preproc_unit([dwi], method=None, pe_dir='j')


def _build(unit, t2w_sdc, name='dp'):
    from qsiprep.workflows.dwi.diffprep import init_diffprep_hmc_wf

    return init_diffprep_hmc_wf(
        unit=unit,
        source_file='/data/sub-01_dwi.nii.gz',
        t2w_sdc=t2w_sdc,
        name=name,
    )


def test_init_diffprep_hmc_wf_contract_hmc_only():
    """Test that no fieldmap and no T2w give HMC only.

    No fieldmap + no T2w -> HMC-only, sdc_method='None', full contract.
    """
    _base_config()
    wf = _build(_make_unit(None), t2w_sdc=False)

    outputnode = wf.get_node('outputnode')
    required = {
        'dwi_files_to_transform',
        'bvec_files_to_transform',
        'bval_files',
        'b0_indices',
        'to_dwi_ref_affines',
        'to_dwi_ref_warps',
        'b0_template',
        'b0_template_mask',
        'cnr_map',
        'slice_quality',
        'sdc_method',
        'motion_params',
        'pre_sdc_template',
    }
    assert required.issubset(set(outputnode.inputs.copyable_trait_names()))
    assert outputnode.inputs.sdc_method == 'None'
    for node in ('tortoise_convert', 'diffprep', 'split_outputs', 'b0_ref_for_coreg'):
        assert wf.get_node(node) is not None


def test_a_t2w_alone_does_not_select_unpile():
    """No fieldmap plus a T2w is not unpile unless the plan asks for it."""
    _base_config()
    wf = _build(_make_unit(None), t2w_sdc=True)
    assert wf.get_node('sdc_wf') is None
    assert wf.get_node('outputnode').inputs.sdc_method == 'None'


def test_init_diffprep_hmc_wf_unpile():
    """Test that an explicit unpile estimation runs unpile after DIFFPREP through init_sdc_wf."""
    _base_config()
    wf = _build(_make_unit('unpile'), t2w_sdc=True)
    sdc_wf = wf.get_node('sdc_wf')
    assert sdc_wf is not None
    assert sdc_wf.get_node('unpile_sdc_wf') is not None
    assert sdc_wf.get_node('outputnode').inputs.method == 'unpile (T2w)'
    assert ('outputnode.method', 'sdc_method') in _connect_fields(wf, 'sdc_wf', 'outputnode')


def _connect_fields(wf, src, dst):
    edge = wf._graph.get_edge_data(wf.get_node(src), wf.get_node(dst))
    return [] if edge is None else list(edge['connect'])


def test_init_diffprep_hmc_wf_synb0_runs_topup_after_diffprep():
    """Test that --sdc-anat-reference synb0 runs TOPUP on DIFFPREP's output.

    The synthetic b=0 is generated from the motion-corrected b=0 and paired with
    it in TOPUP; the field travels as a warp and coregistration sees the
    corrected b=0.
    """
    from qsiplan.models import CorrectionMethod

    from qsiprep.tests.preproc_factory import make_preproc_unit

    config = _base_config()
    try:
        config.workflow.hmc_method = 'tortoise'
        t1w = '/data/sub-01_T1w.nii.gz'
        unit = make_preproc_unit(
            ['/data/sub-01_dwi.nii.gz'],
            method=CorrectionMethod.SYNB0,
            estimation_sources=[t1w],
            anat_files=[t1w],
        )
        # A T2w being available does not bring unpile in.
        wf = _build(unit, t2w_sdc=True, name='dp_synb0')

        assert wf.get_node('outputnode').inputs.sdc_method == 'TOPUP (SynB0)'
        assert wf.get_node('raw_b0s') is None
        # The motion-corrected b=0 seeds the synthesis and is TOPUP's measured image.
        assert ('b0_average', 'inputnode.b0_template') in _connect_fields(
            wf, 'extract_b0s', 'synb0_topup_wf'
        )
        topup_wf = wf.get_node('synb0_topup_wf')
        assert ('outputnode.synthetic_b0', 'synthetic_b0') in _connect_fields(
            topup_wf, 'synb0_wf', 'synb0_topup_inputs'
        )
        assert ('b0_template', 'b0_file') in _connect_fields(topup_wf, 'inputnode', 'topup_inputs')
        # The field travels as a warp, and coregistration sees the corrected b=0.
        assert ('outputnode.out_warp', 'to_dwi_ref_warps') in [
            (src if isinstance(src, str) else src[0], dst)
            for src, dst in _connect_fields(wf, 'synb0_topup_wf', 'outputnode')
        ]
        assert 'transforms' in [
            dst for _, dst in _connect_fields(wf, 'synb0_topup_wf', 'apply_sdc_to_b0')
        ]
        assert ('output_image', 'inputnode.b0_template') in _connect_fields(
            wf, 'apply_sdc_to_b0', 'b0_ref_for_coreg'
        )
        # The generation and field QC are datasunk.
        assert wf.get_node('ds_report_synb0_acquired') is not None
        assert wf.get_node('ds_report_synb0_unet') is not None
        assert wf.get_node('ds_synb0_field_qc') is not None
    finally:
        config.workflow.hmc_method = 'eddy'


def test_unpile_sdc_travels_as_a_warp_not_baked_in():
    """Test that unpile's SDC travels as a warp rather than being baked in.

    The field must reach to_dwi_ref_warps so qsiprep resamples once, and the
    coregistration reference is the b=0 init_sdc_wf unwarped.
    """
    _base_config()
    wf = _build(_make_unit('unpile'), t2w_sdc=True, name='unpile_warp')

    out_fields = [dst for _, dst in _connect_fields(wf, 'sdc_wf', 'outputnode')]
    assert 'to_dwi_ref_warps' in out_fields
    assert ('outputnode.b0_ref', 'b0_template') in _connect_fields(wf, 'sdc_wf', 'outputnode')
    assert ('outputnode.ref_image', 'inputnode.b0_ref') in _connect_fields(
        wf, 'b0_ref_for_coreg', 'sdc_wf'
    )
    # The distorted reference must NOT also feed coregistration directly.
    assert ('outputnode.ref_image', 'b0_template') not in _connect_fields(
        wf, 'b0_ref_for_coreg', 'outputnode'
    )


def test_hmc_only_coregistration_uses_the_b0_directly():
    """Test that HMC-only coregistration uses the b=0 directly.

    Without a susceptibility correction there is nothing to unwarp first.
    """
    _base_config()
    wf = _build(_make_unit(None), t2w_sdc=False, name='no_sdc_coreg')
    assert wf.get_node('apply_sdc_to_b0') is None
    assert ('b0_average', 'inputnode.b0_template') in _connect_fields(
        wf, 'extract_b0s', 'b0_ref_for_coreg'
    )


def test_init_diffprep_hmc_wf_fieldmapless_without_t2w():
    """Test that fieldmap-less processing without a T2w is HMC only.

    Fieldmap-less with no T2w is HMC only: no SDC node, TORTOISE's EPI stage off.
    """
    _base_config()
    wf = _build(_make_unit(None), t2w_sdc=False)
    assert wf.get_node('sdc_wf') is None


def test_cnr_model_label_is_bids_valid():
    """Test that the CNR ``model`` label is BIDS-valid.

    The ``model`` entity names the signal model and must be alphanumeric.

    DIFFPREP emits no CNR of its own, so the ``tortoise`` backend reports the
    MAPMRI model the CNR is actually derived from rather than its own name.
    SHORELine reports its --shoreline-model, and eddy its own name.
    """
    import re

    from qsiprep.workflows.dwi.derivatives import _cnr_model_label

    shoreline_models = ('3dshore', 'tensor', 'none')
    for shoreline_model in shoreline_models:
        assert _cnr_model_label('shoreline', shoreline_model) == shoreline_model
    assert _cnr_model_label('eddy') == 'eddy'
    assert _cnr_model_label('tortoise') == 'MAPMRI'

    entity = re.compile(r'^[a-zA-Z0-9]+$')
    labels = [_cnr_model_label('shoreline', model) for model in shoreline_models]
    labels += [_cnr_model_label('eddy'), _cnr_model_label('tortoise')]
    for label in labels:
        assert entity.match(label), label


def test_cnr_description_flags_in_sample_bias():
    """Test that the CNR description flags its in-sample bias.

    The diffprep CNR is an in-sample fit; the sidecar must say so.
    """
    from qsiprep.workflows.dwi.derivatives import _cnr_description

    baseline = _cnr_description('shoreline')
    assert baseline == 'Contrast-to-noise ratio map for the HMC step.'

    diffprep_desc = _cnr_description('tortoise')
    assert 'MAPMRI' in diffprep_desc
    assert 'in-sample' in diffprep_desc
    assert 'not quantitatively comparable' in diffprep_desc


def test_init_diffprep_hmc_wf_cnr_is_computed_not_placeholder():
    """Test that cnr_map is computed, not a placeholder.

    cnr_map must come from CalculateCNR on the MAPMRI synthesis, not zeros.
    """
    _base_config()
    wf = _build(_make_unit(None), t2w_sdc=False, name='dp_cnr')

    node = wf.get_node('calculate_cnr')
    assert node is not None
    # Same three inputs SliceQC consumes, so no extra model fit is needed.
    assert wf.get_node('synth_dwis') is not None
    assert wf.get_node('split_outputs') is not None

    # cnr_map is fed by calculate_cnr.cnr_image
    edge = wf._graph.get_edge_data(node, wf.get_node('outputnode'))
    assert edge is not None
    assert ('cnr_image', 'cnr_map') in edge['connect']


def test_init_diffprep_hmc_wf_honours_sloppy():
    """Test that --sloppy takes TORTOISE's expensive second pass out, via --niter 0.

    Without it a DIFFPREP node can burn >1h on CI-sized data (emitting no output
    while it does, which trips no_output_timeout).

    It must do so with ``--niter 0`` and NOT by clearing ``is_human_brain``:
    that flag reaches the same ``iterative`` gate but also makes DIFFPREP's
    auto-masking look for a ``<stem>_noise.nii``.
    """
    config = _base_config()

    wf = _build(_make_unit(None), t2w_sdc=False, name='dp_notsloppy')
    node = wf.get_node('diffprep')
    assert node.inputs.is_human_brain is True
    assert not isdefined(node.inputs.niter)
    # a production run gets exactly the correction the user asked for
    assert node.inputs.correction_mode == 'quadratic'

    config.execution.sloppy = True
    try:
        wf = _build(_make_unit(None), t2w_sdc=False, name='dp_sloppy')
        node = wf.get_node('diffprep')
        assert node.inputs.niter == 0
        # --niter 0 only bites on high-b data, so the always-run first pass is
        # bounded by dropping the 24-parameter quadratic fit to rigid.
        assert node.inputs.correction_mode == 'motion'
        # sloppy must not silently redefine what the data *is*
        assert node.inputs.is_human_brain is True
    finally:
        config.execution.sloppy = False


def test_init_diffprep_hmc_wf_rpe_series_runs_per_direction(tmp_path):
    """Test that rpe_series runs DIFFPREP once per phase-encoding direction.

    A single DIFFPREP run models one phase axis / one b=0 reference for the
    whole file, so the concatenated opposing-PE series would be silently
    mis-corrected. The backend re-splits the merged series into its two PE
    groups, corrects each on its own, and recombines before handing the flat
    list to the stock DRBUDDI path.
    """
    _base_config()
    # DRBUDDI's GatherDRBUDDIInputs validates ``epi_fmaps`` (the rpe series) as
    # existing files at build time, so point it at a real (tiny) nii.
    rpe = tmp_path / 'sub-01_dir-PA_dwi.nii.gz'
    _write_dummy_nii(rpe, nvols=2)
    wf = _build(
        _make_unit('rpe_series', rpe_series=[str(rpe)]),
        t2w_sdc=False,
        name='dp_rpe',
    )

    # Per-direction stage present; the single-run DIFFPREP nodes are NOT built.
    for node in (
        'split_rpe_groups',
        'tortoise_convert_g1',
        'diffprep_g1',
        'tortoise_convert_g2',
        'diffprep_g2',
        'recombine_rpe_groups',
    ):
        assert wf.get_node(node) is not None, node
    assert wf.get_node('diffprep') is None
    assert wf.get_node('tortoise_convert') is None

    # The recombined triple feeds the shared downstream split (drop-in for a
    # single DIFFPREP node), and DRBUDDI is wired for SDC.
    recombine = wf.get_node('recombine_rpe_groups')
    split_outputs = wf.get_node('split_outputs')
    edge = wf._graph.get_edge_data(recombine, split_outputs)
    assert edge is not None
    assert ('corrected_dwi_file', 'corrected_dwi_file') in edge['connect']
    assert wf.get_node('drbuddi_sdc_wf') is not None


def test_init_diffprep_hmc_wf_rpe_series_pe_axis(tmp_path):
    """Test that the split node is told the phase-encoding axis of the series.

    DIFFPREP is sign-agnostic on the axis, but the split still labels the
    first-appearing group '+' and the second '-' so provenance is explicit.
    """
    _base_config()
    rpe = tmp_path / 'sub-01_dir-PA_dwi.nii.gz'
    _write_dummy_nii(rpe, nvols=2)
    wf = _build(
        _make_unit('rpe_series', rpe_series=[str(rpe)]),
        t2w_sdc=False,
        name='dp_rpe_axis',
    )
    split = wf.get_node('split_rpe_groups')
    assert split.inputs.pe_axis == 'j'


def test_drbuddi_keeps_its_up_down_rigid(tmp_path):
    """Test that the workflow never disables DRBUDDI's blip-down to blip-up registration.

    ``--DRBUDDI_disable_initial_rigid`` skips the rigid + diffeomorphic + rigid
    registration of the blip-down b=0 to the blip-up b=0. qsiprep motion-corrects
    each phase-encoding series on its own, so the two b=0s reach DRBUDDI in
    different frames and that registration has to stay on, sloppy or not.
    ``sloppy`` cheapens DRBUDDI through --DRBUDDI_stage alone.
    """
    from qsiprep.interfaces.tortoise import DRBUDDI

    up = tmp_path / 'up.nii'
    down = tmp_path / 'down.nii'
    _write_dummy_nii(up, nvols=1)
    _write_dummy_nii(down, nvols=1)
    up_json = tmp_path / 'up.json'
    up_json.write_text('{"PhaseEncodingDirection": "j"}')

    common = {
        'fieldmap_type': 'rpe_series',
        'blip_up_image': str(up),
        'blip_down_image': str(down),
        'blip_up_json': str(up_json),
    }
    for sloppy in (True, False):
        cmd = DRBUDDI(sloppy=sloppy, **common).cmdline
        assert '--DRBUDDI_disable_initial_rigid' not in cmd
        assert '--DRBUDDI_start_with_diffeomorphic_for_rigid_reg' not in cmd

    assert DRBUDDI(sloppy=True, **common).cmdline.count('--DRBUDDI_stage') == 4
    assert '--DRBUDDI_stage' not in DRBUDDI(sloppy=False, **common).cmdline

    rpe = tmp_path / 'sub-01_dir-PA_dwi.nii.gz'
    _write_dummy_nii(rpe)
    groups = _make_unit('rpe_series', rpe_series=[str(rpe)])
    config = _base_config()
    try:
        for sloppy in (True, False):
            config.execution.sloppy = sloppy
            wf = _build(groups, t2w_sdc=False, name=f'up_down_rigid_{sloppy}')
            node = wf.get_node('drbuddi_sdc_wf.drbuddi')
            assert not isdefined(node.inputs.start_with_diffeomorphic_for_rigid_reg)
            assert not isdefined(node.inputs.disable_initial_rigid)
    finally:
        config.execution.sloppy = False


def test_sloppy_stage_schedules_are_the_defaults_on_the_sloppy_grid():
    """Test that the sloppy schedules keep TORTOISE's default physical sizes on the sloppy grid.

    Image smoothing is a standard deviation in voxels of the ~1 mm working grid.
    field_smoothing is a variance in voxels of each stage's downsampled grid, so
    after the pyramid factor is rescaled it has to follow that stage's voxel size
    squared, not the grid spacing.
    """
    import math
    import re

    from qsiprep.interfaces.tortoise import SLOPPY_DRBUDDI, SLOPPY_EPI_WORKING_RES

    def stages(schedule):
        return [
            tuple(float(v) for v in m)
            for m in re.findall(
                r'cfs=\\\{(\d+):(\d+):([\d.]+)\\\},field_smoothing=\\\{([\d.]+):([\d.]+)\\\}',
                schedule,
            )
        ]

    def check(sloppy, defaults):
        assert len(sloppy) == len(defaults)
        for (niter, f2, s2, u2, t2), (n0, f, s, u, t) in zip(sloppy, defaults, strict=True):
            assert niter < n0
            assert f2 >= 1
            assert s2 * SLOPPY_EPI_WORKING_RES == pytest.approx(s, abs=0.05)
            stage_mm, default_mm = f2 * SLOPPY_EPI_WORKING_RES, f
            assert math.sqrt(u2) * stage_mm == pytest.approx(math.sqrt(u) * default_mm, rel=0.02)
            assert math.sqrt(t2) * stage_mm == pytest.approx(math.sqrt(t) * default_mm, rel=0.05)

    drbuddi_defaults = [(500, 6, 4, 9, 0), (500, 4, 3, 8, 0), (500, 2, 2, 7, 0), (500, 1, 1, 7, 0)]
    assert SLOPPY_DRBUDDI.count('--DRBUDDI_stage') == 4
    check(stages(SLOPPY_DRBUDDI), drbuddi_defaults)
    # the structural joins through its own metric, as in DRBUDDI's defaults
    assert SLOPPY_DRBUDDI.count('CCJacS') == 3
    assert SLOPPY_DRBUDDI.count('CCSK') == 1


def test_sloppy_drbuddi_metrics_resolve_without_fa(tmp_path):
    """Test that every structural metric in the sloppy schedule finds its str_id.

    DRBUDDI drops the FA metric (CC) when it has no FA images, which is always
    the case for an epi fieldmap's b=0s. It then looks up each remaining
    metric's options by its new position in the parsed ``metrics={...}`` list,
    so a CC ahead of CCJacS hands CCJacS the string "CC" and the str_id parse
    throws std::out_of_range.
    """
    import re

    from qsiprep.interfaces.tortoise import DRBUDDI

    up = tmp_path / 'up.nii'
    down = tmp_path / 'down.nii'
    _write_dummy_nii(up, nvols=1)
    _write_dummy_nii(down, nvols=1)
    up_json = tmp_path / 'up.json'
    up_json.write_text('{"PhaseEncodingDirection": "j"}')

    def stage_metrics(fieldmap_type):
        cmd = DRBUDDI(
            fieldmap_type=fieldmap_type,
            sloppy=True,
            blip_up_image=str(up),
            blip_down_image=str(down),
            blip_up_json=str(up_json),
        ).cmdline
        return [
            m.replace('\\', '').split(':')
            for m in re.findall(r'metrics=\\\{(.*?)\\\},restrict', cmd)
        ]

    epi = stage_metrics('epi')
    assert len(epi) == 4
    for metrics in epi:
        # DRBUDDI_Diffeo::SetImagesForMetrics: CC is erased without FA, then the
        # parser's metric strings are indexed by the post-erase position.
        kept = [m for m in metrics if m != 'CC']
        for pos, metric in enumerate(kept):
            if metric.startswith(('CCJacS', 'CCSK')):
                assert 'str_id=' in metrics[pos]
        assert metrics[0] == 'MSJac'
        assert any(m.startswith(('CCJacS', 'CCSK')) for m in metrics)

    # A reverse-PE series gives DRBUDDI FA images, so CC stays in.
    assert all('CC' in metrics for metrics in stage_metrics('rpe_series'))


def test_init_diffprep_hmc_wf_pepolar_always_uses_drbuddi(tmp_path):
    """Test that TORTOISE corrects PEPOLAR with DRBUDDI regardless of --sdc-method.

    The builder no longer rejects TOPUP itself; backend feasibility is owned by
    the grouping validation / config layer, not the workflow builders.
    """
    epi = tmp_path / 'sub-01_epi.nii.gz'
    _write_dummy_nii(epi)
    config = _base_config()
    config.workflow.sdc_method = 'topup'
    try:
        wf = _build(_make_unit('epi', epi=[str(epi)]), False)
        assert wf.get_node('drbuddi_sdc_wf') is not None
    finally:
        config.workflow.sdc_method = 'drbuddi'


def test_sloppy_epi_working_res_only_under_sloppy():
    """Test that the working-grid override is emitted for --sloppy and nowhere else.

    A stock (unpatched) TORTOISE rejects --epi_working_res, so a normal run must
    not emit it. 2.5mm is a deliberate speed choice for smoke tests, not a
    validated registration resolution.
    """
    from qsiprep.interfaces.tortoise import SLOPPY_EPI_WORKING_RES, sloppy_epi_working_res

    config = _base_config()
    try:
        config.execution.sloppy = False
        assert sloppy_epi_working_res() == {}

        config.execution.sloppy = True
        assert sloppy_epi_working_res() == {'epi_working_res': SLOPPY_EPI_WORKING_RES}
    finally:
        config.execution.sloppy = False


def test_drbuddi_epi_working_res_on_the_command_line(tmp_path):
    """Test that the trait renders as --epi_working_res, and is absent when unset."""
    from qsiprep.interfaces.tortoise import DRBUDDI

    for name in ('up.nii', 'up.bmtxt', 'up.json', 'down.nii'):
        (tmp_path / name).write_text('')
    kwargs = {
        'blip_up_image': str(tmp_path / 'up.nii'),
        'blip_up_bmat': str(tmp_path / 'up.bmtxt'),
        'blip_up_json': str(tmp_path / 'up.json'),
        'blip_down_image': str(tmp_path / 'down.nii'),
        'fieldmap_type': 'rpe_series',
    }
    assert '--epi_working_res' not in DRBUDDI(**kwargs).cmdline
    assert '--epi_working_res 2.5' in DRBUDDI(epi_working_res=2.5, **kwargs).cmdline


def test_sloppy_reaches_the_drbuddi_node(tmp_path):
    """Test that --sloppy propagates all the way to the DRBUDDI node's command line."""
    from qsiprep.interfaces.tortoise import SLOPPY_EPI_WORKING_RES

    # GatherDRBUDDIInputs takes epi_fmaps as a File trait, so the reverse-PE
    # series has to exist on disk for the workflow to build.
    rpe = tmp_path / 'sub-01_dir-PA_dwi.nii.gz'
    _write_dummy_nii(rpe)
    groups = _make_unit('rpe_series', rpe_series=[str(rpe)])

    config = _base_config()
    try:
        config.execution.sloppy = True
        wf = _build(groups, t2w_sdc=False, name='sloppy_on')
        node = wf.get_node('drbuddi_sdc_wf.drbuddi')
        assert node.inputs.epi_working_res == SLOPPY_EPI_WORKING_RES

        config.execution.sloppy = False
        wf_off = _build(groups, t2w_sdc=False, name='sloppy_off')
        node_off = wf_off.get_node('drbuddi_sdc_wf.drbuddi')
        assert not isdefined(node_off.inputs.epi_working_res)
    finally:
        config.execution.sloppy = False


def test_unpile_is_recognised_as_sdc_for_reporting():
    """Test that the reportlet gate recognises unpile, which carries no fieldmap.

    ``init_dwi_preproc_wf`` writes the SDC figure for every unit with an unpile
    stage, whatever the head motion method.
    """
    from qsiplan.models import CorrectionMethod

    from qsiprep.tests.preproc_factory import make_preproc_unit
    from qsiprep.workflows.fieldmap.base import unpile_target

    config = _base_config()
    try:
        for hmc in ('tortoise', 'eddy', 'shoreline'):
            config.workflow.hmc_method = hmc
            assert unpile_target(_make_unit('unpile')) == 't2w', hmc

        # A T2w on disk alone does not select unpile.
        t2w = ['/data/sub-01_T2w.nii.gz']
        fieldmapless = make_preproc_unit(['/data/sub-01_dwi.nii.gz'], anat_files=t2w)
        assert unpile_target(fieldmapless) is None
        assert unpile_target(_make_unit(None)) is None
        # A measured fieldmap goes through its own SDC reports instead.
        rpe = _make_unit('rpe_series', rpe_series=['/data/sub-01_dir-PA_dwi.nii.gz'])
        assert unpile_target(rpe) is None
        epi = _make_unit('epi', epi=['/data/sub-01_epi.nii.gz'])
        assert unpile_target(epi) is None

        # A SynB0 unit is corrected by TOPUP after DIFFPREP, not unpile; the
        # reportlet gate counts the TOPUP stage instead.
        synb0 = make_preproc_unit(
            ['/data/sub-01_dwi.nii.gz'],
            method=CorrectionMethod.SYNB0,
            estimation_sources=['/data/sub-01_T1w.nii.gz'],
            anat_files=['/data/sub-01_T1w.nii.gz'],
        )
        assert unpile_target(synb0) is None
        assert synb0.run.stage_with('topup') is not None
    finally:
        config.workflow.hmc_method = 'eddy'


def test_sdc_reportlet_desc_is_registered_in_the_report_spec():
    """Test that the SDC reportlet desc every fieldmap-less correction writes is in the spec.

    A desc absent from reports-spec.yml is written to disk but never shown.
    """
    import yaml

    from qsiprep.data import load as load_data

    spec = yaml.safe_load(load_data('reports-spec.yml').read_text())
    descs = set()
    for section in spec['sections']:
        for r in section.get('reportlets', []):
            bids = r.get('bids')
            if not isinstance(bids, dict):
                continue
            desc = bids.get('desc')
            # some entries carry a list of descs
            descs.update(desc if isinstance(desc, list) else [desc])
    assert 'sdc' in descs
    assert 'sdcT2w' not in descs


def test_non_shelled_rpe_series_uses_the_stock_drbuddi_path(tmp_path):
    """Test that non-shelled reverse-PE series no longer auto-synthesize.

    The old behaviour routed CS-DSI data to a qsiprep-side predicted-shell
    workflow, on the theory that DRBUDDI cannot tensor-fit a usable [b0, FA] from
    a q-space grid. Measurement contradicted that: the plain-tensor FA resolves
    corpus callosum, internal capsule and corona radiata on real HASC55 data and
    lands within ~0.002 correlation of a synthesized-shell target for half the
    runtime. Synthesis is now opt-in via --diffprep-config.
    """
    rpe = tmp_path / 'sub-01_dir-PA_dwi.nii.gz'
    _write_dummy_nii(rpe)

    _base_config()
    wf = _build(
        _make_unit('rpe_series', rpe_series=[str(rpe)]),
        t2w_sdc=False,
        name='dp_nonshelled',
    )
    # Stock DRBUDDI workflow, not the removed synthesis path.
    assert wf.get_node('drbuddi_sdc_wf') is not None
    assert wf.get_node('predict_up_shell') is None
    assert wf.get_node('predict_down_shell') is None
    # The per-direction DIFFPREP split still runs -- that is independent of
    # how DRBUDDI's target is built.
    assert wf.get_node('recombine_rpe_groups') is not None


def test_drbuddi_synth_shell_is_opt_in(tmp_path):
    """Test that the synthesis flags reach DRBUDDI only when explicitly configured.

    A stock (unpatched) TORTOISE rejects --DRBUDDI_synth_shell_bval, so absence
    must mean the flag is never emitted -- not emitted as 0.
    """
    import json as _json

    rpe = tmp_path / 'sub-01_dir-PA_dwi.nii.gz'
    _write_dummy_nii(rpe)
    groups = _make_unit('rpe_series', rpe_series=[str(rpe)])

    config = _base_config()
    try:
        # default: off, and no trait set at all
        wf = _build(groups, t2w_sdc=False, name='dp_synth_off')
        node = wf.get_node('drbuddi_sdc_wf.drbuddi')
        # cmdline is not buildable here -- blip_up_image arrives by connection
        # at runtime. Flag rendering is covered by test_drbuddi_synth_shell_cmdline.
        assert not isdefined(node.inputs.synth_shell_bval)
        assert not isdefined(node.inputs.synth_shell_ndirs)

        # opt-in
        cfg = tmp_path / 'synth_on.json'
        cfg.write_text(_json.dumps({'drbuddi_synth_shell_bval': 1000}))
        config.workflow.diffprep_config = str(cfg)
        wf_on = _build(groups, t2w_sdc=False, name='dp_synth_on')
        node_on = wf_on.get_node('drbuddi_sdc_wf.drbuddi')
        assert node_on.inputs.synth_shell_bval == 1000
        assert node_on.inputs.synth_shell_ndirs == 30
    finally:
        config.workflow.diffprep_config = None


def test_drbuddi_synth_shell_cmdline(tmp_path):
    """Test that the synthesis traits render as the TORTOISE flags."""
    from qsiprep.interfaces.tortoise import DRBUDDI

    for name in ('up.nii', 'up.bmtxt', 'up.json', 'down.nii'):
        (tmp_path / name).write_text('')
    kwargs = {
        'blip_up_image': str(tmp_path / 'up.nii'),
        'blip_up_bmat': str(tmp_path / 'up.bmtxt'),
        'blip_up_json': str(tmp_path / 'up.json'),
        'blip_down_image': str(tmp_path / 'down.nii'),
        'fieldmap_type': 'rpe_series',
    }
    assert '--DRBUDDI_synth_shell_bval' not in DRBUDDI(**kwargs).cmdline
    cmd = DRBUDDI(synth_shell_bval=1000, synth_shell_ndirs=30, **kwargs).cmdline
    assert '--DRBUDDI_synth_shell_bval 1000' in cmd
    assert '--DRBUDDI_synth_shell_ndirs 30' in cmd


def test_diffprep_node_declares_its_threads():
    """Test that DIFFPREP declares its threads, consistent with the other TORTOISE nodes.

    Caveat, measured rather than assumed: OMP_NUM_THREADS does NOT actually bound
    TORTOISEProcess (~1893% CPU at OMP_NUM_THREADS=4 versus ~2071% unconstrained
    on a 24-core host), and neither does ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS.
    This keeps the declaration consistent and correct for tools that do honour it;
    it does not make the node's CPU use match n_procs.
    """
    config = _base_config()
    config.nipype.omp_nthreads = 7
    wf = _build(_make_unit(None), t2w_sdc=False, name='threads_declared')
    node = wf.get_node('diffprep')
    assert node.inputs.num_threads == 7
    # nipype's own accounting must match what the tool is allowed to use
    assert node.n_procs == 7


def test_diffprep_interface_exports_omp_num_threads_to_the_subprocess():
    """Test that OMP_NUM_THREADS is exported to the subprocess.

    The env var goes on inputs.environ (passed to the child), not os.environ.
    """
    from qsiprep.interfaces.tortoise import DIFFPREP

    assert DIFFPREP(num_threads=5).inputs.environ.get('OMP_NUM_THREADS') == '5'


def test_rpe_series_diffprep_nodes_also_declare_threads(tmp_path):
    """Test that the per-PE-direction DIFFPREP nodes also declare threads.

    The per-PE-direction DIFFPREP nodes share diffprep_kwargs, so they inherit it.
    """
    import nibabel as nb
    import numpy as np

    config = _base_config()
    config.nipype.omp_nthreads = 6
    # the rpe path needs the partner series to exist
    partner = tmp_path / 'sub-01_dir-PA_dwi.nii.gz'
    nb.Nifti1Image(np.zeros((4, 4, 4, 6), dtype='float32'), np.eye(4)).to_filename(str(partner))
    rpe = _make_unit('rpe_series', rpe_series=[str(partner)])

    wf = _build(rpe, t2w_sdc=False, name='rpe_threads')
    group_nodes = [n for n in wf._get_all_nodes() if n.name.startswith('diffprep_g')]
    assert group_nodes, 'no per-group DIFFPREP nodes found'
    for node in group_nodes:
        assert node.inputs.num_threads == 6


def test_diffprep_passes_ncores_to_tortoise():
    """Test that DIFFPREP passes --ncores to TORTOISE.

    --ncores is the only knob that actually bounds TORTOISEProcess.

    num_threads only sets OMP_NUM_THREADS, which TORTOISE overrides via
    omp_set_num_threads().
    """
    config = _base_config()
    config.nipype.omp_nthreads = 8
    wf = _build(_make_unit(None), t2w_sdc=False, name='ncores_wired')
    node = wf.get_node('diffprep')
    assert node.inputs.ncores == 8
    # nipype's accounting and the process's real budget must agree
    assert node.n_procs == 8


def _okan_series(tmp_path):
    """Write a smooth two-volume series on an oblique, LPS-stored grid and its transforms.

    Volume 0 is DIFFPREP's reference (identity); volume 1 is moved and has linear and
    quadratic eddy-current terms along the phase axis (y).
    """
    import nibabel as nb
    from nibabel.affines import from_matvec
    from nibabel.eulerangles import euler2mat

    shape = (20, 24, 16)
    affine = from_matvec(euler2mat(0.15, 0.0, 0.1) @ np.diag([-2.0, -2.0, 2.5]), [21, 25, -18])
    index = np.indices(shape, dtype=float)
    volume = 100 + 50 * np.sin(index[0] / 3) * np.cos(index[1] / 4) + 2 * index[2]
    series = tmp_path / 'series.nii'
    nb.Nifti1Image(np.stack([volume, volume], -1).astype('float32'), affine).to_filename(series)

    identity = np.zeros(24)
    identity[7] = 1
    moved = identity.copy()
    moved[:6] = [1.5, -1.0, 0.8, 0.04, -0.03, 0.05]
    moved[6:14] = [0.01, 1.06, -0.02, 2e-4, -1e-4, 1.5e-4, 3e-4, -2e-4]
    rows = [identity, moved]
    transforms = tmp_path / 'series_moteddy_transformations.txt'
    np.savetxt(transforms, rows)
    return series, transforms, rows


def test_diffprep_displacement_fields(tmp_path):
    """Test that each field points from a voxel to where DIFFPREP samples it, in ITK's LPS."""
    import nibabel as nb

    from qsiprep.interfaces.tortoise import DIFFPREPDisplacementFields
    from qsiprep.utils.jacobian import _okan_source_index

    series, transforms, rows = _okan_series(tmp_path)
    res = DIFFPREPDisplacementFields(
        dwi_file=str(series), transformations_file=str(transforms)
    ).run(cwd=str(tmp_path))

    img = nb.load(series)
    assert len(res.outputs.dwi_files) == len(res.outputs.forward_transforms) == 2
    for vol, (dwi_file, field_file) in enumerate(
        zip(res.outputs.dwi_files, res.outputs.forward_transforms, strict=True)
    ):
        np.testing.assert_array_equal(nb.load(dwi_file).dataobj, img.dataobj[..., vol])
        field = nb.load(field_file)
        assert field.shape == img.shape[:3] + (1, 3)
        assert field.header.get_intent()[0] == 'vector'

        index = np.indices(img.shape[:3], dtype=float).reshape(3, -1)
        ras = np.asanyarray(field.dataobj).reshape(-1, 3).T * [[-1], [-1], [1]]
        source = index + np.linalg.solve(img.affine[:3, :3], ras)
        expected = _okan_source_index(rows[vol], img.shape[:3], img.affine).reshape(3, -1)
        np.testing.assert_allclose(source, expected, atol=1e-4)

    np.savetxt(transforms, rows[:1])
    iface = DIFFPREPDisplacementFields(dwi_file=str(series), transformations_file=str(transforms))
    with pytest.raises(ValueError, match='1 DIFFPREP transforms for the 2 volumes'):
        iface.run(cwd=str(tmp_path))


def test_diffprep_fields_reproduce_its_resampling_in_ants(tmp_path):
    """Test that antsApplyTransforms with a field reproduces DIFFPREP's resampling.

    ``resample_with_okan_transform`` is the reconstruction checked against TORTOISE's own
    output; ITK's and scipy's linear interpolation agree wherever the sample is inside the
    grid, so the two must match there.
    """
    if shutil.which('antsApplyTransforms') is None:
        pytest.skip('antsApplyTransforms required for this test')
    import nibabel as nb
    from nipype.interfaces import ants

    from qsiprep.interfaces.tortoise import DIFFPREPDisplacementFields
    from qsiprep.utils.jacobian import _okan_source_index, resample_with_okan_transform

    series, transforms, rows = _okan_series(tmp_path)
    fields = DIFFPREPDisplacementFields(
        dwi_file=str(series), transformations_file=str(transforms)
    ).run(cwd=str(tmp_path))
    expected = nb.load(
        resample_with_okan_transform(str(series), str(transforms), str(tmp_path / 'expected.nii'))
    ).get_fdata()

    shape = expected.shape[:3]
    for vol, (dwi_file, field_file) in enumerate(
        zip(fields.outputs.dwi_files, fields.outputs.forward_transforms, strict=True)
    ):
        out = ants.ApplyTransforms(
            dimension=3,
            input_image=dwi_file,
            reference_image=dwi_file,
            transforms=[field_file],
            interpolation='Linear',
            output_image=str(tmp_path / f'ants_{vol}.nii.gz'),
        ).run(cwd=str(tmp_path))
        ours = nb.load(out.outputs.output_image).get_fdata()

        source = _okan_source_index(rows[vol], shape, nb.load(series).affine)
        inside = np.all(
            [(source[axis] >= 1) & (source[axis] <= shape[axis] - 2) for axis in range(3)],
            axis=0,
        )
        assert inside.mean() > 0.5
        np.testing.assert_allclose(ours[inside], expected[..., vol][inside], rtol=1e-4)


@pytest.mark.parametrize(
    ('extra_args', 'deferred'),
    [
        ([], True),
        (['--niter', '3'], True),
        (['--gibbs 1'], True),
        (['--repol', '1'], True),
        (['--s2v 1'], False),
        # TORTOISE scales only its own final output for drift, not DIFFPREP's
        (['--big_delta 0.03 --drift linear'], True),
        (['--denoising', 'for_reg'], False),
    ],
)
def test_defer_diffprep_resampling(extra_args, deferred):
    from qsiprep.interfaces.tortoise import defer_diffprep_resampling

    assert defer_diffprep_resampling(extra_args) is deferred


@pytest.mark.parametrize(
    ('settings', 'message'),
    [
        ({'extra_args': ['--rot_eddy_center', 'center_voxel']}, 'Set the "rot_eddy_center" key'),
        ({'extra_args': ['--repol 1 --rot_eddy_center isocenter']}, 'Set the "rot_eddy_center"'),
        ({'rot_eddy_center': 'centre_voxel'}, "it must be one of 'isocenter'"),
    ],
)
def test_diffprep_config_refuses_a_center_qsiprep_cannot_follow(tmp_path, settings, message):
    """Test that the center is set only by its key, to a value QSIPrep can reproduce."""
    import json as _json

    from qsiprep.utils.diffprep_config import load_diffprep_config

    cfg = tmp_path / 'cfg.json'
    cfg.write_text(_json.dumps(settings))
    with pytest.raises(ValueError, match=message):
        load_diffprep_config(str(cfg))


@pytest.mark.parametrize('center', ['isocenter', 'center_voxel', 'center_slice'])
def test_diffprep_center_reaches_every_consumer(tmp_path, center):
    """Test that DIFFPREP, its displacement fields and its Jacobian share one center."""
    import json as _json

    from qsiprep.interfaces.tortoise import DIFFPREP_CENTER_TEXT

    config = _base_config()
    cfg = tmp_path / 'cfg.json'
    cfg.write_text(_json.dumps({'rot_eddy_center': center}))
    config.workflow.diffprep_config = str(cfg)
    try:
        wf = _build(_make_unit(), t2w_sdc=False, name='dp_center')
    finally:
        config.workflow.diffprep_config = None

    for node in ('diffprep', 'ec_jacobian', 'diffprep_warps'):
        assert wf.get_node(node).inputs.rot_eddy_center == center, node
    assert f'centered on {DIFFPREP_CENTER_TEXT[center]}.' in wf.__desc__


@pytest.mark.parametrize('rpe', [False, True])
@pytest.mark.parametrize('extra_args', [[], ['--s2v', '1']])
def test_diffprep_output_is_resampled_from_its_input(tmp_path, extra_args, rpe):
    """Test that the outputs are resampled from DIFFPREP's input unless extra_args prevent it."""
    import json as _json

    config = _base_config()
    cfg = tmp_path / 'cfg.json'
    cfg.write_text(_json.dumps({'extra_args': extra_args}))
    config.workflow.diffprep_config = str(cfg)
    unit = _make_unit()
    if rpe:
        rpe_file = tmp_path / 'sub-01_dir-PA_dwi.nii.gz'
        _write_dummy_nii(rpe_file, nvols=2)
        unit = _make_unit('rpe_series', rpe_series=[str(rpe_file)])
    try:
        wf = _build(unit, t2w_sdc=False, name='dp_fields')
    finally:
        config.workflow.diffprep_config = None

    deferred = not extra_args
    source = wf.get_node('diffprep_warps' if deferred else 'split_outputs')
    edge = wf._graph.get_edge_data(source, wf.get_node('outputnode'))
    assert ('dwi_files', 'dwi_files_to_transform') in edge['connect']
    assert ('forward_transforms', 'to_dwi_ref_affines') in edge['connect']
    assert (wf.get_node('diffprep_warps') is not None) == deferred
    if rpe:
        # The groups' uncorrected series are recombined only for the fields
        recombine = wf.get_node('recombine_rpe_groups')
        for group_id in (1, 2):
            edge = wf._graph.get_edge_data(wf.get_node(f'diffprep_g{group_id}'), recombine)
            connection = ('uncorrected_dwi_file', f'group{group_id}_uncorrected_dwi_file')
            assert (connection in edge['connect']) == deferred
        if deferred:
            edge = wf._graph.get_edge_data(recombine, source)
            assert ('uncorrected_dwi_file', 'dwi_file') in edge['connect']


@pytest.mark.integration
@pytest.mark.diffprep
def test_reconstructed_transform_reproduces_moteddy(tmp_path, working_dir):
    """Test that the reconstructed transform reproduces TORTOISE's own output.

    The ship gate: our reconstruction must match TORTOISE's own output.

    Reproducing ``_moteddy.nii`` validates the *combined* motion+EC map, which
    is what pins the parameter convention. Splitting the EC determinant out of
    it is licensed separately, by DIFFPREP's motion component being rigid
    (columns 0-5), unlike SHORELine's affine default. Both must hold.
    """
    from pathlib import Path

    import nibabel as nb
    import numpy as np

    from qsiprep.utils.jacobian import resample_with_okan_transform

    work = Path(working_dir)

    def _one(pattern):
        # next() on an empty rglob raises StopIteration, which pytest reports
        # without naming the pattern that found nothing.
        found = sorted(work.rglob(pattern))
        assert found, f'No {pattern} under {work}; DIFFPREP did not run or its output was pruned.'
        return found[0]

    transformations = _one('*_moteddy_transformations.txt')
    tortoise_output = transformations.with_name(
        transformations.name.replace('_transformations.txt', '.nii')
    )
    imported = transformations.with_name(
        transformations.name.replace('_moteddy_transformations.txt', '.nii')
    )

    ours = resample_with_okan_transform(
        str(imported), str(transformations), str(tmp_path / 'ours.nii.gz')
    )
    mine = np.asanyarray(nb.load(ours).dataobj)
    theirs = np.asanyarray(nb.load(str(tortoise_output)).dataobj)

    inside = theirs > np.percentile(theirs, 60)
    r = np.corrcoef(mine[inside], theirs[inside])[0, 1]
    assert r > 0.99, (
        f'Reconstructed motion+eddy resampling vs TORTOISE _moteddy.nii: '
        f'r={r:.5f}. Below 0.99 means the 24-parameter convention is wrong, '
        'and the EC Jacobian must NOT ship -- fall back to documenting the gap.'
    )
