"""HMC + SDC backend that wraps TORTOISEV4 DIFFPREP.

HMC + SDC backend that wraps TORTOISEV4 DIFFPREP
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: init_diffprep_hmc_wf

DIFFPREP fits a signal model over arbitrary q-space and corrects **head motion
and eddy currents on shelled and non-shelled data** (where FSL eddy cannot run).
Susceptibility distortion correction is performed with **TORTOISE-native** tools
where possible:

* reverse-PE (``epi`` / ``rpe_series``) -> DRBUDDI (:func:`init_drbuddi_wf`)
* GRE / phase fieldmaps, SyN and unpile -> qsiprep's fieldmap machinery
  (:func:`init_sdc_wf`)
* no fieldmap -> SynB0 + TOPUP after DIFFPREP, else HMC only

This mirrors the SDC coverage of :func:`~qsiprep.workflows.dwi.fsl.init_fsl_hmc_wf`.
"""

import numpy as np
from nipype.interfaces import ants
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe
from niworkflows.engine.workflows import LiterateWorkflow as Workflow

from ... import config
from ...interfaces.gradients import ExtractB0s, SliceQC
from ...interfaces.jacobian import OkanQuadraticJacobian
from ...interfaces.nilearn import EnhanceB0
from ...interfaces.shoreline import CalculateCNR
from ...interfaces.tortoise import (
    DIFFPREP,
    DIFFPREP_CENTER_TEXT,
    ConcatenateDIFFPREPGroups,
    DIFFPREPDisplacementFields,
    DIFFPREPMotionParams,
    DIFFPREPSplitOutputs,
    SplitDWIsByDistortionGroup,
    SynthesizeDWIs,
    TORTOISEConvert,
    defer_diffprep_resampling,
    generate_diffprep_boilerplate,
)
from ...utils.bids import find_bval
from ...utils.diffprep_config import load_diffprep_config
from ...utils.gpu import gpu_enabled
from ...utils.sdc import eddy_applies_topup
from ..fieldmap.base import NO_SDC_DESC, SDC_ANAT_CONNECTIONS, init_gre_seed_wf, init_sdc_wf
from ..fieldmap.drbuddi import init_drbuddi_wf, seeds_from_gre
from ..fieldmap.synb0 import connect_post_hmc_synb0_topup
from .gradwarp import (
    connect_gradwarp_coreg_reference,
    connect_gradwarp_sdc_reference,
    connect_gradwarp_sdc_volumes,
    resolve_gradwarp_plan,
)
from .util import init_dwi_reference_wf, tortoise_convert_mem_gb

# BIDS PhaseEncodingDirection axes already match what TORTOISEProcess expects
# in its own JSON input -- TORTOISE consumes "i", "j", "k" (with optional "-")
# straight from the BIDS sidecar.
_VALID_PE = {'i', 'i-', 'j', 'j-', 'k', 'k-'}


def _as_transform_list(value):
    """Wrap a single transform path in a list for MapNode/MultiObject inputs.

    Deliberately not named ``_listify``: ``resampling._listify`` has different
    semantics (it asserts single-element-ness and passes ``Undefined``
    through), and this module calls ``gradwarp`` helpers that use *that* one.
    """
    return [value]


def _resolve_phase_encoding(pe_dir):
    """Validate a BIDS PhaseEncodingDirection value, falling back to 'j'."""
    if pe_dir in _VALID_PE:
        return pe_dir
    config.loggers.workflow.warning(
        'PhaseEncodingDirection %r is missing or unrecognized; assuming "j" '
        '(anterior-posterior) for DIFFPREP.',
        pe_dir,
    )
    return 'j'


def _write_sidecar_json(nii_file, phase_encoding_direction, working_dir=None):
    """Write a BIDS-style JSON sidecar that TORTOISEProcess can read.

    Function-node helper. Writes a BIDS-style JSON sidecar with the same
    basename as ``nii_file`` so TORTOISEProcess can read PhaseEncodingDirection
    from it.

    The sidecar goes into this node's own cwd, not next to ``nii_file``; only
    the basename is reused. Keeping the output in the node's directory lets the
    ``copyfile=True`` propagation to the ``diffprep`` node stage a valid sidecar
    even after the upstream node's cache is cleared.

    Every import is local: nipype runs a Function node's source on its own,
    so module-level imports are not visible here.
    """
    import json
    import os
    import os.path as op

    base = op.basename(nii_file)
    if base.endswith('.nii.gz'):
        base = base[: -len('.nii.gz')]
    elif base.endswith('.nii'):
        base = base[: -len('.nii')]
    out_dir = working_dir if working_dir else os.getcwd()
    json_file = op.abspath(op.join(out_dir, base + '.json'))
    with open(json_file, 'w') as fobj:
        json.dump({'PhaseEncodingDirection': phase_encoding_direction}, fobj)
    return json_file


def _write_pe_json_node(name):
    """Create a function-node that writes a PhaseEncodingDirection sidecar for TORTOISE."""
    return pe.Node(
        niu.Function(
            input_names=['nii_file', 'phase_encoding_direction', 'working_dir'],
            output_names=['json_file'],
            function=_write_sidecar_json,
        ),
        name=name,
    )


def _diffprep_run_bvals(unit):
    """Read the b-values of each DIFFPREP run, or ``None`` when a series has no ``.bval``.

    A reverse-PE series is corrected by one DIFFPREP run per phase-encoding
    polarity, and every other unit by a single run.
    """
    if unit.has_bidirectional_dwi:
        runs = [list(unit.plus_files), list(unit.minus_files)]
    else:
        runs = [list(unit.dwi_files)]
    run_bvals = []
    for files in runs:
        bvals = []
        for path in files:
            bval_file = find_bval(path)
            if bval_file is None:
                return None
            bvals.append(np.loadtxt(bval_file, ndmin=1))
        run_bvals.append(np.concatenate(bvals))
    return run_bvals


def _build_rpe_diffprep_stage(
    workflow,
    inputnode,
    diffprep_kwargs,
    pe_axis,
    b0_threshold,
    n_procs,
    mem_gb,
    sidecars,
    uncorrected,
):
    """Wire the per-phase-encoding-direction DIFFPREP stage for ``rpe_series``.

    Mirrors TORTOISE's own ``for(int PE=0;PE<2;PE++)`` loop: the already-merged
    (denoised + b0-harmonized) series is re-split into its two PE groups, each
    single-PE group is corrected by its own DIFFPREP run, and the two corrected
    outputs are recombined in the original volume order. The returned node
    exposes the same outputs as a single DIFFPREP node, so everything
    downstream (split, QC, CNR, motion params, DRBUDDI) is identical;
    ``uncorrected`` says whether that includes ``uncorrected_dwi_file``.

    Returns
    -------
    nipype.pipeline.engine.Node
        The ``ConcatenateDIFFPREPGroups`` node providing the recombined outputs.
    """
    split_groups = pe.Node(
        SplitDWIsByDistortionGroup(pe_axis=pe_axis, b0_threshold=b0_threshold, sidecars=sidecars),
        name='split_rpe_groups',
        mem_gb=mem_gb,
    )
    workflow.connect([
        (inputnode, split_groups, [
            ('dwi_file', 'dwi_file'),
            ('bval_file', 'bval_file'),
            ('bvec_file', 'bvec_file'),
            ('original_files', 'original_files'),
        ]),
    ])  # fmt:skip

    recombine = pe.Node(ConcatenateDIFFPREPGroups(), name='recombine_rpe_groups', mem_gb=mem_gb)
    workflow.connect([
        (split_groups, recombine, [('group_assignments', 'group_assignments')]),
    ])  # fmt:skip

    for group_id in (1, 2):
        convert = pe.Node(TORTOISEConvert(), name=f'tortoise_convert_g{group_id}', mem_gb=mem_gb)
        write_json = _write_pe_json_node(f'write_pe_json_g{group_id}')
        diffprep = pe.Node(
            DIFFPREP(**diffprep_kwargs),
            name=f'diffprep_g{group_id}',
            n_procs=n_procs,
        )
        workflow.connect([
            (split_groups, convert, [
                (f'group{group_id}_dwi_file', 'dwi_file'),
                (f'group{group_id}_bval_file', 'bval_file'),
                (f'group{group_id}_bvec_file', 'bvec_file'),
            ]),
            (convert, write_json, [('dwi_file', 'nii_file')]),
            (split_groups, write_json, [(f'group{group_id}_pe_dir', 'phase_encoding_direction')]),
            (convert, diffprep, [
                ('dwi_file', 'dwi_file'),
                ('bmtxt_file', 'bmtxt_file'),
            ]),
            (write_json, diffprep, [('json_file', 'json_file')]),
            (diffprep, recombine, [
                ('corrected_dwi_file', f'group{group_id}_dwi_file'),
                ('corrected_bmtxt_file', f'group{group_id}_bmtxt_file'),
                ('transformations_file', f'group{group_id}_transformations_file'),
            ]),
        ])  # fmt:skip
        if uncorrected:
            workflow.connect([
                (diffprep, recombine, [
                    ('uncorrected_dwi_file', f'group{group_id}_uncorrected_dwi_file'),
                ]),
            ])  # fmt:skip

    return recombine


def init_diffprep_hmc_wf(
    unit,
    source_file,
    t2w_sdc,
    name='diffprep_hmc_wf',
):
    """Build an HMC + SDC workflow that uses TORTOISEV4 DIFFPREP.

    HMC + SDC workflow that uses TORTOISEV4 DIFFPREP for motion + eddy
    correction, and TORTOISE-native SDC (DRBUDDI) or qsiprep's own fieldmap
    machinery.

    Drop-in peer of :func:`~qsiprep.workflows.dwi.fsl.init_fsl_hmc_wf` with an
    identical inputnode/outputnode contract. DIFFPREP's corrected series feeds
    QC, CNR and SDC estimation; the output is resampled from the series DIFFPREP
    read, with each volume's transform as a displacement field, unless
    ``extra_args`` make the corrected series more than that resampling
    (:func:`~qsiprep.interfaces.tortoise.defer_diffprep_resampling`).

    Parameters
    ----------
    unit : :class:`~qsiplan.adapters.PreprocUnit`
        The DWI series to correct together and the fieldmap that corrects them.
    source_file : str
        Path to the source DWI file (used for report naming).
    t2w_sdc : bool
        Whether a T2w image is available for distortion correction (used for
        DRBUDDI's multi-modal registration).
    name : str, optional
        Workflow name.
    """
    workflow = Workflow(name=name)

    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'dwi_file',
                'bvec_file',
                'bval_file',
                'json_file',
                'original_files',
                't1_preproc',
                't1_brain',
                't1_mask',
                't1_seg',
                't1_2_mni_reverse_transform',
                't2w_unfatsat',
                'gradwarp_field',
                'to_template_affine_transform',
                'acpc_inv_transform',
                'dwi_sampling_grid',
            ]
        ),
        name='inputnode',
    )

    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'b0_template',
                'dwiref_anchor',
                'b0_template_mask',
                'pre_sdc_template',
                'hmc_optimization_data',
                'sdc_method',
                'slice_quality',
                'motion_params',
                'ec_file',
                'ec_jacobian_images',
                'cnr_map',
                'bvec_files_to_transform',
                'dwi_files_to_transform',
                'b0_indices',
                'bval_files',
                'to_dwi_ref_affines',
                'to_dwi_ref_warps',
                'sdc_scaling_images',
                'fieldmap_type',
                # Only defined when a GRE fieldmap was used
                'fieldmap_motion',
                'b0_up_image',
                'b0_up_corrected_image',
                'b0_down_image',
                'b0_down_corrected_image',
                'up_fa_image',
                'up_fa_corrected_image',
                'down_fa_image',
                'down_fa_corrected_image',
                't2w_image',
            ],
        ),
        name='outputnode',
    )

    # Whether a spatial gradwarp field exists for this unit. It gates two
    # things: gradwarp-correcting SDC estimation inputs (see the note above
    # connect_gradwarp_sdc_volumes in gradwarp.py) and gradwarp-correcting the
    # b=0 that coregistration is estimated from (see the note above
    # connect_gradwarp_coreg_reference).
    #
    # No TOPUP carve-out applies here: every SDC warp this backend produces is
    # carried out in to_dwi_ref_warps and applied downstream of gradwarp. The
    # SDC half covers the DRBUDDI, GRE/SyN/unpile and SynB0 + TOPUP branches.
    gradwarp_plan = resolve_gradwarp_plan(unit)
    has_gradwarp = gradwarp_plan is not None and gradwarp_plan.warp_dim is not None

    # Several nodes below hold the whole series as float32; size their memory
    # from the data rather than guessing.
    series_mem_gb = tortoise_convert_mem_gb(list(unit.dwi_files))

    # A SynB0 estimation is corrected by TOPUP after DIFFPREP, from the
    # motion-corrected b=0 and a synthetic b=0 generated from it.
    use_synb0_topup = unit.run.stage_with('topup') is not None and not eddy_applies_topup(unit)
    # A GRE fieldmap that lists this unit's DWI without being the applied
    # correction seeds DRBUDDI when a reverse-PE pair was preferred to it.
    gre_drbuddi_init = seeds_from_gre(unit)

    # Load any user-supplied DIFFPREP config (or our defaults)
    diffprep_cfg = load_diffprep_config(config.workflow.diffprep_config)
    # "use_cuda" counts as user intent only when the user's own config file sets
    # it -- the shipped default must not "conflict" with --gpu on every run.
    _legacy_use_cuda = diffprep_cfg.get('use_cuda') if config.workflow.diffprep_config else None
    diffprep_gpu = gpu_enabled('diffprep', config_file_value=_legacy_use_cuda)
    drbuddi_gpu = gpu_enabled('drbuddi', config_file_value=_legacy_use_cuda)

    rot_eddy_center = diffprep_cfg['rot_eddy_center']
    config.loggers.workflow.info(
        'DIFFPREP rotation and eddy-current center (rot_eddy_center=%s): %s. QSIPrep applies '
        "DIFFPREP's transforms about the same center, in the final resampling and the "
        'eddy-current Jacobian.',
        rot_eddy_center,
        DIFFPREP_CENTER_TEXT[rot_eddy_center],
    )
    if rot_eddy_center == 'center_slice':
        config.loggers.workflow.warning(
            'rot_eddy_center "center_slice": TORTOISE\'s help describes it as the in-plane '
            'isocenter on the central slice (0, 0, center slice), but DIFFPREP computes it as '
            'the center voxel of the image, exactly as "center_voxel". QSIPrep follows what '
            'DIFFPREP computes.'
        )

    synth_shell_bval = diffprep_cfg.get('drbuddi_synth_shell_bval')

    pe_dir = _resolve_phase_encoding(unit.pe_dir or None)

    correction_mode = diffprep_cfg['correction_mode']

    # --sloppy uses ONLY --niter 0 plus rigid-only correction. Clearing
    # ``is_human_brain`` would also disable the iterative pass but is not a
    # speed knob: it changes DIFFPREP's auto-masking. And --niter 0 alone does
    # not bound runtime on low-b data (the
    # always-run first pass fits a 24-parameter quadratic per volume), so the
    # correction mode is dropped to 'motion' as well.
    effective_correction_mode = correction_mode
    if config.execution.sloppy:
        effective_correction_mode = 'motion'
        sloppy_kwargs = {'niter': 0}
        config.loggers.workflow.warning(
            '--sloppy: running DIFFPREP rigid-only (-c motion, --niter 0) instead '
            'of %s. Eddy-current correction is DISABLED; this is for smoke-testing '
            'the pipeline, not for real data.',
            correction_mode,
        )
    else:
        sloppy_kwargs = {}

    # Described after the --sloppy downgrade so the methods section reports the
    # correction that actually ran, not the one that was asked for.
    workflow.__desc__ = generate_diffprep_boilerplate(
        effective_correction_mode,
        run_bvals=_diffprep_run_bvals(unit),
        b0_id=diffprep_cfg['b0_id'],
        is_human_brain=diffprep_cfg['is_human_brain'],
        niter=sloppy_kwargs.get('niter'),
        extra_args=diffprep_cfg['extra_args'],
        rot_eddy_center=rot_eddy_center,
    )

    diffprep_kwargs = dict(
        # num_threads only sets OMP_NUM_THREADS, which TORTOISEProcess ignores
        # (it sizes its thread pool from hardware concurrency and calls
        # omp_set_num_threads itself); ncores is the knob that actually bounds
        # it, so nipype's n_procs declaration and real CPU use agree.
        num_threads=config.nipype.omp_nthreads,
        ncores=config.nipype.omp_nthreads,
        # Only forwarded when explicitly set: the right value depends on the
        # GPU/CPU balance of the node, and TORTOISE's own default should stand
        # rather than qsiprep inventing one.
        **(
            {'gpu_cpu_ratio': config.workflow.tortoise_gpu_cpu_ratio}
            if config.workflow.tortoise_gpu_cpu_ratio
            else {}
        ),
        correction_mode=effective_correction_mode,
        b0_id=diffprep_cfg['b0_id'],
        is_human_brain=diffprep_cfg['is_human_brain'],
        rot_eddy_center=rot_eddy_center,
        extra_args=diffprep_cfg['extra_args'],
        use_cuda=diffprep_gpu,
        **sloppy_kwargs,
    )

    defer_resampling = defer_diffprep_resampling(diffprep_cfg['extra_args'])

    # DIFFPREP stage. A reverse-PE *series* is corrected once per phase-encoding
    # direction (DIFFPREP models a single phase axis / single b=0 reference for
    # a whole file), then recombined; every other case is a single DIFFPREP run.
    # Both expose the same outputs via ``corrected_node``.
    if unit.has_bidirectional_dwi:
        corrected_node = _build_rpe_diffprep_stage(
            workflow,
            inputnode,
            diffprep_kwargs,
            pe_axis=pe_dir[0],
            b0_threshold=config.workflow.b0_threshold,
            n_procs=config.nipype.omp_nthreads,
            mem_gb=series_mem_gb,
            sidecars=unit.sidecar_overrides(),
            uncorrected=defer_resampling,
        )
    else:
        # Convert gzipped niftis + FSL gradients into TORTOISE format (.nii + .bmtxt).
        tortoise_convert = pe.Node(
            TORTOISEConvert(), name='tortoise_convert', mem_gb=series_mem_gb
        )

        # TORTOISE reads PhaseEncodingDirection from a BIDS-style JSON next to the
        # .nii. Generate one so DIFFPREP can pick the right phase axis.
        write_pe_json = _write_pe_json_node('write_pe_json')
        write_pe_json.inputs.phase_encoding_direction = pe_dir

        diffprep = pe.Node(
            DIFFPREP(**diffprep_kwargs),
            name='diffprep',
            n_procs=config.nipype.omp_nthreads,
        )
        workflow.connect([
            (inputnode, tortoise_convert, [
                ('dwi_file', 'dwi_file'),
                ('bval_file', 'bval_file'),
                ('bvec_file', 'bvec_file'),
            ]),
            (tortoise_convert, write_pe_json, [('dwi_file', 'nii_file')]),
            (tortoise_convert, diffprep, [
                ('dwi_file', 'dwi_file'),
                ('bmtxt_file', 'bmtxt_file'),
            ]),
            (write_pe_json, diffprep, [('json_file', 'json_file')]),
        ])  # fmt:skip

        corrected_node = diffprep

    split_outputs = pe.Node(
        DIFFPREPSplitOutputs(b0_threshold=config.workflow.b0_threshold),
        name='split_outputs',
        mem_gb=series_mem_gb,
    )

    motion_params = pe.Node(DIFFPREPMotionParams(), name='motion_params')

    # Build a pre-SDC template from the corrected b=0 series for the report.
    extract_b0s = pe.Node(
        ExtractB0s(b0_threshold=config.workflow.b0_threshold),
        name='extract_b0s',
    )
    enhance_pre_sdc = pe.Node(EnhanceB0(), name='enhance_pre_sdc')

    # A "true" b0 reference for downstream coregistration (matches fsl path).
    b0_ref_for_coreg = init_dwi_reference_wf(
        gen_report=False,
        desc='b0_for_coreg',
        name='b0_ref_for_coreg',
        source_file=source_file,
    )

    # Slice-wise QC for the carpet plot: fit a MAPMRI model to the corrected DWI
    # and synthesize an "ideal" volume at every corrected gradient, then score
    # observed-vs-ideal per slice with the same SliceQC node SHORELine uses.
    synth_dwis = pe.Node(
        SynthesizeDWIs(num_threads=config.nipype.omp_nthreads),
        name='synth_dwis',
        n_procs=config.nipype.omp_nthreads,
        mem_gb=series_mem_gb,
    )
    slice_qc = pe.Node(SliceQC(), name='slice_qc')

    # CNR from the same MAPMRI synthesis, using SHORELine's CalculateCNR so the
    # map means the same thing (per-voxel var(predicted) / var(predicted -
    # observed)) as it does for the other backends. DIFFPREP emits no CNR of its
    # own, and the map is a required downstream ApplyTransforms input.
    calculate_cnr = pe.Node(CalculateCNR(), name='calculate_cnr', mem_gb=2)

    # TORTOISE eddy-current Jacobian, for Jacobian weighting. Built from
    # effective_correction_mode (post-sloppy), not the configured
    # correction_mode: passing the configured value would attempt quadratic
    # recovery from motion-only transforms on every --sloppy run. 'cubic' is
    # a valid, existing DIFFPREP mode that OkanQuadraticJacobian does not
    # implement a determinant for. Whether this run's eddy-current component
    # was applied, unmodulated (cubic), or simply did not occur (motion) is
    # derived from ``effective_correction_mode`` by
    # ``jacobian_provenance.jacobian_provenance_for`` for the sidecar, rather
    # than recorded here.
    ec_jacobian = pe.Node(
        OkanQuadraticJacobian(
            correction_mode=effective_correction_mode,
            rot_eddy_center=rot_eddy_center,
        ),
        name='ec_jacobian',
    )

    workflow.connect([
        (corrected_node, split_outputs, [
            ('corrected_dwi_file', 'corrected_dwi_file'),
            ('corrected_bmtxt_file', 'corrected_bmtxt_file'),
        ]),
        (corrected_node, motion_params, [('transformations_file', 'transformations_file')]),

        (split_outputs, outputnode, [
            ('bvec_files', 'bvec_files_to_transform'),
            ('bval_files', 'bval_files'),
            ('b0_indices', 'b0_indices'),
        ]),
        (motion_params, outputnode, [
            ('spm_motion_file', 'motion_params'),
            ('diffprep_ec_file', 'ec_file'),
        ]),

        # Eddy-current Jacobian: evaluated on the DIFFPREP input grid (the
        # grid _moteddy.nii -- and thus extract_b0s.b0_average -- is in), not
        # the output grid.
        (corrected_node, ec_jacobian, [('transformations_file', 'transformations_file')]),
        (extract_b0s, ec_jacobian, [('b0_average', 'reference_image')]),
        (ec_jacobian, outputnode, [('ec_jacobian_images', 'ec_jacobian_images')]),

        # Pre-SDC enhancement (report)
        (corrected_node, extract_b0s, [('corrected_dwi_file', 'dwi_series')]),
        (split_outputs, extract_b0s, [('b0_indices', 'b0_indices')]),
        (extract_b0s, enhance_pre_sdc, [('b0_average', 'b0_file')]),
        (enhance_pre_sdc, outputnode, [('enhanced_file', 'pre_sdc_template')]),

        # b0 reference for coregistration (b0_template is wired below: on the
        # SynB0 + TOPUP path it has to be the SDC-corrected b=0, not the raw one)
        (inputnode, b0_ref_for_coreg, [
            ('t1_brain', 'inputnode.t1_brain'),
            ('t1_mask', 'inputnode.t1_mask'),
        ]),
        (b0_ref_for_coreg, outputnode, [('outputnode.dwi_mask', 'b0_template_mask')]),

        # Carpet-plot QC + CNR (both from the shared MAPMRI synthesis)
        (corrected_node, synth_dwis, [
            ('corrected_dwi_file', 'dwi_file'),
            ('corrected_bmtxt_file', 'bmtxt_file'),
        ]),
        (b0_ref_for_coreg, synth_dwis, [('outputnode.dwi_mask', 'mask_file')]),
        (split_outputs, slice_qc, [('dwi_files', 'uncorrected_dwi_files')]),
        (synth_dwis, slice_qc, [
            ('per_volume_synth', 'ideal_image_files'),
            ('qc_mask', 'mask_image'),
        ]),
        (slice_qc, outputnode, [('slice_stats', 'slice_quality')]),
        (split_outputs, calculate_cnr, [('dwi_files', 'hmc_warped_images')]),
        (synth_dwis, calculate_cnr, [
            ('per_volume_synth', 'predicted_images'),
            ('qc_mask', 'mask_image'),
        ]),
        (calculate_cnr, outputnode, [('cnr_image', 'cnr_map')]),
    ])  # fmt:skip

    # The hmc slot (to_dwi_ref_affines) takes displacement fields as well as affines.
    # The b-vectors are DIFFPREP's rotated ones either way: ComposeTransforms leaves
    # fields out of the affine it reorients them with.
    if defer_resampling:
        diffprep_warps = pe.Node(
            DIFFPREPDisplacementFields(rot_eddy_center=rot_eddy_center),
            name='diffprep_warps',
            mem_gb=series_mem_gb,
        )
        workflow.connect([
            (corrected_node, diffprep_warps, [
                ('uncorrected_dwi_file', 'dwi_file'),
                ('transformations_file', 'transformations_file'),
            ]),
            (diffprep_warps, outputnode, [
                ('dwi_files', 'dwi_files_to_transform'),
                ('forward_transforms', 'to_dwi_ref_affines'),
            ]),
        ])  # fmt:skip
    else:
        workflow.connect([
            (split_outputs, outputnode, [
                ('dwi_files', 'dwi_files_to_transform'),
                ('forward_transforms', 'to_dwi_ref_affines'),
            ]),
        ])  # fmt:skip

    # The b=0 that coregistration sees must have been through every transform
    # that precedes coregistration in the composed chain. On the SynB0 + TOPUP
    # path the field is estimated from DIFFPREP's output, so it is applied here,
    # together with gradwarp when there is one; the other branches correct the
    # reference inside init_sdc_wf or DRBUDDI.
    #
    # Both go into one resampling, in chain order (gradwarp, then SDC). ANTs
    # applies a transform list last-first -- see ComposeTransforms, which
    # reverses its native-to-target order before handing it over -- so the SDC
    # warp is listed first and the gradwarp field second. Correcting here rather
    # than downstream of b0_ref_for_coreg keeps b0_template_mask, which that
    # workflow also produces, in the same geometry as the reference itself.
    sdc_warp_port = None
    if use_synb0_topup:
        synb0_topup_wf = connect_post_hmc_synb0_topup(
            workflow, unit, inputnode, (extract_b0s, 'b0_average'), source_file, has_gradwarp
        )
        sdc_warp_port = (synb0_topup_wf, 'outputnode.out_warp')

    if sdc_warp_port is not None:
        sdc_warp_node, sdc_warp_field = sdc_warp_port
        apply_sdc_to_b0 = pe.Node(
            ants.ApplyTransforms(interpolation='LanczosWindowedSinc', float=True),
            name='apply_sdc_to_b0',
        )
        workflow.connect([
            (extract_b0s, apply_sdc_to_b0, [
                ('b0_average', 'input_image'),
                ('b0_average', 'reference_image'),
            ]),
            (apply_sdc_to_b0, b0_ref_for_coreg, [('output_image', 'inputnode.b0_template')]),
        ])  # fmt:skip

        if has_gradwarp:
            sdc_then_gradwarp = pe.Node(niu.Merge(2), name='sdc_then_gradwarp')
            workflow.connect([
                (sdc_warp_node, sdc_then_gradwarp, [(sdc_warp_field, 'in1')]),
                (inputnode, sdc_then_gradwarp, [('gradwarp_field', 'in2')]),
                (sdc_then_gradwarp, apply_sdc_to_b0, [('out', 'transforms')]),
            ])  # fmt:skip
        else:
            workflow.connect([
                (sdc_warp_node, apply_sdc_to_b0, [
                    ((sdc_warp_field, _as_transform_list), 'transforms'),
                ]),
            ])  # fmt:skip
    else:
        workflow.connect([
            (extract_b0s, b0_ref_for_coreg, [('b0_average', 'inputnode.b0_template')]),
        ])  # fmt:skip

    # SDC decision tree (TORTOISE-native where possible).

    # 1. PEPOLAR -> DRBUDDI. Both an ``epi`` fieldmap (a reverse-PE b=0/EPI in
    #    fmap/) and a reverse-PE *series* (``rpe_series``) land here. Non-shelled
    #    series take the same path; DRBUDDI's plain tensor fit is adequate for a
    #    q-space grid, and shell synthesis is opt-in via
    #    "drbuddi_synth_shell_bval" for the cases where it is not.
    if unit.is_pepolar:
        # For rpe_series the per-direction DIFFPREP stage above already produced
        # a single recombined series in the original merged order, so
        # GatherDRBUDDIInputs re-splits it into up/down exactly as it does for
        # the FSL backend.
        #
        # DRBUDDI's warp is carried as to_dwi_ref_warps and applied downstream
        # of gradwarp/HMC, not baked into DIFFPREP's own resampling, so it
        # reaches ComposeJacobianWeights externally (recorded by
        # jacobian_provenance.jacobian_provenance_for, not here).
        drbuddi_wf = init_drbuddi_wf(
            unit=unit,
            t2w_sdc=t2w_sdc,
            use_cuda=drbuddi_gpu,
            synth_shell_bval=synth_shell_bval,
            synth_shell_ndirs=diffprep_cfg.get('drbuddi_synth_shell_ndirs', 30),
            initialize_from_field=gre_drbuddi_init,
        )

        if has_gradwarp:
            connect_gradwarp_sdc_volumes(
                workflow, inputnode, split_outputs, 'dwi_files', drbuddi_wf
            )
        else:
            workflow.connect([
                (split_outputs, drbuddi_wf, [('dwi_files', 'inputnode.dwi_files')]),
            ])  # fmt:skip

        workflow.connect([
            (split_outputs, drbuddi_wf, [
                ('bvec_files', 'inputnode.bvec_files'),
                ('bval_files', 'inputnode.bval_files'),
            ]),
            (inputnode, drbuddi_wf, [
                ('t1_brain', 'inputnode.t1_brain'),
                ('t2w_unfatsat', 'inputnode.t2w_unfatsat'),
                ('original_files', 'inputnode.original_files'),
            ]),
            (extract_b0s, drbuddi_wf, [('b0_average', 'inputnode.b0_ref')]),
            (drbuddi_wf, outputnode, [
                ('outputnode.sdc_warps', 'to_dwi_ref_warps'),
                ('outputnode.sdc_scaling_images', 'sdc_scaling_images'),
                ('outputnode.method', 'sdc_method'),
                ('outputnode.fieldmap_type', 'fieldmap_type'),
                ('outputnode.b0_up_image', 'b0_up_image'),
                ('outputnode.b0_up_corrected_image', 'b0_up_corrected_image'),
                ('outputnode.b0_down_image', 'b0_down_image'),
                ('outputnode.b0_down_corrected_image', 'b0_down_corrected_image'),
                ('outputnode.up_fa_image', 'up_fa_image'),
                ('outputnode.up_fa_corrected_image', 'up_fa_corrected_image'),
                ('outputnode.down_fa_image', 'down_fa_image'),
                ('outputnode.down_fa_corrected_image', 'down_fa_corrected_image'),
                ('outputnode.t2w_image', 't2w_image'),
                ('outputnode.b0_ref', 'b0_template'),
                ('outputnode.dwiref_anchor', 'dwiref_anchor'),
            ]),
        ])  # fmt:skip

        if gre_drbuddi_init:
            gre_seed_wf = init_gre_seed_wf(unit, has_gradwarp, source_file, use='drbuddi')
            workflow.connect([
                (extract_b0s, gre_seed_wf, [('b0_average', 'inputnode.b0_template')]),
                (inputnode, gre_seed_wf, [
                    ('t1_brain', 'inputnode.t1_brain'),
                    ('t1_2_mni_reverse_transform', 'inputnode.t1_2_mni_reverse_transform'),
                    ('gradwarp_field', 'inputnode.gradwarp_field'),
                ]),
                (gre_seed_wf, drbuddi_wf, [('outputnode.out_warp', 'inputnode.initial_field')]),
                (gre_seed_wf, outputnode, [('outputnode.fieldmap_motion', 'fieldmap_motion')]),
            ])  # fmt:skip
        return workflow

    # 2. SynB0 -> TOPUP after DIFFPREP, the same contract as DRBUDDI: the warp is
    #    carried out (to_dwi_ref_warps) rather than baked in, so it composes with
    #    HMC and coregistration and the data is resampled once; b0_ref_for_coreg is
    #    already corrected (apply_sdc_to_b0 above).
    if use_synb0_topup:
        outputnode.inputs.sdc_method = 'TOPUP (SynB0)'
        workflow.connect([
            (b0_ref_for_coreg, outputnode, [('outputnode.ref_image', 'b0_template')]),
            (synb0_topup_wf, outputnode, [
                (('outputnode.out_warp', _as_transform_list), 'to_dwi_ref_warps'),
            ]),
        ])  # fmt:skip
        return workflow

    # 3. GRE / phase fieldmaps, or the fieldmap-less SyN and unpile corrections
    #    -> qsiprep's init_sdc_wf. The warp is applied downstream
    #    (to_dwi_ref_warps), decoupled from HMC.
    if unit.is_gre or unit.is_nipreps_syn or unit.is_unpile:
        # This warp is applied downstream (to_dwi_ref_warps), decoupled from
        # HMC, so it reaches ComposeJacobianWeights externally (recorded by
        # jacobian_provenance.jacobian_provenance_for, not here).
        b0_sdc_wf = init_sdc_wf(unit, gradwarp=has_gradwarp, source_file=source_file)

        if has_gradwarp:
            connect_gradwarp_sdc_reference(
                workflow,
                inputnode,
                b0_ref_for_coreg,
                ('outputnode.ref_image', 'outputnode.ref_image_brain', 'outputnode.dwi_mask'),
                b0_sdc_wf,
            )
        else:
            workflow.connect([
                (b0_ref_for_coreg, b0_sdc_wf, [
                    ('outputnode.ref_image', 'inputnode.b0_ref'),
                    ('outputnode.ref_image_brain', 'inputnode.b0_ref_brain'),
                    ('outputnode.dwi_mask', 'inputnode.b0_mask'),
                ]),
            ])  # fmt:skip

        workflow.connect([
            (inputnode, b0_sdc_wf, SDC_ANAT_CONNECTIONS),
            (b0_sdc_wf, outputnode, [
                ('outputnode.method', 'sdc_method'),
                ('outputnode.b0_ref', 'b0_template'),
                ('outputnode.out_warp', 'to_dwi_ref_warps'),
                ('outputnode.fieldmap_motion', 'fieldmap_motion'),
            ]),
        ])  # fmt:skip
        return workflow

    # 4. No fieldmap -> HMC only.
    outputnode.inputs.sdc_method = 'None'
    workflow.__postdesc__ = NO_SDC_DESC
    if has_gradwarp:
        connect_gradwarp_coreg_reference(
            workflow, inputnode, b0_ref_for_coreg, 'outputnode.ref_image', outputnode
        )
    else:
        workflow.connect([
            (b0_ref_for_coreg, outputnode, [('outputnode.ref_image', 'b0_template')]),
        ])  # fmt:skip

    return workflow
