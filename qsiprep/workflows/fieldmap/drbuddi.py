# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
"""Susceptibility distortion correction workflows using DRBUDDI.

.. _sdc_drbuddi :

Correcting Susceptibility Distortion with DRBUDDI
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

DRBUDDI is part of the TORTOISE software that estimates and corrects
susceptibility distortion. It has multiple modes of operation

  1. Use $b=0$ images to estimate distortion.

  2. Perform a multimodal registration using $b=0$ images and FA images.
     This requires two DWI series with opposite phase encoding directions

  3. Either (1) or (2) but a t2w image is used as well

"""

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe
from niworkflows.engine.workflows import LiterateWorkflow as Workflow

from ... import config
from ...interfaces.tortoise import (
    DRBUDDI,
    DRBUDDIAggregateOutputs,
    GatherDRBUDDIInputs,
    generate_drbuddi_boilerplate,
    sloppy_epi_working_res,
)
from ..dwi.registration import init_structural_to_b0_alignment_wf

DEFAULT_MEMORY_MIN_GB = 0.01

# Seeding DRBUDDI from a GRE fieldmap that also lists a PEPOLAR unit is disabled
# for now: it did not perform well. The code path is kept (and unit-tested by
# patching this flag) so the method can be revisited. While it is False, a GRE
# fieldmap listed alongside a PEPOLAR correction goes unused, and DRBUDDI starts
# from identity.
GRE_SEEDS_DRBUDDI = False


def _synth_shell_kwargs(bval, ndirs):
    """Return DRBUDDI shell-synthesis kwargs, or an empty dict when the opt-in is off.

    Returned as kwargs rather than passed as 0 so that a stock (unpatched)
    TORTOISE, which does not know --DRBUDDI_synth_shell_bval, is unaffected
    unless the user explicitly asks for synthesis.
    """
    if not bval or bval <= 0:
        return {}
    return {'synth_shell_bval': float(bval), 'synth_shell_ndirs': int(ndirs)}


def _negate_displacement_field(in_file):
    """Negate every vector of an ITK displacement field.

    The blip-down ("-" polarity) susceptibility distortion is the opposite of
    blip-up, so DRBUDDI's initial down field is the negation of the up field.
    The vectors live in the same world frame, so a plain element-wise negation
    flips the polarity; the NIFTI_INTENT_VECTOR intent is preserved (TORTOISE
    and ANTs read it as zeros without it).
    """
    import os

    import nibabel as nb
    import numpy as np

    img = nb.load(in_file)
    neg = nb.Nifti1Image(
        (np.asanyarray(img.dataobj) * -1.0).astype('float32'), img.affine, img.header
    )
    neg.header.set_intent('vector')
    out_file = os.path.abspath('initial_moving_transform.nii.gz')
    neg.to_filename(out_file)
    return out_file


def seeds_from_gre(unit):
    """Check whether DRBUDDI starts from ``unit``'s GRE candidate.

    This is the case for any PEPOLAR unit that a GRE fieldmap also lists, except
    when DRBUDDI only refines TOPUP's correction, which a full GRE warp would
    duplicate. Always False while :data:`GRE_SEEDS_DRBUDDI` is off.
    """
    return (
        GRE_SEEDS_DRBUDDI
        and unit.is_pepolar
        and unit.gre_init_estimation is not None
        and unit.run.stage_with('topup') is None
    )


def init_drbuddi_wf(
    unit,
    t2w_sdc,
    use_cuda=False,
    synth_shell_bval=None,
    synth_shell_ndirs=30,
    initialize_from_field=False,
):
    """Build a workflow that corrects susceptibility distortion with DRBUDDI.

    This workflow implements the heuristics to choose a
    :abbr:`SDC (susceptibility distortion correction)` strategy.

    .. workflow::
        :graph2use: orig
        :simple_form: yes

        from qsiprep.workflows.fieldmap import init_drbuddi_wf
        from qsiprep.tests.preproc_factory import make_preproc_unit
        from qsiplan.models import CorrectionMethod
        ap = 'data/tinytensor/sub-tinytensors/dwi/sub-tinytensors_dir-AP_dwi.nii.gz'
        pa = 'data/tinytensor/sub-tinytensors/dwi/sub-tinytensors_dir-PA_dwi.nii.gz'
        wf = init_drbuddi_wf(
            make_preproc_unit(
                [ap, pa],
                method=CorrectionMethod.PEPOLAR,
                pe_dirs={ap: 'j', pa: 'j-'},
            ),
            t2w_sdc=False,
        )

    Parameters
    ----------
    unit : :class:`~qsiplan.adapters.PreprocUnit`
        The reverse-PE DWI series (and any epi fieldmaps) to correct
    t2w_sdc : bool
        Should a T2w image be included in the DRBUDDI run? With
        ``--force t2w-based-dwiref`` (``config.workflow.force_t2w_based_dwiref``)
        a run that includes one hands on the T2w, as DRBUDDI's rigid registration
        placed it, as its ``dwiref_anchor``, and DRBUDDI always runs the
        multistart search for that rigid (structural rigid tolerance 0).
    use_cuda : bool, optional
        Run ``DRBUDDI_cuda`` instead of ``DRBUDDI``. The GPU must be exposed to
        the container. Results differ from the CPU build, so this is not purely
        a speed knob. Callers pass ``gpu_enabled('drbuddi')``, which is driven by
        ``--gpu`` (with ``"use_cuda"`` in ``--diffprep-config`` as a legacy
        fallback).
    synth_shell_bval : float or None, optional
        b-value of a single shell that TORTOISE synthesizes as DRBUDDI's
        registration target. None or a value <= 0 disables shell synthesis
        (the default), which keeps compatibility with an unpatched TORTOISE.
    synth_shell_ndirs : int, optional
        Number of directions in the synthesized shell. Only used when
        ``synth_shell_bval`` enables shell synthesis.
    initialize_from_field : bool, optional
        Seed DRBUDDI's diffeomorphic search from an external displacement field
        (e.g. a GRE-fieldmap-derived warp) supplied on ``inputnode.initial_field``.
        The field becomes the initial up (blip-up) transform and its negation the
        initial down transform.


    Inputs
    ------
    initial_field
        (only when ``initialize_from_field``) an ITK displacement field in the
        pre-SDC b=0 world frame that corrects the blip-up ("+" polarity) b=0.
    dwi_file : str
        Path to a motion/eddy corrected DWI file (in LPS+)
    bval_file : str
        Corresponding bval file for dwi_file
    bvec_file : str
        Corresponding bvec file for dwi_file (in LPS+)
    original_files : list
        List of the original BIDS file for each image in dwi_file
    t1_brain
        T1w image, brain-masked
    t2_brain
        T2w image, brain masked
    b0_ref
        Pre-SDC b=0 reference in the frame ``dwi_files`` are in. The T2w is
        pre-aligned to it (antsAI rotation search) before reaching DRBUDDI,
        whose internal rigid registration cannot recover large rotations.

    Outputs
    -------
    b0_ref
        An unwarped b0 reference (DRBUDDI's corrected b=0)
    dwiref_anchor
        The image that places this run relative to the subject's other runs and
        the anatomical: ``b0_ref``, or under ``--force t2w-based-dwiref`` the
        T2w as DRBUDDI placed it on the corrected b=0. For alignment only.
    b0_mask
        The corresponding new mask after unwarping
    sdc_warps
        The deformation fields to unwarp the susceptibility distortions in each image
        in dwi_file

    """
    workflow = Workflow(name='drbuddi_sdc_wf')
    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'dwi_files',
                'bval_files',
                'bvec_files',
                'original_files',
                't1_brain',
                't1_wm_seg',
                't2w_unfatsat',
                'b0_ref',
                'initial_field',
            ]
        ),
        name='inputnode',
    )

    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'b0_ref',
                'dwiref_anchor',
                'b0_mask',
                'sdc_warps',
                'sdc_scaling_images',
                'report',
                'method',
                # From SDC
                'fieldmap_type',
                'b0_up_image',
                'b0_up_corrected_image',
                'b0_down_image',
                'b0_down_corrected_image',
                'up_fa_image',
                'up_fa_corrected_image',
                'down_fa_image',
                'down_fa_corrected_image',
                't2w_image',
            ]
        ),
        name='outputnode',
    )

    if not unit.is_pepolar:
        raise Exception('DRBUDDI workflow requires a PEPOLAR fieldmap')

    # The interfaces still discriminate on this legacy string:
    # reverse-PE *series* vs a dedicated epi b=0.
    fieldmap_type = unit.pepolar_fieldmap_type
    epi_fmaps = list(unit.minus_files) if unit.has_bidirectional_dwi else list(unit.extra_b0)

    # --force t2w-based-dwiref acts only where DRBUDDI incorporates a T2w.
    t2w_dwiref = bool(t2w_sdc and config.workflow.force_t2w_based_dwiref)
    if config.workflow.force_t2w_based_dwiref and not t2w_sdc:
        config.loggers.workflow.warning(
            '--force t2w-based-dwiref has no effect on %s: DRBUDDI uses no T2w for it, '
            'so it is anchored to its corrected b=0, unlike runs that have a T2w.',
            ', '.join(str(f) for f in unit.dwi_files),
        )

    workflow.__desc__ = generate_drbuddi_boilerplate(
        fieldmap_type=fieldmap_type,
        t2w_sdc=t2w_sdc,
        with_topup=unit.run.stage_with('topup') is not None,
        initialized=initialize_from_field,
        t2w_dwiref=t2w_dwiref,
    )

    outputnode.inputs.method = f'PEB/PEPOLAR (phase-encoding based / PE-POLARity): {fieldmap_type}'
    if initialize_from_field:
        outputnode.inputs.method += ' (GRE-initialized)'

    gather_drbuddi_inputs = pe.Node(
        GatherDRBUDDIInputs(
            dwi_series_pedir=unit.pe_dir,
            epi_fmaps=epi_fmaps,
            b0_threshold=config.workflow.b0_threshold,
            fieldmap_type=fieldmap_type,
            # Model-derived metadata so the up/down blip split skips sidecar reads.
            sidecars=unit.sidecar_overrides(),
        ),
        name='gather_drbuddi_inputs',
    )

    drbuddi = pe.Node(
        DRBUDDI(
            fieldmap_type=fieldmap_type,
            num_threads=config.nipype.omp_nthreads,
            sloppy=config.execution.sloppy,
            **sloppy_epi_working_res(),
            **_synth_shell_kwargs(synth_shell_bval, synth_shell_ndirs),
            use_cuda=use_cuda,
            # The blip-up and blip-down b=0s reach DRBUDDI in separate frames
            # (each series is motion-corrected on its own), so its up/down
            # rigid stays on even though the structural is pre-aligned.
        ),
        name='drbuddi',
        n_procs=config.nipype.omp_nthreads,
    )
    if t2w_dwiref:
        # The T2w's placement becomes the run's anchor, so never take DRBUDDI's
        # shortcut of keeping the CC or MI rigid when the two roughly agree.
        drbuddi.inputs.structural_rigid_tolerance = 0.0

    if initialize_from_field:
        drbuddi.inputs.keep_initial_transform_fixed = True
        negate_initial_field = pe.Node(
            niu.Function(
                input_names=['in_file'],
                output_names=['out_file'],
                function=_negate_displacement_field,
            ),
            name='negate_initial_field',
        )
        workflow.connect([
            (inputnode, drbuddi, [('initial_field', 'initial_fixed_transform')]),
            (inputnode, negate_initial_field, [('initial_field', 'in_file')]),
            (negate_initial_field, drbuddi, [('out_file', 'initial_moving_transform')]),
        ])  # fmt:skip

    aggregate_drbuddi = pe.Node(
        DRBUDDIAggregateOutputs(fieldmap_type=fieldmap_type, anchor_from_structural=t2w_dwiref),
        name='aggregate_drbuddi',
    )

    workflow.connect([
        (inputnode, gather_drbuddi_inputs, [
            ('dwi_files', 'dwi_files'),
            ('bval_files', 'bval_files'),
            ('bvec_files', 'bvec_files'),
            ('original_files', 'original_files'),
        ]),
        (gather_drbuddi_inputs, drbuddi, [
            ('blip_assignments', 'blip_assignments'),
            ('blip_up_image', 'blip_up_image'),
            ('blip_up_json', 'blip_up_json'),
            ('blip_up_bmat', 'blip_up_bmat'),
            ('blip_down_image', 'blip_down_image'),
            ('blip_down_bmat', 'blip_down_bmat')]),
        (drbuddi, outputnode, [
            ('blip_down_b0', 'b0_down_image'),
            ('blip_up_b0', 'b0_up_image'),
            ('blip_down_b0_corrected', 'b0_down_corrected_image'),
            ('blip_up_b0_corrected', 'b0_up_corrected_image'),
            ('blip_down_FA', 'down_fa_image'),
            ('blip_up_FA', 'up_fa_image'),
            ('structural_image', 't2w_image'),
        ]),
        (drbuddi, aggregate_drbuddi, [
            ('undistorted_reference', 'undistorted_reference'),
            ('bdown_to_bup_rigid_trans_h5', 'bdown_to_bup_rigid_trans_h5'),
            ('blip_down_b0', 'blip_down_b0'),
            ('blip_down_b0_corrected', 'blip_down_b0_corrected'),
            ('blip_down_b0_corrected_jac', 'blip_down_b0_corrected_jac'),
            ('blip_down_b0_quad', 'blip_down_b0_quad'),
            ('blip_up_b0', 'blip_up_b0'),
            ('blip_up_b0_corrected', 'blip_up_b0_corrected'),
            ('blip_up_b0_corrected_jac', 'blip_up_b0_corrected_jac'),
            ('blip_up_b0_quad', 'blip_up_b0_quad'),
            ('deformation_finv', 'deformation_finv'),
            ('deformation_minv', 'deformation_minv'),
            ('blip_up_FA', 'blip_up_FA'),
            ('blip_down_FA', 'blip_down_FA'),
            ('structural_image', 'structural_image'),
        ]),
        (gather_drbuddi_inputs, aggregate_drbuddi, [('blip_assignments', 'blip_assignments')]),
        (aggregate_drbuddi, outputnode, [
            ('sdc_warps', 'sdc_warps'),
            ('sdc_scaling_images', 'sdc_scaling_images'),
            ('up_fa_corrected_image', 'up_fa_corrected_image'),
            ('down_fa_corrected_image', 'down_fa_corrected_image'),
            ('b0_ref', 'b0_ref'),
            ('dwiref_anchor', 'dwiref_anchor'),
        ]),
    ])  # fmt:skip

    if t2w_sdc:
        t2w_to_b0_wf = init_structural_to_b0_alignment_wf(name='t2w_to_b0_wf')
        workflow.connect([
            (inputnode, t2w_to_b0_wf, [
                ('t2w_unfatsat', 'inputnode.structural_image'),
                ('b0_ref', 'inputnode.b0_ref'),
            ]),
            (t2w_to_b0_wf, drbuddi, [
                ('outputnode.structural_aligned', 'structural_image'),
            ]),
        ])  # fmt:skip

    return workflow
