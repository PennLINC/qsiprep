"""Orchestrating the dwi-preprocessing workflow.

Orchestrating the dwi-preprocessing workflow
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: init_dwi_preproc_wf

"""

import os

from nipype.interfaces import utility as niu
from nipype.interfaces.base import isdefined
from nipype.pipeline import engine as pe
from niworkflows.engine.workflows import LiterateWorkflow as Workflow
from qsiplan.models import CorrectionMethod

from ... import config
from ...interfaces import DerivativesDataSink, DerivativesMaybeDataSink
from ...interfaces.confounds import DMRISummary
from ...interfaces.gradients import BVecsToLPSWorld
from ...interfaces.itk import ReversePEMotion
from ...interfaces.reports import DiffusionSummary
from ...interfaces.utils import TestInput
from ...utils.eddy_config import eddy_applies_gre
from ...utils.misc import DWI2ANAT_DOF_TO_TRANSFORM
from ...utils.sdc import eddy_applies_topup
from ..fieldmap.base import unpile_has_gre_prior
from ..fieldmap.drbuddi import seeds_from_gre
from ..fieldmap.pepolar import init_extended_pepolar_report_wf, pepolar_files_by_polarity

# dwi workflows
from ..fieldmap.unwarp import init_fmap_unwarp_report_wf
from .confounds import init_dwi_confs_wf
from .diffprep import init_diffprep_hmc_wf
from .fsl import init_fsl_hmc_wf
from .gradwarp import describe_gradient_correction, init_gradwarp_wf
from .hmc_sdc import init_qsiprep_hmcsdc_wf
from .merge import SERIES_LIST_FIELDS
from .pre_hmc import init_dwi_pre_hmc_wf
from .registration import init_b0_to_anat_registration_wf, init_direct_b0_acpc_wf
from .util import _create_mem_gb, _get_wf_name

DEFAULT_MEMORY_MIN_GB = 0.01


def init_dwi_preproc_wf(
    unit,
    t2w_sdc,
    output_prefix,
    source_file,
    do_biascorr=True,
    denoising_desc='',
) -> Workflow:
    """Build a workflow that runs the dwi preprocessing stages of qsiprep.

    .. workflow::
        :graph2use: orig
        :simple_form: yes

        from qsiprep.workflows.dwi.base import init_dwi_preproc_wf
        from qsiprep.tests.preproc_factory import make_preproc_unit
        wf = init_dwi_preproc_wf(
            make_preproc_unit(['/data/bids/sub-1/dwi/sub-1_dwi.nii.gz']),
            t2w_sdc=False,
            output_prefix='',
            source_file='/data/bids/sub-1/dwi/sub-1_dwi.nii.gz')

    Parameters
    ----------
    unit : :class:`~qsiplan.adapters.PreprocUnit`
        The DWI series to correct together and the fieldmap that corrects them
    t2w_sdc : bool
        Include T2w scans in distortion correction
    output_prefix : str
        beginning of the output file name (eg 'sub-1_buds-j')
    source_file : str
        The file name template used for derivatives
    do_biascorr : bool, optional
        Whether bias correction is applied to the DWI data; used for the methods
        boilerplate and provenance. Default is True.
    denoising_desc : str, optional
        Methods boilerplate for the denoising of the member series, which runs
        outside this workflow (see
        :func:`~qsiprep.workflows.dwi.merge.init_dwi_series_denoise_wf`).

    Inputs
    ------
    dwi_files
        the unit's member series, conformed and denoised, one per file in
        ``unit.dwi_files`` and in the same order (see
        :func:`~qsiprep.workflows.dwi.merge.init_dwi_series_denoise_wf`)
    bval_files
        bvals of each series
    bvec_files
        conformed bvecs of each series
    raw_dwi_files
        the member series, conformed but not denoised
    noise_images
        noise image of each series
    denoising_confounds
        denoising confounds of each series
    validation_reports
        conformation report of each series
    t1_preproc
        Bias-corrected structural template image
    t1_brain
        Skull-stripped ``t1_preproc``
    t1_mask
        Mask of the skull-stripped template image
    t1_output_grid
        Image to write out DWIs aligned to t1
    t1_seg
        Segmentation of preprocessed structural image, including
        gray-matter (GM), white-matter (WM) and cerebrospinal fluid (CSF)
    t1_2_mni_forward_transform
        ANTs-compatible affine-and-warp transform file
    t1_2_mni_reverse_transform
        ANTs-compatible affine-and-warp transform file (inverse)
    to_template_affine_transform
        Full affine to the anatomical template that AC-PC alignment was
        extracted from (consumed by the SynB0 generation workflow)
    acpc_inv_transform
        Inverse of the AC-PC rigid transform
    subjects_dir
        FreeSurfer SUBJECTS_DIR
    subject_id
        FreeSurfer subject ID

    Outputs
    -------
    dwi_t1
        dwi series, resampled to T1w space
    dwi_mask_t1
        dwi series mask in T1w space
    bvals_t1
        bvalues of the dwi series
    bvecs_t1
        bvecs after aligning to the T1w and resampling
    local_bvecs_t1
        voxelwise bvecs accounting for local displacements
    gradient_table_t1
        MRTrix-style gradient table
    dwi_mni
        dwi series, resampled to template space
    dwi_mask_mni
        dwi series mask in template space
    bvals_mni
        bvalues of the dwi series
    bvecs_mni
        bvecs after aligning to the T1w and resampling
    local_bvecs_mni
        voxelwise bvecs accounting for local displacements
    gradient_table_mni
        MRTrix-style gradient table
    confounds_file
        estimated motion parameters and zipper scores
    raw_qc_file
        DSI Studio QC file for the raw data
    raw_concatenated
        concatenated raw images for a qc report
    carpetplot_data
        path to a file containing carpetplot data

    See Also
    --------
    * :py:func:`~qsiprep.workflows.dwi.hmc.init_dwi_hmc_wf`
    * :py:func:`~qsiprep.workflows.dwi.registration.init_dwi_t1_trans_wf`
    * :py:func:`~qsiprep.workflows.dwi.registration.init_dwi_reg_wf`
    * :py:func:`~qsiprep.workflows.dwi.confounds.init_dwi_confounds_wf`

    """
    dwi_only = config.workflow.anat_modality == 'none'
    output_dir = config.execution.output_dir

    all_dwis = list(unit.dwi_files)

    mem_gb = {'filesize': 1, 'resampled': 1, 'largemem': 1}
    dwi_nvols = 10
    # Determine resource usage
    for scan in all_dwis:
        if not os.path.exists(scan):
            # For docs building
            continue
        _dwi_nvols, _mem_gb = _create_mem_gb(scan)
        dwi_nvols += _dwi_nvols
        mem_gb['filesize'] += _mem_gb['filesize']
        mem_gb['resampled'] += _mem_gb['resampled']
        mem_gb['largemem'] += _mem_gb['largemem']

    wf_name = _get_wf_name(output_prefix)
    workflow = Workflow(name=wf_name)
    config.loggers.workflow.debug(
        'Creating DWI processing workflow for <%s> (%.2f GB). '
        'Memory resampled/largemem=%.2f/%.2f GB.',
        source_file,
        mem_gb['filesize'],
        mem_gb['resampled'],
        mem_gb['largemem'],
    )
    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                *SERIES_LIST_FIELDS,
                'subjects_dir',
                'subject_id',
                't1_preproc',
                't1_brain',
                't1_mask',
                't1_seg',
                't1_aseg',
                't1_aparc',
                't1_2_mni_forward_transform',
                't2w_unfatsat',
                't1_2_mni_reverse_transform',
                't2w_files',
                'dwi_sampling_grid',
                'to_template_affine_transform',
                'acpc_inv_transform',
            ]
        ),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'confounds',
                'hmc_optimization_data',
                'itk_b0_to_t1',
                'itk_t1_to_b0',
                'noise_images',
                'dwi_files',
                'cnr_map',
                'bval_files',
                'bvec_files',
                'b0_ref_image',
                'dwiref_anchor_image',
                'b0_indices',
                'dwi_mask',
                'hmc_xforms',
                'fieldwarps',
                'gradwarp_field',
                'original_files',
                'original_bvecs',
                # The acquired b-vectors in the frame of bvec_files, for the
                # sampling-scheme report.
                'acquired_bvec_file',
                'raw_qc_file',
                'coreg_score',
                'raw_concatenated',
                'carpetplot_data',
                'fieldmap_hz',
                # One entry per GRE or reverse phase-encoded fieldmap, empty without one
                'fieldmap_motion',
                # Only written out by the TORTOISE/DIFFPREP backend.
                'ec_jacobian_images',
                # Only written out when DRBUDDI ran: TORTOISE's LSR ratios.
                'sdc_scaling_images',
            ]
        ),
        name='outputnode',
    )
    workflow.__desc__ = f"""

#### Diffusion data preprocessing

{denoising_desc.lstrip()}"""

    pre_hmc_wf = init_dwi_pre_hmc_wf(
        unit=unit,
        orientation='LAS' if unit.run.hmc_stage.tool == 'eddy' else 'LPS',
        source_file=source_file,
    )
    test_pre_hmc_connect = pe.Node(TestInput(), name='test_pre_hmc_connect')
    # bvec_files are the backend's output b-vectors, which eddy and DIFFPREP have
    # already rotated for head motion, so the acquired ones come from before HMC,
    # converted to the LPS+ world frame every backend writes bvec_files in.
    acquired_bvecs = pe.Node(
        BVecsToLPSWorld(),
        name='acquired_bvecs',
        run_without_submitting=True,
    )
    hmc_tool = unit.run.hmc_stage.tool
    if hmc_tool == 'shoreline':
        hmc_wf = init_qsiprep_hmcsdc_wf(
            unit=unit,
            source_file=source_file,
            t2w_sdc=t2w_sdc,
        )

    elif hmc_tool == 'eddy':
        hmc_wf = init_fsl_hmc_wf(
            unit=unit,
            source_file=source_file,
            t2w_sdc=t2w_sdc,
            name='hmc_sdc_wf',
        )

    elif hmc_tool == 'tortoise':
        # TORTOISE DIFFPREP performs its own SDC internally (DRBUDDI for reverse-PE,
        # SynB0 + TOPUP after DIFFPREP, or qsiprep's init_sdc_wf for
        # GRE/phase/SyN/unpile) -- exactly as init_fsl_hmc_wf owns its SDC. So no
        # fieldmap guard here; the branching lives inside init_diffprep_hmc_wf.
        hmc_wf = init_diffprep_hmc_wf(
            unit=unit,
            source_file=source_file,
            t2w_sdc=t2w_sdc,
            name='hmc_sdc_wf',
        )

    else:
        raise ValueError(f'Unknown HMC tool: {hmc_tool!r}')

    workflow.connect([
        (inputnode, pre_hmc_wf, [
            (field, f'inputnode.{field}') for field in SERIES_LIST_FIELDS
        ]),
        (pre_hmc_wf, hmc_wf, [
            ('outputnode.dwi_file', 'inputnode.dwi_file'),
            ('outputnode.bval_file', 'inputnode.bval_file'),
            ('outputnode.bvec_file', 'inputnode.bvec_file'),
            ('outputnode.json_file', 'inputnode.json_file'),
            ('outputnode.original_files', 'inputnode.original_files'),
        ]),
        (inputnode, hmc_wf, [
            ('t1_preproc', 'inputnode.t1_preproc'),
            ('t1_brain', 'inputnode.t1_brain'),
            ('t1_mask', 'inputnode.t1_mask'),
            ('t1_seg', 'inputnode.t1_seg'),
            ('t2w_unfatsat', 'inputnode.t2w_unfatsat'),
            ('t1_2_mni_reverse_transform', 'inputnode.t1_2_mni_reverse_transform'),
            ('to_template_affine_transform', 'inputnode.to_template_affine_transform'),
            ('acpc_inv_transform', 'inputnode.acpc_inv_transform'),
            ('dwi_sampling_grid', 'inputnode.dwi_sampling_grid'),
        ]),
        (pre_hmc_wf, outputnode, [
            ('outputnode.qc_file', 'raw_qc_file'),
            ('outputnode.original_files', 'original_files'),
            ('outputnode.bvec_file', 'original_bvecs'),
            ('outputnode.noise_images', 'noise_images'),
            ('outputnode.raw_concatenated', 'raw_concatenated'),
        ]),
        (pre_hmc_wf, test_pre_hmc_connect, [('outputnode.raw_concatenated', 'test1')]),
        (pre_hmc_wf, acquired_bvecs, [
            ('outputnode.dwi_file', 'dwi_file'),
            ('outputnode.bvec_file', 'bvec_file'),
        ]),
        (acquired_bvecs, outputnode, [('bvec_file', 'acquired_bvec_file')]),
    ])  # fmt:skip

    # Gradient nonlinearity correction. The field is built off the pre-HMC
    # reference so it does not depend on the HMC backend selected above.
    gradwarp_wf = init_gradwarp_wf(unit)
    if gradwarp_wf is not None:
        # The field feeds hmc_wf, so its text would print before the head motion
        # correction it says it follows; describe it at the end of hmc_wf's.
        hmc_wf.__postdesc__ = f'{hmc_wf.__postdesc__ or ""}\n\n{gradwarp_wf.__desc__}\n\n'
        gradwarp_wf.__desc__ = None
        if gradwarp_wf.needs_reference:
            # mk_displacementMaps.cxx (what CreateNonlinearityDisplacementMap
            # wraps) reads its reference image as a 3D NIfTI, not the 4D series
            # pre_hmc_wf.outputnode.dwi_file is -- feeding it the merged 4D file
            # throws at runtime. The field depends only on the sampling grid, not
            # on image content, so any single volume on that grid is a valid
            # reference; volume 0 is cheapest and needs no bvals/bvecs.
            #
            # The same volume is the 'before' image of gradwarp_wf's reportlet,
            # so a unit that builds a field always wants one -- including when
            # --gradient-file is a ready-made displacement field and there is no
            # field builder to feed.
            gradwarp_ref = pe.Node(
                niu.Function(function=_extract_first_volume, output_names=['out_file']),
                name='gradwarp_ref',
            )
            workflow.connect([
                (pre_hmc_wf, gradwarp_ref, [('outputnode.dwi_file', 'in_file')]),
                (gradwarp_ref, gradwarp_wf, [('out_file', 'inputnode.ref_image')]),
            ])  # fmt:skip
        elif gradwarp_wf.plan.warp_dim is None:
            # A DIS3D unit builds no field at all: the scanner already corrected
            # the geometry, and finalize's grad_dev node is fed the coefficient
            # file rather than a field, so nothing would consume one. The empty
            # workflow is still added to the graph, where its plan can be read.
            workflow.add_nodes([gradwarp_wf])
        # A DIS3D unit gets no spatial correction -- applying one would
        # double-correct data the scanner already corrected.
        if gradwarp_wf.plan.warp_dim is not None:
            # This field reaches resampling.py's ComposeJacobianWeights
            # whenever Jacobian weighting is on (see init_dwi_trans_wf).
            # ``jacobian_provenance.jacobian_provenance_for`` recomputes this
            # same condition (``resolve_gradwarp_plan(unit).warp_dim is not
            # None``) from ``unit`` alone for the sidecar.
            workflow.connect([
                (gradwarp_wf, outputnode, [
                    ('outputnode.gradwarp_field', 'gradwarp_field'),
                ]),
                # The HMC/SDC backends gradwarp the images their susceptibility
                # estimation runs on, wherever that field is applied downstream
                # of gradwarp (see gradwarp.connect_gradwarp_sdc_volumes).
                (gradwarp_wf, hmc_wf, [
                    ('outputnode.gradwarp_field', 'inputnode.gradwarp_field'),
                ]),
            ])  # fmt:skip

    # --force t2w-based-dwiref: where DRBUDDI placed the T2w on this group's
    # b=0, that T2w (the anchor) decides where the group goes; reports and
    # outputs keep the b=0.
    uses_drbuddi = unit.run.stage_with('drbuddi') is not None
    anchored = bool(
        config.workflow.force_t2w_based_dwiref and uses_drbuddi and t2w_sdc and not dwi_only
    )
    if config.workflow.force_t2w_based_dwiref and not uses_drbuddi:
        config.loggers.workflow.warning(
            '--force t2w-based-dwiref has no effect on %s: it is not corrected with '
            'DRBUDDI, so it is anchored to its own b=0, unlike groups that are.',
            ', '.join(str(f) for f in unit.dwi_files),
        )
    # Every DRBUDDI branch sets dwiref_anchor; leaving it unset would fail the
    # registration rather than quietly anchor this group to its b=0.
    anchor_field = 'outputnode.dwiref_anchor' if anchored else 'outputnode.b0_template'
    workflow.connect([(hmc_wf, outputnode, [(anchor_field, 'dwiref_anchor_image')])])

    if not dwi_only:
        # calculate dwi registration to T1w
        b0_coreg_wf = init_b0_to_anat_registration_wf(
            write_report=True,
            transform_type=DWI2ANAT_DOF_TO_TRANSFORM[config.workflow.dwi2anat_dof],
            anchored=anchored,
        )
    else:
        b0_coreg_wf = init_direct_b0_acpc_wf(write_report=True)

    ds_report_coreg = pe.Node(
        DerivativesDataSink(
            datatype='figures',
            suffix='dwi',
            desc='acpc' if dwi_only else 'coreg',
            source_file=source_file,
        ),
        name='ds_report_coreg',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )

    # Fieldmap reports should vary depending on which type of correction the
    # compiled run actually performs. PEPOLAR (epi, rpe series) can produce
    # considerably more detailed reports.
    doing_topup = unit.run.stage_with('topup') is not None
    doing_drbuddi = unit.run.stage_with('drbuddi') is not None
    doing_unpile = unit.run.stage_with('unpile') is not None
    if not config.workflow.two_pass_sdc and not (
        (doing_topup and (not eddy_applies_topup(unit) or unit.method is CorrectionMethod.SYNB0))
        or unit.is_gre
        or seeds_from_gre(unit)
        or (doing_unpile and unpile_has_gre_prior(unit))
        or (doing_unpile and unit.run.stage_with('unpile').structural_target == 'synb0')
    ):
        config.loggers.workflow.warning(
            '--force one-pass-sdc changes nothing for %s: it applies to SynB0 + TOPUP, '
            'to unpile against a SynB0, and to GRE fieldmap registration.',
            source_file,
        )
    if unit.is_gre or unit.is_nipreps_syn or doing_topup or doing_unpile:
        fmap_unwarp_report_wf = init_fmap_unwarp_report_wf()
        ds_report_sdc = pe.Node(
            DerivativesDataSink(
                datatype='figures',
                desc='sdc',
                suffix='dwi',
                source_file=source_file,
            ),
            name='ds_report_sdc',
            mem_gb=DEFAULT_MEMORY_MIN_GB,
            run_without_submitting=True,
        )

        workflow.connect([
            (inputnode, fmap_unwarp_report_wf, [('t1_seg', 'inputnode.in_seg')]),
            (hmc_wf, fmap_unwarp_report_wf, [
                ('outputnode.pre_sdc_template', 'inputnode.in_pre'),
                ('outputnode.b0_template', 'inputnode.in_post'),
            ]),
            (b0_coreg_wf, fmap_unwarp_report_wf, [
                ('outputnode.itk_b0_to_t1', 'inputnode.in_xfm'),
            ]),
            (fmap_unwarp_report_wf, ds_report_sdc, [('outputnode.report', 'in_file')]),
        ])  # fmt:skip

    fieldmap_motion = pe.Node(niu.Merge(2), name='fieldmap_motion', run_without_submitting=True)
    workflow.connect([
        (hmc_wf, fieldmap_motion, [('outputnode.fieldmap_motion', 'in1')]),
        (fieldmap_motion, outputnode, [('out', 'fieldmap_motion')]),
    ])  # fmt:skip
    forward_files, reverse_files = pepolar_files_by_polarity(unit)
    if reverse_files:
        reverse_pe_motion = pe.Node(
            ReversePEMotion(
                forward_files=forward_files,
                reverse_files=reverse_files,
                b0_threshold=config.workflow.b0_threshold,
                # The eddy workflow already runs FSL tools; the others should not need them
                use_flirt=hmc_tool == 'eddy',
            ),
            name='reverse_pe_motion',
        )
        workflow.connect([(reverse_pe_motion, fieldmap_motion, [('motion', 'in2')])])

    if eddy_applies_topup(unit) or eddy_applies_gre(unit):
        workflow.connect([(hmc_wf, outputnode, [('outputnode.fieldmap_hz', 'fieldmap_hz')])])

    if hmc_tool == 'tortoise':
        # Only init_diffprep_hmc_wf's outputnode has this field -- shoreline
        # and eddy have no TORTOISE eddy-current Jacobian to report.
        workflow.connect([
            (hmc_wf, outputnode, [('outputnode.ec_jacobian_images', 'ec_jacobian_images')]),
        ])  # fmt:skip

    if doing_drbuddi:
        # DRBUDDI's LSR ratios: TORTOISE's default signal redistribution for
        # reverse phase-encoded data, which replaces the Jacobian weight.
        workflow.connect([
            (hmc_wf, outputnode, [('outputnode.sdc_scaling_images', 'sdc_scaling_images')]),
        ])  # fmt:skip

    # DRBUDDI has some extra reports that we want to save. Make sure we get them!
    if doing_drbuddi:
        # segment_t2w is a boolean flag (the T2w image itself arrives via the
        # inputnode); pass the availability bool straight through.
        extended_pepolar_report_wf = init_extended_pepolar_report_wf(segment_t2w=t2w_sdc)

        ds_report_fa_sdc = pe.Node(
            DerivativesMaybeDataSink(
                datatype='figures',
                desc='sdcFA',
                suffix='dwi',
                source_file=source_file,
            ),
            name='ds_report_fa_sdc',
            mem_gb=DEFAULT_MEMORY_MIN_GB,
            run_without_submitting=True,
        )

        ds_report_b0_sdc = pe.Node(
            DerivativesMaybeDataSink(
                datatype='figures',
                desc='sdcdrbuddi' if not t2w_sdc else 'sdcdrbuddiT2w',
                suffix='dwi',
                source_file=source_file,
            ),
            name='ds_report_b0_sdc',
            mem_gb=DEFAULT_MEMORY_MIN_GB,
            run_without_submitting=True,
        )

        workflow.connect([
            (hmc_wf, extended_pepolar_report_wf, [
                ('outputnode.b0_template', 'inputnode.b0_ref'),
                ('outputnode.fieldmap_type', 'inputnode.fieldmap_type'),
                ('outputnode.b0_up_image', 'inputnode.b0_up_image'),
                ('outputnode.b0_up_corrected_image', 'inputnode.b0_up_corrected_image'),
                ('outputnode.b0_down_image', 'inputnode.b0_down_image'),
                ('outputnode.b0_down_corrected_image', 'inputnode.b0_down_corrected_image'),
                ('outputnode.up_fa_image', 'inputnode.up_fa_image'),
                ('outputnode.up_fa_corrected_image', 'inputnode.up_fa_corrected_image'),
                ('outputnode.down_fa_image', 'inputnode.down_fa_image'),
                ('outputnode.down_fa_corrected_image', 'inputnode.down_fa_corrected_image'),
                ('outputnode.t2w_image', 'inputnode.t2w_image'),
            ]),
            (b0_coreg_wf, extended_pepolar_report_wf, [
                ('outputnode.itk_b0_to_t1', 'inputnode.t1w_seg_transform'),
            ]),
            (inputnode, extended_pepolar_report_wf, [('t1_seg', 'inputnode.t1w_seg')]),
            (extended_pepolar_report_wf, ds_report_fa_sdc, [
                ('outputnode.fa_sdc_report', 'in_file'),
            ]),
            (extended_pepolar_report_wf, ds_report_b0_sdc, [
                ('outputnode.b0_sdc_report', 'in_file'),
            ]),
        ])  # fmt:skip

    summary = pe.Node(
        DiffusionSummary(
            # '' (no PE info) -> None, which the summary renders as "MISSING".
            pe_direction=unit.pe_dir or None,
            hmc_model=(
                config.workflow.shoreline_model
                if config.workflow.hmc_method == 'shoreline'
                else config.workflow.hmc_method
            ),
            dwi2anat_dof=config.workflow.dwi2anat_dof,
            dwi_biascorrect=config.workflow.dwi_biascorrect,
            dwi_biascorrect_applied=do_biascorr,
            denoise_method=config.workflow.denoise_method,
            dwidenoise_window=config.workflow.dwidenoise_window,
            gradient_correction=describe_gradient_correction(
                gradwarp_wf.plan if gradwarp_wf is not None else None
            ),
        ),
        name='summary',
        mem_gb=DEFAULT_MEMORY_MIN_GB,
        run_without_submitting=True,
    )
    if hmc_tool == 'shoreline':
        # Only SHORELine optimizes a selectable transform. Gating on the resolved
        # method, not the value, keeps a stale hmc_transform out of eddy and
        # TORTOISE summaries.
        summary.inputs.hmc_transform = config.workflow.hmc_transform

    workflow.connect([
        (inputnode, b0_coreg_wf, [
            ('t1_brain', 'inputnode.t1_brain'),
            ('t1_seg', 'inputnode.t1_seg'),
            ('subjects_dir', 'inputnode.subjects_dir'),
            ('subject_id', 'inputnode.subject_id'),
        ]),
        (hmc_wf, b0_coreg_wf, [(anchor_field, 'inputnode.ref_b0_brain')]),
        (hmc_wf, summary, [('outputnode.sdc_method', 'distortion_correction')]),
        (b0_coreg_wf, ds_report_coreg, [('outputnode.report', 'in_file')]),
        (b0_coreg_wf, outputnode, [
            (('outputnode.itk_b0_to_t1', _get_first), 'itk_b0_to_t1'),
            (('outputnode.itk_t1_to_b0', _get_first), 'itk_t1_to_b0'),
            ('outputnode.coreg_metric', 'coreg_score'),
        ]),
    ])  # fmt:skip
    if anchored:
        workflow.connect(
            [(hmc_wf, b0_coreg_wf, [('outputnode.b0_template', 'inputnode.report_b0')])]
        )

    # Compute and gather confounds
    confounds_wf = init_dwi_confs_wf()
    ds_confounds = pe.Node(
        DerivativesDataSink(
            source_file=source_file,
            base_directory=str(output_dir),
            desc='confounds',
            suffix='timeseries',
        ),
        name='ds_confounds',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )
    workflow.connect([(confounds_wf, ds_confounds, [
        ('outputnode.confounds_file', 'in_file'),
        ('outputnode.confounds_metadata', 'meta_dict'),
    ])])  # fmt:skip

    # Carpetplot and confounds plot
    conf_plot = pe.Node(DMRISummary(), name='conf_plot', mem_gb=mem_gb['resampled'])
    ds_report_dwi_conf = pe.Node(
        DerivativesDataSink(
            datatype='figures',
            desc='carpetplot',
            suffix='dwi',
            source_file=source_file,
        ),
        name='ds_report_dwi_conf',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )
    workflow.connect([
        (hmc_wf, confounds_wf, [
            ('outputnode.slice_quality', 'inputnode.sliceqc_file'),
            ('outputnode.motion_params', 'inputnode.motion_params'),
            ('outputnode.ec_file', 'inputnode.ec_file'),
        ]),
        (pre_hmc_wf, confounds_wf, [
            ('outputnode.denoising_confounds', 'inputnode.denoising_confounds'),
            ('outputnode.bval_file', 'inputnode.bval_file'),
            ('outputnode.bvec_file', 'inputnode.bvec_file'),
            ('outputnode.original_files', 'inputnode.original_files'),
        ]),
        (hmc_wf, conf_plot, [
            ('outputnode.slice_quality', 'sliceqc_file'),
            ('outputnode.b0_template_mask', 'sliceqc_mask'),
        ]),
        (confounds_wf, conf_plot, [('outputnode.confounds_file', 'confounds_file')]),
        (confounds_wf, outputnode, [('outputnode.confounds_file', 'confounds')]),
        (conf_plot, ds_report_dwi_conf, [('out_file', 'in_file')]),
        (conf_plot, outputnode, [('carpetplot_json', 'carpetplot_data')]),
        (hmc_wf, outputnode, [
            ('outputnode.hmc_optimization_data', 'hmc_optimization_data'),
            ('outputnode.b0_indices', 'b0_indices'),
            ('outputnode.bval_files', 'bval_files'),
            ('outputnode.bvec_files_to_transform', 'bvec_files'),
            ('outputnode.b0_template', 'b0_ref_image'),
            ('outputnode.cnr_map', 'cnr_map'),
            ('outputnode.b0_template_mask', 'dwi_mask'),
            ('outputnode.to_dwi_ref_affines', 'hmc_xforms'),
            ('outputnode.to_dwi_ref_warps', 'fieldwarps'),
            ('outputnode.dwi_files_to_transform', 'dwi_files'),
        ]),
    ])  # fmt:skip

    # Reporting
    ds_report_summary = pe.Node(
        DerivativesDataSink(
            datatype='figures',
            desc='summary',
            suffix='dwi',
            source_file=source_file,
        ),
        name='ds_report_summary',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )

    workflow.connect([
        (pre_hmc_wf, summary, [('outputnode.validation_reports', 'validation_reports')]),
        (summary, ds_report_summary, [('out_report', 'in_file')]),
    ])  # fmt:skip

    # Fill-in datasinks of reportlets seen so far
    for node in workflow.list_node_names():
        if node.split('.')[-1].startswith('ds_report'):
            workflow.get_node(node).inputs.base_directory = str(config.execution.output_dir)
            src_file = workflow.get_node(node).inputs.source_file
            if not isdefined(src_file) or src_file is None:
                workflow.get_node(node).inputs.source_file = source_file

    return workflow


def _get_first(lll):
    return lll[0]


def _extract_first_volume(in_file, newpath=None):
    """Pull a single 3D volume off a (possibly 4D) DWI series.

    ``CreateNonlinearityDisplacementMap`` reads its reference image as a 3D
    NIfTI (``mk_displacementMaps.cxx``'s ``main`` loads it with
    ``readImageD<ImageType3D>``, not a 4D-aware reader), so a merged 4D DWI
    series cannot be handed to it directly. The gradwarp field only depends on
    the sampling grid, not on image content, so any single volume works;
    volume 0 is cheapest and needs no bvals/bvecs. Nipype ``Function`` nodes
    run in a fresh namespace, so imports live inside the function body.

    The extract goes into ``newpath``, defaulting to the working directory:
    with nothing between the BIDS input and this node (a single series and
    ``--denoise-method none``), ``in_file`` is the raw BIDS file, and writing
    next to it fails on the read-only input mount every container run uses.
    """
    import os

    import nibabel as nb
    from nilearn.image import index_img
    from nipype.utils.filemanip import fname_presuffix

    if nb.load(in_file).ndim == 3:
        return in_file

    out_file = fname_presuffix(in_file, suffix='_vol0', newpath=newpath or os.getcwd())
    index_img(in_file, 0).to_filename(out_file)
    return out_file
