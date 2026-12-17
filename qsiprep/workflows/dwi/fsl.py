"""Implementing the FSL preprocessing workflow.

Implementing the FSL preprocessing workflow
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: init_fsl_hmc_wf

"""

import os

from nipype.interfaces import ants, fsl
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe
from niworkflows.engine.workflows import LiterateWorkflow as Workflow
from qsiplan.models import CorrectionMethod

from ... import config
from ...data import load as load_data
from ...interfaces import DerivativesDataSink
from ...interfaces.eddy import (
    Eddy2SPMMotion,
    ExtendedEddy,
    GatherEddyInputs,
    Synb0TopupInputs,
    boilerplate_from_eddy_config,
)
from ...interfaces.fmap import ModulateByWarpJacobian, ParallelTOPUP, TopupFieldToWarp
from ...interfaces.gradients import ExtractB0s
from ...interfaces.images import ConformDwi, IntraModalMerge, SplitDWIsFSL
from ...interfaces.nilearn import EnhanceB0
from ...interfaces.reports import TopupSummary
from ...interfaces.synb0 import Synb0FieldQC
from ...utils.eddy_config import eddy_applies_gre, eddy_modulates_distortion, load_eddy_args
from ...utils.gpu import gpu_enabled
from ..fieldmap.base import NO_SDC_DESC, SDC_ANAT_CONNECTIONS, init_gre_seed_wf, init_sdc_wf
from ..fieldmap.drbuddi import init_drbuddi_wf, seeds_from_gre
from ..fieldmap.synb0 import init_synb0_wf
from .gradwarp import (
    connect_gradwarp_coreg_reference,
    connect_gradwarp_sdc_reference,
    connect_gradwarp_sdc_volumes,
    resolve_gradwarp_plan,
)

# dwi workflows
from .util import add_synb0_outputs, init_dwi_reference_wf

DEFAULT_MEMORY_MIN_GB = 0.01


def init_fsl_hmc_wf(
    unit,
    source_file,
    t2w_sdc,
    slice_quality='outlier_n_sqr_stdev_map',
    name='fsl_hmc_wf',
):
    """Build a workflow that runs the dwi preprocessing stages using FSL tools.

    I couldn't get this to work reliably unless everything was oriented in LAS+ before going to
    TOPUP and eddy. For this reason, if TOPUP is going to be used (for an epi fieldmap or an
    RPE series) or there is no fieldmap correction, operations occurring before eddy are done in
    LAS+. The fieldcoefs are applied during eddy's run and the corrected series comes out.
    This is finally converted to LPS+ and sent to the rest of the pipeline.

    If a GRE fieldmap is available, the correction is applied to eddy's outputs after they have
    been converted back to LPS+.

    Finally, if SyN is chosen, it is applied to the LPS+ converted, eddy-resampled data.

    Parameters
    ----------
    unit : :class:`~qsiplan.adapters.PreprocUnit`
        the DWI series to correct together and the fieldmap that corrects them
    source_file : str
        Path to the source DWI file (used for report and derivative naming).
    t2w_sdc : bool
        Whether a T2w image is available for distortion correction (used for
        DRBUDDI's multi-modal registration).
    slice_quality : str, optional
        Name of the eddy output that is sent to ``outputnode.slice_quality`` and
        ``outputnode.hmc_optimization_data``. Default is
        ``'outlier_n_sqr_stdev_map'``.
    name : str, optional
        Name of workflow (default: ``fsl_hmc_wf``)

    Inputs
    ------
    dwi_file : str
        DWI series. Possibly concatenated, denoised, etc
    bvec_file : str
        bvec file
    bval_file : str
        bval file
    json_file : str
        path to sidecar json file for dwi_file
    b0_indices : list
        Indexes into ``dwi_files`` that correspond to b=0 volumes
    b0_images : list
        List of single b=0 volumes
    original_files : list
        List of the files from which each DWI volume came. One per original file
    t1_brain : str
        Skull stripped T1w image
    t1_mask : str
        mask for t1_brain
    """
    # Check for FSL binary
    fsl_check = os.environ.get('FSL_BUILD')
    if fsl_check == 'no_fsl':
        raise Exception(
            """Container in use does not have FSL. To use this workflow,
            please download the qsiprep container with FSL installed."""
        )
    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'dwi_file',
                'bvec_file',
                'bval_file',
                'json_file',
                'b0_indices',
                'b0_images',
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
                'pre_sdc_template',
                'bval_files',
                'hmc_optimization_data',
                'sdc_method',
                'slice_quality',
                'motion_params',
                'ec_file',
                'cnr_map',
                'bvec_files_to_transform',
                'dwi_files_to_transform',
                'b0_indices',
                'to_dwi_ref_affines',
                'to_dwi_ref_warps',
                'sdc_scaling_images',
                'rpe_b0_info',
                # From SDC
                'fieldmap_type',
                'fieldmap_hz',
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
                # Not from SDC, but from the eddy-resampled data
                'b0_template',
                'dwiref_anchor',
                'b0_template_mask',
            ]
        ),
        name='outputnode',
    )

    workflow = Workflow(name=name)
    omp_nthreads = config.nipype.omp_nthreads
    if config.workflow.eddy_config is None:
        # load from the defaults
        eddy_cfg_file = str(load_data('eddy_params.json'))
    else:
        eddy_cfg_file = config.workflow.eddy_config

    eddy_args = load_eddy_args()

    # Whether eddy is Jacobian-modulating its own resampling at all. This is
    # known now, but whether TOPUP or a GRE fieldmap is the run's
    # susceptibility source is not decided until further down -- only a field
    # eddy applies itself (TOPUP's, or a GRE fieldmap's) is baked into eddy's
    # resampling and thus left unmodulated by this setting; DRBUDDI/SyN warps
    # are applied downstream of eddy and QSIPrep Jacobian-modulates those itself
    # regardless of eddy's resampling method. So only 'eddy-current' -- eddy's
    # own component, never modulated under a non-'jac' method regardless of the
    # SDC method -- is recorded here; 'susceptibility' is gated further down. Both
    # feed into the sidecar via ``jacobian_provenance.jacobian_provenance_for``,
    # which recomputes this same fact from ``load_eddy_args()`` rather than
    # threading it through here -- see that module for why.
    eddy_will_modulate = eddy_modulates_distortion(eddy_args)
    if not eddy_will_modulate:
        config.loggers.workflow.warning(
            'eddy is configured with method=%s, not "jac", so its own '
            'eddy-current distortion correction will NOT be '
            'Jacobian-modulated. QSIPrep cannot retrofit this: eddy has '
            'already baked its resampling in and exports no field for the '
            'eddy-current component. Whether the susceptibility component is '
            "also affected depends on whether TOPUP is this run's SDC "
            'method, resolved separately.',
            eddy_args.get('method'),
        )

    gather_inputs = pe.Node(
        GatherEddyInputs(
            b0_threshold=config.workflow.b0_threshold,
            raw_image_sdc=False,
            eddy_config=eddy_cfg_file,
            num_threads=omp_nthreads,
            # Model-derived PE/readout metadata so eddy's acqp/index and TOPUP's
            # datain are built without re-reading sidecars from disk.
            sidecars=unit.sidecar_overrides(),
        ),
        name='gather_inputs',
        n_procs=omp_nthreads,
    )
    enhance_pre_sdc = pe.Node(EnhanceB0(), name='enhance_pre_sdc')

    # --gpu wins over "use_cuda" in --eddy-config (gpu_enabled warns on conflict).
    # Only treat the value as user intent when the user actually supplied the
    # config file -- otherwise the shipped default would "conflict" with --gpu.
    _legacy_use_cuda = eddy_args.get('use_cuda') if config.workflow.eddy_config else None
    eddy_args['use_cuda'] = gpu_enabled('eddy', config_file_value=_legacy_use_cuda)

    # Run in parallel if possible
    if eddy_args['use_cuda']:
        eddy_args['num_threads'] = 1
        config.loggers.workflow.info('Using CUDA and %d threads in eddy', eddy_args['num_threads'])
    else:
        eddy_args['num_threads'] = omp_nthreads
        config.loggers.workflow.info('Using %d threads in eddy', eddy_args['num_threads'])
    # A GRE fieldmap goes into eddy (--field) the way TOPUP's field does, so
    # movement-by-susceptibility follows --eddy-config for both.
    gre_to_eddy = eddy_applies_gre(unit)
    pre_eddy_b0_ref_wf = init_dwi_reference_wf(
        source_file=source_file,
        name='pre_eddy_b0_ref_wf',
        gen_report=False,
    )
    eddy = pe.Node(ExtendedEddy(**eddy_args), name='eddy')
    spm_motion = pe.Node(Eddy2SPMMotion(), name='spm_motion')

    # Convert eddy outputs back to LPS+, split them
    back_to_lps = pe.Node(ConformDwi(orientation='LPS'), name='back_to_lps')
    cnr_lps = pe.Node(ConformDwi(orientation='LPS'), name='cnr_lps')
    split_eddy_lps = pe.Node(
        SplitDWIsFSL(b0_threshold=config.workflow.b0_threshold, deoblique_bvecs=True),
        name='split_eddy_lps',
    )

    extract_b0_series = pe.Node(
        ExtractB0s(b0_threshold=config.workflow.b0_threshold), name='extract_b0_series'
    )
    b0_ref_for_coreg = init_dwi_reference_wf(
        gen_report=False,
        desc='b0_for_coreg',
        name='b0_ref_for_coreg',
        source_file=source_file,
    )

    workflow.connect([
        # These images and gradients should be in LAS+
        (inputnode, gather_inputs, [
            ('dwi_file', 'dwi_file'),
            ('bval_file', 'bval_file'),
            ('bvec_file', 'bvec_file'),
            ('json_file', 'json_file'),
            ('original_files', 'original_files'),
        ]),
        (inputnode, pre_eddy_b0_ref_wf, [
            ('t1_brain', 'inputnode.t1_brain'),
            ('t1_seg', 'inputnode.t1_seg'),
            ('t1_mask', 'inputnode.t1_mask'),
        ]),
        (gather_inputs, eddy, [
            ('eddy_indices', 'in_index'),
            ('eddy_acqp', 'in_acqp'),
            ('json_file', 'json'),
            ('multiband_factor', 'multiband_factor'),
        ]),
        (inputnode, eddy, [
            ('dwi_file', 'in_file'),
            ('bval_file', 'in_bval'),
            ('bvec_file', 'in_bvec'),
        ]),
        (gather_inputs, outputnode, [('forward_transforms', 'to_dwi_ref_affines')]),
        (gather_inputs, enhance_pre_sdc, [('pre_topup_image', 'b0_file')]),
        (enhance_pre_sdc, outputnode, [('enhanced_file', 'pre_sdc_template')]),
        (eddy, back_to_lps, [
            ('out_corrected', 'dwi_file'),
            ('out_rotated_bvecs', 'bvec_file'),
        ]),
        (inputnode, back_to_lps, [('bval_file', 'bval_file')]),
        (back_to_lps, split_eddy_lps, [
            ('dwi_file', 'dwi_file'),
            ('bval_file', 'bval_file'),
            ('bvec_file', 'bvec_file'),
        ]),
        (inputnode, outputnode, [('original_files', 'original_files')]),
        (split_eddy_lps, outputnode, [
            ('dwi_files', 'dwi_files_to_transform'),
            ('bvec_files', 'bvec_files_to_transform'),
            ('bval_files', 'bval_files'),
            ('b0_indices', 'b0_indices'),
        ]),
        (eddy, cnr_lps, [('out_cnr_maps', 'dwi_file')]),
        (cnr_lps, outputnode, [('dwi_file', 'cnr_map')]),
        (eddy, outputnode, [
            (slice_quality, 'slice_quality'),
            (slice_quality, 'hmc_optimization_data'),
        ]),
        (eddy, spm_motion, [('out_parameter', 'eddy_motion')]),
        (inputnode, spm_motion, [('dwi_file', 'ref_file')]),
        (spm_motion, outputnode, [
            ('spm_motion_file', 'motion_params'),
            ('eddy_ec_file', 'ec_file'),
        ]),
        # Create a b=0 reference from Eddy's output
        (back_to_lps, extract_b0_series, [
            ('dwi_file', 'dwi_series'),
            ('bval_file', 'bval_file'),
        ]),
        (extract_b0_series, b0_ref_for_coreg, [('b0_average', 'inputnode.b0_template')]),
        (b0_ref_for_coreg, outputnode, [('outputnode.dwi_mask', 'b0_template_mask')]),
    ])  # fmt:skip

    # Fieldmap correction to be done in LAS+: TOPUP for rpe series or epi fieldmap
    # If a topupref is provided, use it for TOPUP
    if unit.is_pepolar:
        fieldmap_type = unit.pepolar_fieldmap_type
    elif unit.is_gre:
        fieldmap_type = unit.gre_suffix
    elif unit.is_nipreps_syn:
        fieldmap_type = 'syn'
    elif unit.is_unpile:
        fieldmap_type = 'unpile'
    elif unit.method is CorrectionMethod.SYNB0:
        fieldmap_type = 'synb0'
    else:
        fieldmap_type = ''
    # The plan already encodes DRBUDDI's single-blip-pair constraint: a
    # multi-axis or multi-readout unit has no refinement stage, and the
    # TOPUP+eddy stage pools every blip group.
    run_topup = unit.run.stage_with('topup') is not None
    run_drbuddi = unit.run.stage_with('drbuddi') is not None
    # Only a field eddy applies itself (TOPUP's, or a GRE fieldmap's) is baked
    # into eddy's own resampling (see the `eddy_will_modulate` block above), so
    # 'susceptibility' is only unmodulated when one of those is this run's
    # susceptibility source. DRBUDDI/SyN apply their warp downstream of eddy,
    # and QSIPrep Jacobian-modulates that warp itself, so recording
    # 'susceptibility' as unmodulated in that case would mislabel the sidecar.
    # ``jacobian_provenance.jacobian_provenance_for`` mirrors this condition
    # from ``unit`` alone, so nothing is recorded here.
    if fieldmap_type == 'synb0' and not run_topup:
        # The plan gave this unit no TOPUP stage: nothing on the eddy path
        # consumes the synthetic b=0, so the series stays uncorrected.
        fieldmap_type = ''
    workflow.__desc__ = boilerplate_from_eddy_config(
        eddy_args,
        fieldmap_type,
        pepolar_method='+'.join(['topup'] * run_topup + ['drbuddi'] * run_drbuddi),
        gre_in_eddy=gre_to_eddy,
    )
    # init_sdc_wf, which would say so, is built only when a correction runs
    if not (run_topup or run_drbuddi or unit.is_gre or unit.is_nipreps_syn or unit.is_unpile):
        workflow.__postdesc__ = NO_SDC_DESC

    # Whether a spatial gradwarp field exists for this unit. It gates two
    # things: gradwarp-correcting SDC estimation inputs (see the note above
    # connect_gradwarp_sdc_volumes in gradwarp.py) and gradwarp-correcting the
    # b=0 that coregistration is estimated from (see the note above
    # connect_gradwarp_coreg_reference).
    #
    # The SDC half covers the DRBUDDI and GRE/SyN nodes below, never TOPUP's:
    # eddy bakes TOPUP's field into the raw data upstream of ComposeTransforms,
    # so that field has to be estimated in the same raw space it is applied in.
    # The coregistration half has no such carve-out -- it acts on eddy's output,
    # downstream of everything eddy applied.
    gradwarp_plan = resolve_gradwarp_plan(unit)
    has_gradwarp = gradwarp_plan is not None and gradwarp_plan.warp_dim is not None

    # Are we running TOPUP?
    doing_synb0 = fieldmap_type == 'synb0'
    if run_topup:
        # If there are EPI fieldmaps in fmaps/, make sure they get to TOPUP. It will always use
        # b=0 images from the DWI series regardless
        gather_inputs.inputs.topup_requested = True
        if doing_synb0:
            # A SynB0 estimation's "sources" are anatomical images, not extra
            # b=0 candidates; the synthetic volume joins TOPUP's inputs below,
            # so a single measured distortion group is enough.
            gather_inputs.inputs.synb0_requested = True
        elif unit.extra_b0:
            gather_inputs.inputs.epi_fmaps = list(unit.extra_b0)

        outputnode.inputs.sdc_method = 'TOPUP (SynB0)' if doing_synb0 else 'TOPUP'
        # NB: topup's b=0 images are deliberately *not* gradwarp-corrected;
        # eddy applies the resulting field to raw data (see above).
        topup = pe.Node(
            ParallelTOPUP(out_field='fieldmap_HZ.nii.gz', scale=1, nthreads=omp_nthreads),
            name='topup',
            n_procs=omp_nthreads,
        )
        topup_summary = pe.Node(TopupSummary(), name='topup_summary')
        ds_report_topupsummary = pe.Node(
            DerivativesDataSink(
                datatype='figures',
                desc='topupsummary',
                suffix='dwi',
                source_file=source_file,
            ),
            name='ds_report_topupsummary',
            run_without_submitting=True,
            mem_gb=DEFAULT_MEMORY_MIN_GB,
        )
        ds_pepolar_qc_tsv = pe.Node(
            DerivativesDataSink(
                desc='pepolar',
                suffix='qc',
                extension='tsv',
                source_file=source_file,
            ),
            name='ds_pepolar_qc_tsv',
            run_without_submitting=True,
            mem_gb=DEFAULT_MEMORY_MIN_GB,
        )

        # Enhance and skullstrip the TOPUP output to get a mask for eddy
        unwarped_mean = pe.Node(IntraModalMerge(hmc=False, to_lps=False), name='unwarped_mean')
        # Register the first volume of topup imain to the first volume of the merged dwi
        topup_to_eddy_reg = pe.Node(
            fsl.FLIRT(dof=6, output_type='NIFTI_GZ'), name='topup_to_eddy_reg'
        )
        transform_mask_to_eddy = pe.Node(
            fsl.ApplyXFM(apply_xfm=True, interp='nearestneighbour', output_type='NIFTI_GZ'),
            name='transform_mask_to_eddy',
        )
        transform_fmap_to_eddy = pe.Node(
            fsl.ApplyXFM(apply_xfm=True, interp='nearestneighbour', output_type='NIFTI_GZ'),
            name='transform_fmap_to_eddy',
        )

        if doing_synb0:
            # Generate the synthetic distortion-free b=0 from the T1w and the
            # (pre-SDC) distorted b=0 reference, then join it to TOPUP's
            # inputs as a zero-readout distortion group. The TOPUP config is
            # the one tuned for the synthetic-b=0 pair, or its no-subsampling
            # variant when an axis has an odd number of voxels.
            synb0_b0_ref_wf = init_dwi_reference_wf(
                gen_report=False,
                desc='b0_for_synb0',
                name='synb0_b0_ref_wf',
                source_file=source_file,
            )
            synb0_wf = init_synb0_wf()
            synb0_topup_inputs = pe.Node(Synb0TopupInputs(), name='synb0_topup_inputs')

            # Scalar QC of the SynB0-driven field (halo/displacement checks)
            synb0_field_qc = pe.Node(Synb0FieldQC(), name='synb0_field_qc')
            ds_synb0_field_qc = pe.Node(
                DerivativesDataSink(
                    source_file=source_file,
                    desc='synb0field',
                    suffix='qc',
                    extension='.tsv',
                ),
                name='ds_synb0_field_qc',
                run_without_submitting=True,
                mem_gb=DEFAULT_MEMORY_MIN_GB,
            )
            workflow.connect([
                (gather_inputs, synb0_b0_ref_wf, [
                    ('pre_topup_image', 'inputnode.b0_template'),
                ]),
                (inputnode, synb0_wf, [
                    ('t1_preproc', 'inputnode.t1_preproc'),
                    ('t1_brain', 'inputnode.t1_brain'),
                    ('t1_seg', 'inputnode.t1_seg'),
                    ('to_template_affine_transform',
                     'inputnode.to_template_affine_transform'),
                    ('acpc_inv_transform', 'inputnode.acpc_inv_transform'),
                    ('dwi_sampling_grid', 'inputnode.output_grid'),
                ]),
                (synb0_b0_ref_wf, synb0_wf, [
                    ('outputnode.ref_image', 'inputnode.b0_ref'),
                    ('outputnode.ref_image_brain', 'inputnode.b0_ref_brain'),
                ]),
                (gather_inputs, synb0_topup_inputs, [
                    ('topup_datain', 'topup_datain'),
                    ('topup_imain', 'topup_imain'),
                ]),
                (synb0_wf, synb0_topup_inputs, [
                    ('outputnode.synthetic_b0', 'synthetic_b0'),
                ]),
                (synb0_topup_inputs, topup, [
                    ('topup_datain', 'encoding_file'),
                    ('topup_imain', 'in_file'),
                    ('topup_config', 'config'),
                ]),
            ])  # fmt:skip
            if config.workflow.two_pass_sdc:
                # The U-Net copies part of the b=0's distortion into the synthetic
                # b=0, so TOPUP underestimates the field. The b=0 is unwarped with
                # the first field (Jacobian-modulated), a new synthetic b=0 is
                # generated from it, and TOPUP runs again on the original inputs
                # paired with the new synthetic one; eddy consumes the second field.
                field_to_warp_pass1 = pe.Node(TopupFieldToWarp(), name='synb0_field_to_warp')
                unwarp_b0_pass1 = pe.Node(
                    ants.ApplyTransforms(
                        dimension=3, interpolation='LanczosWindowedSinc', float=True
                    ),
                    name='synb0_unwarp_b0',
                )
                modulate_pass1 = pe.Node(ModulateByWarpJacobian(), name='synb0_modulate_b0')
                synb0_b0_ref_wf_pass2 = init_dwi_reference_wf(
                    gen_report=False,
                    desc='b0_for_synb0',
                    name='synb0_b0_ref_wf_pass2',
                    source_file=source_file,
                )
                synb0_wf_pass2 = init_synb0_wf(name='synb0_wf_pass2')
                synb0_topup_inputs_pass2 = pe.Node(
                    Synb0TopupInputs(), name='synb0_topup_inputs_pass2'
                )
                topup_pass2 = pe.Node(
                    ParallelTOPUP(out_field='fieldmap_HZ.nii.gz', scale=1, nthreads=omp_nthreads),
                    name='topup_pass2',
                    n_procs=omp_nthreads,
                )
                workflow.connect([
                    (topup, field_to_warp_pass1, [('out_field', 'fieldmap')]),
                    (synb0_topup_inputs, field_to_warp_pass1, [('topup_datain', 'datain')]),
                    (gather_inputs, field_to_warp_pass1, [('pre_topup_image', 'reference')]),
                    (gather_inputs, unwarp_b0_pass1, [
                        ('pre_topup_image', 'input_image'),
                        ('pre_topup_image', 'reference_image'),
                    ]),
                    (field_to_warp_pass1, unwarp_b0_pass1, [('out_warp', 'transforms')]),
                    (unwarp_b0_pass1, modulate_pass1, [('output_image', 'in_file')]),
                    (field_to_warp_pass1, modulate_pass1, [
                        ('out_warp', 'warp'),
                        ('pe_axis', 'pe_axis'),
                    ]),
                    (modulate_pass1, synb0_b0_ref_wf_pass2, [
                        ('out_file', 'inputnode.b0_template'),
                    ]),
                    (inputnode, synb0_wf_pass2, [
                        ('t1_preproc', 'inputnode.t1_preproc'),
                        ('t1_brain', 'inputnode.t1_brain'),
                        ('t1_seg', 'inputnode.t1_seg'),
                        ('to_template_affine_transform',
                         'inputnode.to_template_affine_transform'),
                        ('acpc_inv_transform', 'inputnode.acpc_inv_transform'),
                        ('dwi_sampling_grid', 'inputnode.output_grid'),
                    ]),
                    (synb0_b0_ref_wf_pass2, synb0_wf_pass2, [
                        ('outputnode.ref_image', 'inputnode.b0_ref'),
                        ('outputnode.ref_image_brain', 'inputnode.b0_ref_brain'),
                    ]),
                    (gather_inputs, synb0_topup_inputs_pass2, [
                        ('topup_datain', 'topup_datain'),
                        ('topup_imain', 'topup_imain'),
                    ]),
                    (synb0_wf_pass2, synb0_topup_inputs_pass2, [
                        ('outputnode.synthetic_b0', 'synthetic_b0'),
                    ]),
                    (synb0_topup_inputs_pass2, topup_pass2, [
                        ('topup_datain', 'encoding_file'),
                        ('topup_imain', 'in_file'),
                        ('topup_config', 'config'),
                    ]),
                ])  # fmt:skip
                topup = topup_pass2
                synb0_wf = synb0_wf_pass2
                synb0_b0_ref_wf = synb0_b0_ref_wf_pass2
                synb0_topup_inputs = synb0_topup_inputs_pass2
            # The derivatives and the field QC describe the last pass.
            add_synb0_outputs(workflow, synb0_wf, source_file)
            workflow.connect([
                (topup, synb0_field_qc, [('out_field', 'fieldmap')]),
                (synb0_b0_ref_wf, synb0_field_qc, [('outputnode.dwi_mask', 'mask')]),
                (synb0_topup_inputs, synb0_field_qc, [('topup_datain', 'datain')]),
                (synb0_field_qc, ds_synb0_field_qc, [('qc_file', 'in_file')]),
            ])  # fmt:skip
        else:
            workflow.connect([
                (gather_inputs, topup, [
                    ('topup_datain', 'encoding_file'),
                    ('topup_imain', 'in_file'),
                    ('topup_config', 'config'),
                ]),
            ])  # fmt:skip

        workflow.connect([
            (gather_inputs, ds_pepolar_qc_tsv, [('b0_tsv', 'in_file')]),
            (topup, eddy, [('out_field', 'field')]),
            (gather_inputs, topup_to_eddy_reg, [
                ('topup_first', 'in_file'),
                ('eddy_first', 'reference'),
            ]),
            (topup_to_eddy_reg, eddy, [('out_matrix_file', 'field_mat')]),

            # Use corrected images from TOPUP to make a mask for eddy
            (topup, unwarped_mean, [('out_corrected', 'in_files')]),
            (unwarped_mean, pre_eddy_b0_ref_wf, [('out_avg', 'inputnode.b0_template')]),

            # Ensure that the mask is aligned with eddy's first image
            (pre_eddy_b0_ref_wf, transform_mask_to_eddy, [('outputnode.dwi_mask', 'in_file')]),
            (topup, transform_fmap_to_eddy, [('out_field', 'in_file')]),
            (topup_to_eddy_reg, transform_mask_to_eddy, [('out_matrix_file', 'in_matrix_file')]),
            (topup_to_eddy_reg, transform_fmap_to_eddy, [('out_matrix_file', 'in_matrix_file')]),
            (gather_inputs, transform_mask_to_eddy, [('eddy_first', 'reference')]),
            (gather_inputs, transform_fmap_to_eddy, [('eddy_first', 'reference')]),
            (transform_mask_to_eddy, eddy, [('out_file', 'in_mask')]),
            (transform_fmap_to_eddy, outputnode, [('out_file', 'fieldmap_hz')]),

            # Save reports
            (gather_inputs, topup_summary, [('topup_report', 'summary')]),
            (topup_summary, ds_report_topupsummary, [('out_report', 'in_file')]),
        ])  # fmt:skip

        if not run_drbuddi:
            config.loggers.workflow.info('Using single-stage SDC, TOPUP-only')
            workflow.connect([
                # There will be no SDC warps, they are applied by eddy
                (gather_inputs, outputnode, [('forward_warps', 'to_dwi_ref_warps')]),
            ])  # fmt:skip
            # eddy has already baked TOPUP's field into this image, so the only
            # transform still missing before coregistration is gradwarp.
            if has_gradwarp:
                connect_gradwarp_coreg_reference(
                    workflow, inputnode, b0_ref_for_coreg, 'outputnode.ref_image', outputnode
                )
            else:
                workflow.connect([
                    (b0_ref_for_coreg, outputnode, [('outputnode.ref_image', 'b0_template')]),
                ])  # fmt:skip
    else:
        # If we're not using TOPUP we need to make a mask for eddy based on the
        # distorted brain shapes
        distorted_merge = pe.Node(IntraModalMerge(hmc=True, to_lps=False), name='distorted_merge')
        # Use the distorted mask for eddy
        workflow.connect([
            (gather_inputs, distorted_merge, [('topup_imain', 'in_files')]),
            (distorted_merge, pre_eddy_b0_ref_wf, [('out_avg', 'inputnode.b0_template')]),
            (pre_eddy_b0_ref_wf, eddy, [('outputnode.dwi_mask', 'in_mask')]),
        ])  # fmt:skip

    if run_drbuddi:
        outputnode.inputs.sdc_method = 'DRBUDDI'
        config.loggers.workflow.info('Running DRBUDDI for SDC')
        # Unlike TOPUP-only (baked into eddy's own resampling, see above),
        # DRBUDDI's warp is carried in to_dwi_ref_warps and applied downstream
        # of eddy, so it reaches ComposeJacobianWeights externally (recorded
        # by jacobian_provenance.jacobian_provenance_for, not here).

        # Let gather_inputs know we're doing pepolar, even though it's not topup
        gather_inputs.inputs.topup_requested = True
        if unit.extra_b0:
            gather_inputs.inputs.epi_fmaps = list(unit.extra_b0)

        gre_seed = seeds_from_gre(unit)
        drbuddi_wf = init_drbuddi_wf(
            unit=unit,
            t2w_sdc=t2w_sdc,
            use_cuda=gpu_enabled('drbuddi'),
            initialize_from_field=gre_seed,
        )

        if has_gradwarp:
            connect_gradwarp_sdc_volumes(
                workflow, inputnode, split_eddy_lps, 'dwi_files', drbuddi_wf
            )
        else:
            workflow.connect([
                (split_eddy_lps, drbuddi_wf, [('dwi_files', 'inputnode.dwi_files')]),
            ])  # fmt:skip

        workflow.connect([
            (split_eddy_lps, drbuddi_wf, [
                ('bval_files', 'inputnode.bval_files'),
                ('bvec_files', 'inputnode.bvec_files'),
            ]),
            (inputnode, drbuddi_wf, [
                ('t1_brain', 'inputnode.t1_brain'),
                ('t2w_unfatsat', 'inputnode.t2w_unfatsat'),
                ('original_files', 'inputnode.original_files'),
            ]),
            (pre_eddy_b0_ref_wf, drbuddi_wf, [
                ('outputnode.ref_image', 'inputnode.b0_ref'),
            ]),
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
        if gre_seed:
            gre_seed_wf = init_gre_seed_wf(unit, has_gradwarp, source_file, use='drbuddi')
            workflow.connect([
                (extract_b0_series, gre_seed_wf, [('b0_average', 'inputnode.b0_template')]),
                (inputnode, gre_seed_wf, [
                    ('t1_brain', 'inputnode.t1_brain'),
                    ('t1_2_mni_reverse_transform', 'inputnode.t1_2_mni_reverse_transform'),
                    ('gradwarp_field', 'inputnode.gradwarp_field'),
                ]),
                (gre_seed_wf, drbuddi_wf, [('outputnode.out_warp', 'inputnode.initial_field')]),
                (gre_seed_wf, outputnode, [('outputnode.fieldmap_motion', 'fieldmap_motion')]),
            ])  # fmt:skip

        return workflow

    if unit.is_gre or unit.is_nipreps_syn or unit.is_unpile:
        config.loggers.workflow.info(f'Computing fieldmap directly from {fieldmap_type}')
        outputnode.inputs.sdc_method = fieldmap_type

        # A GRE fieldmap handed to eddy must be estimated on a PRE-eddy reference
        # (b0_ref_for_coreg is built from eddy's own output). It is fed in the raw,
        # gradient-distorted frame like TOPUP's field, so gradient unwarping
        # (applied downstream) composes with it and needs no gradwarp mode here.
        b0_sdc_wf = init_sdc_wf(
            unit,
            gradwarp=has_gradwarp and not gre_to_eddy,
            use='eddy' if gre_to_eddy else 'apply',
            source_file=source_file,
        )
        workflow.connect([
            (b0_sdc_wf, outputnode, [('outputnode.fieldmap_motion', 'fieldmap_motion')]),
        ])  # fmt:skip

        if gre_to_eddy:
            # Register the field's reference to eddy's first volume for --field_mat.
            gre_to_eddy_reg = pe.Node(
                fsl.FLIRT(dof=6, output_type='NIFTI_GZ'), name='gre_to_eddy_reg'
            )
            gre_field_to_eddy = pe.Node(
                fsl.ApplyXFM(apply_xfm=True, interp='nearestneighbour', output_type='NIFTI_GZ'),
                name='gre_field_to_eddy',
            )
            workflow.connect([
                # Estimate the fieldmap on the pre-eddy b=0 reference (the same
                # distorted reference the non-TOPUP path already builds for eddy's
                # mask), rather than the post-eddy b0_ref_for_coreg.
                (pre_eddy_b0_ref_wf, b0_sdc_wf, [
                    ('outputnode.ref_image', 'inputnode.b0_ref'),
                    ('outputnode.ref_image_brain', 'inputnode.b0_ref_brain'),
                    ('outputnode.dwi_mask', 'inputnode.b0_mask'),
                ]),
                (inputnode, b0_sdc_wf, SDC_ANAT_CONNECTIONS),
                # Hand eddy the fieldmap in Hz (its --field convention matches
                # FUGUE, so no sign flip) plus the field->eddy rigid transform.
                # The field sits on the pre-eddy reference's grid, so that distorted
                # reference is what gets registered to eddy's (distorted) first volume,
                # as the TOPUP branch does with topup_first. A rigid fit between the
                # unwarped reference and a distorted volume would absorb part of the
                # distortion into --field_mat.
                (pre_eddy_b0_ref_wf, gre_to_eddy_reg, [('outputnode.ref_image', 'in_file')]),
                (gather_inputs, gre_to_eddy_reg, [('eddy_first', 'reference')]),
                (b0_sdc_wf, eddy, [('outputnode.fieldmap_hz', 'field')]),
                (gre_to_eddy_reg, eddy, [('out_matrix_file', 'field_mat')]),
                # eddy now bakes in the SDC in the raw frame -- out_warp is
                # deliberately NOT applied downstream (that would double-correct).
                (gather_inputs, outputnode, [('forward_warps', 'to_dwi_ref_warps')]),
                (b0_sdc_wf, outputnode, [('outputnode.method', 'sdc_method')]),
                # The field eddy applied, on eddy's grid, for the displacement map.
                (b0_sdc_wf, gre_field_to_eddy, [('outputnode.fieldmap_hz', 'in_file')]),
                (gre_to_eddy_reg, gre_field_to_eddy, [('out_matrix_file', 'in_matrix_file')]),
                (gather_inputs, gre_field_to_eddy, [('eddy_first', 'reference')]),
                (gre_field_to_eddy, outputnode, [('out_file', 'fieldmap_hz')]),
            ])  # fmt:skip
            # The coregistration reference still needs gradient unwarping; the
            # DWI receives it from the composed gradwarp field, exactly as the
            # TOPUP-only branch handles its eddy-baked field.
            if has_gradwarp:
                connect_gradwarp_coreg_reference(
                    workflow, inputnode, b0_ref_for_coreg, 'outputnode.ref_image', outputnode
                )
            else:
                workflow.connect([
                    (b0_ref_for_coreg, outputnode, [('outputnode.ref_image', 'b0_template')]),
                ])  # fmt:skip
        else:
            # Send to SDC workflow (applied after eddy).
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
                # These deformations will be applied later, use the unwarped image now
                (b0_sdc_wf, outputnode, [
                    ('outputnode.out_warp', 'to_dwi_ref_warps'),
                    ('outputnode.method', 'sdc_method'),
                    ('outputnode.b0_ref', 'b0_template'),
                ]),
            ])  # fmt:skip

    if not fieldmap_type:
        outputnode.inputs.sdc_method = 'None'
        if has_gradwarp:
            connect_gradwarp_coreg_reference(
                workflow, inputnode, b0_ref_for_coreg, 'outputnode.ref_image', outputnode
            )
        else:
            workflow.connect([
                (b0_ref_for_coreg, outputnode, [('outputnode.ref_image', 'b0_template')]),
            ])  # fmt:skip
    return workflow
