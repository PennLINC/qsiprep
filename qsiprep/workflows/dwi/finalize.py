"""Final steps on the preprocessed data.

Final steps on the preprocessed data
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: init_dwi_finalize_wf

"""

import os

from nipype.interfaces import ants
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe
from nireports.interfaces.reporting.base import (
    SimpleBeforeAfterRPT as SimpleBeforeAfter,
)
from niworkflows.engine.workflows import LiterateWorkflow as Workflow
from qsiplan.adapters import unit_to_sidecar

from ... import config
from ...data import load as load_data
from ...interfaces import DerivativesDataSink
from ...interfaces.bias import N4WeightMask
from ...interfaces.bids import DerivativesMaybeDataSink, DerivativesSidecar
from ...interfaces.dsi_studio import DSIStudioBTable
from ...interfaces.dwi_merge import MergeFinalConfounds, SplitResampledDWIs
from ...interfaces.gradients import ExtractB0s
from ...interfaces.gradunwarp import CreateGradientNonlinearityBMatrix
from ...interfaces.jacobian import ComposeJacobianWeights
from ...interfaces.mrtrix import DWIBiasCorrect, MRTrixGradientTable
from ...interfaces.nilearn import Merge
from ...interfaces.noise_map import NOISE_QUANTITIES, ResampleNoiseMaps
from ...interfaces.reports import GradientPlot, SDCWarpPlot, SeriesQC
from ...interfaces.tortoise import defer_diffprep_resampling
from ...utils.diffprep_config import load_diffprep_config
from ...utils.eddy_config import (
    eddy_applies_gre,
    eddy_modulates_distortion,
    effective_eddy_resampling_method,
    load_eddy_args,
)
from ...utils.jacobian import pe_axis_from_direction
from ...utils.jacobian_provenance import jacobian_provenance_for
from ...utils.sdc import eddy_applies_topup, pe_readout_time, sdc_warp_source
from ...utils.spaces import (
    ACPC,
    ANAT,
    DWIREF,
    bids_space,
    res_entities_for,
    spec_node_suffix,
)
from ...utils.versions import mrtrix3_version, versioned
from .derivatives import DENOISER_MAPS, init_dwi_derivatives_wf, written_denoiser_maps
from .gradwarp import resolve_gradwarp_plan
from .qc import init_mask_overlap_wf, init_modelfree_qc_wf
from .resampling import _get_first, _listify, init_dwi_trans_wf

# dwi workflows
from .util import _create_mem_gb, init_dwi_reference_wf

DEFAULT_MEMORY_MIN_GB = 0.01


def _select_grid(grids, index):
    """Pick one output grid out of the list the anatomical workflow produced."""
    return grids[index]


def dwiref_level_name(make_dwiref):
    """Return the ``space-`` value of the dwiref frame a run resolved to."""
    return 'subject' if make_dwiref else 'distortiongroup'


def dropped_stages(spec, dwiref_level):
    """Return the ``ComposeTransforms`` stages a DWI spec leaves out of its chain.

    ``acpc`` and ``anat`` keep the whole chain (``anat`` adds a trailing rigid). A
    ``dwiref`` output stops in its reference frame: before the coregistration, and,
    at the distortion-group level, before the subject-template stages too.
    """
    if spec.space != DWIREF:
        return ()
    if dwiref_level == 'subject':
        return ('b=0 to T1w',)
    return ('to b=0 affine', 'to b=0 warp', 'b=0 to T1w')


def space_phrase(spec, dwiref_level):
    """Name a DWI spec's space for the methods text."""
    if spec.space == ANAT:
        return 'the space of the anatomical reference (before AC-PC alignment)'
    if spec.space == DWIREF and dwiref_level == 'subject':
        return 'the space of the subject-level *b*=0 reference (the dwiref template)'
    if spec.space == DWIREF:
        return "the space of each distortion group's *b*=0 reference"
    return 'ACPC'


def _grid_metadata(grid_file, label=None):
    """Report the grid's voxel size as BIDS ``Resolution``: text, keyed by res label."""
    import nibabel as nb

    zooms = [round(float(z), 4) for z in nb.load(grid_file).header.get_zooms()[:3]]
    if len(set(zooms)) == 1:
        size = f'{zooms[0]:g} mm isotropic'
    else:
        size = ' x '.join(f'{z:g}' for z in zooms) + ' mm'
    return {'Resolution': size if label is None else {label: size}}


def init_dwi_finalize_wf(
    unit,
    name,
    source_file,
    output_prefix,
    dwi_specs,
    t2w_sdc=False,
    do_biascorr=True,
    write_derivatives=True,
    make_dwiref=False,
):
    """Build a workflow that runs the resampling parts of the dwi preprocessing workflow.

    .. workflow::
        :graph2use: orig
        :simple_form: yes

        from qsiprep.workflows.dwi.base import init_dwi_finalize_wf
        wf = init_dwi_finalize_wf(name='finalize_wf',
                                  omp_nthreads=1,
                                  output_dir='.',
                                  dwi_specs=parse_output_spaces(['acpc:res-2mm']),
                                  template='MNI152NLin2009cAsym',
                                  b0_threshold=100,
                                  low_mem=False,
                                  output_prefix='',
                                  make_dwiref=False,
                                  write_local_bvecs=False,
                                  do_biascorr=True,
                                  source_file='/data/sub-1/dwi/sub-1_dwi.nii.gz',
                                  num_dwi=1)

    Parameters
    ----------
    unit : :class:`~qsiplan.adapters.PreprocUnit`
        The DWI series that were corrected together and the fieldmap that
        corrected them.
    name : str
        Name of workflow
    source_file : str
        The file name template used for derivatives and reports.
    output_prefix : str
        beginning of the output file name (eg 'sub-1_buds-j')
    dwi_specs : list of :class:`~qsiprep.utils.spaces.SpaceSpec`
        The requested DWI output spaces (``acpc``, ``anat``, ``dwiref``) and
        resolutions. One ``init_dwi_trans_wf`` and one group of derivatives sinks
        is built per spec; the Jacobian weight maps they resample are built once.
        Every output on a DWI grid carries its ``res-`` entity, even when only one
        is requested, except ``res-native``.
    t2w_sdc : bool, optional
        Whether a T2w is available for SDC (honoring --anat-modality and
        --ignore t2w); kept for the reports that name the T2w consumer.
    do_biascorr : bool, optional
        Whether to apply B1 bias field correction to the resampled DWI series.
    write_derivatives : bool, optional
        Is this the final output? If so, write the final derivatives. If these
        resampled outputs will be combined with other distortion groups at the end,
        then return the resampled, non-concatenated images
    make_dwiref : bool, optional
        Whether an across-session dwiref template was built, in which case a
        reportlet of this session's b=0 aligned to the template is written. It also
        names the frame of a ``dwiref`` output: ``subject`` when True, otherwise
        ``distortiongroup``.

    Inputs
    ------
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
    subjects_dir
        FreeSurfer SUBJECTS_DIR
    subject_id
        FreeSurfer subject ID
    dwi_sampling_grids
        A list of NIfTI1 files with the grid spacing and FoV to resample the DWIs
        to, one per requested DWI spec, in ``dwi_specs`` order.
    acpc_transform
        The rigid AC-PC alignment (resamples the anatomical frame into ACPC)
    acpc_inv_transform
        Its inverse, which carries an ``anat`` output from ACPC to the anatomical frame
    b0_ref_image
        A Nifti of the b0 reference that was used for hmc and sdc
    dwiref
        The dwiref image created from all b0 ref images
    source_file
        The file name template used for derivatives
    raw_qc_file
        The QC file from the DWI data before any preprocessing
    raw_concatenated
        The original raw images in a single 4D file
    carpetplot_data
        File containing carpetplot data

    Outputs
    -------
    dwi_t1
        dwi series, resampled to T1w space. If write_derivitaves, this is a
        4d file. Otherwise it's a list of resampled images.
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
    """
    all_dwis = list(unit.dwi_files)
    gradwarp_plan = resolve_gradwarp_plan(unit)

    mem_gb = {'filesize': 1, 'resampled': 1, 'largemem': 1}
    dwi_nvols = 10

    # Dispatch from the compiled run, not the deprecated config spelling: those
    # can disagree after automatic method resolution. Only a field eddy applied
    # arrives as fieldmap_hz; TOPUP after DIFFPREP arrives as a warp.
    doing_topup = eddy_applies_topup(unit)

    # Determine information to be used for displacement map.
    readout_time = pe_readout_time(unit)
    warp_source, estimation_method = sdc_warp_source(unit, gre_in_eddy=eddy_applies_gre(unit))

    dwiref_level = dwiref_level_name(make_dwiref)

    sdc_warp_meta = None
    if warp_source is not None:
        # {space} is filled in per output space below
        layout = (
            'Stored on the {space} output grid in the ITK displacement-field layout, with '
            'vectors in {space} world coordinates (LPS, mm), so 3D Slicer or ITK-SNAP can '
            'display it. It is a map for inspection, not a transform for resampling: '
            'it holds no DWI-to-{space} coregistration, and qsiprep applies the correction '
            'in DWI space.'
        )
        description = (
            'Susceptibility (EPI) distortion displacement of the first DWI series. At '
            'each point of the corrected {space} image, the vector points to where that '
            f'tissue appeared in the distorted data. {layout}'
        )
        rebuilt_topup = (
            'the TOPUP off-resonance field, rebuilt as voxel shift = '
            'field_Hz * TotalReadoutTime along the phase-encoding axis'
        )
        if warp_source == 'topup':
            description += f' Rebuilt from {rebuilt_topup}.'
        elif warp_source == 'gre_in_eddy':
            description += (
                ' Rebuilt from the GRE fieldmap eddy applied, as voxel shift = '
                'field_Hz * TotalReadoutTime along the phase-encoding axis.'
            )
        elif warp_source == 'topup+drbuddi':
            description += (
                f" The total correction: {rebuilt_topup}, followed by DRBUDDI's refinement "
                '(also written on its own as desc-sdcrefinement).'
            )
        sdc_warp_meta = {
            'EstimationMethod': estimation_method,
            'Units': 'mm',
            'VectorConvention': 'LPS',
            'Description': description,
        }

    sdc_refinement_meta = None
    if warp_source == 'topup+drbuddi':
        sdc_refinement_meta = {
            'EstimationMethod': 'DRBUDDI',
            'Units': 'mm',
            'VectorConvention': 'LPS',
            'Description': (
                "DRBUDDI's refinement of the first DWI series after eddy had already "
                "corrected it with TOPUP's field: the part of the total correction "
                '(desc-sdc) that DRBUDDI changed. Large vectors mark where DRBUDDI '
                f'disagreed with TOPUP. {layout}'
            ),
        }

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

    workflow = Workflow(name=name)

    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'itk_b0_to_t1',
                'b0_to_dwiref_transforms',
                'dwiref_to_t1_affine',
                't1_2_mni_forward_transform',
                'hmc_optimization_data',
                'dwi_files',
                'cnr_map',
                'bval_files',
                'bvec_files',
                # The acquired b-vectors, in the frame of bvec_files.
                'acquired_bvec_file',
                'b0_ref_image',
                'dwiref',
                'dwiref_wm_seg',
                'b0_indices',
                'dwi_mask',
                'original_files',
                'hmc_xforms',
                'fieldwarps',
                'gradwarp_field',
                # Only set by the TORTOISE/DIFFPREP backend.
                'ec_jacobian_images',
                # Only set when DRBUDDI ran: TORTOISE's LSR ratios.
                'sdc_scaling_images',
                'output_grid',
                'subjects_dir',
                'subject_id',
                't1_preproc',
                't1_brain',
                't1_mask',
                't1_seg',
                't1_aseg',
                't1_aparc',
                't1_2_mni_reverse_transform',
                'dwi_sampling_grids',
                # Anatomical frame <-> ACPC, for anat outputs and their Dice
                'acpc_transform',
                'acpc_inv_transform',
                'raw_qc_file',
                'coreg_score',
                'raw_concatenated',
                'confounds',
                'carpetplot_data',
                # Only written out if TOPUP was used
                'fieldmap_hz',
                # Transforms to ACPC space, in the order they apply
                'sdc_transform_files',
                # Native denoiser maps, their written paths and the denoiser's
                # parameters, in unit.dwi_files order
                *(
                    field
                    for denoiser_map in DENOISER_MAPS
                    for field in (denoiser_map.images, denoiser_map.native)
                ),
                'denoising_meta',
            ]
        ),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'dwi_t1',
                'dwi_mask_t1',
                'cnr_map_t1',
                'bvals_t1',
                'bvecs_t1',
                'local_bvecs_t1',
                't1_b0_ref',
                'confounds',
                'gradient_table_t1',
                'btable_t1',
                'hmc_optimization_data',
                # Only defined when Jacobian weighting applied (no --ignore jacobian)
                # weights: forwarded from the first dwi_trans_wf.
                'jacobian_weights',
                'jacobian_weight_index',
                'jacobian_method',
                # Only written out if TOPUP was used
                'fieldmap_hz_t1',
                # The SDC displacement field on the ACPC grid
                'sdc_warp_to_template',
                # TOPUP+DRBUDDI only: DRBUDDI's refinement of the TOPUP field
                'sdc_refinement_to_template',
                # One list slot per resolution, like dwi_t1
                *(
                    f'{denoiser_map.field}{suffix}'
                    for denoiser_map in DENOISER_MAPS
                    for suffix in ('_t1', '_meta')
                ),
            ]
        ),
        name='outputnode',
    )
    # ``make_dwiref`` is the RESOLVED level, not the requested one:
    # with a single DWI group the template is skipped upstream and the dwiref
    # inputs are never connected, so these nodes must not exist.
    if make_dwiref:
        # The reportlet shows one image -- this session's b=0 -- on the template
        # grid before and after its own transform, with white-matter contours
        # from the anatomy held fixed as landmarks.
        b0_to_template_grid = pe.Node(
            ants.ApplyTransforms(interpolation='LanczosWindowedSinc', float=True),
            name='b0_to_template_grid',
        )
        b0_to_template_grid.inputs.transforms = [str(load_data('itkIdentityTransform.txt'))]

        b0_aligned_to_template = pe.Node(
            ants.ApplyTransforms(interpolation='LanczosWindowedSinc', float=True),
            name='b0_aligned_to_template',
        )

        b0_to_im_template = pe.Node(
            SimpleBeforeAfter(
                before_label='b=0 (header only)',
                after_label='b=0 aligned to template',
            ),
            name='b0_to_im_template',
        )
        ds_report_dwiref_coreg = pe.Node(
            DerivativesDataSink(
                datatype='figures',
                desc='dwirefcoreg',
                suffix='dwi',
                source_file=source_file,
                base_directory=config.execution.output_dir,
            ),
            name='ds_report_dwiref_coreg',
            run_without_submitting=True,
            mem_gb=DEFAULT_MEMORY_MIN_GB,
        )
        workflow.connect([
            # Both frames land on the template grid so the only difference
            # between them is the transform being assessed.
            (inputnode, b0_to_template_grid, [
                ('b0_ref_image', 'input_image'),
                ('dwiref', 'reference_image'),
            ]),
            (inputnode, b0_aligned_to_template, [
                ('b0_ref_image', 'input_image'),
                ('dwiref', 'reference_image'),
                ('b0_to_dwiref_transforms', 'transforms'),
            ]),
            (b0_to_template_grid, b0_to_im_template, [('output_image', 'before')]),
            (b0_aligned_to_template, b0_to_im_template, [('output_image', 'after')]),
            (inputnode, b0_to_im_template, [('dwiref_wm_seg', 'wm_seg')]),
            (b0_to_im_template, ds_report_dwiref_coreg, [('out_report', 'in_file')]),
        ])  # fmt:skip

    if not write_derivatives and gradwarp_plan is not None:
        # write_derivatives is False only under --distortion-group-merge:
        # init_distortion_group_merge_wf writes the derivatives for this
        # output instead, and it has no grad_dev node. Say so rather than
        # silently not honouring the documented promise.
        config.loggers.workflow.warning(
            'Gradient nonlinearity: %s is written by the distortion-group '
            'merge workflow (--distortion-group-merge), which does not '
            'produce a gradient deviation map. The spatial gradwarp '
            'correction is still applied, but no *_graddev.nii.gz and no '
            'GradientWarpDimensions sidecar key will be written for this '
            'output.',
            unit.output_name,
        )

    sdc_fields = []  # (outputnode field, report desc, figure title)
    if warp_source is not None:
        sdc_fields.append(
            ('sdc_warp_to_template', 'sdcwarp', f'SDC displacement field, {estimation_method}')
        )
    if warp_source == 'topup+drbuddi':
        sdc_fields.append(
            (
                'sdc_refinement_to_template',
                'sdcrefinement',
                'DRBUDDI refinement of the TOPUP field',
            )
        )

    (
        jacobian_applied_corrections,
        jacobian_unmodulated_corrections,
        jacobian_unmodulated_reason,
    ) = jacobian_provenance_for(unit)

    # Fan out the resampling: one dwi_trans_wf (and, when write_derivatives, one
    # group of derivatives sinks) per requested DWI space and resolution. Every
    # output on a DWI grid carries its res- entity, as in fMRIPrep, so QSIRecon
    # selects a resolution by name. Node names only gain a suffix with several
    # specs, which keeps single-spec working directories reusable.
    multi_spec = len(dwi_specs) > 1
    # Figures carry space- only when a space other than ACPC is written, so an
    # ACPC-only run keeps its reportlet names.
    figures_name_space = any(spec.space != ACPC for spec in dwi_specs)
    # Built once, from the first spec that reaches the derivatives section below.
    gradient_plot = None
    grad_dev_initial_ref = None

    # The merge path (final_merge_wf in base.py) consumes these per spec, so every
    # DWI spec reaches the outputnode as one slot of a list in dwi_specs order. A
    # single spec gives a one-element list, so consumers index rather than
    # special-case.
    merged_fields = ['dwi_t1', 'bvals_t1', 'bvecs_t1', 't1_b0_ref', 'cnr_map_t1']
    denoiser_maps = written_denoiser_maps()
    for denoiser_map in denoiser_maps:
        merged_fields += [f'{denoiser_map.field}_t1', f'{denoiser_map.field}_meta']

    merged_outputs = {
        field: pe.Node(niu.Merge(len(dwi_specs)), name=f'merge_out_{field}')
        for field in merged_fields
    }
    # A field eddy applied itself arrives as fieldmap_hz, as for the SDC map
    fieldmap_in_eddy = doing_topup or warp_source == 'gre_in_eddy'
    workflow.connect(
        [(merge, outputnode, [('out', field)]) for field, merge in merged_outputs.items()]
    )

    # The weight covers gradwarp and SDC only. HMC is excluded by policy and is
    # coordinate-safe to exclude because it is the outermost transform in the
    # pull-back (see the design spec); coregistration and the dwiref and
    # template warps are excluded because modulating by a spatial-normalization
    # warp is VBM-style volume modulation, wrong for DWI signal.
    weighting = 'jacobian' not in (config.workflow.ignore or [])
    if weighting:
        # The maps are in undistorted b=0 reference space, so one set serves every
        # output grid. num_threads/n_procs are paired as for scale_dwis: the node
        # shells out to antsApplyTransforms and CreateJacobianDeterminantImage,
        # which run single-threaded on nipype's default.
        compose_jacobian = pe.Node(
            ComposeJacobianWeights(
                num_threads=config.nipype.omp_nthreads,
                pe_axis=pe_axis_from_direction(
                    unit.dwi_metadata.get('PhaseEncodingDirection', 'j')
                ),
            ),
            name='compose_jacobian',
            n_procs=config.nipype.omp_nthreads,
        )
        workflow.connect([
            (inputnode, compose_jacobian, [
                ('dwi_files', 'dwi_files'),
                ('b0_ref_image', 'b0_ref_image'),
                ('dwi_mask', 'mask'),
                (('gradwarp_field', _listify), 'gradwarp_field'),
                ('fieldwarps', 'fieldwarps'),
                ('ec_jacobian_images', 'ec_jacobian_images'),
                ('sdc_scaling_images', 'sdc_scaling_images'),
            ]),
            (compose_jacobian, outputnode, [('method', 'jacobian_method')]),
        ])  # fmt:skip

    for index, spec in enumerate(dwi_specs):
        label = spec.resolution.label
        suffix = spec_node_suffix(spec, dwi_specs)
        space = bids_space(spec, dwiref_level)
        res_entities = res_entities_for(spec)
        figure_entities = {**res_entities, **({'space': space} if figures_name_space else {})}
        # res-native* is resolved from the DWI headers, so its res- entity is
        # symbolic (res-nativemin) and the sidecar is the only place a run reports
        # the voxel size it turned out to be.
        write_resolution_meta = multi_spec or spec.resolution.kind == 'native'

        dwi_trans_wf = init_dwi_trans_wf(
            source_file=source_file,
            name=f'dwi_trans_wf{suffix}',
            template=space_phrase(spec, dwiref_level),
            resolution=spec.resolution,
            mem_gb=mem_gb['resampled'],
            use_compression=False,
            concatenate=True,
            doing_topup=doing_topup,
            sdc_warp_source=warp_source,
            sdc_pe_dir=unit.pe_dir,
            sdc_readout_time=readout_time,
            drop_stages=dropped_stages(spec, dwiref_level),
        )

        # Apply denoising to the interpolated data if requested
        final_denoise_wf = init_finalize_denoising_wf(
            source_file=source_file,
            do_biascorr=do_biascorr,
            num_dwi_acquisitions=len(all_dwis),
            sink_entities=figure_entities,
            name=f'final_denoise_wf{suffix}',
        )

        workflow.connect([
            (inputnode, dwi_trans_wf, [
                ('b0_indices', 'inputnode.b0_indices'),
                ('bval_files', 'inputnode.bval_files'),
                ('bvec_files', 'inputnode.bvec_files'),
                ('cnr_map', 'inputnode.cnr_map'),
                ('t1_mask', 'inputnode.t1_mask'),
                ('hmc_xforms', 'inputnode.hmc_xforms'),
                ('fieldwarps', 'inputnode.fieldwarps'),
                ('gradwarp_field', 'inputnode.gradwarp_field'),
                ('dwi_files', 'inputnode.dwi_files'),
                (('dwi_sampling_grids', _select_grid, index), 'inputnode.output_grid'),
                ('b0_to_dwiref_transforms',
                 'inputnode.b0_to_dwiref_transforms'),
                ('dwiref_to_t1_affine',
                 'inputnode.dwiref_to_t1_affine'),
                ('itk_b0_to_t1', 'inputnode.itk_b0_to_t1'),
            ]),
            (inputnode, final_denoise_wf, [('confounds', 'inputnode.confounds')]),
            (dwi_trans_wf, final_denoise_wf, [
                ('outputnode.dwi_resampled', 'inputnode.dwi_t1'),
                ('outputnode.bvals', 'inputnode.dwi_t1_bval'),
                ('outputnode.rotated_bvecs', 'inputnode.dwi_t1_bvec'),
                ('outputnode.b0_series', 'inputnode.t1_b0_series'),
                ('outputnode.dwi_ref_resampled', 'inputnode.t1_b0_ref'),
                ('outputnode.resampled_dwi_mask', 'inputnode.dwi_mask_t1'),
                ('outputnode.resampled_qc', 'inputnode.series_qc_t1'),
            ]),
        ])  # fmt:skip

        if weighting:
            workflow.connect([
                (compose_jacobian, dwi_trans_wf, [
                    ('jacobian_weight_images', 'inputnode.jacobian_weight_images'),
                ]),
            ])  # fmt:skip

        if spec.space == ANAT:
            # The full ACPC chain, then ACPC to the anatomical frame. The rigid's
            # rotation reaches the b-vectors through compose_affines.
            workflow.connect([
                (inputnode, dwi_trans_wf, [
                    ('acpc_inv_transform', 'inputnode.trailing_transform'),
                ]),
            ])  # fmt:skip

        if doing_topup or warp_source == 'gre_in_eddy':
            workflow.connect([
                (inputnode, dwi_trans_wf, [('fieldmap_hz', 'inputnode.fieldmap_hz')]),
            ])  # fmt:skip

        workflow.connect([
            (dwi_trans_wf, merged_outputs['bvals_t1'], [
                ('outputnode.bvals', f'in{index + 1}'),
            ]),
            (dwi_trans_wf, merged_outputs['bvecs_t1'], [
                ('outputnode.rotated_bvecs', f'in{index + 1}'),
            ]),
            (dwi_trans_wf, merged_outputs['cnr_map_t1'], [
                ('outputnode.cnr_map_resampled', f'in{index + 1}'),
            ]),
            (final_denoise_wf, merged_outputs['dwi_t1'], [
                ('outputnode.dwi_t1', f'in{index + 1}'),
            ]),
            (final_denoise_wf, merged_outputs['t1_b0_ref'], [
                ('outputnode.t1_b0_ref', f'in{index + 1}'),
            ]),
        ])  # fmt:skip

        # The derivatives field of each denoiser map carried to this grid, and its node
        resample_maps = {}
        for denoiser_map in denoiser_maps:
            field, kind = denoiser_map.field, denoiser_map.kind
            resample_map = _noise_map_node(
                unit,
                fieldmap_in_eddy=fieldmap_in_eddy,
                kind=kind,
                name=f'{denoiser_map.resample_node}{suffix}',
            )
            resample_maps[field] = resample_map
            if write_resolution_meta and res_entities:
                resample_map.inputs.resolution_label = label

            workflow.connect([
                (inputnode, resample_map, [
                    (denoiser_map.images, 'noise_images'),
                    (denoiser_map.native, 'native_noise_maps'),
                    ('denoising_meta', 'series_meta'),
                    ('confounds', 'confounds_file'),
                    (('dwi_sampling_grids', _select_grid, index), 'reference_image'),
                ]),
                (dwi_trans_wf, resample_map, [
                    ('outputnode.volume_transforms', 'volume_transforms'),
                ]),
                (resample_map, merged_outputs[f'{field}_t1'], [('out_file', f'in{index + 1}')]),
                (resample_map, merged_outputs[f'{field}_meta'], [
                    ('meta_dict', f'in{index + 1}'),
                ]),
            ])  # fmt:skip
            if fieldmap_in_eddy:
                workflow.connect([(inputnode, resample_map, [('fieldmap_hz', 'fieldmap_hz')])])

            if kind != 'noise':
                # Only the noise map takes the signal's intensity factors
                continue

            if weighting:
                workflow.connect([
                    (compose_jacobian, resample_map, [
                        ('jacobian_weight_images', 'native_weight_images'),
                        ('method', 'weight_method'),
                    ]),
                    (dwi_trans_wf, resample_map, [
                        ('outputnode.jacobian_weight_transforms', 'weight_transforms'),
                    ]),
                ])  # fmt:skip

            if do_biascorr:
                workflow.connect([
                    (final_denoise_wf, resample_map, [('outputnode.bias_field', 'bias_field')]),
                ])  # fmt:skip

        if index == 0:
            # Nothing outside this workflow reads these per resolution: the direct
            # path's derivatives read each resolution's own nodes, and the merge path
            # reads only the five list-valued fields above.
            workflow.connect([
                (dwi_trans_wf, outputnode, [
                    ('outputnode.local_bvecs', 'local_bvecs_t1'),
                ]),
                (final_denoise_wf, outputnode, [
                    ('outputnode.confounds', 'confounds'),
                    ('outputnode.dwi_mask_t1', 'dwi_mask_t1'),
                ]),
                (inputnode, outputnode, [('hmc_optimization_data', 'hmc_optimization_data')]),
            ])  # fmt:skip
            if doing_topup:
                workflow.connect([
                    (dwi_trans_wf, outputnode, [
                        ('outputnode.fieldmap_hz_resampled', 'fieldmap_hz_t1'),
                    ]),
                ])  # fmt:skip
            if weighting:
                workflow.connect([
                    (dwi_trans_wf, outputnode, [
                        ('outputnode.jacobian_weights', 'jacobian_weights'),
                        ('outputnode.jacobian_weight_index', 'jacobian_weight_index'),
                    ]),
                ])  # fmt:skip
            for field, _, _ in sdc_fields:
                workflow.connect([
                    (dwi_trans_wf, outputnode, [(f'outputnode.{field}', field)]),
                ])  # fmt:skip

        # The workflow is done with this resolution if we will be concatenating
        # images later -- the derivatives sinks below are skipped entirely.
        if not write_derivatives:
            continue

        # CONNECT TO DERIVATIVES #####################
        gtab_t1 = pe.Node(MRTrixGradientTable(), name=f'gtab_t1{suffix}')
        btab_t1 = pe.Node(DSIStudioBTable(bvec_convention='DIPY'), name=f'btab_t1{suffix}')
        t1_dice_calc = init_mask_overlap_wf(name=f't1_dice_calc{suffix}')
        # The anatomical mask is in ACPC, so the Dice is always computed there. An
        # output in another space carries its mask into ACPC first; the score
        # describes the same overlap whichever space reports it.
        if spec.space == ACPC:
            workflow.connect([
                (dwi_trans_wf, t1_dice_calc, [
                    ('outputnode.resampled_dwi_mask', 'inputnode.dwi_mask'),
                ]),
            ])  # fmt:skip
        else:
            mask_to_acpc = pe.Node(
                ants.ApplyTransforms(interpolation='NearestNeighbor', float=True),
                name=f'dwi_mask_to_acpc{suffix}',
            )
            workflow.connect([
                (dwi_trans_wf, mask_to_acpc, [('outputnode.resampled_dwi_mask', 'input_image')]),
                (inputnode, mask_to_acpc, [('t1_mask', 'reference_image')]),
                (mask_to_acpc, t1_dice_calc, [('output_image', 'inputnode.dwi_mask')]),
            ])  # fmt:skip
            if spec.space == ANAT:
                workflow.connect([(inputnode, mask_to_acpc, [('acpc_transform', 'transforms')])])
            elif dwiref_level == 'subject':
                workflow.connect([
                    (inputnode, mask_to_acpc, [
                        (('dwiref_to_t1_affine', _get_first), 'transforms'),
                    ]),
                ])  # fmt:skip
            else:
                workflow.connect([(inputnode, mask_to_acpc, [('itk_b0_to_t1', 'transforms')])])

        if gradient_plot is None:
            # bvecs don't change with the output grid, so the sampling-scheme
            # report is built once, from the primary (first-requested) resolution.
            gradient_plot = pe.Node(
                GradientPlot(), name='gradient_plot', run_without_submitting=True
            )
            gradient_plot.inputs.source_pe_dirs = {
                path: overrides['PhaseEncodingDirection']
                for path, overrides in unit.sidecar_overrides().items()
            }
            ds_report_gradients = pe.Node(
                DerivativesDataSink(
                    datatype='figures',
                    desc='samplingscheme',
                    suffix='dwi',
                    source_file=source_file,
                ),
                name='ds_report_gradients',
                run_without_submitting=True,
                mem_gb=DEFAULT_MEMORY_MIN_GB,
            )
            workflow.connect([
                (dwi_trans_wf, gradient_plot, [
                    ('outputnode.rotated_bvecs', 'final_bvec_file'),
                ]),
                (inputnode, gradient_plot, [
                    ('acquired_bvec_file', 'orig_bvec_files'),
                    ('bval_files', 'orig_bval_files'),
                    ('original_files', 'source_files'),
                ]),
                (gradient_plot, ds_report_gradients, [('plot_file', 'in_file')]),
            ])  # fmt:skip

            # Glyph reportlets to exhibit the effect of SDC in ACPC space. The
            # displacement is the same field on every grid, so like the
            # sampling-scheme report these are built once, from the primary
            # resolution.
            for field, desc, title in sdc_fields:
                plot = pe.Node(
                    SDCWarpPlot(title=f'{title} ({space} space)'),
                    name=f'{desc}_plot',
                    mem_gb=DEFAULT_MEMORY_MIN_GB,
                )
                ds_report = pe.Node(
                    DerivativesDataSink(
                        datatype='figures',
                        desc=desc,
                        suffix='dwi',
                        source_file=source_file,
                    ),
                    name=f'ds_report_{desc}',
                    run_without_submitting=True,
                    mem_gb=DEFAULT_MEMORY_MIN_GB,
                )
                workflow.connect([
                    (dwi_trans_wf, plot, [(f'outputnode.{field}', 'warp_file')]),
                    (final_denoise_wf, plot, [('outputnode.t1_b0_ref', 'b0_ref')]),
                    (plot, ds_report, [('out_file', 'in_file')]),
                ])  # fmt:skip

        dwi_derivatives_wf = init_dwi_derivatives_wf(
            source_file=source_file,
            resolution=spec.resolution,
            space=space,
            # hmcOptimization is produced before resampling and is the same for
            # every DWI spec; writing it from every dwi_derivatives_wf instance
            # would be a same-path collision, so only the first spec writes it.
            write_hmc_optimization=(index == 0),
            name=f'dwi_derivatives_wf{suffix}',
            sdc_warp_meta=_format_space(sdc_warp_meta, space),
            sdc_refinement_meta=_format_space(sdc_refinement_meta, space),
            jacobian_applied_corrections=jacobian_applied_corrections,
            jacobian_unmodulated_corrections=jacobian_unmodulated_corrections,
            jacobian_unmodulated_reason=jacobian_unmodulated_reason,
        )
        workflow.connect([
            (inputnode, dwi_derivatives_wf, [
                ('dwi_files', 'inputnode.source_file'),
                ('hmc_optimization_data', 'inputnode.hmc_optimization_data'),
            ]),
            (dwi_trans_wf, dwi_derivatives_wf, [
                ('outputnode.bvals', 'inputnode.bvals_t1'),
                ('outputnode.rotated_bvecs', 'inputnode.bvecs_t1'),
                ('outputnode.cnr_map_resampled', 'inputnode.cnr_map_t1'),
                ('outputnode.local_bvecs', 'inputnode.local_bvecs_t1'),
            ]),
            (final_denoise_wf, dwi_derivatives_wf, [
                ('outputnode.dwi_t1', 'inputnode.dwi_t1'),
                ('outputnode.t1_b0_ref', 'inputnode.t1_b0_ref'),
                ('outputnode.dwi_mask_t1', 'inputnode.dwi_mask_t1'),
            ]),
            (gtab_t1, dwi_derivatives_wf, [('gradient_file', 'inputnode.gradient_table_t1')]),
            (btab_t1, dwi_derivatives_wf, [('btable_file', 'inputnode.btable_t1')]),
        ])  # fmt:skip

        for field, resample_map in resample_maps.items():
            workflow.connect([
                (resample_map, dwi_derivatives_wf, [
                    ('out_file', f'inputnode.{field}_t1'),
                    ('meta_dict', f'inputnode.{field}_meta'),
                ]),
            ])  # fmt:skip

        if weighting:
            workflow.connect([
                (compose_jacobian, dwi_derivatives_wf, [
                    ('method', 'inputnode.jacobian_method'),
                ]),
                (dwi_trans_wf, dwi_derivatives_wf, [
                    ('outputnode.jacobian_weights', 'inputnode.jacobian_weights'),
                    ('outputnode.jacobian_weight_index', 'inputnode.jacobian_weight_index'),
                    ('outputnode.jacobian_weight_deviation',
                     'inputnode.jacobian_weight_deviation'),
                ]),
            ])  # fmt:skip

        if sdc_fields and spec.space == ACPC:
            # The written transforms name the chain into ACPC, so other spaces'
            # maps leave TransformFile out rather than name the wrong chain.
            workflow.connect([
                (inputnode, dwi_derivatives_wf, [
                    ('sdc_transform_files', 'inputnode.sdc_transform_files'),
                ]),
            ])  # fmt:skip
        for field, _, _ in sdc_fields:
            workflow.connect([
                (dwi_trans_wf, dwi_derivatives_wf, [
                    (f'outputnode.{field}', f'inputnode.{field}'),
                ]),
            ])  # fmt:skip

        # Combine all the QC measures for a series QC
        series_qc = pe.Node(SeriesQC(output_file_name=output_prefix), name=f'series_qc{suffix}')
        ds_series_qc = pe.Node(
            DerivativesDataSink(
                space=space,
                desc='image',
                suffix='qc',
                extension='tsv',
                source_file=source_file,
                base_directory=config.execution.output_dir,
                **res_entities,
            ),
            name=f'ds_series_qc{suffix}',
            run_without_submitting=True,
            mem_gb=DEFAULT_MEMORY_MIN_GB,
        )
        # Only written when DSI Studio or cs_dmri could not measure a QC stage; see SeriesQC.
        ds_report_qc_warnings = pe.Node(
            DerivativesMaybeDataSink(
                datatype='figures',
                desc='qcwarnings',
                suffix='dwi',
                source_file=source_file,
                **figure_entities,
            ),
            name=f'ds_report_qc_warnings{suffix}',
            run_without_submitting=True,
            mem_gb=DEFAULT_MEMORY_MIN_GB,
        )

        # Write a metadata sidecar for the derivatives
        merged_sidecar_data = unit_to_sidecar(unit)
        if gradwarp_plan is not None:
            # No spatial warp (DIS3D) still gets a value here: 'none' says the
            # scanner had already corrected the geometry, not that this field is
            # absent from the sidecar.
            merged_sidecar_data['GradientWarpDimensions'] = gradwarp_plan.warp_dim or 'none'
        merged_sidecar = pe.Node(
            DerivativesSidecar(sidecar_data=merged_sidecar_data, source_file=source_file),
            name=f'merged_sidecar{suffix}',
        )
        ds_merged_sidecar = pe.Node(
            DerivativesDataSink(
                space=space,
                desc='preproc',
                extension='.json',
                source_file=source_file,
                base_directory=config.execution.output_dir,
                **res_entities,
            ),
            name=f'ds_merged_sidecar{suffix}',
            run_without_submitting=True,
            mem_gb=DEFAULT_MEMORY_MIN_GB,
        )

        if write_resolution_meta:
            # res-native* is resolved from the DWI headers at run time, so the
            # sidecar is the only place a run reports what the grid turned out to
            # be. It goes here rather than on the data sinks: niworkflows derives a
            # sidecar path from the sink's own filename, and the preproc dwi, bval,
            # bvec, b and b_table sinks all share this node's stem.
            grid_metadata = pe.Node(
                niu.Function(
                    input_names=['grid_file', 'label'],
                    output_names=['meta_dict'],
                    function=_grid_metadata,
                ),
                name=f'grid_metadata{suffix}',
                run_without_submitting=True,
            )
            if res_entities:
                grid_metadata.inputs.label = label
            workflow.connect([
                (inputnode, grid_metadata, [
                    (('dwi_sampling_grids', _select_grid, index), 'grid_file'),
                ]),
                (grid_metadata, merged_sidecar, [('meta_dict', 'extra_data')]),
            ])  # fmt:skip

        # Write the carpetplot data (which is the text output from eddy)
        ds_carpetplot_data = pe.Node(
            DerivativesDataSink(
                space=space,
                desc='slice',
                suffix='qc',
                source_file=source_file,
                base_directory=config.execution.output_dir,
                **res_entities,
            ),
            name=f'ds_carpetplot{suffix}',
            run_without_submitting=True,
            mem_gb=DEFAULT_MEMORY_MIN_GB,
        )

        # The voxelwise gradient deviation tensor (grad_dev): gradient nonlinearity
        # corrupts the diffusion encoding itself, not just voxel positions, and no
        # scanner can correct that -- the bval/bvec table holds one value per
        # volume and has nowhere to put spatially varying information. So this is
        # produced whenever a gradwarp plan resolves, even for a DIS3D unit that
        # gets no spatial correction at all. The L matrix is voxelwise, so it is
        # produced once per requested DWI spec, on that grid.
        if gradwarp_plan is not None:
            if grad_dev_initial_ref is None:
                # CreateGradientNonlinearityBMatrix reads both -f and -i as 3D
                # NIfTIs (TORTOISE's main() calls readImageD<ImageType3D> for
                # both). t1_b0_ref is already a single reference volume
                # (init_dwi_reference_wf's ref_image), but raw_concatenated is the
                # raw series in one 4D file, so a single volume has to be
                # extracted from it. The raw series does not depend on the output
                # grid, so this is built once and shared across resolutions.
                grad_dev_initial_ref = pe.Node(
                    niu.Function(function=_extract_first_b0, output_names=['out_file']),
                    name='grad_dev_initial_ref',
                )
                workflow.connect([
                    (inputnode, grad_dev_initial_ref, [
                        ('raw_concatenated', 'in_file'),
                        ('b0_indices', 'b0_indices'),
                    ]),
                ])  # fmt:skip

            # Known approximation: the tool orients the L matrix with a rigid
            # transform it estimates itself from these two images
            # (``rigid_trans = RigidRegisterImages(final_b0, initial_b0)`` in
            # CreateGradientNonlinearityBMatrix.cxx), rather than with
            # ``itk_b0_to_t1`` -- the affine qsiprep actually resampled the data
            # with. HCP instead reuses its real ``diff2str.mat``. Matching TORTOISE
            # was the deliberate choice here, and TORTOISE likewise does not
            # propagate the nonlinear SDC part into the L matrix, but the two
            # transforms are not guaranteed identical. Recorded in the sidecar.
            grad_dev = pe.Node(
                CreateGradientNonlinearityBMatrix(
                    nonlinearity=gradwarp_plan.coeff_file,
                    is_ge=gradwarp_plan.is_ge,
                ),
                name=f'grad_dev{suffix}',
            )
            ds_grad_dev = pe.Node(
                DerivativesDataSink(
                    source_file=source_file,
                    base_directory=config.execution.output_dir,
                    space=space,
                    suffix='graddev',
                    extension='.nii.gz',
                    compress=True,
                    meta_dict={
                        'Description': (
                            'Voxelwise gradient deviation tensor (row-major 3x3 L '
                            'matrix per voxel). The effective diffusion gradient at '
                            'a voxel is L @ g; because L carries scaling and shear, '
                            'both the b-vector and the b-value deviate per voxel.'
                        ),
                        'GradientCoefficientFile': os.path.basename(gradwarp_plan.coeff_file),
                        'GradientWarpDimensions': gradwarp_plan.warp_dim or 'none',
                        # A boolean, not a Manufacturer string: all that was
                        # resolved is whether TORTOISE's GE code path was taken.
                        'GradientCoefficientIsGE': gradwarp_plan.is_ge,
                        'GradientCorrectionBasis': gradwarp_plan.basis,
                        # CreateGradientNonlinearityBMatrix re-derives its own rigid
                        # initial->final transform rather than consuming qsiprep's
                        # coregistration affine, so the L matrix is oriented by a
                        # transform close to, but not identical to, the one that
                        # actually resampled the data. See the note on the node
                        # below.
                        'GradientDeviationOrientation': (
                            'Oriented by a rigid registration estimated internally by '
                            "TORTOISE's CreateGradientNonlinearityBMatrix between the raw "
                            f'native b=0 and the final {space} b=0, not by the coregistration '
                            'transform QSIPrep applied to the data.'
                        ),
                    },
                    **res_entities,
                ),
                name=f'ds_grad_dev{suffix}',
                mem_gb=DEFAULT_MEMORY_MIN_GB,
            )
            workflow.connect([
                (grad_dev_initial_ref, grad_dev, [('out_file', 'initial_image')]),
                (final_denoise_wf, grad_dev, [('outputnode.t1_b0_ref', 'final_image')]),
                (grad_dev, ds_grad_dev, [('grad_dev', 'in_file')]),
            ])  # fmt:skip

            workflow.connect([(grad_dev, series_qc, [('grad_dev', 'grad_dev_file')])])  # fmt:skip
            # A DIS3D unit has no applied field, so it gets no displacement columns.
            if gradwarp_plan.warp_dim is not None:
                workflow.connect([
                    (inputnode, series_qc, [
                        ('gradwarp_field', 'gradwarp_field'),
                        ('dwi_mask', 'gradwarp_mask_file'),
                    ]),
                ])  # fmt:skip

        workflow.connect([
            (inputnode, series_qc, [
                ('raw_qc_file', 'pre_qc'),
                ('confounds', 'confounds_file'),
            ]),
            (inputnode, ds_carpetplot_data, [('carpetplot_data', 'in_file')]),
            (t1_dice_calc, series_qc, [('outputnode.dice_score', 't1_dice_score')]),
            (final_denoise_wf, series_qc, [
                ('outputnode.series_qc_postproc', 't1_qc_postproc'),
            ]),
            (series_qc, ds_series_qc, [('series_qc_file', 'in_file')]),
            (series_qc, ds_report_qc_warnings, [('qc_warnings_report', 'in_file')]),
            (dwi_trans_wf, series_qc, [
                ('outputnode.cnr_map_resampled', 't1_cnr_file'),
            ]),
            (final_denoise_wf, series_qc, [('outputnode.dwi_mask_t1', 't1_mask_file')]),
            (dwi_derivatives_wf, series_qc, [('tsnr.out_file', 't1_tsnr_file')]),
            (dwi_trans_wf, series_qc, [('outputnode.resampled_qc', 't1_qc')]),
            (dwi_trans_wf, gtab_t1, [
                ('outputnode.bvals', 'bval_file'),
                ('outputnode.rotated_bvecs', 'bvec_file'),
            ]),
            (dwi_trans_wf, btab_t1, [
                ('outputnode.bvals', 'bval_file'),
                ('outputnode.rotated_bvecs', 'bvec_file'),
            ]),
            (inputnode, t1_dice_calc, [('t1_mask', 'inputnode.anatomical_mask')]),
            (merged_sidecar, ds_merged_sidecar, [('derivatives_json', 'in_file')]),
        ])  # fmt:skip

        for field, resample_map in resample_maps.items():
            workflow.connect([
                (resample_map, series_qc, [
                    ('out_file', f'{field}_file'),
                    ('meta_dict', f'{field}_meta'),
                ]),
            ])  # fmt:skip
        if 'noise_map' in resample_maps:
            series_qc.inputs.noise_quantity = NOISE_QUANTITIES[config.workflow.denoise_method]
        if weighting:
            workflow.connect([
                (dwi_trans_wf, series_qc, [
                    ('outputnode.jacobian_weights', 'jacobian_weights'),
                    ('outputnode.jacobian_weight_index', 'jacobian_weight_index'),
                    ('outputnode.jacobian_weight_deviation', 'jacobian_weight_deviation'),
                ]),
            ])  # fmt:skip

        if index == 0:
            workflow.connect([
                (gtab_t1, outputnode, [('gradient_file', 'gradient_table_t1')]),
                (btab_t1, outputnode, [('btable_file', 'btable_t1')]),
            ])  # fmt:skip

        if doing_topup:
            workflow.connect([
                (dwi_trans_wf, series_qc, [
                    ('outputnode.fieldmap_hz_resampled', 't1_fieldmap_hz_file'),
                ]),
            ])  # fmt:skip

    return workflow


def _format_space(meta, space):
    """Fill the output space into an SDC map's sidecar text."""
    if meta is None:
        return None
    return {
        key: value.format(space=space) if isinstance(value, str) else value
        for key, value in meta.items()
    }


def _noise_map_node(unit, fieldmap_in_eddy, kind='noise', name='resample_noise'):
    """Build the node that carries the unit's noise, rank or rank density maps to ACPC.

    Parameters
    ----------
    unit : :class:`~qsiplan.adapters.PreprocUnit`
        The correction unit.
    fieldmap_in_eddy : bool
        Whether eddy applied an off-resonance field (TOPUP's, or a GRE
        fieldmap's) in its own resampling, which the maps must then undo
        before following the volumes' transforms.
    kind : {'noise', 'rank', 'rankdensity'}, optional
        Which map the node carries. Rank and rank density maps are not intensities,
        so they take none of the noise map's scalings.
    """
    import math

    denoise_method = config.workflow.denoise_method
    use_phase = 'phase' not in (config.workflow.ignore or [])
    overrides = unit.sidecar_overrides()
    bids_dir = str(config.execution.bids_dir) if config.execution.bids_dir else None
    map_name = {'noise': 'noise map', 'rank': 'rank map', 'rankdensity': 'rank density map'}[kind]

    def _meta(dwi_file, key):
        value = overrides.get(dwi_file, {}).get(key)
        return unit.metadata_for(dwi_file).get(key) if value is None else value

    series_files = list(unit.dwi_files)
    channel_scales = []
    sources = []
    for dwi_file in series_files:
        # dwidenoise(2) report complex noise summed over both channels
        complex_denoised = (
            kind == 'noise'
            and denoise_method.startswith('dwidenoise')
            and use_phase
            and unit.dwi_phase_files.get(dwi_file) is not None
        )
        channel_scales.append(1 / math.sqrt(2) if complex_denoised else 1.0)
        sources.append(
            os.path.relpath(dwi_file, bids_dir) if bids_dir else os.path.basename(dwi_file)
        )
    pe_directions = [_meta(dwi_file, 'PhaseEncodingDirection') or '' for dwi_file in series_files]
    readout_times = [_meta(dwi_file, 'TotalReadoutTime') for dwi_file in series_files]

    hmc_tool = unit.run.hmc_stage.tool
    approximations = []
    backend = {'eddy': 'eddy', 'tortoise': 'DIFFPREP'}.get(hmc_tool)
    if backend == 'DIFFPREP' and defer_diffprep_resampling(
        load_diffprep_config(config.workflow.diffprep_config)['extra_args']
    ):
        backend = None
    if backend is not None:
        approximations.append(
            f'{backend} resampled the volumes itself and exports no transform for them, so the '
            f"head motion of each series' reference b=0 volume is not applied to its {map_name}."
        )

    fieldmap_modulated = False
    if hmc_tool == 'eddy' and kind == 'noise':
        eddy_args = load_eddy_args()
        fieldmap_modulated = fieldmap_in_eddy and eddy_modulates_distortion(eddy_args)
        if effective_eddy_resampling_method(eddy_args) == 'lsr':
            approximations.append(
                "eddy's least-squares restoration combines volumes of opposite phase "
                'encoding; its effect on the noise is not modeled.'
            )

    return pe.Node(
        ResampleNoiseMaps(
            kind=kind,
            series_files=series_files,
            series_sources=sources,
            channel_scales=channel_scales,
            pe_directions=pe_directions,
            readout_times=[None if trt is None else float(trt) for trt in readout_times],
            denoise_method=denoise_method,
            b0_threshold=config.workflow.b0_threshold,
            fieldmap_modulated=fieldmap_modulated,
            approximations=approximations,
            output_dir=str(config.execution.output_dir),
            num_threads=config.nipype.omp_nthreads,
        ),
        name=name,
        n_procs=config.nipype.omp_nthreads,
    )


def _extract_first_b0(in_file, b0_indices, newpath=None):
    """Pull the first b=0 volume off a (possibly 4D) raw DWI series.

    ``-i`` is the native-space image that ``-f`` (the final b=0, in ACPC space)
    is related back to. In TORTOISE's in-process equivalent
    (``FINALDATA::ComputeLImgFromField``) that pairing uses a rigid
    b0-to-structural transform it already holds; the standalone binary is given
    only the two images, so it has to derive that transform from them. Volume 0
    of the raw series is not guaranteed to be a b=0, which would make the
    derivation cross-contrast and a bad transform would give a silently wrong
    ``L`` map. Picking the first b=0 costs nothing -- same grid, same affine --
    and removes the hazard.

    ``b0_indices`` indexes volumes of the merged series, the same ordering
    ``raw_concatenated`` has. Nipype ``Function`` nodes run in a fresh
    namespace, so imports live inside the function body.
    """
    import nibabel as nb
    from nilearn.image import index_img
    from nipype.utils.filemanip import fname_presuffix

    try:
        index = int(b0_indices[0])
    except (TypeError, IndexError, ValueError):
        # No b=0 was identified (or the input is unconnected): fall back to the
        # first volume, which is what the series' own reference would be.
        index = 0

    if nb.load(in_file).ndim == 3:
        return in_file

    out_file = fname_presuffix(in_file, suffix=f'_vol{index}', newpath=newpath)
    index_img(in_file, index).to_filename(out_file)
    return out_file


def init_finalize_denoising_wf(
    source_file,
    do_biascorr,
    num_dwi_acquisitions,
    split_biascorr=False,
    do_patch2self=False,
    sink_entities=None,
    name='final_denoise_wf',
):
    """Build a workflow for the denoising steps that run after alignment.

    Some denoising can only happen after images have been aligned.
    """
    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'confounds',
                'dwi_t1',
                'dwi_t1_bval',
                'dwi_t1_bvec',
                't1_b0_series',
                't1_b0_ref',
                'dwi_mask_t1',
                'series_qc_t1',
            ]
        ),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'confounds',
                'dwi_t1',
                't1_b0_series',
                't1_b0_ref',
                'dwi_mask_t1',
                'series_qc_postproc',
                # Only defined with bias correction: the field the series was divided by
                'bias_field',
            ]
        ),
        name='outputnode',
    )
    workflow = Workflow(name=name)
    omp_nthreads = config.nipype.omp_nthreads
    # If no denoising, send it back
    if not (do_biascorr or do_patch2self):
        workflow.connect([
            (inputnode, outputnode, [
                ('confounds', 'confounds'),
                ('dwi_t1', 'dwi_t1'),
                ('t1_b0_series', 't1_b0_series'),
                ('t1_b0_ref', 't1_b0_ref'),
                ('dwi_mask_t1', 'dwi_mask_t1')
            ]),
        ])  # fmt:skip
        return workflow

    # Hold the results of maybe bias correction
    bias_corrected = pe.Node(
        niu.IdentityInterface(fields=['dwi_t1', 'bias_field', 'bias_confounds']),
        name='bias_corrected',
    )

    if do_biascorr:
        mrtrix3 = versioned('*MRtrix3*', mrtrix3_version())
        workflow.__desc__ = (
            'After resampling, B1 field inhomogeneity was corrected with `dwibiascorrect` from '
            f'{mrtrix3} [@mrtrix3] using the N4 algorithm [@n4]. '
        )
        # dwibiascorrect hands this mask to N4 as a WEIGHT image (-w), not a mask
        # (-x), so its binary values become the per-voxel weights of a
        # least-squares fit on log intensities. Dark voxels inside the mask are
        # therefore huge outliers. Damp them first -- see interfaces/bias.py.
        # This affects only what biascorr fits; dwi_mask_t1 goes downstream
        # unchanged.
        n4_weights = pe.Node(N4WeightMask(), name='n4_weights')
        workflow.connect([
            (inputnode, n4_weights, [
                ('dwi_t1', 'dwi_file'),
                ('dwi_t1_bval', 'bval_file'),
                ('dwi_mask_t1', 'mask_file'),
            ]),
        ])  # fmt:skip

        if not split_biascorr:
            biascorr = pe.Node(
                DWIBiasCorrect(
                    method='ants',
                    bzero_max=config.workflow.b0_threshold,
                    mrtrix_version=config.workflow.mrtrix_version,
                ),
                name='biascorr',
                n_procs=omp_nthreads,
            )
            ds_report_biascorr = pe.Node(
                DerivativesDataSink(
                    datatype='figures',
                    desc='biascorrpost',
                    source_file=source_file,
                    **(sink_entities or {}),
                ),
                name='ds_report_' + name + '_biascorr',
                run_without_submitting=True,
                mem_gb=DEFAULT_MEMORY_MIN_GB,
            )
            workflow.connect([
                (inputnode, biascorr, [
                    ('dwi_t1', 'in_file'),
                    ('dwi_t1_bval', 'in_bval'),
                    ('dwi_t1_bvec', 'in_bvec'),
                ]),
                (n4_weights, biascorr, [('out_file', 'mask')]),
                (biascorr, ds_report_biascorr, [('out_report', 'in_file')]),
                (biascorr, bias_corrected, [
                    ('out_file', 'dwi_t1'),
                    ('bias_image', 'bias_field'),
                    ('nmse_text', 'bias_confounds'),
                ]),
            ])  # fmt:skip

        else:
            biascorrs = []
            reports = []
            scan_split = pe.Node(
                SplitResampledDWIs(n_images=num_dwi_acquisitions), name='scan_split'
            )
            gather_corrected_images = pe.Node(
                niu.Merge(num_dwi_acquisitions), name='gather_corrected_images'
            )
            gather_nmse_txts = pe.Node(niu.Merge(num_dwi_acquisitions), name='gather_nmse_txts')
            gather_bias_images = pe.Node(
                niu.Merge(num_dwi_acquisitions), name='gather_bias_images'
            )

            merge_corrected_images = pe.Node(
                Merge(is_dwi=True, dtype='f4'), name='merge_corrected_images'
            )
            merge_bias_images = pe.Node(Merge(is_dwi=True, dtype='f4'), name='merge_bias_images')

            # Loop over each original image
            for scan_num in range(num_dwi_acquisitions):
                scan_num += 1
                biascorrs.append(
                    pe.Node(
                        DWIBiasCorrect(
                            method='ants',
                            bzero_max=config.workflow.b0_threshold,
                            mrtrix_version=config.workflow.mrtrix_version,
                        ),
                        name='biascorr%d' % scan_num,
                        n_procs=omp_nthreads,
                    )
                )
                reports.append(
                    pe.Node(
                        DerivativesDataSink(
                            datatype='figures',
                            desc=f'biascorrpost{name}{scan_num}',
                            suffix='dwi',
                        ),
                        name='ds_report_' + name + '_biascorr%d' % scan_num,
                        run_without_submitting=True,
                        mem_gb=DEFAULT_MEMORY_MIN_GB,
                    )
                )
                workflow.connect([
                    (n4_weights, biascorrs[-1], [('out_file', 'mask')]),
                    (scan_split, biascorrs[-1], [
                        ('dwi_file_%d' % scan_num, 'in_file'),
                        ('bval_file_%d' % scan_num, 'in_bval'),
                        ('bvec_file_%d' % scan_num, 'in_bvec'),
                    ]),
                    (biascorrs[-1], gather_corrected_images, [('out_file', 'in%d' % scan_num)]),
                    (biascorrs[-1], gather_nmse_txts, [('nmse_text', 'in%d' % scan_num)]),
                    (biascorrs[-1], gather_bias_images, [('bias_image', 'in%d' % scan_num)]),
                    (biascorrs[-1], reports[-1], [('out_report', 'in_file')]),
                    (scan_split, reports[-1], [('source_file_%d' % scan_num, 'source_file')]),
                ])  # fmt:skip

            workflow.connect([
                (inputnode, scan_split, [
                    ('dwi_t1', 'dwi_file'),
                    ('dwi_t1_bval', 'bval_file'),
                    ('dwi_t1_bvec', 'bvec_file'),
                    ('confounds', 'confounds'),
                ]),
                (gather_corrected_images, merge_corrected_images, [('out', 'in_files')]),
                (merge_corrected_images, bias_corrected, [('out_file', 'dwi_t1')]),
                (gather_nmse_txts, bias_corrected, [('out', 'bias_confounds')]),
                (gather_bias_images, merge_bias_images, [('out', 'in_files')]),
                (merge_bias_images, bias_corrected, [('out_file', 'bias_field')]),
            ])  # fmt:skip

    p2s_buffernode = pe.Node(
        niu.IdentityInterface(fields=['denoised_image', 'noise_image', 'nmse_text']),
        name='p2s_buffernode',
    )
    if do_patch2self:
        raise NotImplementedError()
    else:
        workflow.connect([(bias_corrected, p2s_buffernode, [('dwi_t1', 'dwi_t1')])])

    # Extract some additional derivatives from the corrected
    extract_b0_series = pe.Node(ExtractB0s(), name='extract_b0_series')
    final_b0_ref = init_dwi_reference_wf(
        gen_report=True,
        desc='resampled',
        name='final_b0_ref',
        source_file=source_file,
        sink_entities=sink_entities,
    )

    # Calculate QC metrics on the resampled data
    calculate_qc = init_modelfree_qc_wf(
        bvec_convention='DIPY',  # Resampled is always LPS+
        name='calculate_qc',
    )
    update_confounds = pe.Node(MergeFinalConfounds(), name='update_confounds')

    workflow.connect([
        # Get the new b=0 data from the denoised images
        (p2s_buffernode, extract_b0_series, [('dwi_t1', 'dwi_series')]),
        (inputnode, extract_b0_series, [('dwi_t1_bval', 'bval_file')]),
        (extract_b0_series, final_b0_ref, [('b0_average', 'inputnode.b0_template')]),
        (inputnode, final_b0_ref, [('dwi_mask_t1', 'inputnode.t1_mask')]),
        (extract_b0_series, outputnode, [('b0_series', 't1_b0_series')]),
        (final_b0_ref, outputnode, [
            ('outputnode.ref_image', 't1_b0_ref'),
            ('outputnode.dwi_mask', 'dwi_mask_t1'),
        ]),

        # New QC on the whole series
        (inputnode, calculate_qc, [
            ('dwi_t1_bval', 'inputnode.bval_file'),
            ('dwi_t1_bvec', 'inputnode.bvec_file'),
        ]),
        (p2s_buffernode, calculate_qc, [('dwi_t1', 'inputnode.dwi_file')]),
        (final_b0_ref, calculate_qc, [('outputnode.dwi_mask', 'inputnode.mask_file')]),
        (calculate_qc, outputnode, [('outputnode.qc_summary', 'series_qc_postproc')]),

        # Update confounds with new nmse's
        (inputnode, update_confounds, [('confounds', 'confounds')]),
        (bias_corrected, update_confounds, [
            ('bias_confounds', 'bias_correction_confounds'),
        ]),
        (p2s_buffernode, update_confounds, [
            ('nmse_text', 'patch2self_correction_confounds'),
        ]),

        # The final version
        (p2s_buffernode, outputnode, [('dwi_t1', 'dwi_t1')]),
    ])  # fmt:skip
    if do_biascorr:
        workflow.connect([(bias_corrected, outputnode, [('bias_field', 'bias_field')])])
    return workflow
