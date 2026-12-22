"""Merging Distortion Groups.

Merging Distortion Groups
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: init_distortion_group_merge_wf

"""

import logging

import nipype.pipeline.engine as pe
from nipype.interfaces import ants
from nipype.interfaces import utility as niu
from niworkflows.engine.workflows import LiterateWorkflow as Workflow
from qsiplan.adapters import assembly_to_sidecar

from ... import config
from ...interfaces import DerivativesDataSink
from ...interfaces.bids import DerivativesMaybeDataSink, DerivativesSidecar
from ...interfaces.dsi_studio import DSIStudioBTable
from ...interfaces.dwi_merge import AveragePEPairs, MergeDWIs
from ...interfaces.mrtrix import MRTrixGradientTable
from ...interfaces.nilearn import Merge
from ...interfaces.noise_map import NOISE_QUANTITIES, ConcatNoiseMaps
from ...interfaces.reports import GradientPlot, SeriesQC
from ...interfaces.shoreline import MergeIterationSummaries
from ...utils.spaces import resolution_entities
from .derivatives import (
    DENOISER_MAPS,
    init_dwi_derivatives_wf,
    writes_hmc_optimization,
    written_denoiser_maps,
)
from .finalize import _grid_metadata
from .qc import init_mask_overlap_wf, init_modelfree_qc_wf
from .util import init_dwi_reference_wf

DEFAULT_MEMORY_MIN_GB = 0.01
LOGGER = logging.getLogger('nipype.workflow')


def init_distortion_group_merge_wf(
    merging_strategy,
    inputs_list,
    source_file,
    output_prefix,
    name,
    assembly=None,
    units=(),
    resolution=None,
    write_shared_outputs=True,
    space='ACPC',
    figures_name_space=False,
) -> Workflow:
    r"""Combine the finalized DWI series of several correction units into one output.

    ``merging_strategy`` selects averaging or concatenation.

    The inputnode has the following fields for each entry in ``inputs_list``:

    ``[workflow_name]_image...``
        One input for each volume in each input image.
    ``[workflow_name]_bval...``
        One input for each input image. path to the corresponding bval file
    ``[workflow_name]_bvec...``
        One input for each input image. path to the corresponding final bvec file
    ``[workflow_name]_original_bvec...``
        One input for each input image. Path to the original bvec file
    ``[workflow_name]_acquired_bvec...``
        One input for each input image. The acquired (pre-HMC) b-vectors in the
        LPS+ world frame of the final ones, for the sampling-scheme report
    ``[workflow_name]_original_image...``
        One input for each input image. Path to the original dwi file
    ``[workflow_name]_raw_concatenated_image``
        One input for each input image. Path to the original images after concatenation
    ``[workflow_name]_hmc_optimization_data``
        One input for each input image. The unit's SHORELine iteration summary
        (``outputnode.hmc_optimization_data`` of its ``dwi_preproc_wf``); only
        consumed when the run writes the ``hmcOptimization`` derivative
    ``[workflow_name]_fieldmap_motion``
        One input for each input image. The head movements between the unit's
        fieldmaps and its DWI, empty without a fieldmap
    ``[workflow_name]_confounds``
        One input for each input image. Path to the confounds files
    ``[workflow_name]_b0_ref``
        One input for each input image. Path to the b=0 reference image
    ``[workflow_name]_carpetplot_data``
        One input for each input image. Path to the hmc carpetplot data
    ``[workflow_name]_noise_map``, ``[workflow_name]_noise_map_meta``
        One input for each input image. The unit's noise maps on the ACPC grid
        and their sidecar; only consumed when a denoiser ran and the units are
        concatenated
    ``[workflow_name]_rank_map``, ``[workflow_name]_rank_map_meta``,
    ``[workflow_name]_rank_density``, ``[workflow_name]_rank_density_meta``
        The same for the unit's rank and rank density maps; only consumed when the
        denoiser wrote them

    Parameters
    ----------
    merging_strategy : str
        'average': averages images that originally sampled the same q-space coordinate
        'concat': concatenates images in the 4th dimension
    inputs_list : list of str
        List if identifiers for inputs. There will be bvals, bvecs, niis and original
        bvecs.
    source_file : str
        Source file (relative to the ``dwi/`` directory) used to name the merged
        derivatives and reports.
    output_prefix : str
        Prefix for the merged DWI series and the series QC file.
    name : str
        Name of workflow
    assembly : :class:`~qsiplan.plan.OutputAssembly`, optional
        The plan assembly this workflow realizes; with ``units`` (the member
        :class:`~qsiplan.adapters.PreprocUnit`\ s) it drives the
        merged output's provenance sidecar and the gradient plot's
        phase-encoding colors.
    units : tuple of :class:`~qsiplan.adapters.PreprocUnit`, optional
        The correction units being merged. Their phase encoding directions color
        the gradient plot, and they are recorded in the provenance sidecar when
        ``assembly`` is given.
    resolution : :class:`~qsiprep.utils.spaces.Resolution` or None, optional
        The output resolution. Adds a ``res-<label>`` entity (none for
        ``res-native``) to every sink this workflow owns, so sibling merge workflows
        for the other resolutions do not write the same filenames.
    write_shared_outputs : bool, optional
        The sampling-scheme reportlet and the hmcOptimization sidecar do not vary by
        output space, so exactly one merge workflow per output writes them. Pass
        ``True`` for the first DWI spec and ``False`` for the rest.
    space : str, optional
        The ``space-`` entity of the merged series: ``ACPC``, ``anat`` or
        ``subject`` (a subject-level dwiref; a distortion-group dwiref is never
        merged). Outside ACPC, ``inputnode.to_acpc_transform`` carries the merged
        mask into ACPC for its Dice with the anatomical mask.
    figures_name_space : bool, optional
        Add ``space-`` to the reportlets, as finalize does when a space other than
        ACPC was requested.

    Outputs
    -------
    merged_image
        The input images merged into a single image (averaged or concatenated)
    merged_bval
        The bvals corresponding to merged_image
    bvecs_t1
        The bvecs corresponding to merged_image, in ACPC space
    t1_b0_ref
        The b=0 reference of the merged series, in ACPC space
    dwi_mask_t1
        Brain mask for the merged series, in ACPC space
    cnr_map_t1
        Contrast-to-noise map for the merged series
    """
    workflow = Workflow(name=name)
    res_entities = resolution_entities(resolution)
    figure_entities = {**res_entities, **({'space': space} if figures_name_space else {})}
    source_file = 'dwi/' + source_file
    sanitized_inputs = [name.replace('-', '_') for name in inputs_list]
    input_names = ['t1_brain', 't1_mask', 't1_seg', 'dwi_sampling_grid', 'to_acpc_transform']
    for suffix in [
        '_image',
        '_bval',
        '_bvec',
        '_original_bvec',
        '_acquired_bvec',
        '_b0_ref',
        '_cnr',
        '_carpetplot_data',
        '_original_image',
        '_raw_concatenated_image',
        '_confounds',
        '_hmc_optimization_data',
        '_fieldmap_motion',
        *(
            f'_{denoiser_map.field}{meta}'
            for denoiser_map in DENOISER_MAPS
            for meta in ('', '_meta')
        ),
    ]:
        input_names += [name + suffix for name in sanitized_inputs]
    inputnode = pe.Node(niu.IdentityInterface(fields=input_names), name='inputnode')
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'merged_image',
                'merged_bval',
                'dwi_mask_t1',
                'cnr_map_t1',
                'bvecs_t1',
                'btable_t1',
                't1_b0_ref',
                'confounds',
                'gradient_table_t1',
            ]
        ),
        name='outputnode',
    )

    num_inputs = len(input_names)
    merge_images = pe.Node(niu.Merge(num_inputs), name='merge_images')
    merge_bval = pe.Node(niu.Merge(num_inputs), name='merge_bval')
    merge_bvec = pe.Node(niu.Merge(num_inputs), name='merge_bvec')
    merge_original_bvec = pe.Node(niu.Merge(num_inputs), name='merge_original_bvec')
    merge_acquired_bvec = pe.Node(niu.Merge(num_inputs), name='merge_acquired_bvec')
    merge_original_image = pe.Node(niu.Merge(num_inputs), name='merge_original_image')
    merge_b0_refs = pe.Node(niu.Merge(num_inputs), name='merge_b0_refs')
    merge_fieldmap_motion = pe.Node(niu.Merge(num_inputs), name='merge_fieldmap_motion')
    merge_raw_concatenated_image = pe.Node(
        niu.Merge(num_inputs), name='merge_raw_concatenated_image'
    )
    merge_confounds = pe.Node(niu.Merge(num_inputs), name='merge_confounds')
    merge_cnrs = pe.Node(niu.Merge(num_inputs), name='merge_cnrs')
    merge_carpetplot_data = pe.Node(niu.Merge(num_inputs), name='merge_carpetplot_data')

    # Merge the input data from each distortion group: safe even if eddy was used
    for input_num, input_name in enumerate(sanitized_inputs):
        merge_input_name = 'in%d' % (input_num + 1)
        workflow.connect([
            (inputnode, merge_images, [(input_name + '_image', merge_input_name)]),
            (inputnode, merge_bval, [(input_name + '_bval', merge_input_name)]),
            (inputnode, merge_bvec, [(input_name + '_bvec', merge_input_name)]),
            (inputnode, merge_original_bvec, [(input_name + '_original_bvec', merge_input_name)]),
            (inputnode, merge_acquired_bvec, [(input_name + '_acquired_bvec', merge_input_name)]),
            (inputnode, merge_original_image, [
                (input_name + '_original_image', merge_input_name),
            ]),
            (inputnode, merge_raw_concatenated_image, [
                (input_name + '_raw_concatenated_image', merge_input_name),
            ]),
            (inputnode, merge_b0_refs, [(input_name + '_b0_ref', merge_input_name)]),
            (inputnode, merge_fieldmap_motion, [
                (input_name + '_fieldmap_motion', merge_input_name),
            ]),
            (inputnode, merge_cnrs, [(input_name + '_cnr', merge_input_name)]),
            (inputnode, merge_confounds, [(input_name + '_confounds', merge_input_name)]),
            (inputnode, merge_carpetplot_data, [
                (input_name + '_carpetplot_data', merge_input_name),
            ]),
        ])  # fmt:skip

    if merging_strategy.lower() == 'average':
        distortion_merger = pe.Node(AveragePEPairs(), name='distortion_merger')
        workflow.connect([
            (merge_carpetplot_data, distortion_merger, [('out', 'carpetplot_data')]),
        ])  # fmt:skip
    elif merging_strategy.startswith('concat'):
        distortion_merger = pe.Node(
            MergeDWIs(merged_prefix=output_prefix), name='distortion_merger'
        )
    else:
        raise ValueError(f'Unknown merging_strategy: {merging_strategy!r}')
    b0_ref_wf = init_dwi_reference_wf(
        name='merged_b0_ref',
        gen_report=True,
        source_file=source_file,
        sink_entities=figure_entities,
    )
    concat_cnr_images = pe.Node(Merge(), name='concat_cnr_images')

    workflow.connect([
        (merge_images, distortion_merger, [('out', 'dwi_files')]),
        (merge_bval, distortion_merger, [('out', 'bval_files')]),
        (merge_bvec, distortion_merger, [('out', 'bvec_files')]),
        (merge_original_bvec, distortion_merger, [('out', 'original_bvec_files')]),
        (merge_acquired_bvec, distortion_merger, [('out', 'acquired_bvec_files')]),
        (merge_original_image, distortion_merger, [('out', 'bids_dwi_files')]),
        (merge_raw_concatenated_image, distortion_merger, [('out', 'raw_concatenated_files')]),
        (merge_b0_refs, distortion_merger, [('out', 'b0_refs')]),
        (merge_confounds, distortion_merger, [('out', 'denoising_confounds')]),
        (merge_cnrs, concat_cnr_images, [('out', 'in_files')]),
        (concat_cnr_images, outputnode, [('out_file', 'cnr_map_t1')]),
    ])  # fmt:skip

    # Calculate QC on the merged raw and processed data
    raw_qc_wf = init_modelfree_qc_wf(bvec_convention='auto', skull_strip=True, name='raw_qc_wf')
    processed_qc_wf = init_modelfree_qc_wf(
        bvec_convention='DIPY',  # Always LPS+ when resampled
        name='processed_qc_wf',
    )
    # Combine all the QC measures for a series QC
    series_qc = pe.Node(SeriesQC(output_file_name=output_prefix), name='series_qc')
    ds_series_qc = pe.Node(
        DerivativesDataSink(
            # The QC describes the merged series in its space, as in finalize.py.
            space=space,
            desc='image',
            suffix='qc',
            extension='tsv',
            source_file=source_file,
            base_directory=config.execution.output_dir,
            **res_entities,
        ),
        name='ds_series_qc',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )
    # Only written when there is something to warn about; see SeriesQC.
    ds_report_qc_warnings = pe.Node(
        DerivativesMaybeDataSink(
            datatype='figures',
            desc='qcwarnings',
            suffix='dwi',
            source_file=source_file,
            **figure_entities,
        ),
        name='ds_report_qc_warnings',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )

    # CONNECT TO DERIVATIVES
    gtab_t1 = pe.Node(MRTrixGradientTable(), name='gtab_t1')
    btab_t1 = pe.Node(DSIStudioBTable(bvec_convention='DIPY'), name='btab_t1')
    t1_dice_calc = init_mask_overlap_wf(name='t1_dice_calc')
    if write_shared_outputs:
        # bvecs do not change with the output grid, so one merge workflow per
        # output draws the sampling scheme.
        gradient_plot = pe.Node(GradientPlot(), name='gradient_plot', run_without_submitting=True)
        if units:
            gradient_plot.inputs.source_pe_dirs = {
                path: overrides['PhaseEncodingDirection']
                for unit in units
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
            (outputnode, gradient_plot, [('bvecs_t1', 'final_bvec_file')]),
            # out_bvec is bvecs_t1, the final b-vectors: the acquired panel takes
            # the pre-HMC ones, aligned with the merged volumes (#1230).
            (distortion_merger, gradient_plot, [
                ('acquired_bvec', 'orig_bvec_files'),
                ('out_bval', 'orig_bval_files'),
                ('acquired_original_images', 'source_files'),
            ]),
            (gradient_plot, ds_report_gradients, [('plot_file', 'in_file')]),
        ])  # fmt:skip

    dwi_derivatives_wf = init_dwi_derivatives_wf(
        source_file=source_file,
        resolution=resolution,
        space=space,
        write_hmc_optimization=write_shared_outputs,
    )

    # Averaged phase-encoding pairs mix two series per volume, so only concat gets maps
    denoiser_maps = written_denoiser_maps()
    if denoiser_maps and merging_strategy.startswith('concat'):
        for denoiser_map in denoiser_maps:
            field = denoiser_map.field
            prefix = field.removesuffix('_map')
            merge_maps = pe.Node(niu.Merge(len(sanitized_inputs)), name=f'merge_{prefix}_maps')
            merge_meta = pe.Node(niu.Merge(len(sanitized_inputs)), name=f'merge_{prefix}_meta')
            concat_maps = pe.Node(
                ConcatNoiseMaps(kind=denoiser_map.kind),
                name=f'concat_{prefix}_maps',
                mem_gb=DEFAULT_MEMORY_MIN_GB,
            )
            for input_num, input_name in enumerate(sanitized_inputs):
                workflow.connect([
                    (inputnode, merge_maps, [
                        (f'{input_name}_{field}', 'in%d' % (input_num + 1)),
                    ]),
                    (inputnode, merge_meta, [
                        (f'{input_name}_{field}_meta', 'in%d' % (input_num + 1)),
                    ]),
                ])  # fmt:skip

            workflow.connect([
                (merge_maps, concat_maps, [('out', 'noise_maps')]),
                (merge_meta, concat_maps, [('out', 'meta_dicts')]),
                (distortion_merger, concat_maps, [
                    ('merged_denoising_confounds', 'confounds_file'),
                ]),
                (concat_maps, dwi_derivatives_wf, [
                    ('out_file', f'inputnode.{field}_t1'),
                    ('meta_dict', f'inputnode.{field}_meta'),
                ]),
                (concat_maps, series_qc, [
                    ('out_file', f'{field}_file'),
                    ('meta_dict', f'{field}_meta'),
                ]),
            ])  # fmt:skip
            if denoiser_map.kind == 'noise':
                series_qc.inputs.noise_quantity = NOISE_QUANTITIES[config.workflow.denoise_method]
    elif denoiser_maps and write_shared_outputs:
        LOGGER.warning(
            'No ACPC denoiser maps are written for %s: averaging phase-encoding '
            'pairs combines two series in each volume. The native maps of each series are '
            'still written.',
            output_prefix,
        )

    # dwi_derivatives_wf builds a ds_optimization sink under the same condition,
    # and that sink's in_file is mandatory: feed it or the merged output's
    # datasink fails at run time. The per-unit finalize workflows return before
    # their derivatives under --distortion-group-merge, so this is the only
    # place the units' SHORELine iteration summaries get written: stacked into
    # one table, a row's input_name saying which unit it came from.
    if write_shared_outputs and writes_hmc_optimization():
        merge_hmc_optimization = pe.Node(
            niu.Merge(len(sanitized_inputs)), name='merge_hmc_optimization'
        )
        merge_iteration_summaries = pe.Node(
            MergeIterationSummaries(input_names=list(inputs_list)),
            name='merge_iteration_summaries',
            mem_gb=DEFAULT_MEMORY_MIN_GB,
        )
        for input_num, input_name in enumerate(sanitized_inputs):
            workflow.connect([
                (inputnode, merge_hmc_optimization, [
                    (input_name + '_hmc_optimization_data', 'in%d' % (input_num + 1)),
                ]),
            ])  # fmt:skip
        workflow.connect([
            (merge_hmc_optimization, merge_iteration_summaries, [
                ('out', 'iteration_summary_files'),
            ]),
            (merge_iteration_summaries, dwi_derivatives_wf, [
                ('iteration_summary_file', 'inputnode.hmc_optimization_data'),
            ]),
        ])  # fmt:skip

    # Write the provenance sidecar for the merged derivative, mirroring the
    # direct (single-run) path's unit sidecar in finalize.py.
    if assembly is not None:
        merged_sidecar = pe.Node(
            DerivativesSidecar(
                sidecar_data=assembly_to_sidecar(assembly, list(units)),
                source_file=source_file,
            ),
            name='merged_sidecar',
        )
        # A res-native* grid is reported nowhere but here: its size is only known
        # at run time, and finalize.py builds no grid_metadata for a unit that gets
        # merged. Computed by the same function as the direct path, so both report
        # the size the same way.
        grid_metadata = pe.Node(
            niu.Function(
                input_names=['grid_file', 'label'],
                output_names=['meta_dict'],
                function=_grid_metadata,
            ),
            name='grid_metadata',
            run_without_submitting=True,
        )
        if res_entities:
            grid_metadata.inputs.label = resolution.label
        workflow.connect([
            (inputnode, grid_metadata, [('dwi_sampling_grid', 'grid_file')]),
            (grid_metadata, merged_sidecar, [('meta_dict', 'extra_data')]),
        ])  # fmt:skip
        ds_merged_sidecar = pe.Node(
            DerivativesDataSink(
                space=space,
                desc='preproc',
                extension='.json',
                source_file=source_file,
                base_directory=config.execution.output_dir,
                **res_entities,
            ),
            name='ds_merged_sidecar',
            run_without_submitting=True,
            mem_gb=DEFAULT_MEMORY_MIN_GB,
        )
        workflow.connect([
            (merged_sidecar, ds_merged_sidecar, [('derivatives_json', 'in_file')]),
        ])  # fmt:skip

    # The anatomical mask is in ACPC, so the Dice is computed there, as in finalize.py
    if space == 'ACPC':
        workflow.connect([
            (b0_ref_wf, t1_dice_calc, [('outputnode.dwi_mask', 'inputnode.dwi_mask')]),
        ])  # fmt:skip
    else:
        mask_to_acpc = pe.Node(
            ants.ApplyTransforms(interpolation='NearestNeighbor', float=True),
            name='dwi_mask_to_acpc',
        )
        workflow.connect([
            (b0_ref_wf, mask_to_acpc, [('outputnode.dwi_mask', 'input_image')]),
            (inputnode, mask_to_acpc, [
                ('t1_mask', 'reference_image'),
                ('to_acpc_transform', 'transforms'),
            ]),
            (mask_to_acpc, t1_dice_calc, [('output_image', 'inputnode.dwi_mask')]),
        ])  # fmt:skip

    workflow.connect([
        # Mask the new b=0 reference
        (distortion_merger, b0_ref_wf, [('merged_b0_ref', 'inputnode.b0_template')]),
        (inputnode, b0_ref_wf, [
            ('t1_brain', 'inputnode.t1_brain'),
            ('t1_mask', 'inputnode.t1_mask'),
            ('t1_seg', 'inputnode.t1_seg'),
        ]),
        (b0_ref_wf, outputnode, [
            ('outputnode.ref_image', 't1_b0_ref'),
            ('outputnode.dwi_mask', 'dwi_mask_t1'),
        ]),

        # QC connections
        (distortion_merger, raw_qc_wf, [
            ('merged_raw_dwi', 'inputnode.dwi_file'),
            ('merged_raw_bvec', 'inputnode.bvec_file'),
            ('out_bval', 'inputnode.bval_file'),
        ]),
        (distortion_merger, processed_qc_wf, [
            ('out_dwi', 'inputnode.dwi_file'),
            ('out_bvec', 'inputnode.bvec_file'),
            ('out_bval', 'inputnode.bval_file'),
        ]),
        (distortion_merger, series_qc, [('merged_denoising_confounds', 'confounds_file')]),
        (raw_qc_wf, series_qc, [('outputnode.qc_summary', 'pre_qc')]),
        (processed_qc_wf, series_qc, [('outputnode.qc_summary', 't1_qc')]),
        (b0_ref_wf, processed_qc_wf, [('outputnode.dwi_mask', 'inputnode.mask_file')]),
        (inputnode, t1_dice_calc, [('t1_mask', 'inputnode.anatomical_mask')]),
        (t1_dice_calc, series_qc, [('outputnode.dice_score', 't1_dice_score')]),
        (merge_fieldmap_motion, series_qc, [('out', 'fieldmap_motion')]),
        (b0_ref_wf, series_qc, [('outputnode.dwi_mask', 't1_mask_file')]),
        (dwi_derivatives_wf, series_qc, [('tsnr.out_file', 't1_tsnr_file')]),
        (series_qc, ds_series_qc, [('series_qc_file', 'in_file')]),
        (series_qc, ds_report_qc_warnings, [('qc_warnings_report', 'in_file')]),
        (distortion_merger, outputnode, [
            ('out_bval', 'merged_bval'),
            ('out_bvec', 'bvecs_t1'),
            ('out_dwi', 'merged_image'),
            ('merged_denoising_confounds', 'confounds'),
        ]),

        # Gradient tables for the merged series
        (distortion_merger, gtab_t1, [
            ('out_bval', 'bval_file'),
            ('out_bvec', 'bvec_file'),
        ]),
        (distortion_merger, btab_t1, [
            ('out_bval', 'bval_file'),
            ('out_bvec', 'bvec_file'),
        ]),
        (gtab_t1, outputnode, [('gradient_file', 'gradient_table_t1')]),
        (btab_t1, outputnode, [('btable_file', 'btable_t1')]),

        # Connect merged results to outputs
        (outputnode, dwi_derivatives_wf, [
            ('merged_image', 'inputnode.dwi_t1'),
            ('dwi_mask_t1', 'inputnode.dwi_mask_t1'),
            ('cnr_map_t1', 'inputnode.cnr_map_t1'),
            ('merged_bval', 'inputnode.bvals_t1'),
            ('bvecs_t1', 'inputnode.bvecs_t1'),
            ('t1_b0_ref', 'inputnode.t1_b0_ref'),
            ('gradient_table_t1', 'inputnode.gradient_table_t1'),
            ('btable_t1', 'inputnode.btable_t1'),
        ]),
    ])  # fmt:skip

    return workflow
