"""Writing outputs from a dwi preproc workflow.

Writing outputs from a dwi preproc workflow
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: init_dwi_derivatives_wf

"""

from dataclasses import dataclass

from nipype import logging
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe
from niworkflows.engine.workflows import LiterateWorkflow as Workflow

from ... import config
from ...interfaces import DerivativesDataSink
from ...interfaces.bids import DerivativesMaybeDataSink
from ...interfaces.jacobian import StackJacobianWeights
from ...interfaces.tsnr import DWITSNR
from ...utils.sdc import sdc_displacement_sidecar
from ...utils.spaces import resolution_entities

DEFAULT_MEMORY_MIN_GB = 0.01

# The BIDS ``model`` entity on the CNR derivative names the *signal model* the
# CNR was computed from, not the HMC backend: SHORELine's --shoreline-config
# "model" (3dshore, tensor, none), or eddy's own name. The ``tortoise`` backend breaks
# that: DIFFPREP itself emits no CNR, so qsiprep derives one from the MAPMRI fit
# it already runs for slice QC, and the entity must name MAPMRI.
_CNR_MODEL_LABELS = {'tortoise': 'MAPMRI'}


def _cnr_model_label(hmc_method, shoreline_model=None):
    """Return the BIDS-safe ``model`` entity naming the signal model behind the CNR map."""
    if hmc_method == 'shoreline':
        return shoreline_model
    return _CNR_MODEL_LABELS.get(hmc_method, hmc_method)


def _cnr_description(hmc_method):
    """Return the sidecar description for the CNR map, flagging DIFFPREP's in-sample fit."""
    desc = 'Contrast-to-noise ratio map for the HMC step.'
    if hmc_method == 'tortoise':
        desc += (
            ' DIFFPREP does not emit a CNR map, so this was computed from the '
            'MAPMRI model qsiprep fits to the corrected data for slice-wise QC. '
            'Unlike the SHORELine CNR -- whose predictions exclude q-space '
            'neighbours of the volume being predicted -- these predictions are '
            'in-sample (the model is fit to all volumes and synthesized at the '
            'measured gradients), so values are optimistically biased and are '
            'not quantitatively comparable to the 3dSHORE or eddy CNR. The '
            'spatial pattern remains informative.'
        )
    return desc


def _tsnr_meta(n_b0, median_tsnr):
    """Return sidecar metadata for the TSNR map."""
    return {
        'Description': (
            'Temporal SNR (mean/SD across the b=0 volumes) of the final '
            'resampled series. With few b=0 volumes the estimate is noisy.'
        ),
        'NumberOfB0Volumes': n_b0,
        'MedianTSNR': median_tsnr,
    }


LOGGER = logging.getLogger('nipype.workflow')


def writes_noise_maps():
    """Whether this run's denoiser writes noise maps."""
    from ...interfaces.noise_map import NOISE_QUANTITIES

    return config.workflow.denoise_method in NOISE_QUANTITIES


def writes_rank_density():
    """Whether this run's denoiser writes signal-rank density maps.

    Only dwidenoise2 estimates one, and only with a multi-row schedule.
    """
    from ...utils.misc import dwidenoise2_writes_rank_density, load_dwidenoise2_config

    if config.workflow.denoise_method != 'dwidenoise2':
        return False

    params = {}
    if config.workflow.denoise_config is not None:
        params = load_dwidenoise2_config(config.workflow.denoise_config)
    return dwidenoise2_writes_rank_density(params)


def writes_rank_maps():
    """Whether this run's denoiser writes signal-rank maps.

    svht_denoise and dwidenoise2 always can; dwidenoise only from the development
    branch, as the stable one has no ``-rank``.
    """
    denoise_method = config.workflow.denoise_method
    if denoise_method == 'dwidenoise':
        return config.workflow.mrtrix_version == 'dev'
    return denoise_method in ('dwidenoise2', 'svht')


@dataclass(frozen=True)
class DenoiserMap:
    """A map a denoiser writes per series, and the fields that carry it.

    ``field`` names the derivatives and finalize outputs (``<field>_t1`` and
    ``<field>_meta``) and the merge inputs (``<output>_<field>``); ``kind`` is the
    :class:`~qsiprep.interfaces.noise_map.ResampleNoiseMaps` kind. The series
    workflows output the denoiser's image as ``series_image`` and its written
    derivative as ``series_file``, which the finalize workflow takes, in
    ``unit.dwi_files`` order, as ``images`` and ``native``.
    """

    field: str
    kind: str
    series_image: str
    series_file: str
    images: str
    native: str
    # The name of the finalize workflow's resampling node
    resample_node: str


DENOISER_MAPS = (
    DenoiserMap(
        'noise_map',
        'noise',
        'noise_image',
        'noise_map_file',
        'noise_images',
        'native_noise_maps',
        'resample_noise',
    ),
    DenoiserMap(
        'rank_map',
        'rank',
        'rank_image',
        'rank_file',
        'rank_images',
        'native_rank_maps',
        'resample_rank',
    ),
    DenoiserMap(
        'rank_density',
        'rankdensity',
        'rank_density_image',
        'rank_density_file',
        'rank_density_images',
        'native_rank_density_maps',
        'resample_rank_density',
    ),
)


def written_denoiser_maps():
    """Return the :class:`DenoiserMap` of each map this run's denoiser writes."""
    writes = {
        'noise': writes_noise_maps(),
        'rank': writes_rank_maps(),
        'rankdensity': writes_rank_density(),
    }
    return [denoiser_map for denoiser_map in DENOISER_MAPS if writes[denoiser_map.kind]]


def denoiser_map_entities(kind):
    """Return the BIDS entities, other than space and res, of a denoiser map."""
    if kind == 'noise':
        from ...interfaces.noise_map import noise_map_statistic

        return {'statistic': noise_map_statistic(config.workflow.denoise_method), 'desc': 'noise'}

    return {'desc': kind}


def writes_hmc_optimization():
    """Whether this run writes the ``hmcOptimization`` derivative.

    SHORELine's ``IterationSummary`` (``init_dwi_model_hmc_wf``) only exists
    with a 3dSHORE signal model and more than one iteration, so the
    ``hmc_optimization_data`` the HMC backends expose is a CSV worth writing
    only then (eddy's is its outlier map, written elsewhere). Both consumers of
    that field -- the per-run ``init_dwi_derivatives_wf`` and the
    distortion-group merge, which has to concatenate the per-unit files before
    sinking them -- share this one decision so neither builds a
    ``ds_optimization`` sink the other cannot feed.
    """
    return (
        config.workflow.hmc_method == 'shoreline'
        and config.workflow.shoreline_model == '3dshore'
        and config.workflow.shoreline_iters > 1
    )


def init_dwi_derivatives_wf(
    source_file,
    resolution=None,
    space='ACPC',
    write_hmc_optimization=True,
    name='dwi_derivatives_wf',
    sdc_warp_meta=None,
    sdc_refinement_meta=None,
    jacobian_applied_corrections=(),
    jacobian_unmodulated_corrections=(),
    jacobian_unmodulated_reason=None,
) -> Workflow:
    """Set up a battery of datasinks to store derivatives in the right location.

    When ``sdc_warp_meta`` is given (a dict of sidecar metadata), the SDC
    (susceptibility) displacement is also written as a map on the output grid,
    for inspection rather than for resampling. ``sdc_refinement_meta`` does the
    same for DRBUDDI's refinement of the TOPUP field (TOPUP+DRBUDDI only).

    The three ``jacobian_*`` arguments are this run's own intensity-modulation
    provenance -- see ``qsiprep.utils.jacobian_provenance.jacobian_provenance_for``,
    which the caller (``init_dwi_finalize_wf``) computes from the ``unit`` it has
    and this function does not. They are set directly as ``StackJacobianWeights``
    node inputs, because they are per-run facts, not invocation-global ones.

    Parameters
    ----------
    resolution : Resolution or None
        The resolution these derivatives are on. Adds a ``res-<label>`` entity to
        every DWI sink below, as the pipeline always does, except for
        ``res-native``. ``None`` writes no ``res-`` entity and is kept only for
        callers that build this workflow on its own.
    space : str
        The ``space-`` entity of every DWI sink: ``ACPC``, ``anat``, or the dwiref
        level (``distortiongroup``, ``session`` or ``subject``).
    write_hmc_optimization : bool
        The hmcOptimization sidecar is produced before resampling and does not vary
        by output resolution. When ``init_dwi_derivatives_wf`` is instantiated once
        per ACPC resolution, every instance would otherwise write the exact same
        path -- a same-path collision under nipype's MultiProc plugin. Callers doing
        that fan-out should pass this as ``True`` for exactly one instance (its first
        spec) and ``False`` for the rest.
    """
    output_dir = str(config.execution.output_dir)
    workflow = Workflow(name=name)
    res_entities = resolution_entities(resolution)
    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'source_file',
                'dwi_t1',
                'dwi_mask_t1',
                'cnr_map_t1',
                'bvals_t1',
                'bvecs_t1',
                'local_bvecs_t1',
                't1_b0_ref',
                'gradient_table_t1',
                'btable_t1',
                'hmc_optimization_data',
                'series_qc',
                # Only defined when Jacobian weighting applied (no --ignore jacobian)
                # weights: see StackJacobianWeights below.
                'jacobian_weights',
                'jacobian_weight_index',
                'jacobian_weight_deviation',
                'jacobian_method',
                'sdc_warp_to_template',
                'sdc_refinement_to_template',
                'sdc_transform_files',
                # Only set for the maps the denoiser wrote: see ResampleNoiseMaps
                *(
                    f'{denoiser_map.field}{suffix}'
                    for denoiser_map in DENOISER_MAPS
                    for suffix in ('_t1', '_meta')
                ),
            ]
        ),
        name='inputnode',
    )

    if write_hmc_optimization and writes_hmc_optimization():
        ds_optimization = pe.Node(
            DerivativesDataSink(
                source_file=source_file,
                base_directory=output_dir,
                suffix='hmcOptimization',
            ),
            name='ds_optimization',
            run_without_submitting=True,
            mem_gb=DEFAULT_MEMORY_MIN_GB,
        )
        workflow.connect([(inputnode, ds_optimization, [('hmc_optimization_data', 'in_file')])])

    # Temporal SNR over the b=0 volumes, computed on the final resampled series
    # so it reflects what the user actually gets. See interfaces/tsnr.py for why
    # b=0 only.
    tsnr = pe.Node(DWITSNR(), name='tsnr', mem_gb=DEFAULT_MEMORY_MIN_GB)
    tsnr_meta = pe.Node(
        niu.Function(
            input_names=['n_b0', 'median_tsnr'],
            output_names=['meta_dict'],
            function=_tsnr_meta,
        ),
        name='tsnr_meta',
        run_without_submitting=True,
    )
    ds_tsnr = pe.Node(
        DerivativesDataSink(
            source_file=source_file,
            base_directory=output_dir,
            space=space,
            statistic='tsnr',
            suffix='dwimap',
            extension='.nii.gz',
            compress=True,
            **res_entities,
        ),
        name='ds_tsnr',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )

    # 4D DWI in ACPC space

    ds_dwi_t1 = pe.Node(
        DerivativesDataSink(
            source_file=source_file,
            base_directory=output_dir,
            space=space,
            desc='preproc',
            suffix='dwi',
            extension='.nii.gz',
            compress=True,
            **res_entities,
        ),
        name='ds_dwi_t1',
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )
    ds_bvals_t1 = pe.Node(
        DerivativesDataSink(
            source_file=source_file,
            base_directory=output_dir,
            space=space,
            suffix='dwi',
            extension='.bval',
            desc='preproc',
            **res_entities,
        ),
        name='ds_bvals_t1',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )
    ds_bvecs_t1 = pe.Node(
        DerivativesDataSink(
            source_file=source_file,
            base_directory=output_dir,
            space=space,
            suffix='dwi',
            extension='.bvec',
            desc='preproc',
            **res_entities,
        ),
        name='ds_bvecs_t1',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )
    ds_t1_b0_ref = pe.Node(
        DerivativesDataSink(
            source_file=source_file,
            base_directory=output_dir,
            space=space,
            desc='preproc',
            suffix='dwiref',
            extension='.nii.gz',
            compress=True,
            **res_entities,
        ),
        name='ds_t1_b0_ref',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )
    ds_dwi_mask_t1 = pe.Node(
        DerivativesDataSink(
            source_file=source_file,
            base_directory=output_dir,
            space=space,
            desc='brain',
            suffix='mask',
            extension='.nii.gz',
            compress=True,
            **res_entities,
        ),
        name='ds_dwi_mask_t1',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )
    ds_cnr_map_t1 = pe.Node(
        DerivativesDataSink(
            source_file=source_file,
            base_directory=output_dir,
            space=space,
            model=_cnr_model_label(config.workflow.hmc_method, config.workflow.shoreline_model),
            statistic='cnr',
            suffix='dwimap',
            extension='.nii.gz',
            compress=True,
            meta_dict={
                'Description': _cnr_description(config.workflow.hmc_method),
            },
            **res_entities,
        ),
        name='ds_cnr_map_t1',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )
    ds_gradient_table_t1 = pe.Node(
        DerivativesDataSink(
            source_file=source_file,
            base_directory=output_dir,
            space=space,
            desc='preproc',
            suffix='dwi',
            extension='.b',
            **res_entities,
        ),
        name='ds_gradient_table_t1',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )
    ds_btable_t1 = pe.Node(
        DerivativesDataSink(
            source_file=source_file,
            base_directory=output_dir,
            space=space,
            desc='preproc',
            suffix='dwi',
            extension='.b_table.txt',
            **res_entities,
        ),
        name='ds_btable_t1',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )

    workflow.connect([
        (inputnode, tsnr, [
            ('dwi_t1', 'dwi_file'),
            ('bvals_t1', 'bval_file'),
            ('dwi_mask_t1', 'mask_file'),
        ]),
        (tsnr, tsnr_meta, [
            ('n_b0', 'n_b0'),
            ('median_tsnr', 'median_tsnr'),
        ]),
        (tsnr, ds_tsnr, [('out_file', 'in_file')]),
        (tsnr_meta, ds_tsnr, [('meta_dict', 'meta_dict')]),
        (inputnode, ds_dwi_t1, [('dwi_t1', 'in_file')]),
        (inputnode, ds_bvals_t1, [('bvals_t1', 'in_file')]),
        (inputnode, ds_bvecs_t1, [('bvecs_t1', 'in_file')]),
        (inputnode, ds_t1_b0_ref, [('t1_b0_ref', 'in_file')]),
        (inputnode, ds_dwi_mask_t1, [('dwi_mask_t1', 'in_file')]),
        (inputnode, ds_cnr_map_t1, [('cnr_map_t1', 'in_file')]),
        (inputnode, ds_gradient_table_t1, [('gradient_table_t1', 'in_file')]),
        (inputnode, ds_btable_t1, [('btable_t1', 'in_file')]),
    ])  # fmt:skip

    # The Jacobian weight derivative records the weights QSIPrep applied, and
    # nothing else. When --ignore jacobian is given, or when every applied
    # modulation was internal to a backend (e.g. --hmc-method eddy with TOPUP
    # and no gradwarp), ComposeJacobianWeights produces no maps, jacobian_weights
    # stays Undefined all the way down this pipe, and DerivativesMaybeDataSink
    # no-ops -- no file is written. A unity map is never synthesized for that
    # case: it would assert "we modulated by 1", which is false.
    if 'jacobian' not in (config.workflow.ignore or []):
        stack_jacobian = pe.Node(
            StackJacobianWeights(
                applied_corrections=list(jacobian_applied_corrections),
                unmodulated_corrections=list(jacobian_unmodulated_corrections),
                unmodulated_reason=jacobian_unmodulated_reason,
                volumes=config.workflow.write_jacobian_4d,
            ),
            name='stack_jacobian',
        )
        ds_jacobian = pe.Node(
            DerivativesMaybeDataSink(
                source_file=source_file,
                base_directory=output_dir,
                space=space,
                **res_entities,
                desc='jacobian',
                suffix='dwimap',
                extension='.nii.gz',
                compress=True,
            ),
            name='ds_jacobian',
            mem_gb=DEFAULT_MEMORY_MIN_GB,
        )
        workflow.connect([
            (inputnode, stack_jacobian, [
                ('jacobian_weights', 'weight_images'),
                ('jacobian_weight_index', 'weight_index'),
                ('jacobian_weight_deviation', 'volume_deviation'),
                ('jacobian_method', 'method'),
            ]),
            (stack_jacobian, ds_jacobian, [
                ('out_file', 'in_file'),
                ('meta_dict', 'meta_dict'),
            ]),
        ])  # fmt:skip

    # The SDC displacement in ACPC space. It is a map of the
    # correction, not a transform: the correction is applied separately.
    # Only written when SDC is applied.
    for name, field, desc, meta in (
        ('ds_sdc_warp_t1', 'sdc_warp_to_template', 'sdc', sdc_warp_meta),
        (
            'ds_sdc_refinement_t1',
            'sdc_refinement_to_template',
            'sdcrefinement',
            sdc_refinement_meta,
        ),
    ):
        if meta is None:
            continue
        sidecar = pe.Node(
            niu.Function(function=sdc_displacement_sidecar, output_names=['meta']),
            name=f'{name}_sidecar',
            run_without_submitting=True,
        )
        sidecar.inputs.meta = meta
        sidecar.inputs.output_dir = output_dir
        ds_sdc_field = pe.Node(
            DerivativesDataSink(
                source_file=source_file,
                base_directory=output_dir,
                space=space,
                **res_entities,
                desc=desc,
                suffix='displacement',
                extension='.nii.gz',
                compress=True,
            ),
            name=name,
            run_without_submitting=True,
            mem_gb=DEFAULT_MEMORY_MIN_GB,
        )
        workflow.connect([
            (inputnode, sidecar, [('sdc_transform_files', 'transform_files')]),
            (inputnode, ds_sdc_field, [(field, 'in_file')]),
            (sidecar, ds_sdc_field, [('meta', 'meta_dict')]),
        ])  # fmt:skip

    # Maybe sinks: outputs averaged from phase-encoding pairs have no denoiser maps
    for denoiser_map in written_denoiser_maps():
        field = denoiser_map.field
        ds_denoiser_map = pe.Node(
            DerivativesMaybeDataSink(
                source_file=source_file,
                base_directory=output_dir,
                space=space,
                suffix='dwimap',
                extension='.nii.gz',
                compress=True,
                **denoiser_map_entities(denoiser_map.kind),
                **res_entities,
            ),
            name=f'ds_{field}_t1',
            run_without_submitting=True,
            mem_gb=DEFAULT_MEMORY_MIN_GB,
        )
        workflow.connect([
            (inputnode, ds_denoiser_map, [
                (f'{field}_t1', 'in_file'),
                (f'{field}_meta', 'meta_dict'),
            ]),
        ])  # fmt:skip

    # If requested, write local bvecs

    # if config.workflow.write_local_bvecs:
    #     ds_local_bvecs_t1 = pe.Node(
    #         DerivativesDataSink(
    #             base_directory=output_dir,
    #             source_file=source_file,
    #             space="ACPC",
    #             suffix="bvec",
    #             compress=True,
    #         ),
    #         name="ds_local_bvecs_t1",
    #         run_without_submitting=True,
    #         mem_gb=DEFAULT_MEMORY_MIN_GB,
    #     )
    #     workflow.connect([(inputnode, ds_local_bvecs_t1, [('local_bvecs_t1', 'in_file')])])
    return workflow
