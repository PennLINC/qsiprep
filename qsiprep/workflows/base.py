# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright The NiPreps Developers <nipreps@gmail.com>
#
# Changed to run qsiprep workflows
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#
"""QSIPrep base processing workflows.

qsiprep base processing workflows
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: init_qsiprep_wf
.. autofunction:: init_single_subject_wf

"""

import dataclasses
import os
import shutil
import sys
from collections import defaultdict
from copy import deepcopy

from dipy import __version__ as dipy_ver
from nilearn import __version__ as nilearn_ver
from nipype.interfaces import ants
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe
from niworkflows.engine.workflows import LiterateWorkflow as Workflow
from packaging.version import Version
from qsiplan import (
    GroupingError,
    build_dwi_grouping,
    describe_processing,
    render_report_segment,
    report_text,
)
from qsiplan.adapters import plan_concatenation_scheme, plan_preproc_units
from qsiplan.cli_spec import policy_from_namespace
from qsiplan.methods import HmcMethod
from qsiplan.plan import compile_plan

from .. import config
from ..interfaces import (
    AboutSummary,
    BIDSDataGrabber,
    BIDSInfo,
    DerivativesDataSink,
    InteractiveReport,
    SubjectSummary,
)
from ..interfaces.images import SamplingGrid
from ..interfaces.itk import InvertITKAffine
from ..utils.bids import (
    anatomical_reference_mismatch,
    check_output_names_are_bids_unique,
    collect_anatomical_derivatives,
    collect_data,
    get_source_file,
)
from ..utils.eddy_config import eddy_applies_gre
from ..utils.misc import add_session_entity, dwi_biascorrect_enabled, fix_multi_source_name
from ..utils.plan import method_selection_from_config
from ..utils.sdc import sdc_warp_source, t2w_available_for_sdc, t2w_sdc_enabled
from .anatomical.volume import (
    anat_biascorrect_enabled,
    init_anat_preproc_wf,
    init_output_grid_wf,
)
from .dwi.base import init_dwi_preproc_wf
from .dwi.derivatives import written_denoiser_maps
from .dwi.distortion_group_merge import init_distortion_group_merge_wf
from .dwi.dwiref import dwiref_scopes, init_dwiref_wf
from .dwi.finalize import _select_grid, init_dwi_finalize_wf
from .dwi.merge import SERIES_FIELDS, init_dwi_series_denoise_wf
from .dwi.resampling import _get_first, spread_resampling_threads


def init_series_denoise_wfs(preproc_units, orientation):
    """Build one conform+denoise workflow per distinct raw DWI series.

    Denoising depends only on the series, not on the unit it is corrected in,
    so a series listed in several units (a virtual acquisition) is denoised
    once and the result is shared. Returns ``{path: workflow}``.
    """
    series_wfs = {}
    for unit in preproc_units:
        for dwi_file in unit.dwi_files:
            if dwi_file in series_wfs:
                continue
            # qsiplan's shelled/non-shelled call for this series, as for eddy's
            record = unit.grouping.files.get(dwi_file)
            series_wfs[dwi_file] = init_dwi_series_denoise_wf(
                dwi_file,
                metadata=unit.metadata_for(dwi_file),
                phase_file=unit.dwi_phase_files.get(dwi_file),
                orientation=orientation,
                shelled=record.shelled if record is not None else None,
            )
    return series_wfs


def unit_denoising_desc(series_wfs, unit):
    """Join the denoising boilerplate of a unit's member series, once per distinct text."""
    descs = []
    for dwi_file in unit.dwi_files:
        desc = series_wfs[dwi_file].denoising_desc
        if desc not in descs:
            descs.append(desc)
    return ''.join(descs)


def connect_series_to_unit(workflow, series_wfs, unit, dwi_preproc_wf, name):
    """Feed a unit's denoised member series into its preprocessing workflow.

    Each per-series output is collected into a list ordered like
    ``unit.dwi_files`` and connected to the matching list field on
    ``dwi_preproc_wf.inputnode``. ``name`` keeps the collector nodes unique
    within ``workflow``.
    """
    for series_field, list_field in SERIES_FIELDS:
        collect = pe.Node(
            niu.Merge(len(unit.dwi_files)),
            name=f'collect_{list_field}_{name}',
            run_without_submitting=True,
        )
        for index, dwi_file in enumerate(unit.dwi_files, start=1):
            workflow.connect(
                series_wfs[dwi_file], f'outputnode.{series_field}', collect, f'in{index}'
            )
        workflow.connect(collect, 'out', dwi_preproc_wf, f'inputnode.{list_field}')


def connect_noise_maps_to_unit(workflow, series_wfs, unit, dwi_finalize_wf, name):
    """Feed a unit's native denoiser maps, in ``unit.dwi_files`` order, to its finalize wf."""
    fields = [('denoising_meta', 'denoising_meta')]
    for denoiser_map in written_denoiser_maps():
        fields += [
            (denoiser_map.series_image, denoiser_map.images),
            (denoiser_map.series_file, denoiser_map.native),
        ]

    for series_field, input_field in fields:
        collect = pe.Node(
            niu.Merge(len(unit.dwi_files)),
            # connect_series_to_unit already owns collect_noise_images_<name>
            name=f'collect_finalize_{input_field}_{name}',
            run_without_submitting=True,
        )
        for index, dwi_file in enumerate(unit.dwi_files, start=1):
            workflow.connect(
                series_wfs[dwi_file], f'outputnode.{series_field}', collect, f'in{index}'
            )
        workflow.connect(collect, 'out', dwi_finalize_wf, f'inputnode.{input_field}')


@dataclasses.dataclass
class DwirefScope:
    """One dwiref (subject- or session-level) and the nodes its units connect to."""

    #: The session label of a session-level dwiref, None for a subject-level one
    session: str | None
    #: The init_dwiref_wf workflow
    workflow: object
    #: The sink of the dwiref's from-<level>_to-ACPC transform
    ds_to_acpc: object
    #: Built from a single distortion group, which is its own dwiref
    single_group: bool
    #: Whether each group's transform to the dwiref is a single affine
    xfm_is_affine: bool

    @property
    def tag(self):
        """Name the dwiref in node names: ``subject`` or ``ses_<label>``."""
        return 'subject' if self.session is None else f'ses_{self.session}'


def add_dwiref(workflow, anat_preproc_wf, inputs_list, source_file, level, session=None):
    """Build one dwiref and its derivatives, and return them as a :class:`DwirefScope`.

    Parameters
    ----------
    workflow : Workflow
        The single-subject workflow the dwiref is added to.
    anat_preproc_wf : Workflow
        The anatomical workflow the dwiref is coregistered to.
    inputs_list : list of str
        The output names of the units the dwiref is built from.
    source_file : str
        The anatomical source name its derivatives are named from. It carries the
        ``ses-`` entity of a session-level dwiref.
    level : {'session', 'subject'}
        The level the dwiref is built at, which is the ``space-`` value of its frame.
    session : str or None, optional
        The session label of a session-level dwiref.
    """
    # A subject-level dwiref keeps the node names it had before session-level ones existed
    suffix = '' if session is None else f'_ses_{session}'
    single_group = len(inputs_list) == 1
    dwiref_wf = init_dwiref_wf(
        inputs_list=inputs_list,
        t1w_source_file=source_file,
        transform=config.workflow.dwiref_construction_transform,
        num_iterations=config.workflow.dwiref_construction_iters,
        anchored=config.workflow.force_t2w_based_dwiref,
        session=session,
        name=f'dwiref{suffix}_wf',
    )
    workflow.connect([
        (anat_preproc_wf, dwiref_wf, [
            ('outputnode.t1_preproc', 'inputnode.t1_preproc'),
            ('outputnode.t1_brain', 'inputnode.t1_brain'),
            ('outputnode.t1_mask', 'inputnode.t1_mask'),
            ('outputnode.t1_seg', 'inputnode.t1_seg'),
            ('outputnode.t1_aseg', 'inputnode.t1_aseg'),
            ('outputnode.t1_aparc', 'inputnode.t1_aparc'),
            ('outputnode.t1_2_mni_forward_transform', 'inputnode.t1_2_mni_forward_transform'),
            ('outputnode.t1_2_mni_reverse_transform', 'inputnode.t1_2_mni_reverse_transform'),
        ]),
    ])  # fmt:skip

    ds_dwiref = pe.Node(
        DerivativesDataSink(
            source_file=source_file,
            base_directory=config.execution.output_dir,
            datatype='dwi',
            space=level,
            suffix='dwiref',
            extension='.nii.gz',
            compress=True,
        ),
        name=f'ds_dwiref{suffix}',
        run_without_submitting=True,
    )
    workflow.connect([(dwiref_wf, ds_dwiref, [('outputnode.dwiref', 'in_file')])])

    # The same template resampled into ACPC. desc carries the level, so it
    # cannot collide with the per-output space-ACPC_desc-preproc references.
    ds_dwiref_acpc = pe.Node(
        DerivativesDataSink(
            source_file=source_file,
            base_directory=config.execution.output_dir,
            datatype='dwi',
            space='ACPC',
            desc=level,
            suffix='dwiref',
            extension='.nii.gz',
            compress=True,
        ),
        name=f'ds_dwiref_acpc{suffix}',
        run_without_submitting=True,
    )
    if config.workflow.anat_modality == 'none':
        workflow.connect([
            (dwiref_wf, ds_dwiref_acpc, [('outputnode.dwiref_acpc', 'in_file')]),
        ])  # fmt:skip
    else:
        # Written on the grid the ACPC anatomicals are written on (D9)
        dwiref_acpc_to_anat_grid = pe.Node(
            ants.ApplyTransforms(
                interpolation='LanczosWindowedSinc',
                float=True,
                transforms=['identity'],
            ),
            name=f'dwiref_acpc_to_anat_grid{suffix}',
        )
        workflow.connect([
            (dwiref_wf, dwiref_acpc_to_anat_grid, [('outputnode.dwiref_acpc', 'input_image')]),
            (anat_preproc_wf, dwiref_acpc_to_anat_grid, [
                ('outputnode.acpc_anat_grid', 'reference_image'),
            ]),
            (dwiref_acpc_to_anat_grid, ds_dwiref_acpc, [('output_image', 'in_file')]),
        ])  # fmt:skip

    # Without this the dwiref space is a dead end: nothing can be mapped
    # into or out of it after the fact.
    ds_dwiref_to_acpc = pe.Node(
        DerivativesDataSink(
            source_file=source_file,
            base_directory=config.execution.output_dir,
            datatype='dwi',
            mode='image',
            extension='.mat',
            **{'from': level, 'to': 'ACPC'},
            desc='coreg',
            suffix='xfm',
        ),
        name=f'ds_dwiref_to_acpc{suffix}',
        run_without_submitting=True,
    )
    workflow.connect([
        (dwiref_wf, ds_dwiref_to_acpc, [('outputnode.dwiref_to_t1_affine', 'in_file')]),
    ])  # fmt:skip

    ds_acpc_to_dwiref = pe.Node(
        DerivativesDataSink(
            source_file=source_file,
            base_directory=config.execution.output_dir,
            datatype='dwi',
            mode='image',
            extension='.mat',
            **{'from': 'ACPC', 'to': level},
            desc='coreg',
            suffix='xfm',
        ),
        name=f'ds_acpc_to_dwiref{suffix}',
        run_without_submitting=True,
    )
    # ANTs' reverse transform is the forward .mat with an inverse flag the file cannot
    # carry: write the actual inverse under the from-ACPC name
    invert_acpc_to_dwiref = pe.Node(
        InvertITKAffine(),
        name=f'invert_acpc_to_dwiref{suffix}',
        run_without_submitting=True,
    )
    workflow.connect([
        (dwiref_wf, invert_acpc_to_dwiref, [('outputnode.t1_to_dwiref_affine', 'in_file')]),
        (invert_acpc_to_dwiref, ds_acpc_to_dwiref, [('out_file', 'in_file')]),
    ])  # fmt:skip

    # TemplateQC and the per-group distortiongroup->dwiref transform export exist only
    # for linear templates: mvtc2 exposes no per-input aligned images, and its
    # per-group transform is an [affine, warp] pair that does not fit a
    # single-file .mat sink. A single group builds no template, so it has no
    # TemplateQC, but its transform is an identity affine and is written.
    xfm_is_affine = (
        config.workflow.dwiref_construction_transform in ('Rigid', 'Affine') or single_group
    )
    if xfm_is_affine and not single_group:
        ds_template_qc = pe.Node(
            DerivativesDataSink(
                source_file=source_file,
                base_directory=config.execution.output_dir,
                datatype='dwi',
                desc='templateQC',
                suffix='dwiref',
                extension='.tsv',
            ),
            name=f'ds_template_qc{suffix}',
            run_without_submitting=True,
        )
        workflow.connect([
            (dwiref_wf, ds_template_qc, [('outputnode.template_qc_file', 'in_file')]),
        ])  # fmt:skip

        ds_template_agreement = pe.Node(
            DerivativesDataSink(
                source_file=source_file,
                base_directory=config.execution.output_dir,
                datatype='dwi',
                # Computed from midpoint-space aligned images, so the previous
                # space-ACPC tag described a space this image is not in.
                space=level,
                desc='agreement',
                suffix='dwiref',
                extension='.nii.gz',
                compress=True,
            ),
            name=f'ds_template_agreement{suffix}',
            run_without_submitting=True,
        )
        workflow.connect([
            (dwiref_wf, ds_template_agreement, [
                ('outputnode.template_agreement_map', 'in_file'),
            ]),
        ])  # fmt:skip

    return DwirefScope(
        session=session,
        workflow=dwiref_wf,
        ds_to_acpc=ds_dwiref_to_acpc,
        single_group=single_group,
        xfm_is_affine=xfm_is_affine,
    )


def _build_dwi_plan(subject_data, selection):
    """Group one subject and compile the selected execution plan."""
    policy = policy_from_namespace(config.workflow)
    grouping = build_dwi_grouping(
        layout=config.execution.layout,
        subject_data=subject_data,
        **dataclasses.asdict(policy),
        b0_threshold=config.workflow.b0_threshold,
        strict=False,
    )
    return grouping, compile_plan(grouping, selection)


def init_qsiprep_wf():
    """Organize the execution of qsiprep, with a sub-workflow for each subject.

    .. workflow::
        :graph2use: orig
        :simple_form: yes

        import os
        os.environ['FREESURFER_HOME'] = os.getcwd()
        from qsiprep.workflows.base import init_qsiprep_wf

        wf = init_qsiprep_wf()
    """
    ver = Version(config.environment.version)
    qsiprep_wf = Workflow(name=f'qsiprep_{ver.major}_{ver.minor}_wf')
    qsiprep_wf.base_dir = config.execution.work_dir

    for subject_id, session_ids in config.execution.processing_list:
        # We may need to select a session or multiple sessions to consider together
        single_subject_wf = init_single_subject_wf(subject_id, session_ids)

        # Should we put these in session specific directories? The uuid is unique but opaque
        single_subject_wf.config['execution']['crashdump_dir'] = str(
            config.execution.output_dir / f'sub-{subject_id}' / 'log' / config.execution.run_uuid
        )
        for node in single_subject_wf._get_all_nodes():
            node.config = deepcopy(single_subject_wf.config)
        qsiprep_wf.add_nodes([single_subject_wf])

        # Dump a copy of the config file into the log directory
        log_dir = (
            config.execution.output_dir / f'sub-{subject_id}' / 'log' / config.execution.run_uuid
        )
        log_dir.mkdir(exist_ok=True, parents=True)
        config.to_filename(log_dir / 'qsiprep.toml')
        # The toml only records the path, so keep the settings the denoiser actually ran with.
        # The parser only accepts --denoise-config for a method that reads it.
        if config.workflow.denoise_config is not None:
            shutil.copyfile(
                config.workflow.denoise_config,
                log_dir / f'{config.workflow.denoise_method}.json',
            )
    spread_resampling_threads(qsiprep_wf)
    return qsiprep_wf


def init_single_subject_wf(subject_id: str, session_ids: list):
    """Organize the preprocessing pipeline for a single subject.

    This workflow collects and reports information about the subject, and prepares
    sub-workflows to perform anatomical and diffusion preprocessing.

    Anatomical preprocessing is performed in a single workflow, regardless of
    the number of sessions.
    Diffusion preprocessing is performed using a separate workflow for each
    session's dwi series.

    .. workflow::
        :graph2use: orig
        :simple_form: yes

        from qsiprep.workflows.base import init_single_subject_wf

        wf = init_single_subject_wf('qsiprepXtest')

    Parameters
    ----------
    subject_id : str
        Single subject label
    session_ids : list of str or None
        Session labels to process for this subject. Used to collect the data and
        name the workflow; may be empty or None.
    """
    if subject_id == 'qsiprepXtest':
        # for documentation purposes
        subject_data = {
            't1w': ['/completely/made/up/path/sub-01_T1w.nii.gz'],
            'dwi': ['/completely/made/up/path/sub-01_dwi.nii.gz'],
            't2w': ['/completely/made/up/path/sub-01_T2w.nii.gz'],
            'roi': [],
        }
        config.loggers.workflow.warning('Building a test workflow')
    else:
        subject_data = collect_data(
            config.execution.layout,
            subject_id,
            session_label=session_ids,
            filters=config.execution.bids_filters,
            bids_validate=False,
            ignore=config.workflow.ignore,
        )[0]

    # Make sure we always go through these two checks
    if subject_data['dwi'] == []:
        raise Exception(f'No DWI images found for participant {subject_id}.')

    if not config.workflow.anat_modality == 'none' and not subject_data.get(
        config.workflow.anat_modality.lower()
    ):
        raise Exception(
            f'No {config.workflow.anat_modality} images found for participant {subject_id}. '
            'To bypass anatomical processing choose '
            '--anat-modality none'
        )

    from ..utils.spaces import (
        ACPC,
        ANAT,
        DWIREF,
        NativeResolutionMismatch,
        OutputSpacesError,
        bids_space,
        describe_acpc_anchor,
        dwi_specs_of,
        resolve_output_spaces,
        resolved_zooms,
        run_zooms,
        select_acpc_anchor,
        spec_node_suffix,
        zooms_label,
    )

    output_spaces = config.workflow.parsed_output_spaces()
    if any(spec.needs_cohort_resolution for spec in output_spaces):
        if session_ids and len(session_ids) > 1:
            raise RuntimeError(
                'Automatic cohort selection is only available for single session processing.'
            )
    output_spaces = resolve_output_spaces(
        output_spaces,
        config.execution.bids_dir,
        subject_id,
        None if not session_ids else session_ids[0],
    )
    acpc_anchor = select_acpc_anchor(output_spaces)
    dwi_specs = dwi_specs_of(output_spaces)
    standard_specs = [s for s in output_spaces if s.is_template]
    if config.workflow.anat_modality == 'none' and any(s.space == ANAT for s in dwi_specs):
        raise OutputSpacesError(
            'The "anat" output space is the anatomical frame, so it needs an anatomical '
            'image, but --anat-modality is none. Use "acpc" or "dwiref" instead.'
        )
    anchor_note = describe_acpc_anchor(output_spaces, acpc_anchor)
    chose_between_cohorts = (
        len({s.cohort for s in standard_specs if s.space == acpc_anchor.space}) > 1
    )
    log_anchor = (
        config.loggers.workflow.warning if chose_between_cohorts else config.loggers.workflow.info
    )
    log_anchor(anchor_note)

    # The methods this run selected: the axis every routing decision reads, and
    # the grouping policy, which names the fieldmap-less correction.
    selection = method_selection_from_config()
    policy = policy_from_namespace(config.workflow)

    # The anatomical workflow only builds its T2w branch -- and therefore only
    # produces ``t2w_unfatsat`` -- when asked for additional T2ws. Keep this in
    # sync with utils.sdc.t2w_available_for_sdc, which decides whether the consumers of
    # that output get switched on.
    additional_t2ws = 0
    if t2w_sdc_enabled(selection, policy) and subject_data['t2w']:
        additional_t2ws = len(subject_data['t2w'])

    # Inspect the dwi data and provide advice on pipeline choices
    # provide_processing_advice(subject_data, layout, unringing_method)

    _ses_name = '_ses_' + '_'.join(map(str, session_ids)) if session_ids else ''
    workflow = Workflow(name=f'sub_{subject_id}{_ses_name}_wf')
    workflow.__desc__ = f"""
Preprocessing was performed with *QSIPrep* {config.environment.version} [@cieslak2021qsiprep],
which is based on *Nipype* {config.environment.nipype_version}
[@nipype1; @nipype2; RRID:SCR_002502] and follows the *NiPreps* framework [@nipreps].

"""
    workflow.__postdesc__ = f"""

Many internal operations of *QSIPrep* use
*Nilearn* {nilearn_ver} [@nilearn, RRID:SCR_001362] and
*DIPY* {dipy_ver} [@dipy].
For more details of the pipeline, see [the processing pipeline details in *QSIPrep*'s
documentation](https://qsiprep.readthedocs.io/en/latest/methods/index.html \
"QSIPrep's documentation").


### References

"""

    merging_distortion_groups = not config.workflow.distortion_group_merge.lower() == 'none'

    inputnode = pe.Node(niu.IdentityInterface(fields=['subjects_dir']), name='inputnode')

    bidssrc = pe.Node(
        BIDSDataGrabber(
            subject_data=subject_data,  # Data has already been selected with sub/ses filters
            anatomical_contrast=config.workflow.anat_modality,
        ),
        name='bidssrc',
    )

    bids_info = pe.Node(BIDSInfo(), name='bids_info', run_without_submitting=True)

    summary = pe.Node(
        SubjectSummary(
            templates=[s.fullname for s in standard_specs],
            acpc_anchor=anchor_note,
            mrtrix_version=config.workflow.mrtrix_version,
        ),
        name='summary',
        run_without_submitting=True,
    )

    about = pe.Node(
        AboutSummary(
            version=config.environment.version,
            command=' '.join(sys.argv),
            mrtrix_version=config.workflow.mrtrix_version,
            mrtrix3_home=config.environment.mrtrix3_home or '',
            mrtrix3_version=config.environment.mrtrix3_version or '',
        ),
        name='about',
        run_without_submitting=True,
    )

    report_suffix = (
        'dwi' if config.workflow.anat_modality == 'none' else config.workflow.anat_modality
    )
    ds_report_summary = pe.Node(
        DerivativesDataSink(
            base_directory=config.execution.output_dir,
            datatype='figures',
            desc='summary',
            suffix=report_suffix,
        ),
        name='ds_report_summary',
        run_without_submitting=True,
    )

    ds_report_about = pe.Node(
        DerivativesDataSink(
            base_directory=config.execution.output_dir,
            datatype='figures',
            desc='about',
            suffix=report_suffix,
        ),
        name='ds_report_about',
        run_without_submitting=True,
    )

    num_anat_images = (
        0
        if config.workflow.anat_modality == 'none'
        else len(subject_data[config.workflow.anat_modality.lower()])
    )
    # Preprocessing of anatomical data (includes possible registration template)
    info_modality = (
        'dwi' if config.workflow.anat_modality == 'none' else config.workflow.anat_modality.lower()
    )
    # --anat-biascorrect auto needs the actual files to read ImageType from, and
    # this is the only scope where they are available -- the anatomical workflows
    # receive counts, not paths. Resolved separately per contrast so a normalized
    # T1w does not silently decide the T2w's fate (or vice versa).
    precomputed_anat = None
    if config.execution.derivatives and config.workflow.anat_modality == 'T1w':
        sessionwise = config.workflow.subject_anatomical_reference == 'sessionwise'
        precomputed_anat = collect_anatomical_derivatives(
            config.execution.derivatives,
            subject_id,
            anat_images=subject_data['t1w'],
            session_id=session_ids[0] if (sessionwise and session_ids) else None,
            contrast='T1w',
        )
        if precomputed_anat is None:
            config.loggers.workflow.warning(
                'None of the --derivatives datasets has a preprocessed T1w for '
                f'sub-{subject_id}: running the anatomical preprocessing.'
            )
        else:
            config.loggers.workflow.info(
                'Using the precomputed T1w reference from derivatives dataset "%s" (%s), '
                'built with --subject-anatomical-reference %s, with transforms to: %s; '
                'tissue classes: %s; aseg: %s.',
                precomputed_anat['dataset'],
                precomputed_anat['anat_preproc'],
                precomputed_anat['subject_anatomical_reference'] or '(not recorded)',
                ', '.join(precomputed_anat['transforms']) or 'no templates',
                precomputed_anat['anat_dseg'] or 'none, made from the aseg',
                precomputed_anat['anat_aseg'] or 'none, SynthSeg will run',
            )
            if precomputed_anat['dropped_images']:
                config.loggers.workflow.warning(
                    'Derivatives dataset "%s" has no from-orig_to-T1w transform for %s, '
                    'so its T1w reference was computed without them (for example, '
                    'because their resolution differs from the others): leaving them out.',
                    precomputed_anat['dataset'],
                    ', '.join(precomputed_anat['dropped_images']),
                )

            mismatch = anatomical_reference_mismatch(
                precomputed_anat,
                config.workflow.subject_anatomical_reference,
            )
            if mismatch:
                config.loggers.workflow.warning(mismatch)
    elif config.execution.derivatives:
        config.loggers.workflow.warning(
            'Precomputed anatomical derivatives are only used with --anat-modality T1w.'
        )

    anat_preproc_wf = init_anat_preproc_wf(
        num_anat_images=num_anat_images,
        num_additional_t2ws=additional_t2ws,
        has_rois=bool(subject_data['roi']),
        output_spaces=output_spaces,
        acpc_anchor=acpc_anchor,
        do_biascorr=anat_biascorrect_enabled(subject_data.get(info_modality)),
        t2w_do_biascorr=anat_biascorrect_enabled(subject_data.get('t2w')),
        precomputed=precomputed_anat,
    )

    workflow.connect([
        (inputnode, anat_preproc_wf, [('subjects_dir', 'inputnode.subjects_dir')]),
        (bidssrc, bids_info, [
            ((info_modality,
              fix_multi_source_name,
              config.workflow.subject_anatomical_reference == 'sessionwise',
              config.workflow.anat_modality),
             'in_file'),
        ]),
        (inputnode, summary, [('subjects_dir', 'subjects_dir')]),
        (bidssrc, summary, [('t1w', 't1w'), ('t2w', 't2w')]),
        (bids_info, summary, [('subject_id', 'subject_id')]),
        (bidssrc, anat_preproc_wf, [
            ('t1w', 'inputnode.t1w'),
            ('t2w', 'inputnode.t2w'),
            ('roi', 'inputnode.roi'),
        ]),
        (summary, anat_preproc_wf, [('subject_id', 'inputnode.subject_id')]),
        (bidssrc, ds_report_summary, [
            ((info_modality,
              fix_multi_source_name,
              config.workflow.subject_anatomical_reference == 'sessionwise',
              config.workflow.anat_modality),
             'source_file'),
        ]),
        (summary, ds_report_summary, [('out_report', 'in_file')]),
        (bidssrc, ds_report_about, [
            ((info_modality,
              fix_multi_source_name,
              config.workflow.subject_anatomical_reference == 'sessionwise',
              config.workflow.anat_modality),
             'source_file'),
        ]),
        (about, ds_report_about, [('out_report', 'in_file')]),
    ])  # fmt:skip

    # Group the subject's DWI scans from BIDS metadata alone,
    # then compile the execution plan for the selected methods.
    # The grouping policy comes from the single spec qsiplan and qsiprep share.
    grouping, plan = _build_dwi_plan(subject_data, selection)
    grouping_errors = grouping.errors + [
        issue for issue in plan.issues if issue.severity == 'error'
    ]
    for issue in grouping.warnings:
        config.loggers.workflow.warning(issue.render())
    config.loggers.workflow.info(report_text(grouping))
    config.loggers.workflow.info(describe_processing(grouping, selection))
    if grouping_errors:
        rendered = '\n'.join(issue.render() for issue in grouping_errors)
        raise GroupingError(
            f'The DWI grouping for sub-{subject_id} has {len(grouping_errors)} '
            f'unresolvable problem(s):\n{rendered}'
        )

    # Embed the grouping decision page (fieldmap estimations, which scans combine
    # into each output, how each is corrected, and the executed processing plan
    # drawn from the selected methods) at the top of the subject report.
    # Rendered here because it is built from the DWIGrouping object, which only
    # exists at workflow-construction time. The segment's styles are scoped so
    # it inlines natively into the report (no iframe).
    grouping_report = pe.Node(
        InteractiveReport(segment=render_report_segment(grouping, selection)),
        name='grouping_report',
        run_without_submitting=True,
    )
    ds_report_grouping = pe.Node(
        DerivativesDataSink(
            base_directory=config.execution.output_dir,
            datatype='figures',
            desc='grouping',
            suffix=report_suffix,
        ),
        name='ds_report_grouping',
        run_without_submitting=True,
    )
    workflow.connect([
        (bidssrc, ds_report_grouping, [
            ((info_modality,
              fix_multi_source_name,
              config.workflow.subject_anatomical_reference == 'sessionwise',
              config.workflow.anat_modality),
             'source_file'),
        ]),
        (grouping_report, ds_report_grouping, [('out_report', 'in_file')]),
    ])  # fmt:skip

    # Each PreprocUnit is one HMC+SDC run (one plan ProcessingRun, carried on
    # the unit). concatenation_scheme maps each run's preprocessed result to
    # the final output it is combined into; both are views over the same plan,
    # so they always agree on the (possibly split) run names.
    preproc_units = plan_preproc_units(grouping, plan)
    concatenation_scheme = plan_concatenation_scheme(plan)

    # Refuse to build anything that would overwrite its own outputs.
    check_output_names_are_bids_unique(preproc_units)

    # Built unconditionally: the bias-correction decision needs them for every
    # output, merged or not. With no merging each output maps to a single unit.
    merged_to_subgroups = defaultdict(list)
    for subgroup_name, destination_name in concatenation_scheme.items():
        merged_to_subgroups[destination_name].append(subgroup_name)
    units_by_name = {unit.output_name: unit for unit in preproc_units}

    # One N4 decision per final output, shared by all of its constituents: a
    # merged series is concatenated, so it must be corrected consistently or not
    # at all. Deciding per unit would N4 one constituent and skip another.
    biascorr_by_output = {
        destination: dwi_biascorrect_enabled(
            [path for name in subgroups for path in units_by_name[name].dwi_files]
        )
        for destination, subgroups in merged_to_subgroups.items()
    }

    outputs_to_files = {unit.output_name: unit for unit in preproc_units}
    summary.inputs.dwi_groupings = {
        unit.output_name: {
            'pe_dir': unit.pe_dir,
            'dwi_files': [os.path.basename(path) for path in unit.dwi_files],
            'fieldmap': unit.method.value if unit.method else None,
        }
        for unit in preproc_units
    }

    # Resolve the level (distortion-group, session, subject) of the dwiref, and the
    # units each dwiref is built from. A single distortion group still gets the
    # level's outputs: init_dwiref_wf uses its reference as the dwiref, so the
    # requested level's files always exist.
    dwiref_level, dwiref_units = dwiref_scopes(
        config.workflow.dwiref_definition,
        preproc_units,
        subject_id,
    )
    make_dwiref = dwiref_level != 'distortiongroup'
    dwirefs = {}
    if make_dwiref:
        # A subject-level dwiref is rejected with sessionwise anatomy, and a
        # session-level one is named after its own session, whichever sessions
        # the anatomical reference was built from.
        anat_source_file = fix_multi_source_name(
            subject_data[info_modality],
            include_session=False,
            anatomical_contrast=config.workflow.anat_modality,
        )
        for session, inputs_list in dwiref_units.items():
            dwirefs[session] = add_dwiref(
                workflow,
                anat_preproc_wf,
                inputs_list,
                source_file=(
                    anat_source_file
                    if session is None
                    else add_session_entity(anat_source_file, session)
                ),
                level=dwiref_level,
                session=session,
            )

    # The dwiref each unit is coregistered through
    unit_dwirefs = {
        name: dwirefs[session] for session, names in dwiref_units.items() for name in names
    }

    # A dwiref output lands in the frame --dwiref-definition resolved to, and
    # beside that frame's reference image.
    figures_name_space = any(spec.space != ACPC for spec in dwi_specs)
    if (
        merging_distortion_groups
        and dwiref_level == 'distortiongroup'
        and any(spec.space == DWIREF for spec in dwi_specs)
    ):
        # Each distortion group is its own reference frame, so their dwiref outputs
        # cannot be concatenated (D11).
        merged = sorted(name for name, units in merged_to_subgroups.items() if len(units) > 1)
        if merged:
            raise OutputSpacesError(
                f'sub-{subject_id}: the "dwiref" output space cannot be merged with '
                f'--distortion-group-merge {config.workflow.distortion_group_merge} '
                'when --dwiref-definition is distortion-group: '
                f'{", ".join(merged)} would combine distortion groups that each have '
                'their own reference frame. Use --dwiref-definition session or subject '
                'to give them one shared frame, or --distortion-group-merge none to keep '
                'them apart.'
            )

    # Native resolutions come from each output's own runs, so they are resolved per
    # output, here, where each output's runs are known. nativemin and nativemax take
    # the smallest or largest dimension across the runs; res-native needs one size.
    native_specs = [spec for spec in dwi_specs if spec.resolution.kind == 'native']
    native_zooms = {}
    for destination, subgroups in merged_to_subgroups.items():
        if not native_specs:
            break

        dwi_files = [path for name in subgroups for path in units_by_name[name].dwi_files]
        native_zooms[destination] = run_zooms(dwi_files)
        for spec in native_specs:
            try:
                resolved_zooms(spec.resolution, native_zooms[destination])
            except NativeResolutionMismatch as exc:
                example = f'{spec.space}:res-{zooms_label((min(exc.smallest),) * 3)}'
                raise OutputSpacesError(
                    f'{destination} combines runs with different voxel sizes '
                    f'({exc.listing}), so {spec} is ambiguous. Request '
                    f'{spec.space}:res-nativemin, res-nativemax or a physical size '
                    f'instead, for example {example}.'
                ) from None

    # One grid per space and voxel size, shared by every output that resolves to
    # it. A dwiref grid at the distortion-group level is each unit's own, built
    # in the loop below and cached per unit and voxel size.
    grid_nodes = {}

    # The dwiref each final output is resampled into: every unit of an output
    # shares one, since QSIPlan never builds an output across sessions.
    output_dwirefs = {
        destination: unit_dwirefs[subgroups[0]]
        for destination, subgroups in merged_to_subgroups.items()
        if make_dwiref
    }

    dwiref_masks = {}
    if make_dwiref and any(spec.space == DWIREF for spec in dwi_specs):
        for session, dwiref in dwirefs.items():
            # The template has no mask of its own, so the ACPC brain mask is carried
            # into its frame through the inverse of its coregistration, and its grids
            # are cropped to it as the distortion-group grids are to their b=0 masks.
            # It does not depend on the voxel size, so every grid of a dwiref shares it.
            dwiref_masks[session] = pe.Node(
                ants.ApplyTransforms(
                    interpolation='NearestNeighbor',
                    float=True,
                    invert_transform_flags=[True],
                ),
                name=f'acpc_mask_to_{dwiref.tag}_dwiref',
            )
            workflow.connect([
                (anat_preproc_wf, dwiref_masks[session], [
                    ('outputnode.t1_mask', 'input_image'),
                ]),
                (dwiref.workflow, dwiref_masks[session], [
                    ('outputnode.dwiref', 'reference_image'),
                    (('outputnode.dwiref_to_t1_affine', _get_first), 'transforms'),
                ]),
            ])  # fmt:skip

    def _grid_source(spec, destination):
        """Return the node and field of the grid one output's spec is resampled onto."""
        zooms = resolved_zooms(spec.resolution, native_zooms.get(destination))
        label = zooms_label(zooms)
        # A dwiref grid belongs to its dwiref: one per session at the session level
        dwiref = output_dwirefs[destination] if spec.space == DWIREF else None
        key = (spec.space, zooms, dwiref.session if dwiref else None)
        if key in grid_nodes:
            return grid_nodes[key]

        if spec.space == ACPC:
            grid = init_output_grid_wf(zooms, name=f'output_grid_acpc_{label}_wf')
            workflow.connect([
                (anat_preproc_wf, grid, [
                    ('outputnode.acpc_grid_template', 'inputnode.template_image'),
                ]),
            ])  # fmt:skip
            grid_nodes[key] = (grid, 'outputnode.grid_image')
        elif spec.space == ANAT:
            grid = pe.Node(SamplingGrid(zooms=list(zooms)), name=f'output_grid_anat_{label}')
            workflow.connect([
                (anat_preproc_wf, grid, [
                    ('outputnode.anat_brain', 'fixed_image'),
                    ('outputnode.anat_mask', 'fov_mask'),
                ]),
            ])  # fmt:skip
            grid_nodes[key] = (grid, 'out_file')
        else:
            grid = pe.Node(
                SamplingGrid(zooms=list(zooms)),
                name=f'output_grid_{dwiref.tag}_{label}',
            )
            workflow.connect([
                (dwiref.workflow, grid, [('outputnode.dwiref', 'fixed_image')]),
                (dwiref_masks[dwiref.session], grid, [('output_image', 'fov_mask')]),
            ])  # fmt:skip
            grid_nodes[key] = (grid, 'out_file')
        return grid_nodes[key]

    grid_sources = {
        destination: [
            None
            if spec.space == DWIREF and dwiref_level == 'distortiongroup'
            else _grid_source(spec, destination)
            for spec in dwi_specs
        ]
        for destination in merged_to_subgroups
    }

    # Read unconditionally below even when no merge is happening.
    merging_group_workflows = {}
    if merging_distortion_groups:
        merged_group_names = sorted(set(concatenation_scheme.values()))
        assembly_by_name = {assembly.output_name: assembly for assembly in plan.outputs}

        for merged_group in merged_group_names:
            # Outputs with a single correction unit keep the direct path:
            # there is nothing to merge, and the legacy merge workflow is
            # only exercised when corrected units actually combine.
            if len(merged_to_subgroups[merged_group]) < 2:
                continue

            merging_group_workflows[merged_group] = [
                init_distortion_group_merge_wf(
                    merging_strategy=config.workflow.distortion_group_merge,
                    source_file=merged_group + '_dwi.nii.gz',
                    inputs_list=merged_to_subgroups[merged_group],
                    output_prefix=merged_group,
                    name=(
                        merged_group.replace('-', '_')
                        + '_final_merge_wf'
                        + spec_node_suffix(spec, dwi_specs)
                    ),
                    assembly=assembly_by_name[merged_group],
                    units=[units_by_name[key] for key in merged_to_subgroups[merged_group]],
                    # Every merged output carries its res- entity, like the direct path.
                    resolution=spec.resolution,
                    write_shared_outputs=(index == 0),
                    space=bids_space(spec, dwiref_level),
                    figures_name_space=figures_name_space,
                )
                for index, spec in enumerate(dwi_specs)
            ]

            for index, merge_wf in enumerate(merging_group_workflows[merged_group]):
                spec = dwi_specs[index]
                grid, grid_field = grid_sources[merged_group][index]
                workflow.connect([
                    (anat_preproc_wf, merge_wf, [
                        ('outputnode.t1_brain', 'inputnode.t1_brain'),
                        ('outputnode.t1_seg', 'inputnode.t1_seg'),
                        ('outputnode.t1_mask', 'inputnode.t1_mask'),
                    ]),
                    (grid, merge_wf, [(grid_field, 'inputnode.dwi_sampling_grid')]),
                ])  # fmt:skip
                # The merged mask goes into ACPC for its Dice with the anatomical mask
                if spec.space == ANAT:
                    workflow.connect([
                        (anat_preproc_wf, merge_wf, [
                            ('outputnode.acpc_transform', 'inputnode.to_acpc_transform'),
                        ]),
                    ])  # fmt:skip
                elif spec.space == DWIREF:
                    # Only the session and subject levels get here: an output's
                    # units share one frame
                    workflow.connect([
                        (output_dwirefs[merged_group].workflow, merge_wf, [
                            ('outputnode.dwiref_to_t1_affine', 'inputnode.to_acpc_transform'),
                        ]),
                    ])  # fmt:skip

    # Conform and denoise each raw series once, before the per-unit pipelines.
    # The plan runs every unit through the same HMC tool (selection.hmc), so one
    # orientation serves them all: eddy wants LAS, everything else LPS.
    orientation = 'LAS' if selection.hmc is HmcMethod.EDDY else 'LPS'
    series_wfs = init_series_denoise_wfs(preproc_units, orientation)

    # create a processing pipeline for the dwis in each session
    for output_fname, unit in outputs_to_files.items():
        # naming_name is this output's display name: a single-unit output uses
        # its final name (carrying a curated 'acq-<label>' MultipartID), while a
        # unit that merges into a multi-unit output keeps its per-unit key -- it
        # is a sub-part, not an output, and its siblings would collide. It drives
        # the derivatives (source_file), the preproc work-dir (output_prefix ->
        # _get_wf_name; finalize follows via `name`), and the series-QC row
        # (finalize output_prefix -> SeriesQC), so /work and every derivative
        # carry the same label. Every lookup below stays keyed on output_fname
        # (the unit key); only this display name changes.
        final_output_name = concatenation_scheme[output_fname]
        merged_here = merging_distortion_groups and final_output_name in merging_group_workflows
        naming_name = output_fname if merged_here else final_output_name
        source_file = get_source_file(list(unit.dwi_files), naming_name, suffix='_dwi')
        output_wfname = output_fname.replace('-', '_')
        t2w_sdc = t2w_available_for_sdc(
            subject_data, selection, policy, config.workflow.anat_modality
        )
        do_biascorr = biascorr_by_output[final_output_name]
        dwi_preproc_wf = init_dwi_preproc_wf(
            unit=unit,
            output_prefix=naming_name,
            source_file=source_file,
            t2w_sdc=t2w_sdc,
            do_biascorr=do_biascorr,
            denoising_desc=unit_denoising_desc(series_wfs, unit),
        )
        connect_series_to_unit(workflow, series_wfs, unit, dwi_preproc_wf, output_wfname)
        write_derivatives = not (
            merging_distortion_groups
            and concatenation_scheme[output_fname] in merging_group_workflows
        )
        dwi_finalize_wf = init_dwi_finalize_wf(
            unit=unit,
            name=dwi_preproc_wf.name.replace('dwi_preproc', 'dwi_finalize'),
            output_prefix=naming_name,
            source_file=source_file,
            dwi_specs=dwi_specs,
            t2w_sdc=t2w_sdc,
            do_biascorr=do_biascorr,
            write_derivatives=write_derivatives,
            dwiref_level=dwiref_level,
            dwiref_alignment_report=make_dwiref and not unit_dwirefs[output_fname].single_group,
        )
        if written_denoiser_maps():
            connect_noise_maps_to_unit(workflow, series_wfs, unit, dwi_finalize_wf, output_wfname)
        # The grid of each DWI spec, in dwi_specs order. A dwiref grid at the
        # distortion-group level is this unit's own reference frame.
        unit_grids = pe.Node(
            niu.Merge(len(dwi_specs)),
            name=f'dwi_sampling_grids_{output_wfname}',
            run_without_submitting=True,
        )
        for index, (spec, source) in enumerate(
            zip(dwi_specs, grid_sources[final_output_name], strict=True), start=1
        ):
            if source is None:
                # Two dwiref specs that resolve to one voxel size share this unit's grid
                zooms = resolved_zooms(spec.resolution, native_zooms.get(final_output_name))
                key = ('distortiongroup', output_wfname, zooms)
                if key not in grid_nodes:
                    grid = pe.Node(
                        SamplingGrid(zooms=list(zooms)),
                        name=f'output_grid_distortiongroup_{zooms_label(zooms)}_{output_wfname}',
                    )
                    workflow.connect([
                        (dwi_preproc_wf, grid, [
                            ('outputnode.b0_ref_image', 'fixed_image'),
                            ('outputnode.dwi_mask', 'fov_mask'),
                        ]),
                    ])  # fmt:skip
                    grid_nodes[key] = (grid, 'out_file')
                source = grid_nodes[key]
            workflow.connect(source[0], source[1], unit_grids, f'in{index}')
        workflow.connect(unit_grids, 'out', dwi_finalize_wf, 'inputnode.dwi_sampling_grids')

        # SynB0 writes its synthetic b=0 on the first ACPC grid. Without an acpc
        # output it is written on the b=0 grid instead (add_synb0_outputs), and the
        # ACPC anatomical only stands in for a grid nothing writes.
        acpc_sources = [
            source
            for spec, source in zip(dwi_specs, grid_sources[final_output_name], strict=True)
            if spec.space == ACPC
        ]
        synb0_grid, synb0_field = (
            acpc_sources[0] if acpc_sources else (anat_preproc_wf, 'outputnode.t1_brain')
        )
        workflow.connect([
            (synb0_grid, dwi_preproc_wf, [(synb0_field, 'inputnode.dwi_sampling_grid')]),
        ])  # fmt:skip

        # The SDC displacement maps name, in their sidecars, the written transforms
        # that carried the correction from the DWI frame into ACPC.
        warp_source, _ = sdc_warp_source(unit, gre_in_eddy=eddy_applies_gre(unit))
        names_sdc_transforms = write_derivatives and warp_source is not None

        workflow.connect([
            (anat_preproc_wf, dwi_preproc_wf, [
                ('outputnode.t1_preproc', 'inputnode.t1_preproc'),
                ('outputnode.t1_brain', 'inputnode.t1_brain'),
                ('outputnode.t1_mask', 'inputnode.t1_mask'),
                ('outputnode.t1_seg', 'inputnode.t1_seg'),
                ('outputnode.t1_aseg', 'inputnode.t1_aseg'),
                ('outputnode.t1_aparc', 'inputnode.t1_aparc'),
                ('outputnode.t1_2_mni_forward_transform', 'inputnode.t1_2_mni_forward_transform'),
                ('outputnode.t1_2_mni_reverse_transform', 'inputnode.t1_2_mni_reverse_transform'),
                ('outputnode.t2w_unfatsat', 'inputnode.t2w_unfatsat'),
                ('outputnode.to_template_affine_transform',
                 'inputnode.to_template_affine_transform'),
                ('outputnode.acpc_inv_transform', 'inputnode.acpc_inv_transform'),
            ]),
            (anat_preproc_wf, dwi_finalize_wf, [
                ('outputnode.t1_preproc', 'inputnode.t1_preproc'),
                ('outputnode.t1_brain', 'inputnode.t1_brain'),
                ('outputnode.t1_mask', 'inputnode.t1_mask'),
                ('outputnode.t1_seg', 'inputnode.t1_seg'),
                ('outputnode.t1_aseg', 'inputnode.t1_aseg'),
                ('outputnode.t1_aparc', 'inputnode.t1_aparc'),
                ('outputnode.t1_2_mni_forward_transform', 'inputnode.t1_2_mni_forward_transform'),
                ('outputnode.t1_2_mni_reverse_transform', 'inputnode.t1_2_mni_reverse_transform'),
                ('outputnode.acpc_transform', 'inputnode.acpc_transform'),
                ('outputnode.acpc_inv_transform', 'inputnode.acpc_inv_transform'),
            ]),
            (dwi_preproc_wf, dwi_finalize_wf, [
                ('outputnode.dwi_files', 'inputnode.dwi_files'),
                ('outputnode.cnr_map', 'inputnode.cnr_map'),
                ('outputnode.bval_files', 'inputnode.bval_files'),
                ('outputnode.bvec_files', 'inputnode.bvec_files'),
                ('outputnode.acquired_bvec_file', 'inputnode.acquired_bvec_file'),
                ('outputnode.original_files', 'inputnode.original_files'),
                ('outputnode.b0_ref_image', 'inputnode.b0_ref_image'),
                ('outputnode.dwi_mask', 'inputnode.dwi_mask'),
                ('outputnode.b0_indices', 'inputnode.b0_indices'),
                ('outputnode.hmc_xforms', 'inputnode.hmc_xforms'),
                ('outputnode.fieldwarps', 'inputnode.fieldwarps'),
                ('outputnode.gradwarp_field', 'inputnode.gradwarp_field'),
                ('outputnode.ec_jacobian_images', 'inputnode.ec_jacobian_images'),
                ('outputnode.sdc_scaling_images', 'inputnode.sdc_scaling_images'),
                ('outputnode.itk_b0_to_t1', 'inputnode.itk_b0_to_t1'),
                ('outputnode.hmc_optimization_data', 'inputnode.hmc_optimization_data'),
                ('outputnode.raw_qc_file', 'inputnode.raw_qc_file'),
                ('outputnode.coreg_score', 'inputnode.coreg_score'),
                ('outputnode.raw_concatenated', 'inputnode.raw_concatenated'),
                ('outputnode.confounds', 'inputnode.confounds'),
                ('outputnode.carpetplot_data', 'inputnode.carpetplot_data'),
                ('outputnode.fieldmap_hz', 'inputnode.fieldmap_hz'),
                ('outputnode.fieldmap_motion', 'inputnode.fieldmap_motion'),
            ]),
        ])  # fmt:skip

        # The distortion-group reference: this unit's b=0 after HMC and SDC, in
        # its own grid. Always written, under one name, so the dwiref template's
        # inputs are on disk whatever --dwiref-definition resolves to. The level
        # is in `space`, following fMRIPrep's space-run_boldref.
        ds_run_dwiref = pe.Node(
            DerivativesDataSink(
                source_file=source_file,
                base_directory=config.execution.output_dir,
                datatype='dwi',
                space='distortiongroup',
                suffix='dwiref',
                extension='.nii.gz',
                compress=True,
            ),
            name=f'ds_run_dwiref_{output_wfname}',
            run_without_submitting=True,
        )
        workflow.connect([
            (dwi_preproc_wf, ds_run_dwiref, [('outputnode.b0_ref_image', 'in_file')]),
        ])  # fmt:skip

        if not make_dwiref:
            # The distortion group is the coregistration target, so its own
            # registration to the anatomical is the operative one and is written
            # here. Under a session- or subject-level dwiref this registration still
            # runs, but ComposeTransforms discards it in favor of the dwiref affine,
            # so writing it there would ship a transform nothing uses. fMRIPrep makes
            # the same distinction: from-<coreg-level>_to-T1w, and no more.
            for direction, field in (
                (('distortiongroup', 'ACPC'), 'outputnode.itk_b0_to_t1'),
                (('ACPC', 'distortiongroup'), 'outputnode.itk_t1_to_b0'),
            ):
                src, dst = direction
                ds_coreg_xfm = pe.Node(
                    DerivativesDataSink(
                        source_file=source_file,
                        base_directory=config.execution.output_dir,
                        datatype='dwi',
                        mode='image',
                        extension='.mat',
                        **{'from': src, 'to': dst},
                        desc='coreg',
                        suffix='xfm',
                    ),
                    name=f'ds_{src}_to_{dst}_{output_wfname}',
                    run_without_submitting=True,
                )
                if dst == 'ACPC':
                    workflow.connect([(dwi_preproc_wf, ds_coreg_xfm, [(field, 'in_file')])])
                else:
                    # the reverse transform ANTs hands back is the forward .mat (see
                    # InvertITKAffine): write the true inverse under the from-ACPC name
                    invert_xfm = pe.Node(
                        InvertITKAffine(),
                        name=f'invert_{src}_to_{dst}_{output_wfname}',
                        run_without_submitting=True,
                    )
                    workflow.connect([
                        (dwi_preproc_wf, invert_xfm, [(field, 'in_file')]),
                        (invert_xfm, ds_coreg_xfm, [('out_file', 'in_file')]),
                    ])  # fmt:skip
                if names_sdc_transforms and dst == 'ACPC':
                    connect_sdc_transform_files(
                        workflow, [ds_coreg_xfm], dwi_finalize_wf, output_wfname
                    )

        if make_dwiref:
            dwiref = unit_dwirefs[output_fname]
            input_name = f'inputnode.{output_wfname}_b0_template'
            output_name = f'outputnode.{output_wfname}_transform'

            if config.workflow.force_t2w_based_dwiref:
                workflow.connect([
                    (dwi_preproc_wf, dwiref.workflow, [
                        ('outputnode.dwiref_anchor_image',
                         f'inputnode.{output_wfname}_anchor'),
                    ]),
                ])  # fmt:skip
            workflow.connect([
                (dwi_preproc_wf, dwiref.workflow, [
                    ('outputnode.b0_ref_image', input_name),
                ]),
                (dwiref.workflow, dwi_finalize_wf, [
                    (output_name, 'inputnode.b0_to_dwiref_transforms'),
                    ('outputnode.dwiref_to_t1_affine', 'inputnode.dwiref_to_t1_affine'),
                    ('outputnode.dwiref', 'inputnode.dwiref'),
                    ('outputnode.dwiref_wm_seg', 'inputnode.dwiref_wm_seg'),
                ]),
            ])  # fmt:skip

            if dwiref.xfm_is_affine:
                # Per-group hop into the template space. Paired with
                # from-<level>_to-ACPC in add_dwiref, this closes the round trip:
                # BIDS b=0 -> dwiref -> ACPC -> MNI, and back.
                ds_distortiongroup_to_dwiref = pe.Node(
                    DerivativesDataSink(
                        source_file=source_file,
                        base_directory=config.execution.output_dir,
                        datatype='dwi',
                        mode='image',
                        extension='.mat',
                        **{'from': 'distortiongroup', 'to': dwiref_level},
                        desc='coreg',
                        suffix='xfm',
                    ),
                    name=f'ds_distortiongroup_to_dwiref_{output_wfname}',
                    run_without_submitting=True,
                )
                workflow.connect([
                    (dwiref.workflow, ds_distortiongroup_to_dwiref, [(output_name, 'in_file')]),
                ])  # fmt:skip
                if names_sdc_transforms:
                    connect_sdc_transform_files(
                        workflow,
                        [ds_distortiongroup_to_dwiref, dwiref.ds_to_acpc],
                        dwi_finalize_wf,
                        output_wfname,
                    )

        final_merge_wfs = (
            merging_group_workflows.get(concatenation_scheme[output_fname], [])
            if merging_distortion_groups
            else []
        )
        for index, final_merge_wf in enumerate(final_merge_wfs):
            image_name = f'inputnode.{output_wfname}_image'
            bval_name = f'inputnode.{output_wfname}_bval'
            bvec_name = f'inputnode.{output_wfname}_bvec'
            original_bvec_name = f'inputnode.{output_wfname}_original_bvec'
            acquired_bvec_name = f'inputnode.{output_wfname}_acquired_bvec'
            original_bids_name = f'inputnode.{output_wfname}_original_image'
            raw_concatenated_image_name = f'inputnode.{output_wfname}_raw_concatenated_image'
            confounds_name = f'inputnode.{output_wfname}_confounds'
            b0_ref_name = f'inputnode.{output_wfname}_b0_ref'
            cnr_name = f'inputnode.{output_wfname}_cnr'
            carpetplot_name = f'inputnode.{output_wfname}_carpetplot_data'
            hmc_optimization_name = f'inputnode.{output_wfname}_hmc_optimization_data'
            fieldmap_motion_name = f'inputnode.{output_wfname}_fieldmap_motion'
            for denoiser_map in written_denoiser_maps():
                field = denoiser_map.field
                workflow.connect([
                    (dwi_finalize_wf, final_merge_wf, [
                        ((f'outputnode.{field}_t1', _select_grid, index),
                         f'inputnode.{output_wfname}_{field}'),
                        ((f'outputnode.{field}_meta', _select_grid, index),
                         f'inputnode.{output_wfname}_{field}_meta'),
                    ]),
                ])  # fmt:skip

            workflow.connect([
                # Slot index of each list-valued output: the merge workflow for
                # resolution i only ever sees images already on grid i.
                (dwi_finalize_wf, final_merge_wf, [
                    (('outputnode.bvals_t1', _select_grid, index), bval_name),
                    (('outputnode.bvecs_t1', _select_grid, index), bvec_name),
                    (('outputnode.dwi_t1', _select_grid, index), image_name),
                    (('outputnode.t1_b0_ref', _select_grid, index), b0_ref_name),
                    (('outputnode.cnr_map_t1', _select_grid, index), cnr_name),
                ]),
                (dwi_preproc_wf, final_merge_wf, [
                    ('outputnode.raw_concatenated', raw_concatenated_image_name),
                    ('outputnode.original_bvecs', original_bvec_name),
                    ('outputnode.acquired_bvec_file', acquired_bvec_name),
                    ('outputnode.original_files', original_bids_name),
                    ('outputnode.carpetplot_data', carpetplot_name),
                    ('outputnode.confounds', confounds_name),
                    # From the preproc, not the finalize, workflow: finalize only
                    # forwards hmc_optimization_data when it writes derivatives,
                    # which under a merge it does not.
                    ('outputnode.hmc_optimization_data', hmc_optimization_name),
                    ('outputnode.fieldmap_motion', fieldmap_motion_name),
                ]),
            ])  # fmt:skip

    for node in workflow.list_node_names():
        node_name = node.split('.')[-1]
        if node_name.startswith('ds_'):
            workflow.get_node(node).interface.out_path_base = ''
            workflow.get_node(node).interface.inputs.base_directory = config.execution.output_dir

        if node_name.startswith('ds_report_'):
            workflow.get_node(node).interface.inputs.datatype = 'figures'

    return workflow


def connect_sdc_transform_files(workflow, sinks, dwi_finalize_wf, output_wfname):
    """Pass the written DWI-to-ACPC transforms to the SDC maps' sidecars.

    Parameters
    ----------
    workflow : Workflow
        The subject workflow.
    sinks : list of Node
        Datasinks of the transforms, in the order they apply.
    dwi_finalize_wf : Workflow
        The workflow that writes the SDC maps.
    output_wfname : str
        Suffix for the merge node's name.
    """
    chain = pe.Node(
        niu.Merge(len(sinks)),
        name=f'sdc_transform_files_{output_wfname}',
        run_without_submitting=True,
    )
    workflow.connect(
        [(sink, chain, [('out_file', f'in{index}')]) for index, sink in enumerate(sinks, 1)]
        + [(chain, dwi_finalize_wf, [('out', 'inputnode.sdc_transform_files')])]
    )


def provide_processing_advice(subject_data, layout, unringing_method):
    """Provide advice on preprocessing options based on the data provided."""
    # metadata = {dwi_file: layout.get_metadata(dwi_file) for dwi_file in subject_data["dwi"]}
    config.loggers.utils.warning(
        'Partial Fourier acquisitions found for %s. Consider using --unringing-method rpg'
    )
