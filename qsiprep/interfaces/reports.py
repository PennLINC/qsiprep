# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
"""Interfaces to generate reportlets."""

import html
import os
import os.path as op
import re
import time
from collections import defaultdict

import nibabel as nb
import numpy as np
import pandas as pd
from nilearn.maskers import NiftiLabelsMasker
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    Directory,
    File,
    InputMultiObject,
    InputMultiPath,
    SimpleInterface,
    Str,
    TraitedSpec,
    isdefined,
    traits,
)

from ..utils.jacobian import volume_mean
from ..viz.utils import plot_sdc_warp
from .bids import get_bids_params
from .dsi_studio import QC_WARNINGS_COLUMN
from .gradients import concatenate_bvals, concatenate_bvecs
from .gradunwarp import _mask_on_grid, gradient_nonlinearity_qc

SUBJECT_TEMPLATE = """{mrtrix_warning}\t<ul class="elem-desc">
\t\t<li>Subject ID: {subject_id}</li>
\t\t<li>Structural images: {n_t1s:d} T1-weighted {t2w}</li>
\t\t<li>Diffusion-weighted series: inputs {n_dwis:d}, outputs {n_outputs:d}</li>
{groupings}
\t\t<li>Resampling targets: ACPC</li>
\t\t<li>Transform targets: {output_spaces}</li>
\t\t<li>{acpc_anchor}</li>
\t</ul>
"""

SUBJECT_SESSION_ANAT_TEMPLATE = """\t<ul class="elem-desc">
\t\t<li>Subject ID: {subject_id}</li>
\t\t<li>Session ID: {session_label}</li>
\t\t<li>Structural images: {n_t1s:d} T1-weighted {t2w}</li>
\t\t<li>Diffusion-weighted series: inputs {n_dwis:d}, outputs {n_outputs:d}</li>
{groupings}
\t\t<li>Resampling targets: ACPC</li>
\t</ul>
"""

DIFFUSION_TEMPLATE = """{dwi_biascorrect_warning}\t\t<h3 class="elem-title">Summary</h3>
\t\t<ul class="elem-desc">
\t\t\t<li>Phase-encoding (PE) direction: {pedir}</li>
\t\t\t<li>Susceptibility distortion correction: {sdc}</li>
\t\t\t<li>Coregistration DOF: {coregistration}</li>
\t\t\t<li>DWI bias correction: {dwi_biascorrect}</li>
\t\t\t<li>Denoising Method: {denoise_method}</li>
\t\t\t<li>Denoising Window: {denoise_window}</li>
{hmc_transform_line}\t\t\t<li>HMC Model: {hmc_model}</li>
\t\t\t<li>Gradient correction: {gradient_correction}</li>
\t\t\t<li>DWI series resampled to spaces: ACPC</li>
\t\t\t<li>Confounds collected: {confounds}</li>
\t\t\t<li>Impute slice threshold: {impute_slice_threshold}</li>
\t\t</ul>
{validation_reports}
"""

ABOUT_TEMPLATE = """\t<ul>
\t\t<li>qsiprep version: {version}</li>
\t\t<li>qsiprep command: <code>{command}</code></li>
\t\t<li>MRtrix3: {mrtrix3}</li>
\t\t<li>Date preprocessed: {date}</li>
\t</ul>
</div>
"""

TOPUP_TEMPLATE = """\
\t\t<p class="elem-desc">
\t\t{summary}</p>
"""

GROUPING_TEMPLATE = """\t<ul>
\t\t<li>Output Name: {output_name}</li>
{input_files}
</ul>
"""

DWI_BIASCORRECT_AUTO_WARNING = """\t\t<div class="alert alert-warning" role="alert">
\t\t\t<strong>Automatic bias-correction decision.</strong>
\t\t\tThis run used <code>--dwi-biascorrect auto</code>, which decides whether to run
\t\t\tN4 from the BIDS <code>ImageType</code> metadata. How well that check generalizes
\t\t\tacross vendors and sequences is not established. Confirm the decision below
\t\t\tmatches your expectation for this data.
\t\t</div>
"""

MRTRIX_DEV_WARNING = """\t<div class="alert alert-warning" role="alert">
\t\t<strong>Development-branch MRtrix3.</strong>
\t\tThis run used the MRtrix3 development branch rather than a released version, at
\t\tyour request via <code>--mrtrix-version dev</code>. Development-branch code has not
\t\tbeen through a release cycle and may contain bugs. Inspect these outputs before
\t\trelying on them.
\t</div>
"""

QC_WARNINGS_TEMPLATE = """\t<div class="alert alert-warning" role="alert">
\t\t<strong>Some QC measures could not be computed.</strong>
\t\tThose values are <code>n/a</code> in this series' <code>desc-image_qc.tsv</code>.
\t\tPreprocessing continued, but this failure can point to a problem in the data it
\t\twas run on, such as extreme intensity values, so inspect the outputs.
\t\t<ul>
{items}
\t\t</ul>
\t</div>
"""

FIELDMAP_MOTION_TEMPLATE = """\t<div class="alert alert-warning" role="alert">
\t\t<strong>Large movement between the fieldmap and the DWI.</strong>
\t\tRegistering the fieldmap to the DWI took a rotation of {rotation:.1f}&deg; and a
\t\tdisplacement of {displacement:.1f} mm. Either the head moved between the two scans, in
\t\twhich case the field itself also changed, or the registration failed. In both cases the
\t\tdistortion correction may be inaccurate: check the distortion correction figures. See
\t\t<code>fieldmap_rotation_deg</code>,
\t\t<code>fieldmap_displacement_mm</code> and <code>fieldmap_large_motion</code> in
\t\t<code>desc-image_qc.tsv</code>.
\t</div>
"""

INTERACTIVE_TEMPLATE = """
<script src="https://unpkg.com/vue"></script>
<script src="https://nipreps.github.io/dmriprep-viewer/dmriprepReport.umd.min.js"></script>
<link rel="stylesheet" href="https://nipreps.github.io/dmriprep-viewer/dmriprepReport.css">

<div id="app">
  <demo :report="report"></demo>
</div>

<script>
var report = REPORT
  new Vue({
    components: {
      demo: dmriprepReport
    },
    data () {
      return {
        report
      }
    }
  }).$mount('#app')

</script>
"""


class SummaryOutputSpec(TraitedSpec):
    out_report = File(exists=True, desc='HTML segment containing summary')


class SummaryInterface(SimpleInterface):
    output_spec = SummaryOutputSpec

    def _generate_segment(self):
        raise NotImplementedError()

    def _run_interface(self, runtime):
        segment = self._generate_segment()
        fname = os.path.join(runtime.cwd, 'report.html')
        with open(fname, 'w') as fobj:
            fobj.write(segment)
        self._results['out_report'] = fname
        return runtime


class SubjectSummaryInputSpec(BaseInterfaceInputSpec):
    t1w = InputMultiPath(File(exists=True), desc='T1w structural images')
    t2w = InputMultiPath(File(exists=True), desc='T2w structural images')
    subjects_dir = Directory(desc='FreeSurfer subjects directory')
    subject_id = Str(desc='Subject ID')
    session_label = Str(desc='Session ID')
    dwi_groupings = traits.Dict(desc='groupings of DWI files and their output names')
    output_spaces = traits.List(desc='Target spaces')
    templates = InputMultiObject(traits.Str, desc='Requested standard output spaces')
    acpc_anchor = Str(desc='Which template anchors AC-PC alignment, and why')
    freesurfer_status = traits.Enum('Not run', 'Partial', 'Full', desc='FreeSurfer status')
    mrtrix_version = traits.Enum(
        'stable', 'dev', usedefault=True, desc='which MRtrix3 installation was used'
    )


class SubjectSummaryOutputSpec(SummaryOutputSpec):
    # This exists to ensure that the summary is run prior to the first ReconAll
    # call, allowing a determination whether there is a pre-existing directory
    subject_id = Str(desc='FreeSurfer subject ID')


class SubjectSummary(SummaryInterface):
    input_spec = SubjectSummaryInputSpec
    output_spec = SubjectSummaryOutputSpec

    def _run_interface(self, runtime):
        if isdefined(self.inputs.subject_id):
            self._results['subject_id'] = self.inputs.subject_id
        return super()._run_interface(runtime)

    def _generate_segment(self):
        t2w_seg = ''
        if self.inputs.t2w:
            t2w_seg = f'(+ {len(self.inputs.t2w):d} T2-weighted)'

        # Add text for how the dwis are grouped. A file may be a member of
        # several outputs (virtual acquisition mode), so inputs are counted
        # uniquely.
        input_files = set()
        n_outputs = 0
        groupings = ''
        if isdefined(self.inputs.dwi_groupings):
            for output_fname, group_info in self.inputs.dwi_groupings.items():
                n_outputs += 1
                files_desc = [
                    f'\t\t\t<li>Scan group: {output_fname} '
                    f'(PE Dir {group_info["pe_dir"]})</li><ul>',
                    '\t\t\t\t<li>DWI Files: </li>',
                ]
                for dwi_file in group_info['dwi_files']:
                    files_desc.append(f'\t\t\t\t\t<li> {dwi_file} </li>')
                    input_files.add(dwi_file)
                if group_info['fieldmap'] is not None:
                    files_desc.append(f'\t\t\t\t<li>Fieldmap type: {group_info["fieldmap"]} </li>')
                files_desc.append('</ul>')
                groupings += GROUPING_TEMPLATE.format(
                    output_name=output_fname, input_files='\n'.join(files_desc)
                )

        templates = self.inputs.templates if isdefined(self.inputs.templates) else []
        if templates:
            templates_desc = ', '.join(templates)
        else:
            templates_desc = 'none (no standard space requested)'

        return SUBJECT_TEMPLATE.format(
            subject_id=self.inputs.subject_id,
            n_t1s=len(self.inputs.t1w),
            t2w=t2w_seg,
            n_dwis=len(input_files),
            n_outputs=n_outputs,
            groupings=groupings,
            output_spaces=f'ACPC, {templates_desc}',
            acpc_anchor=(
                self.inputs.acpc_anchor
                if isdefined(self.inputs.acpc_anchor)
                else 'AC-PC alignment is anchored to MNI152NLin2009cAsym.'
            ),
            mrtrix_warning=(MRTRIX_DEV_WARNING if self.inputs.mrtrix_version == 'dev' else ''),
        )


class DiffusionSummaryInputSpec(BaseInterfaceInputSpec):
    distortion_correction = traits.Str(
        desc='Susceptibility distortion correction method', mandatory=True
    )
    pe_direction = traits.Enum(
        None, 'i', 'i-', 'j', 'j-', mandatory=True, desc='Phase-encoding direction detected'
    )
    distortion_correction = traits.Str(mandatory=True, desc='Method used for SDC')
    impute_slice_threshold = traits.CFloat(desc='threshold for imputing a slice')
    hmc_transform = traits.Str(desc='transform optimized during HMC (SHORELine runs only)')
    hmc_model = traits.Str(desc='model used for hmc')
    dwi2anat_dof = traits.Enum(6, 12, desc='Degrees of freedom for coregistration')
    dwi_biascorrect = traits.Enum('n4', 'auto', 'none', desc='--dwi-biascorrect mode requested')
    dwi_biascorrect_applied = traits.Bool(desc='whether N4 actually ran for this output')
    denoise_method = traits.Str(desc='method used for image denoising')
    dwidenoise_window = traits.Either(
        traits.Int(), traits.Str(), desc='window size for dwidenoise'
    )
    gradient_correction = traits.Str(
        'none', usedefault=True, desc='Gradient nonlinearity correction applied'
    )
    output_spaces = traits.List(desc='Target spaces')
    confounds_file = File(exists=True, desc='Confounds file')
    validation_reports = InputMultiObject(File(exists=True))


class DiffusionSummary(SummaryInterface):
    input_spec = DiffusionSummaryInputSpec

    def _generate_segment(self):
        if self.inputs.pe_direction is None:
            pedir = 'MISSING - Assuming Anterior-Posterior'
        else:
            pedir = {'i': 'Left-Right', 'j': 'Anterior-Posterior'}[self.inputs.pe_direction[0]]

        if isdefined(self.inputs.confounds_file):
            with open(self.inputs.confounds_file) as cfh:
                conflist = cfh.readline().strip('\n').strip()
        else:
            conflist = ''

        validation_summaries = []
        if isdefined(self.inputs.validation_reports):
            for summary in self.inputs.validation_reports:
                with open(summary) as summary_f:
                    validation_summaries.extend(summary_f.readlines())
        validation_summary = '\n'.join(validation_summaries)

        hmc_transform_line = ''
        if isdefined(self.inputs.hmc_transform):
            hmc_transform_line = f'\t\t\t<li>HMC Transform: {self.inputs.hmc_transform}</li>\n'

        biascorrect = ''
        biascorrect_warning = ''
        if isdefined(self.inputs.dwi_biascorrect):
            biascorrect = self.inputs.dwi_biascorrect
            if biascorrect == 'auto':
                biascorrect_warning = DWI_BIASCORRECT_AUTO_WARNING
            if isdefined(self.inputs.dwi_biascorrect_applied):
                # Under `auto` the mode alone does not say whether N4 ran.
                outcome = 'applied' if self.inputs.dwi_biascorrect_applied else 'skipped'
                biascorrect = f'{biascorrect} ({outcome})'

        return DIFFUSION_TEMPLATE.format(
            dwi_biascorrect=biascorrect,
            dwi_biascorrect_warning=biascorrect_warning,
            pedir=pedir,
            sdc=self.inputs.distortion_correction,
            coregistration=self.inputs.dwi2anat_dof,
            hmc_transform_line=hmc_transform_line,
            hmc_model=self.inputs.hmc_model,
            denoise_method=self.inputs.denoise_method,
            denoise_window=self.inputs.dwidenoise_window,
            gradient_correction=self.inputs.gradient_correction,
            output_spaces='ACPC',
            confounds=re.sub(r'[\t ]+', ', ', conflist),
            impute_slice_threshold=self.inputs.impute_slice_threshold,
            validation_reports=validation_summary,
        )


class AboutSummaryInputSpec(BaseInterfaceInputSpec):
    version = Str(desc='qsiprep version')
    command = Str(desc='qsiprep command')
    # Date not included - update timestamp only if version or command changes
    mrtrix_version = traits.Enum(
        'stable', 'dev', usedefault=True, desc='which MRtrix3 installation was used'
    )
    mrtrix3_home = Str(desc='path of the MRtrix3 installation that was used')
    mrtrix3_version = Str(desc='version of the MRtrix3 installation that was used')


class AboutSummary(SummaryInterface):
    input_spec = AboutSummaryInputSpec

    def _generate_segment(self):
        mrtrix3 = self.inputs.mrtrix_version
        if isdefined(self.inputs.mrtrix3_version) and self.inputs.mrtrix3_version:
            mrtrix3 = f'{mrtrix3} {self.inputs.mrtrix3_version}'
        if isdefined(self.inputs.mrtrix3_home) and self.inputs.mrtrix3_home:
            mrtrix3 = f'{mrtrix3} ({self.inputs.mrtrix3_home})'
        else:
            mrtrix3 = f'{mrtrix3} (requested; no declared installation, resolved from PATH)'

        return ABOUT_TEMPLATE.format(
            version=self.inputs.version,
            command=self.inputs.command,
            mrtrix3=mrtrix3,
            date=time.strftime('%Y-%m-%d %H:%M:%S %z'),
        )


class TopupSummaryInputSpec(BaseInterfaceInputSpec):
    summary = Str(desc='Summary of TOPUP inputs')


class TopupSummary(SummaryInterface):
    input_spec = TopupSummaryInputSpec

    def _generate_segment(self):
        return TOPUP_TEMPLATE.format(summary=self.inputs.summary)


class InteractiveReportInputSpec(BaseInterfaceInputSpec):
    segment = Str(mandatory=True, desc='pre-rendered HTML segment to write as a reportlet')


class InteractiveReport(SummaryInterface):
    """Write a pre-rendered, self-contained HTML segment as a reportlet.

    The segment is a scoped fragment (its own inline ``<style>``/``<script>``,
    e.g. the DWI grouping widget) that nireports inlines directly into the
    report. Unlike the other summaries, the HTML is assembled by the caller (the
    grouping page is built from a rich Python object at workflow-construction
    time) and passed straight through, so it can be sunk with the standard
    :class:`~qsiprep.interfaces.bids.DerivativesDataSink` provenance.
    """

    input_spec = InteractiveReportInputSpec

    def _generate_segment(self):
        return self.inputs.segment


class GradientPlotInputSpec(BaseInterfaceInputSpec):
    orig_bvec_files = InputMultiObject(
        File(exists=True),
        mandatory=True,
        desc='the acquired bvecs, before head motion correction, in the LPS+ world frame',
    )
    orig_bval_files = InputMultiObject(
        File(exists=True), mandatory=True, desc='bvals from DWISplit'
    )
    source_files = traits.List(desc='source file for each gradient')
    source_pe_dirs = traits.Dict(
        desc='map from source file path to PhaseEncodingDirection, so the viewer '
        'can color by phase encoding as well as by source file'
    )
    final_bvec_file = File(exists=True, desc='bval file')


class GradientPlotOutputSpec(SummaryOutputSpec):
    plot_file = File(exists=True)


class GradientPlot(SummaryInterface):
    input_spec = GradientPlotInputSpec
    output_spec = GradientPlotOutputSpec

    def _run_interface(self, runtime):
        from qsiplan.metadata import B0_THRESHOLD
        from qsiplan.viz.qspace import q_points, scheme_fragment, scheme_payload

        from .. import config

        outfile = os.path.join(runtime.cwd, 'sampling_scheme.html')
        orig_bvecs = concatenate_bvecs(self.inputs.orig_bvec_files)
        bvals = concatenate_bvals(self.inputs.orig_bval_files, None)

        # One color category per source file, plus each file's phase-encoding
        # direction, so the viewer can color by either.
        if isdefined(self.inputs.source_files):
            labels, filenums = np.unique(np.array(self.inputs.source_files), return_inverse=True)
            files = [op.basename(label) for label in labels]
        else:
            labels = np.array(['dwi'])
            filenums = np.zeros(len(bvals), dtype=int)
            files = ['dwi']
        # A PE-pair average carries two source files per volume; keep the first.
        if len(filenums) == len(bvals) * 2:
            filenums = filenums[: len(bvals)]

        pe_map = self.inputs.source_pe_dirs if isdefined(self.inputs.source_pe_dirs) else {}
        file_pes = [pe_map.get(str(label)) or 'unknown' for label in labels]
        pes = list(dict.fromkeys(file_pes))

        panels = [
            {'title': 'Acquired (original b-vectors)', 'coords': q_points(bvals, orig_bvecs)}
        ]
        if isdefined(self.inputs.final_bvec_file):
            final_bvecs = concatenate_bvecs([self.inputs.final_bvec_file])
            panels.append(
                {
                    'title': 'After preprocessing (rotated b-vectors)',
                    'coords': q_points(bvals, final_bvecs),
                }
            )

        meta = [
            {'b': int(round(float(bval))), 'file': int(filenum), 'pe': file_pes[filenum]}
            for bval, filenum in zip(bvals, filenums, strict=True)
        ]
        b0_threshold = (
            B0_THRESHOLD
            if config.workflow.b0_threshold is None
            else float(config.workflow.b0_threshold)
        )
        data = scheme_payload(panels, meta, list(files), pes=pes, b0_threshold=b0_threshold)
        with open(outfile, 'w') as fobj:
            fobj.write(scheme_fragment(data))
        self._results['plot_file'] = outfile
        return runtime


def topup_selection_to_report(
    selected_indices, original_files, spec_lookup, image_source='combined DWI series'
):
    """Write a description of how the images were selected for TOPUP.

    Examples
    --------
    >>> selected_indices = [0, 15, 30, 45]
    >>> original_files = ["sub-1_dir-AP_dwi.nii.gz"] * 30 + ["sub-1_dir-PA_dwi.nii.gz"] * 30
    >>> spec_lookup = {"sub-1_dir-AP_dwi.nii.gz": "0 1 0 0.087",
    ...                "sub-1_dir-PA_dwi.nii.gz": "0 -1 0 0.087"}
    >>> print(topup_selection_to_report(selected_indices, original_files, spec_lookup))
    A total of 2 distortion groups was included in the combined dwi data. Distortion \
group '0 1 0 0.087' was represented by images 0, 15 from sub-1_dir-AP_dwi.nii.gz. \
Distortion group '0 -1 0 0.087' was represented by images 0, 15 from sub-1_dir-PA_dwi.nii.gz. "

    Or

    >>> selected_indices = [0, 15, 30, 45]
    >>> original_files = ["sub-1_dir-AP_run-1_dwi.nii.gz"] * 15 + [
    ...                   "sub-1_dir-AP_run-2_dwi.nii.gz"] * 15 + [
    ...                   "sub-1_dir-PA_dwi.nii.gz"] * 30
    >>> spec_lookup = {"sub-1_dir-AP_run-1_dwi.nii.gz": "0 1 0 0.087",
    ...                "sub-1_dir-AP_run-2_dwi.nii.gz": "0 1 0 0.087",
    ...                "sub-1_dir-PA_dwi.nii.gz": "0 -1 0 0.087"}
    >>> print(topup_selection_to_report(selected_indices, original_files, spec_lookup))
    A total of 2 distortion groups was included in the combined dwi data. Distortion \
group '0 1 0 0.087' was represented by image 0 from sub-1_dir-AP_run-1_dwi.nii.gz and \
image 0 from sub-1_dir-AP_run-2_dwi.nii.gz. Distortion group '0 -1 0 0.087' was represented \
by images 0, 15 from sub-1_dir-PA_dwi.nii.gz.

    >>> selected_indices = [0, 15, 30, 45, 60]
    >>> original_files = ["sub-1_dir-AP_run-1_dwi.nii.gz"] * 15 + [
    ...                   "sub-1_dir-AP_run-2_dwi.nii.gz"] * 15 + [
    ...                   "sub-1_dir-AP_run-3_dwi.nii.gz"] * 15 + [
    ...                   "sub-1_dir-PA_dwi.nii.gz"] * 30
    >>> spec_lookup = {"sub-1_dir-AP_run-1_dwi.nii.gz": "0 1 0 0.087",
    ...                "sub-1_dir-AP_run-2_dwi.nii.gz": "0 1 0 0.087",
    ...                "sub-1_dir-AP_run-3_dwi.nii.gz": "0 1 0 0.087",
    ...                "sub-1_dir-PA_dwi.nii.gz": "0 -1 0 0.087"}
    >>> print(topup_selection_to_report(selected_indices, original_files, spec_lookup))
    A total of 2 distortion groups was included in the combined dwi data. Distortion \
group '0 1 0 0.087' was represented by image 0 from sub-1_dir-AP_run-1_dwi.nii.gz, \
image 0 from sub-1_dir-AP_run-2_dwi.nii.gz and image 0 from sub-1_dir-AP_run-3_dwi.nii.gz. \
Distortion group '0 -1 0 0.087' was represented by images 0, 15 from sub-1_dir-PA_dwi.nii.gz.

    >>> selected_indices = [0, 15, 30, 45]
    >>> original_files = ["sub-1_dir-PA_dwi.nii.gz"] * 60
    >>> spec_lookup = {"sub-1_dir-PA_dwi.nii.gz": "0 -1 0 0.087"}
    >>> print(topup_selection_to_report(selected_indices, original_files, spec_lookup))
    A total of 1 distortion group was included in the combined dwi data. \
Distortion group '0 -1 0 0.087' was represented by images 0, 15, 30, 45 \
from sub-1_dir-PA_dwi.nii.gz.

    """
    image_indices = defaultdict(list)
    for imgnum, image in enumerate(original_files):
        image_indices[image].append(imgnum)

    # Collect the original volume number within each source image
    selected_per_image = defaultdict(list)
    for b0_index in selected_indices:
        b0_image = original_files[b0_index]
        first_index = min(image_indices[b0_image])
        within_image_index = b0_index - first_index
        selected_per_image[b0_image].append(within_image_index)

    # Collect the images and indices within each warp group
    selected_per_warp_group = defaultdict(list)
    for original_image, selection in selected_per_image.items():
        warp_group = spec_lookup[original_image]
        selected_per_warp_group[warp_group].append((original_image, selection))

    # Make the description
    num_groups = len(selected_per_warp_group)
    plural = 's' if num_groups > 1 else ''
    plural2 = 'were' if plural == 's' else 'was'
    desc = [
        f'A total of {num_groups} distortion group{plural} {plural2} included in the '
        f'{image_source} data. '
    ]
    for distortion_group, image_list in selected_per_warp_group.items():
        group_desc = [f"Distortion group '{distortion_group}' was represented by "]
        for image_name, image_indices in image_list:
            formatted_indices = ', '.join(map(str, image_indices))
            plural = 's' if len(image_indices) > 1 else ''
            group_desc += [
                f'image{plural} {formatted_indices} from {op.split(image_name)[-1]}',
                ', ',
            ]
        group_desc[-1] = '. '
        if len(image_list) > 1:
            group_desc[-3] = ' and '
        desc += group_desc

    return ''.join(desc)


class _SDCWarpPlotInputSpec(BaseInterfaceInputSpec):
    warp_file = File(exists=True, mandatory=True, desc='SDC displacement field on the ACPC grid')
    b0_ref = File(exists=True, mandatory=True, desc='ACPC b=0 reference image for the background')
    n_slices = traits.Int(3, usedefault=True, desc='slices to show per plane')
    step = traits.Int(4, usedefault=True, desc='draw an arrow every N voxels')
    title = traits.Str('SDC displacement field (ACPC space)', usedefault=True, desc='figure title')


class _SDCWarpPlotOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='SVG glyph figure of the SDC displacement field')


class SDCWarpPlot(SimpleInterface):
    """Quiver of the SDC displacement field over the ACPC b=0, like Slicer's glyphs.

    Shows how the phase-encoding direction sat relative to the ACPC output and how
    large the susceptibility displacements are (see
    :func:`qsiprep.viz.utils.plot_sdc_warp`).
    """

    input_spec = _SDCWarpPlotInputSpec
    output_spec = _SDCWarpPlotOutputSpec

    def _run_interface(self, runtime):
        self._results['out_file'] = plot_sdc_warp(
            self.inputs.warp_file,
            self.inputs.b0_ref,
            os.path.join(runtime.cwd, 'sdc_warp_glyph.svg'),
            n_slices=self.inputs.n_slices,
            step=self.inputs.step,
            title=self.inputs.title,
        )
        return runtime


class _SeriesQCInputSpec(BaseInterfaceInputSpec):
    pre_qc = File(exists=True, desc='qc file from the raw data', mandatory=True)
    t1_qc = File(exists=True, desc='qc file from preprocessed image in t1 space')
    t1_qc_postproc = File(exists=True, desc='qc file from preprocessed image in template space')
    confounds_file = File(exists=True, desc='confounds file', mandatory=True)
    t1_mask_file = File(exists=True, desc='brain mask in t1 space')
    t1_cnr_file = File(exists=True, desc='CNR file in t1 space')
    t1_fieldmap_hz_file = File(exists=True, desc='Fieldmap in Hz file in t1 space')
    t1_tsnr_file = File(exists=True, desc='b=0 temporal SNR map in t1 space')
    t1_dice_score = traits.Float()
    mni_dice_score = traits.Float()
    fieldmap_motion = InputMultiObject(
        traits.Dict(),
        desc='head movement between the DWI and each of its GRE or reverse phase-encoded '
        'fieldmaps (FieldmapMotion), over the distortion groups of the output',
    )
    grad_dev_file = File(exists=True, desc='gradient deviation tensor map in t1 space')
    gradwarp_field = File(exists=True, desc='applied gradwarp displacement field')
    gradwarp_mask_file = File(exists=True, desc='brain mask in the space of gradwarp_field')
    noise_map_file = File(
        exists=True, desc='denoiser noise map in t1 space, one volume per member series'
    )
    noise_map_meta = traits.Dict(desc='sidecar of noise_map_file')
    noise_quantity = traits.Enum(
        'sigma',
        'residual_rms',
        usedefault=True,
        desc='what the noise map holds, which names its columns',
    )
    rank_map_file = File(exists=True, desc='denoiser signal rank map in t1 space')
    rank_map_meta = traits.Dict(desc='sidecar of rank_map_file')
    rank_density_file = File(exists=True, desc='denoiser signal rank density map in t1 space')
    rank_density_meta = traits.Dict(desc='sidecar of rank_density_file')
    jacobian_weights = InputMultiObject(
        File(exists=True), desc='distinct Jacobian or LSR weight maps in t1 space'
    )
    jacobian_weight_index = traits.List(
        traits.Int(), desc='per-volume index into jacobian_weights'
    )
    jacobian_weight_deviation = traits.Float(
        desc='given when jacobian_weights is already the mean over volumes of '
        "distinct maps: the deviation of a volume's weight from it"
    )
    output_file_name = traits.File()


class _SeriesQCOutputSpec(TraitedSpec):
    series_qc_file = File(exists=True)
    qc_warnings_report = File(
        exists=True,
        desc='HTML reportlet naming QC stages DSI Studio or cs_dmri could not measure, and '
        'warning of a large head movement between a fieldmap and the DWI. Undefined '
        'when there is nothing to warn about.',
    )


class SeriesQC(SimpleInterface):
    input_spec = _SeriesQCInputSpec
    output_spec = _SeriesQCOutputSpec

    def _run_interface(self, runtime):
        image_qc = {}
        qc_warnings = []
        for qc_file, prefix, label in (
            (self.inputs.pre_qc, 'raw_', 'Raw data'),
            (self.inputs.t1_qc, 't1_', 'Resampled data'),
            (self.inputs.t1_qc_postproc, 't1post_', 'Resampled data after final denoising'),
        ):
            if not isdefined(qc_file):
                continue
            stage = _load_qc_file(qc_file, prefix=prefix)
            # The reason travels in merged_qc.csv but is not a QC measure, so it
            # goes to the HTML report rather than into image_qc.tsv.
            warning = stage.pop(prefix + QC_WARNINGS_COLUMN, None)
            if isinstance(warning, str) and warning.strip():
                qc_warnings.append((label, warning.strip()))
            image_qc.update(stage)

        motion_summary = calculate_motion_summary(self.inputs.confounds_file)
        image_qc.update(motion_summary)

        # Add in Dice scores if available
        if isdefined(self.inputs.t1_dice_score):
            image_qc['t1_dice_distance'] = [self.inputs.t1_dice_score]
        if isdefined(self.inputs.mni_dice_score):
            image_qc['mni_dice_distance'] = [self.inputs.mni_dice_score]

        warning_reports = []
        if isdefined(self.inputs.fieldmap_motion) and self.inputs.fieldmap_motion:
            # The worst of the output's fieldmaps
            groups = self.inputs.fieldmap_motion
            rotation = max(group['rotation_deg'] for group in groups)
            displacement = max(group['displacement_mm'] for group in groups)
            large_motion = any(group['large_motion'] for group in groups)
            image_qc['fieldmap_rotation_deg'] = [rotation]
            image_qc['fieldmap_displacement_mm'] = [displacement]
            image_qc['fieldmap_large_motion'] = [large_motion]
            if large_motion:
                warning_reports.append(
                    FIELDMAP_MOTION_TEMPLATE.format(rotation=rotation, displacement=displacement)
                )

        if isdefined(self.inputs.t1_mask_file):
            if isdefined(self.inputs.t1_cnr_file):
                image_qc.update(get_cnr_values(self.inputs.t1_cnr_file, self.inputs.t1_mask_file))
            if isdefined(self.inputs.t1_tsnr_file):
                image_qc.update(
                    get_tsnr_values(self.inputs.t1_tsnr_file, self.inputs.t1_mask_file)
                )
            if isdefined(self.inputs.t1_fieldmap_hz_file):
                image_qc.update(
                    get_fieldmap_values(self.inputs.t1_fieldmap_hz_file, self.inputs.t1_mask_file)
                )
            for map_name, prefix, index_key in DENOISER_MAP_QC:
                map_file = getattr(self.inputs, f'{map_name}_file')
                if not isdefined(map_file):
                    continue
                meta = getattr(self.inputs, f'{map_name}_meta')
                image_qc.update(
                    get_denoiser_map_values(
                        map_file,
                        self.inputs.t1_mask_file,
                        prefix or f'noise_{self.inputs.noise_quantity}',
                        volume_index=meta.get(index_key) if isdefined(meta) else None,
                    )
                )
            if isdefined(self.inputs.jacobian_weights):
                weight_index = self.inputs.jacobian_weight_index
                deviation = self.inputs.jacobian_weight_deviation
                image_qc.update(
                    get_jacobian_values(
                        self.inputs.jacobian_weights,
                        self.inputs.t1_mask_file,
                        weight_index=weight_index if isdefined(weight_index) else None,
                        volume_deviation=deviation if isdefined(deviation) else 0.0,
                    )
                )
            if isdefined(self.inputs.grad_dev_file):
                field = self.inputs.gradwarp_field
                field_mask = self.inputs.gradwarp_mask_file
                image_qc.update(
                    gradient_nonlinearity_qc(
                        self.inputs.grad_dev_file,
                        self.inputs.t1_mask_file,
                        gradwarp_field=field if isdefined(field) else None,
                        gradwarp_mask=field_mask if isdefined(field_mask) else None,
                    )
                )

        # Get the metadata
        output_file = self.inputs.output_file_name
        image_qc['file_name'] = output_file
        bids_info = get_bids_params(output_file)
        image_qc.update(bids_info)
        output = op.join(runtime.cwd, 'dwi_qc.tsv')
        # n/a is the BIDS spelling of a missing value in a TSV.
        pd.DataFrame(image_qc).to_csv(output, sep='\t', index=False, na_rep='n/a')
        self._results['series_qc_file'] = output

        if qc_warnings:
            items = '\n'.join(
                f'\t\t\t<li>{html.escape(label)}: {html.escape(message)}</li>'
                for label, message in qc_warnings
            )
            warning_reports.append(QC_WARNINGS_TEMPLATE.format(items=items))

        if warning_reports:
            report = op.join(runtime.cwd, 'qc_warnings.html')
            with open(report, 'w') as fobj:
                fobj.write('\n'.join(warning_reports))
            self._results['qc_warnings_report'] = report

        return runtime


def _load_qc_file(fname, prefix=''):
    qc_data = pd.read_csv(fname).to_dict(orient='records')[0]
    renamed = {prefix + key: value for key, value in qc_data.items()}
    return renamed


def get_fieldmap_values(fieldmap_image, brain_mask):
    """Parcellate field map and get summary values for each parcel.

    Parameters
    ----------
    fieldmap_image : str
        Path to the field map image.
    brain_mask : str
        Path to the brain mask image.

    Returns
    -------
    freqs : dict
        Dictionary of field map values for each parcel.
    """
    fieldmap_img = nb.load(fieldmap_image)
    mask_img = nb.load(brain_mask)

    freqs = {}
    strategies = ['median', 'minimum', 'maximum', 'mean', 'standard_deviation']
    for strategy in strategies:
        masker = NiftiLabelsMasker(mask_img, strategy=strategy, resampling_target='data')
        hz_values = masker.fit_transform(fieldmap_img).flatten()
        freqs[f'fieldmap_hz_{strategy}'] = hz_values
    return freqs


#: The denoiser maps SeriesQC summarizes: input name, column prefix (the noise map's
#: names its quantity) and the sidecar key giving each output volume's map volume
DENOISER_MAP_QC = (
    ('noise_map', None, 'NoiseMapIndex'),
    ('rank_map', 'rank', 'RankMapIndex'),
    ('rank_density', 'rank_density', 'RankDensityMapIndex'),
)


def _weighted_quantiles(values, weights, quantiles):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    positions = np.searchsorted(cumulative, np.asarray(quantiles) * cumulative[-1])
    return values[order][np.minimum(positions, values.size - 1)]


def get_denoiser_map_values(map_file, brain_mask, prefix, volume_index=None):
    """Summarize a denoiser map inside the brain mask, as ``image_qc.tsv`` columns.

    Parameters
    ----------
    map_file : str
        A noise, rank or rank density map on the output grid, one volume per
        member series.
    brain_mask : str
        A brain mask of the output.
    prefix : str
        The column prefix.
    volume_index : list of int or None, optional
        The map volume describing each output volume (the sidecar's
        ``NoiseMapIndex`` and its kin). Each map volume then counts once per output
        volume it describes, so a short series weighs less than a long one. Without
        it every map volume counts once.

    Returns
    -------
    dict
        See :func:`summarize_in_mask`.
    """
    map_img = nb.load(map_file)
    data = np.asanyarray(map_img.dataobj, dtype=np.float64)
    return summarize_in_mask(data, map_img.affine, brain_mask, prefix, volume_index=volume_index)


def get_tsnr_values(tsnr_image, brain_mask):
    """Summarize the b=0 temporal SNR map inside the brain mask, as ``image_qc.tsv`` columns.

    :class:`~qsiprep.interfaces.tsnr.DWITSNR` writes 0 where it has no estimate
    (no variance across the b=0 volumes, or fewer than two of them), so those
    voxels are left out, as they are from the sidecar's ``MedianTSNR``.

    Returns
    -------
    dict
        The ``b0_tsnr`` summaries of :func:`summarize_in_mask`; empty when the map
        has no estimate in the brain.
    """
    tsnr_img = nb.load(tsnr_image)
    data = np.asanyarray(tsnr_img.dataobj, dtype=np.float64)
    data[data == 0] = np.nan
    return summarize_in_mask(data, tsnr_img.affine, brain_mask, 'b0_tsnr')


def get_jacobian_values(weight_images, brain_mask, weight_index=None, volume_deviation=0.0):
    """Summarize the applied Jacobian or LSR weights inside the brain mask.

    Distinct maps (one per volume with eddy-current correction) are first averaged
    over volumes, as the default ``desc-jacobian`` derivative is, so the columns do
    not depend on ``--write-jacobian-4d``.

    Parameters
    ----------
    weight_images : list of str
        The distinct weight maps on the output grid.
    brain_mask : str
        A brain mask of the output.
    weight_index : list of int or None, optional
        The map applied to each output volume.
    volume_deviation : float, optional
        The deviation to report for a single map, when that map is already the
        mean over volumes of distinct maps.

    Returns
    -------
    dict
        The ``jacobian_weight`` summaries of :func:`summarize_in_mask`, and
        ``jacobian_weight_volume_deviation``: the 99th percentile over voxels of the
        largest relative difference between a volume's own weight and the mean,
        0 when every volume shares one map.
    """
    images = [nb.load(path) for path in weight_images]
    if len(images) == 1:
        data = np.asanyarray(images[0].dataobj, dtype=np.float64)
        deviation = volume_deviation
    else:
        data, deviation = volume_mean(images, list(weight_index or []))
    values = summarize_in_mask(data, images[0].affine, brain_mask, 'jacobian_weight')
    values['jacobian_weight_volume_deviation'] = [deviation]
    return values


def summarize_in_mask(data, affine, brain_mask, prefix, volume_index=None):
    """Summarize a 3D or 4D map inside a brain mask, as ``image_qc.tsv`` columns.

    Parameters
    ----------
    data : numpy.ndarray
        The map.
    affine : numpy.ndarray
        Its voxel-to-world affine.
    brain_mask : str
        A brain mask, resampled to the map's grid if needed.
    prefix : str
        The column prefix.
    volume_index : list of int or None, optional
        For a 4D map, the map volume of each output volume; each map volume counts
        once per entry. Without it every map volume counts once.

    Returns
    -------
    dict
        The ``_median``, ``_mean``, ``_standard_deviation``, ``_p05`` and ``_p95``
        of the map over the brain voxels of every volume. Empty when no brain
        voxel has a finite value.
    """
    if data.ndim == 3:
        data = data[..., np.newaxis]
    mask = _mask_on_grid(brain_mask, data.shape[:3], affine)

    if volume_index is None:
        volume_weights = np.ones(data.shape[3])
    else:
        volume_weights = np.bincount(volume_index, minlength=data.shape[3])[: data.shape[3]]

    in_mask = data[mask]
    weights = np.broadcast_to(volume_weights.astype(np.float64), in_mask.shape)
    keep = np.isfinite(in_mask) & (weights > 0)
    values, weights = in_mask[keep], weights[keep]
    if values.size == 0:
        return {}

    mean = np.average(values, weights=weights)
    p05, median, p95 = _weighted_quantiles(values, weights, [0.05, 0.5, 0.95])
    return {
        f'{prefix}_median': [float(median)],
        f'{prefix}_mean': [float(mean)],
        f'{prefix}_standard_deviation': [
            float(np.sqrt(np.average((values - mean) ** 2, weights=weights)))
        ],
        f'{prefix}_p05': [float(p05)],
        f'{prefix}_p95': [float(p95)],
    }


def get_cnr_values(cnr_image, brain_mask):
    cnr_img = nb.load(cnr_image)
    mask_img = nb.load(brain_mask)

    # Determine which CNRs we's getting
    num_cnrs = 1 if cnr_img.ndim == 3 else cnr_img.shape[3]
    if num_cnrs == 1:
        cnr_labels = ['CNR']
    else:
        cnr_labels = ['CNR%d' % value for value in range(num_cnrs)]

    cnrs = {}
    strategies = ['mean', 'median', 'standard_deviation']
    for strategy in strategies:
        masker = NiftiLabelsMasker(mask_img, strategy=strategy, resampling_target='data')
        cnr_values = masker.fit_transform(cnr_img).flatten()
        for cnr_name, cnr_value in zip(cnr_labels, cnr_values, strict=False):
            cnrs[cnr_name + '_' + strategy] = cnr_value

    return cnrs


def motion_derivatives(translations, rotations, framewise_disp, original_files):
    def padded_diff(data):
        out = np.zeros_like(data)
        out[1:] = np.diff(data, axis=0)
        return out

    drotations = padded_diff(rotations)
    dtranslations = padded_diff(translations)

    # We don't want the relative values across the boundaries of runs.
    # Determine which values should be ignored
    file_labels, _ = pd.factorize(original_files)
    new_files = padded_diff(file_labels)

    def file_masked(data):
        masked_data = data.copy()
        masked_data[new_files > 0] = 0
        return masked_data

    framewise_disp = file_masked(framewise_disp)
    return {
        'mean_fd': [framewise_disp.mean()],
        'max_fd': [framewise_disp.max()],
        'max_rotation': [file_masked(np.abs(rotations)).max()],
        'max_translation': [file_masked(np.abs(translations)).max()],
        'max_rel_rotation': [file_masked(np.abs(drotations)).max()],
        'max_rel_translation': [file_masked(np.abs(dtranslations)).max()],
    }


def calculate_motion_summary(confounds_tsv):
    if not isdefined(confounds_tsv) or confounds_tsv is None:
        return {
            'mean_fd': [np.nan],
            'max_fd': [np.nan],
            'max_rotation': [np.nan],
            'max_translation': [np.nan],
            'max_rel_rotation': [np.nan],
            'max_rel_translation': [np.nan],
        }
    # Single-unit confounds are tab-separated (.tsv); the distortion-group merge
    # feeds MergeDWIs' comma-separated merged confounds (.csv).
    sep = ',' if str(confounds_tsv).endswith('.csv') else '\t'
    df = pd.read_csv(confounds_tsv, delimiter=sep)

    # the default case where each output image comes from one input image
    if 'trans_x' in df.columns:
        translations = df[['trans_x', 'trans_y', 'trans_z']].values
        rotations = df[['rot_x', 'rot_y', 'rot_z']].values
        return motion_derivatives(
            translations, rotations, df['framewise_displacement'], df['original_file']
        )

    # If there was a PE Pair averaging, get motion from both
    motion1 = motion_derivatives(
        df[['trans_x_1', 'trans_y_1', 'trans_z_1']].values,
        df[['rot_x_1', 'rot_y_1', 'rot_z_1']].values,
        df['framewise_displacement_1'],
        df['original_file_1'],
    )

    motion2 = motion_derivatives(
        df[['trans_x_2', 'trans_y_2', 'trans_z_2']].values,
        df[['rot_x_2', 'rot_y_2', 'rot_z_2']].values,
        df['framewise_displacement_2'],
        df['original_file_2'],
    )

    # Combine the FDs from both PE directions
    # both_fd = np.column_stack([m1, m2])
    # framewise_disp = both_fd[np.nanargmax(np.abs(both_fd), axis=1)]
    def compare_series(key_name, comparator):
        m1 = motion1[key_name][0]
        m2 = motion2[key_name][0]
        return [comparator(m1, m2)]

    return {
        'mean_fd': compare_series('mean_fd', lambda a, b: (a + b) / 2),
        'max_fd': compare_series('max_fd', max),
        'max_rotation': compare_series('max_rotation', max),
        'max_translation': compare_series('max_translation', max),
        'max_rel_rotation': compare_series('max_rel_rotation', max),
        'max_rel_translation': compare_series('max_rel_translation', max),
    }
