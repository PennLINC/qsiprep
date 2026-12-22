# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Changes made to parse QSIPrep cli arguments
#
# Copyright The NiPreps Developers <nipreps@gmail.com>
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
"""Parser."""

import sys

from qsiplan import (
    ANAT_REFERENCE_CHOICES,
    FIELDMAPLESS_METHOD_CHOICES,
    fieldmapless_combination_error,
)

from .. import config
from ..utils.gpu import GPU_ALIASES, GPU_TASKS
from ..utils.misc import load_denoise_config, load_shoreline_config


def _build_parser(**kwargs):
    """Build parser object.

    kwargs are passed to argparse.ArgumentParser (mainly useful for debugging).
    """
    from argparse import (
        SUPPRESS,
        Action,
        ArgumentDefaultsHelpFormatter,
        ArgumentParser,
        BooleanOptionalAction,
    )
    from functools import partial
    from pathlib import Path

    from packaging.version import Version

    from .version import check_latest, is_flagged

    # Deprecated options: {option string: (version it is removed in, what happens instead)}
    deprecations = {}

    # Deprecated flags that enable their replacement automatically:
    # {option string: (replacement option, its namespace attribute, the value it is set to)}
    forwarded_deprecations = {}

    def _warn_deprecated(option_string):
        removed_in, detail = deprecations[option_string]
        print(
            f'{option_string} has been deprecated and will be removed in {removed_in}. {detail}',
            file=sys.stderr,
        )

    class DeprecatedForwardAction(Action):
        """Warn about a deprecated flag, and record that its replacement must be enabled.

        The replacement is applied after the whole command line has been read, so the
        outcome does not depend on the order the options were given in.
        """

        def __init__(self, option_strings, dest, nargs=0, **kwargs):
            super().__init__(option_strings, dest, nargs=nargs, **kwargs)

        def __call__(self, parser, namespace, values, option_string=None):
            option_string = option_string or self.option_strings[0]
            _warn_deprecated(option_string)
            pending = getattr(namespace, '_forwarded_deprecations', [])
            namespace._forwarded_deprecations = [*pending, option_string]

    class DeprecationForwardingParser(ArgumentParser):
        """Argument parser that enables the replacements for any deprecated options given."""

        def parse_known_args(self, args=None, namespace=None):
            namespace, extras = super().parse_known_args(args, namespace)

            for option_string in getattr(namespace, '_forwarded_deprecations', []):
                replacement, dest, value = forwarded_deprecations[option_string]
                current = getattr(namespace, dest)
                if current not in (self.get_default(dest), value):
                    self.error(
                        f'{option_string} enables `{replacement} {value}`, which conflicts '
                        f'with the requested `{replacement} {current}`.'
                    )
                setattr(namespace, dest, value)
            if hasattr(namespace, '_forwarded_deprecations'):
                del namespace._forwarded_deprecations

            # The method axes (--hmc-method/--sdc-method), normalized after the
            # whole command line has been read.
            if namespace.hmc_method is None:
                namespace.hmc_method = 'eddy'
            if namespace.shoreline_config is not None and namespace.hmc_method != 'shoreline':
                self.error('--shoreline-config requires --hmc-method shoreline')
            # SHORELine settings come from --shoreline-config (or the shipped
            # defaults). Config and the workflow builders read only these resolved
            # values, which stay None for the other methods.
            namespace.shoreline_model = None
            namespace.shoreline_iters = None
            namespace.hmc_transform = None
            if namespace.hmc_method == 'shoreline':
                try:
                    shoreline = load_shoreline_config(namespace.shoreline_config)
                except ValueError as err:
                    self.error(str(err))
                namespace.shoreline_model = shoreline['model']
                namespace.shoreline_iters = shoreline['iters']
                namespace.hmc_transform = shoreline['transform']
                print(
                    'SHORELine (--hmc-method shoreline) is scheduled for removal '
                    'in a future major release; eddy and tortoise are the '
                    'supported methods.',
                    file=sys.stderr,
                )

            if namespace.denoise_config is not None:
                if namespace.denoise_method not in ('dwidenoise2', 'svht'):
                    self.error('--denoise-config requires --denoise-method dwidenoise2 or svht')
                # Load the file here so that a bad setting fails before any workflow is
                # built. The workflow builder loads it again from the stored path.
                try:
                    load_denoise_config(namespace.denoise_config, namespace.denoise_method)
                except ValueError as err:
                    self.error(str(err))

            if namespace.sdc_method in (None, 'auto'):
                namespace.sdc_method = 'topup' if namespace.hmc_method == 'eddy' else 'drbuddi'
            elif namespace.hmc_method != 'eddy' and 'topup' in namespace.sdc_method:
                self.error(
                    f'--sdc-method {namespace.sdc_method} requires --hmc-method eddy: '
                    'SHORELine and TORTOISE correct PEPOLAR units with DRBUDDI'
                )
            if 'gre-sdc-after-eddy' in (namespace.force or []):
                if namespace.hmc_method != 'eddy':
                    self.error('--force gre-sdc-after-eddy requires --hmc-method eddy')
                print(
                    '--force gre-sdc-after-eddy restores applying a GRE fieldmap after eddy '
                    'for comparison, and is scheduled for removal in a future release.',
                    file=sys.stderr,
                )

            # --force values land on their own boolean attributes so config
            # (and qsiplan's policy bridge) can read them by name.
            namespace.force_sdc_anat_reference = 'sdc-anat-reference' in (namespace.force or [])
            namespace.force_nocsf_synthstrip = 'no-csf-synthstrip' in (namespace.force or [])
            namespace.two_pass_sdc = 'one-pass-sdc' not in (namespace.force or [])
            namespace.force_t2w_based_dwiref = 't2w-based-dwiref' in (namespace.force or [])
            if namespace.force_t2w_based_dwiref:
                ignored = set(namespace.ignore or [])
                if ignored & {'t2w', 'sdc'}:
                    self.error(
                        '--force t2w-based-dwiref needs DRBUDDI to use a T2w: it cannot '
                        'be combined with --ignore ' + ' '.join(sorted(ignored & {'t2w', 'sdc'}))
                    )
                if namespace.sdc_method == 'topup':
                    self.error(
                        '--force t2w-based-dwiref needs DRBUDDI, and --sdc-method is topup '
                        '(the default with --hmc-method eddy): use --sdc-method '
                        'topup+drbuddi, or --hmc-method tortoise or shoreline'
                    )
                if namespace.anat_modality == 'none':
                    self.error(
                        '--force t2w-based-dwiref needs the anatomical workflow, which '
                        'prepares the T2w DRBUDDI uses: it cannot be combined with '
                        '--anat-modality none'
                    )
            if namespace.force_sdc_anat_reference and namespace.sdc_anat_reference == 'none':
                self.error(
                    '--force sdc-anat-reference requires an anatomical SDC '
                    'reference to force: pass --sdc-anat-reference {synb0,invt1w,t2w}'
                )
            invalid = fieldmapless_combination_error(
                namespace.sdc_fieldmapless_method, namespace.sdc_anat_reference
            )
            if invalid:
                self.error(invalid)
            if (
                namespace.sdc_anat_reference in ('synb0', 'invt1w')
                and namespace.anat_modality != 'T1w'
            ):
                self.error(
                    f'--sdc-anat-reference {namespace.sdc_anat_reference} requires '
                    '--anat-modality T1w: the reference image is derived from the '
                    'preprocessed T1w. Pass --sdc-anat-reference none to leave DWI '
                    'series without a fieldmap uncorrected.'
                )

            return namespace, extras

    class OutputSpacesAction(Action):
        """Parse and validate --output-spaces at parse time, storing canonical tokens."""

        def __call__(self, parser, namespace, values, option_string=None):
            from qsiprep.utils.spaces import OutputSpacesError, parse_space_token

            specs = []
            for token in values:
                try:
                    specs.extend(parse_space_token(token))
                except OutputSpacesError as exc:
                    parser.error(str(exc))

            existing = getattr(namespace, self.dest, None) or []
            setattr(namespace, self.dest, [*existing, *[str(s) for s in specs]])

    class DerivativesAction(Action):
        """Collect ``--derivatives`` entries as ``{name: path}``.

        Each entry is ``name=path``, or a bare path, which is named after its folder.
        """

        def __call__(self, parser, namespace, values, option_string=None):
            datasets = dict(getattr(namespace, self.dest, None) or {})
            for value in values:
                name, sep, location = value.partition('=')
                if not sep:
                    location = value
                    name = Path(value).name
                path = Path(location)
                if not name or not path.is_dir():
                    parser.error(f'{option_string}: not a directory: <{location}>.')
                if name in datasets:
                    parser.error(f'{option_string}: duplicate derivatives name "{name}".')
                datasets[name] = path.absolute()
            setattr(namespace, self.dest, datasets)

    def _path_exists(path, parser):
        """Ensure a given path exists."""
        if path is None or not Path(path).exists():
            raise parser.error(f'Path does not exist: <{path}>.')
        return Path(path).absolute()

    def _is_file(path, parser):
        """Ensure a given path exists and it is a file."""
        path = _path_exists(path, parser)
        if not path.is_file():
            raise parser.error(f'Path should point to a file (or symlink of file): <{path}>.')
        return path

    def _min_one(value, parser):
        """Ensure an argument is not lower than 1."""
        value = int(value)
        if value < 1:
            raise parser.error("Argument can't be less than one.")
        return value

    def _iters_at_least_two(value, parser):
        """Ensure the dwiref construction iteration count is usable.

        Only the linear template branch clamps the count; the default nonlinear
        branch hands it straight to antsMultivariateTemplateConstruction2.
        """
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            raise parser.error(f'--dwiref-construction-iters must be an integer, not {value!r}')
        if parsed < 2:
            raise parser.error(
                f'--dwiref-construction-iters must be at least 2; got {parsed}. '
                'Use --dwiref-definition to turn the dwiref template off, not the '
                'iteration count.'
            )
        return parsed

    def _int_or_auto(value, parser):
        """Ensure an argument is an odd integer >= 3 or 'auto'."""
        if value.lower() == 'auto':
            return 'auto'
        try:
            value = int(value)
        except ValueError as exc:
            raise parser.error('Argument must be an integer or "auto".') from exc

        if value < 3:
            raise parser.error('Argument must be an odd integer >= 3.')

        if value % 2 == 0:
            raise parser.error('Argument must be an odd integer >= 3.')

        return value

    def _to_gb(value):
        scale = {'G': 1, 'T': 10**3, 'M': 1e-3, 'K': 1e-6, 'B': 1e-9}
        digits = ''.join([c for c in value if c.isdigit()])
        units = value[len(digits) :] or 'M'
        return int(digits) * scale[units[0]]

    def _drop_sub(value):
        return value[4:] if value.startswith('sub-') else value

    def _drop_ses(value):
        return value[4:] if value.startswith('ses-') else value

    def _process_value(value):
        import bids

        if value is None:
            return bids.layout.Query.NONE
        elif value == '*':
            return bids.layout.Query.ANY
        else:
            return value

    def _filter_pybids_none_any(dct):
        d = {}
        for k, v in dct.items():
            if isinstance(v, list):
                d[k] = [_process_value(val) for val in v]
            else:
                d[k] = _process_value(v)
        return d

    def _bids_filter(value, parser):
        from json import JSONDecodeError, loads

        if value:
            if Path(value).exists():
                try:
                    return loads(Path(value).read_text(), object_hook=_filter_pybids_none_any)
                except JSONDecodeError as e:
                    raise parser.error(f'JSON syntax error in: <{value}>.') from e
            else:
                raise parser.error(f'Path does not exist: <{value}>.')

    verstr = f'QSIPrep v{config.environment.version}'

    parser = DeprecationForwardingParser(
        description=f'{verstr}: q-Space Image Preprocessing workflows',
        formatter_class=ArgumentDefaultsHelpFormatter,
        add_help=False,
        **kwargs,
    )
    PathExists = partial(_path_exists, parser=parser)
    IsFile = partial(_is_file, parser=parser)
    PositiveInt = partial(_min_one, parser=parser)
    IntOrAuto = partial(_int_or_auto, parser=parser)
    IterCount = partial(_iters_at_least_two, parser=parser)
    BIDSFilter = partial(_bids_filter, parser=parser)

    g_required = parser.add_argument_group(
        'Required arguments',
        description=(
            'Every QSIPrep run needs these three positional arguments, which follow the BIDS '
            'App convention.'
        ),
    )
    g_required.add_argument(
        'bids_dir',
        action='store',
        type=PathExists,
        help=(
            'The root folder of a valid BIDS dataset. The sub-<label> directories '
            'should be found at the top level of this folder.'
        ),
    )
    g_required.add_argument(
        'output_dir',
        action='store',
        type=Path,
        help='The output path for preprocessed derivatives and visual reports.',
    )
    g_required.add_argument(
        'analysis_level',
        choices=['participant'],
        help='Processing stage to run. Only "participant" is supported by QSIPrep.',
    )

    g_spaces = parser.add_argument_group(
        'Output spaces',
        description='Where the preprocessed DWI is written, and which templates get transforms.',
    )
    g_spaces.add_argument(
        '--output-spaces',
        nargs='+',
        action=OutputSpacesAction,
        default=None,
        metavar='SPACE',
        help=(
            'Spaces to write outputs to, space delimited. Defaults to '
            '"acpc:res-nativemin MNI152NLin2009cAsym". '
            'The preprocessed DWI is resampled into the DWI spaces: "acpc" (the AC-PC '
            'aligned anatomical frame, the only one QSIRecon reads), "anat" (the '
            'anatomical frame before AC-PC alignment) and "dwiref" (the DWI reference '
            'frame --dwiref-definition chose, named space-distortiongroup, '
            'space-session or space-subject). At least one DWI space is required. '
            'On a DWI space, the resolution is a physical size with an "mm" suffix '
            '("res-2mm", "res-1p5mm", or anisotropic "res-1p5x1p5x3mm"), "res-nativemin" '
            '(the default) or "res-nativemax", which take the smallest or largest voxel '
            'dimension of the runs that make up each output (a 3x4x5 mm input gives '
            '3x3x3 mm for nativemin and 5x5x5 mm for nativemax), or "res-native", the '
            "runs' own voxel size, which may be anisotropic. QSIRecon rejects anisotropic "
            'input. "res-native" needs every run of an output to have the same voxel '
            'size; nativemin and nativemax take the extreme dimension across the runs. '
            'On a template space, the resolution is a TemplateFlow resolution label '
            '("res-1", "res-2"), which selects the grid the template is fetched on; a '
            'template may be listed at several labels ("MNI152NLin2009cAsym:res-1:res-2"). '
            'Physical "mm" sizes are not implemented for template spaces. '
            'Listing a DWI space more than once writes the preprocessed DWI at each '
            'resolution. Template spaces produce transforms and anatomical derivatives; '
            'DWI is never resampled into them. Templates with cohorts accept '
            '"cohort-auto" to pick one from the participant\'s age, as in '
            '"MNIInfant:cohort-auto".'
        ),
    )

    g_bids = parser.add_argument_group(
        'Input data and BIDS filtering',
        description='Select which subjects, sessions and files are read from the input dataset.',
    )
    g_bids.add_argument(
        '--participant-label',
        action='store',
        nargs='+',
        type=_drop_sub,
        metavar='LABEL',
        help=(
            'A space-delimited list of one or more participant identifiers. The "sub-" '
            'prefix may be omitted.'
        ),
    )
    g_bids.add_argument(
        '--session-label',
        action='store',
        nargs='+',
        type=_drop_ses,
        default=None,
        metavar='LABEL',
        help=(
            'A space-delimited list of one or more session identifiers. The "ses-" '
            'prefix may be omitted.'
        ),
    )
    g_bids.add_argument(
        '--bids-filter-file',
        dest='bids_filters',
        action='store',
        type=BIDSFilter,
        metavar='FILE',
        help=(
            'A JSON file describing custom BIDS input filters using PyBIDS. For further '
            'details, see https://fmriprep.org/en/stable/faq.html'
            '#how-do-i-select-only-certain-files-to-be-input-to-fmriprep'
        ),
    )
    g_bids.add_argument(
        '--bids-database-dir',
        metavar='PATH',
        type=Path,
        help=(
            'Path to a PyBIDS database directory, for faster indexing. This is '
            'especially useful for large datasets. The directory is created if it does not '
            'already exist.'
        ),
    )
    g_bids.add_argument(
        '--derivatives',
        action=DerivativesAction,
        nargs='+',
        metavar='[NAME=]PATH',
        help=(
            'One or more derivatives datasets with precomputed results to reuse, each as '
            'NAME=PATH or a bare PATH (named after its folder). QSIPrep reuses an '
            'anatomical reference from sMRIPrep, or from the anatomical stage of '
            'fMRIPrep: the preprocessed T1w, its brain mask, and its transforms to '
            'template spaces. Bias correction, skull stripping, and the registrations to '
            'the templates the derivatives already cover are then skipped. Only used with '
            '--anat-modality T1w.'
        ),
    )
    g_bids.add_argument(
        '--skip-bids-validation',
        action='store_true',
        default=False,
        help='Assume the input dataset is BIDS-compliant and skip validation.',
    )

    g_scope = parser.add_argument_group(
        'Workflow scope',
        description=(
            'Run only part of the workflow, or turn individual corrections on and off. '
            '--ignore disables processing that the input data would otherwise trigger; '
            '--force enables processing that the input metadata would otherwise skip.'
        ),
    )
    g_scope.add_argument(
        '--boilerplate-only',
        '--boilerplate',
        action='store_true',
        default=False,
        help='Generate the boilerplate methods text and exit without running the workflow.',
    )
    g_scope.add_argument(
        '--reports-only',
        action='store_true',
        default=False,
        help=(
            "Only generate reports; don't run the workflows. This reruns report "
            'aggregation only, not reportlet generation for individual nodes.'
        ),
    )
    g_scope.add_argument(
        '--ignore',
        required=False,
        action='store',
        nargs='+',
        default=[],
        choices=[
            'fieldmaps',
            'pepolar-dwis',
            't2w',
            'phase',
            'sdc',
            'shims',
            'fov',
            'gradwarp',
            'jacobian',
        ],
        help=(
            'Ignore selected aspects of the input dataset to disable the corresponding '
            'parts of the workflow (a space-delimited list). '
            '"fieldmaps" skips the fmap/ directory, but reverse phase-encoded DWI runs '
            'still drive susceptibility distortion correction. '
            '"pepolar-dwis" stops pairing DWI series with each other to estimate a '
            'PEPOLAR fieldmap (curated or inferred); those series are still processed, '
            'corrected by a fieldmap they are linked to, a fieldmap-less method, or not '
            'at all. '
            '"t2w" drops T2w images from the workflow entirely, including T2w-based '
            'susceptibility distortion correction. '
            '"phase" ignores phase images, so DWI series are denoised as magnitude-only '
            'data. '
            '"sdc" disables susceptibility distortion correction entirely (fieldmaps, '
            'reverse phase-encoded runs, and fieldmap-less methods are all switched '
            'off). '
            '"shims" treats all ShimSetting values as compatible when grouping series. '
            '"fov" concatenates series with differently-oriented fields of view anyway, '
            "voxel for voxel without resampling, under the first series' affine, in "
            'which case distortion corrections will be misapplied. '
            '"gradwarp" disables gradient nonlinearity correction entirely, including '
            'the voxelwise gradient deviation map. '
            '"jacobian" disables the Jacobian intensity modulation QSIPrep itself applies '
            'for gradient-nonlinearity, susceptibility and eddy-current distortion '
            "corrections. It does not affect FSL eddy's internal modulation, which "
            'eddy applies whenever its resampling method is "jac" (the default; see '
            '--eddy-config).'
        ),
    )
    g_scope.add_argument(
        '--force',
        required=False,
        action='extend',
        nargs='+',
        default=[],
        choices=[
            'gradwarp1D',
            'gradwarp3D',
            'sdc-anat-reference',
            'one-pass-sdc',
            'gre-sdc-after-eddy',
            'no-csf-synthstrip',
            't2w-based-dwiref',
        ],
        help=(
            'Force selected corrections on, overriding what the input metadata implies '
            '(a space-delimited list). '
            '"gradwarp3D" applies the full 3D gradient nonlinearity correction, and '
            '"gradwarp1D" the through-plane component of it only, to every DWI run '
            'regardless of the ImageType field, for data whose DIS2D/DIS3D tags are '
            'absent or untrustworthy. The two are mutually exclusive, and either '
            'requires --gradient-file. '
            '"sdc-anat-reference" escalates --sdc-anat-reference from a fallback to an '
            'override, so that the selected anatomical reference replaces fieldmap '
            'application for every DWI series. It requires an --sdc-anat-reference '
            'other than "none". '
            '"one-pass-sdc" drops the second pass of the registration-based '
            'susceptibility distortion corrections: SynB0 + TOPUP otherwise synthesizes '
            'the SynB0 again from the b=0 unwarped by the first field and runs TOPUP '
            'again, with every head motion method, and a GRE fieldmap is otherwise '
            'registered to the b=0 a second time, against the b=0 its first-pass field '
            'unwarped. '
            '"gre-sdc-after-eddy" applies a GRE fieldmap after eddy, as QSIPrep used to, '
            'instead of handing it to eddy (--field), for comparing the two on real data. '
            'It requires --hmc-method eddy, is deprecated, and will be removed in a '
            'future release. '
            '"no-csf-synthstrip" restricts the nonlinear registration to the template '
            'with a SynthStrip --no-csf brain mask, which excludes CSF and dura at the '
            'brain border, for brains (e.g. with atrophy) where the default mask is '
            'looser than the template mask. Saved brain masks are unaffected. '
            '"t2w-based-dwiref" places each DWI group by the T2w wherever DRBUDDI '
            "includes a T2w in its correction: the T2w, as DRBUDDI's rigid registration "
            'placed it on the corrected b=0, rather than the b=0 itself, is what the '
            'subject template and the registration to the anatomical are estimated from, '
            'and DRBUDDI always runs its multistart search for that rigid. Runs of one '
            'subject then align through a single T2w rather than through b=0s whose '
            'contrast and shading can differ between sessions. Saved images and reports '
            'still show the b=0s. Groups without a T2w in DRBUDDI are placed by their '
            'b=0 (with a warning). It needs DRBUDDI, a T2w and the anatomical '
            'workflow, so it cannot be combined with --ignore t2w, --ignore sdc, '
            '--sdc-method topup or --anat-modality none.'
        ),
    )

    g_anat = parser.add_argument_group(
        'Anatomical processing',
        description=(
            "Processing of the T1w/T2w images that define the subject's anatomical space."
        ),
    )
    g_anat.add_argument(
        '--anat-modality',
        choices=['T1w', 'T2w', 'none'],
        default='T1w',
        help=(
            'Modality to use as the anatomical reference. Images of this contrast are '
            'skull-stripped and segmented for use in the visual reports.'
        ),
    )
    g_anat.add_argument(
        '--infant',
        action='store_true',
        help=(
            'Configure the pipelines to process infant brains. This appends '
            '`MNIInfant:cohort-auto` to `--output-spaces` (unless an MNIInfant entry is '
            "already present), and the cohort is selected from the participant's age."
        ),
    )
    g_anat.add_argument(
        '--subject-anatomical-reference',
        choices=['first-lex', 'unbiased', 'sessionwise'],
        default='first-lex',
        help=(
            'How to define the subject-specific anatomical space. '
            '"sessionwise" produces one anatomical space per session. The others '
            'combine anatomical data across sessions to define a single anatomical '
            'space per subject.'
        ),
    )
    g_anat.add_argument(
        '--anat-biascorrect',
        action='store',
        choices=['n4', 'auto', 'none'],
        default='n4',
        help=(
            'Whether to run N4 bias field correction on ANATOMICAL images. '
            'Note this is separate from --dwi-biascorrect, which only governs '
            'the DWIs. '
            '"n4" (default) always runs it; scanner-side intensity normalization '
            '(e.g. Siemens NORM) does not necessarily remove the need for it. '
            '"none" never runs it. '
            '"auto" skips it when the ImageType or ImageTypeText metadata contains '
            '"NORM", which is how Siemens and others flag console-applied normalization.'
        ),
    )

    g_dwi = parser.add_argument_group(
        'DWI preprocessing',
        description=(
            'Per-series denoising, Gibbs-ringing removal and intensity correction, applied before '
            'head motion correction.'
        ),
    )
    g_dwi.add_argument(
        '--b0-threshold',
        action='store',
        type=int,
        default=100,
        metavar='N',
        help=(
            'Any value in the .bval file below this threshold is treated as a b=0 '
            'image. Note that setting it too high degrades the preprocessing.'
        ),
    )
    g_dwi.add_argument(
        '--denoise-method',
        action='store',
        choices=['dwidenoise', 'dwidenoise2', 'patch2self', 'svht', 'none'],
        default='dwidenoise',
        help=(
            'Image-based denoising method: "dwidenoise" (MRtrix3), "dwidenoise2", '
            '"patch2self" (DIPY), "svht" (svht_denoise), or "none". '
            '"patch2self" is not recommended until DIPY releases a fix for a bug that writes '
            'the wrong data into the last volumes of a series whose number of volumes is not '
            'a multiple of 5. '
            'dwidenoise and dwidenoise2 are restricted to non-commercial use; svht is not. '
            'Settings for dwidenoise2 and svht are given with --denoise-config.'
        ),
    )
    g_dwi.add_argument(
        '--dwidenoise-window',
        action='store',
        type=IntOrAuto,
        default='auto',
        metavar='{auto,N}',
        help=(
            'Window size in voxels for image-based denoising: either an odd positive '
            'integer or "auto". '
            'This applies to the "dwidenoise" method only, where "auto" calculates a '
            'window size from the number of volumes, following the method described in '
            'the dwidenoise documentation. '
            'It is unused by "patch2self", "dwidenoise2" and "svht"; dwidenoise2 sizes its '
            'patches per iteration from its multi-resolution schedule, and svht takes its '
            'patch size from "extent", both of which can be set with --denoise-config '
            'instead.'
        ),
    )
    g_dwi.add_argument(
        '--denoise-config',
        action='store',
        type=IsFile,
        default=None,
        metavar='FILE',
        help=(
            'Path to a JSON file with settings for the denoiser selected by --denoise-method, '
            'which must be dwidenoise2 or svht. Every key is optional, and unknown keys are '
            'an error. '
            'For dwidenoise2, keys other than "schedule" set the dwidenoise2 option of the '
            'same name (for example "demodulate", "decomposition", "estimator" or '
            '"noise_in"; "filter_method" sets -filter). "schedule" is a list of noise '
            'estimation iterations, each a JSON object whose keys are dwidenoise2 schedule '
            'columns (for example "spatial_subsample", "kernel" and "update_noise"), or the '
            'name of a bundled schedule ("default", "legacy" or "vlarge"). Without a '
            'schedule, dwidenoise2 uses its default schedule. '
            'For svht, the keys are "demean" ("none", the default, or "shells", which is '
            'recommended only for shelled schemes), '
            '"extent" (the patch size), "filter_method", "aggregator", "aggregator_fwhm", '
            '"shape", "stride", "vst", "noise_dof" and "preserve_noise_bias". '
            'See the documentation for every key.'
        ),
    )
    g_dwi.add_argument(
        '--unringing-method',
        action='store',
        default='none',
        choices=['none', 'mrdegibbs', 'rpg', 'svht'],
        help=(
            'Method for Gibbs-ringing removal. '
            '"none" takes no action. '
            '"mrdegibbs" uses mrdegibbs from MRtrix3. '
            '"rpg" uses the TORTOISE method, which is suggested for partial Fourier '
            'acquisitions. '
            '"svht" uses svht_denoise, which matches mrdegibbs on full k-space data and '
            'also removes partial Fourier ringing for 7/8 and 6/8 acquisitions phase-encoded '
            'along j, read from the PartialFourier metadata field.'
        ),
    )
    g_dwi.add_argument(
        '--mrtrix-version',
        action='store',
        choices=['stable', 'dev'],
        default='stable',
        help=(
            'Which MRtrix3 installation to use. '
            '"stable" is a released MRtrix3. '
            '"dev" is the MRtrix3 development branch, which is required for '
            'complex-valued unringing with --unringing-method mrdegibbs. The '
            'development branch has not been through a release cycle and may contain '
            'bugs.'
        ),
    )
    g_dwi.add_argument(
        '--dwi-biascorrect',
        action='store',
        choices=['n4', 'auto', 'none'],
        default='n4',
        help=(
            'Whether to run N4 bias field correction on the DWIs, after all data '
            'has been resampled to its final space. '
            'Note this is separate from --anat-biascorrect, which only governs '
            'the anatomicals. '
            '"n4" (default) always runs it. '
            '"none" never runs it; for prescan-normalized data we recommend this, '
            'as bias correction may introduce artifacts on normalized data. '
            '"auto" skips it when the ImageType or ImageTypeText metadata of every DWI '
            'contains "NORM", which is how Siemens and others flag '
            'console-applied normalization.'
        ),
    )
    g_dwi.add_argument(
        '--no-b0-harmonization',
        action='store_true',
        help='Skip rescaling the DWI series so that their b=0 intensities match.',
    )

    g_grouping = parser.add_argument_group(
        'Grouping and concatenation of DWI series',
        description=(
            'How DWI series are combined into outputs. QSIPrep groups series that share an '
            'acquisition geometry, corrects each group, and then merges the results.'
        ),
    )
    g_grouping.add_argument(
        '--separate-all-dwis',
        action='store_true',
        help=(
            "Don't attempt to combine DWI series from multiple runs. Each series is "
            'processed separately.'
        ),
    )
    g_grouping.add_argument(
        '--distortion-group-merge',
        action='store',
        choices=['concat', 'average', 'none'],
        default='concat',
        help=(
            "How to combine the corrected results of an output's correction units. "
            '"concat" appends the images along the fourth dimension. '
            '"average" averages the corrected images at the same q-space coordinate, '
            'for the case where a whole sequence was duplicated in both phase-encoding '
            'directions. '
            '"none" keeps each correction unit as its own output.'
        ),
    )

    g_hmc = parser.add_argument_group(
        'Head motion and eddy-current correction',
        description=(
            'Correction of subject motion and eddy-current distortion. Each method takes its '
            'settings from its own JSON configuration file.'
        ),
    )
    g_hmc.add_argument(
        '--hmc-method',
        action='store',
        # DeprecationForwardingParser still normalizes None to 'eddy', so that this
        # default can move without silently changing behavior. Declaring it here is what
        # makes --help and the generated docs report the real default.
        default='eddy',
        choices=['eddy', 'shoreline', 'tortoise'],
        help=(
            'Which software corrects head motion and eddy currents. '
            '"eddy" (FSL) requires a shelled sampling scheme. '
            '"shoreline" is model-based, works on arbitrary q-space sampling, is '
            'configured with --shoreline-config, and is scheduled for removal in a '
            'future major release. '
            '"tortoise" (TORTOISE DIFFPREP) performs rigid head motion and '
            '24-parameter quadratic eddy-current correction on arbitrary sampling; see '
            '--diffprep-config.'
        ),
    )
    g_hmc.add_argument(
        '--eddy-config',
        action='store',
        metavar='FILE',
        help=(
            'Path to a JSON file with settings for the call to eddy. A default is used '
            'if none is given. The current default can be found at '
            'https://github.com/PennLINC/qsiprep/blob/main/qsiprep/data/eddy_params.json'
        ),
    )
    g_hmc.add_argument(
        '--shoreline-config',
        action='store',
        type=IsFile,
        default=None,
        metavar='FILE',
        help=(
            'Path to a JSON file with settings for SHORELine. This is valid only with '
            '--hmc-method shoreline. Every key is optional. "model" is the signal model '
            'used to predict motion-correction targets: "3dshore" (the default), "tensor", '
            'or "none", which warps each non-b=0 image with the transform of its nearest '
            'b=0 image. "iters" is the number of SHORELine iterations (default: 2). '
            '"transform" is the transformation optimized during head motion correction: '
            '"Affine" (the default) or "Rigid". Unknown keys are an error. The current '
            'defaults can be found at '
            'https://github.com/PennLINC/qsiprep/blob/main/qsiprep/data/shoreline_params.json'
        ),
    )
    g_hmc.add_argument(
        '--diffprep-config',
        action='store',
        metavar='FILE',
        help=(
            'Path to a JSON file with settings for the call to TORTOISE DIFFPREP, used '
            'only with --hmc-method tortoise. This is also where the correction mode is '
            'chosen: "correction_mode" may be "motion" (rigid only), "quadratic" (the '
            'default) or "cubic". A default is used if none is given. The current default '
            'can be found at '
            'https://github.com/PennLINC/qsiprep/blob/main/qsiprep/data/diffprep_params.json'
        ),
    )

    g_sdc = parser.add_argument_group(
        'Susceptibility distortion correction',
        description=(
            'Correction of susceptibility-induced geometric distortion, from fieldmaps, reverse '
            'phase-encoded series, or an anatomical reference.'
        ),
    )
    g_sdc.add_argument(
        '--sdc-method',
        action='store',
        # 'auto' is what None already resolved to; DeprecationForwardingParser treats
        # the two identically.
        default='auto',
        choices=['auto', 'topup', 'drbuddi', 'topup+drbuddi'],
        help=(
            'Which tool corrects susceptibility distortion for PEPOLAR '
            '(blip-up/blip-down) data. '
            '"topup" (FSL) requires --hmc-method eddy. '
            '"drbuddi" uses TORTOISE. '
            '"topup+drbuddi" runs TOPUP followed by DRBUDDI refinement, and requires '
            '--hmc-method eddy. '
            '"auto" selects TOPUP for eddy and DRBUDDI otherwise. '
            'Non-PEPOLAR corrections (GRE fieldmaps and the fieldmap-less correction) '
            'are chosen by the input data and their own flags, not by this one.'
        ),
    )
    g_sdc.add_argument(
        '--sdc-fieldmapless-method',
        action='store',
        default='topup',
        choices=list(FIELDMAPLESS_METHOD_CHOICES),
        help=(
            'Which correction handles DWI series that no fieldmap reaches, once '
            '--sdc-anat-reference names an image. '
            '"topup" (the default) synthesizes an undistorted b=0 from the T1w with '
            'SynB0-DISCO and pairs it with the acquired b=0 in TOPUP: before eddy with '
            '--hmc-method eddy, after head motion correction with --hmc-method tortoise '
            'or shoreline. '
            '"syn" estimates the field with a restricted ANTs SyN registration to the '
            '--sdc-anat-reference image ("synb0" or "invt1w"). '
            '"unpile" (experimental) fits the field with a model of the EPI readout by '
            'matching the motion-corrected b=0 to the --sdc-anat-reference image ("synb0" '
            'or "t2w"), after any head motion method; a GRE fieldmap that also lists the '
            'series is refined rather than replaced. '
            'A DWI series this correction cannot handle (no T1w, or no '
            'PhaseEncodingDirection or TotalReadoutTime) is an error; pass '
            '--sdc-anat-reference none to leave such series uncorrected.'
        ),
    )
    g_sdc.add_argument(
        '--sdc-anat-reference',
        action='store',
        default='none',
        choices=list(ANAT_REFERENCE_CHOICES),
        help=(
            'Which anatomical-derived image the fieldmap-less correction '
            '(--sdc-fieldmapless-method) uses. '
            '"none" (the default) leaves DWI series that no fieldmap reaches '
            'uncorrected. '
            '"synb0" generates a synthetic distortion-free b=0 from the T1w with the '
            'SynB0-DISCO U-Net. '
            '"invt1w" uses the inverted-contrast T1w (with "syn" only). '
            '"t2w" uses the real T2w (with "unpile" only). '
            'synb0 and invt1w require --anat-modality T1w.'
        ),
    )
    g_sdc.add_argument(
        '--write-jacobian-4d',
        action='store_true',
        default=False,
        help=(
            'Write the volume-wise Jacobian intensity modulation as one map per DWI volume. '
            'By default, when the modulation differs between volumes (as with eddy-current '
            'correction), its mean over volumes is written as a single 3D map. The per-volume '
            'weights differ from the mean by about 1%%; use this flag when the exact weights '
            'are needed, for example to reverse the modulation.'
        ),
    )

    g_gradwarp = parser.add_argument_group(
        'Gradient nonlinearity correction',
        description=(
            'Correction of gradient nonlinearity, from a scanner coefficient file or a '
            'precomputed displacement field. See also --force gradwarp1D, --force '
            'gradwarp3D and --ignore gradwarp under Workflow scope.'
        ),
    )
    g_gradwarp.add_argument(
        '--gradient-file',
        required=False,
        action='store',
        type=IsFile,
        metavar='FILE',
        help=(
            'Path to a gradient nonlinearity information file, matching the input to '
            "TORTOISE's --grad_nonlin: a scanner coefficient file (.grad for Siemens, "
            '.dat for GE, .gc for the TORTOISE binary format) or an ITK displacement '
            'field (.nii/.nii.gz). It applies to every DWI run in the dataset. Whether '
            'the spatial correction is applied to a given run, and in which dimensions, '
            "is decided from that run's ImageType field unless --force gradwarp1D, "
            '--force gradwarp3D or --ignore gradwarp says otherwise. The voxelwise '
            'gradient deviation map is written whenever this is given.'
        ),
    )

    g_coreg = parser.add_argument_group(
        'Coregistration to the anatomical reference',
        description="Alignment of the DWI reference to the subject's anatomical space.",
    )
    g_coreg.add_argument(
        '--dwiref-definition',
        action='store',
        choices=['distortion-group', 'session', 'subject'],
        default='distortion-group',
        help=(
            'Which reference image DWI-to-anatomical coregistration targets. '
            '"distortion-group" (default) registers each distortion group\'s own b=0 '
            'reference to the anatomical. "subject" builds a single midpoint template '
            "from every group's reference, registers that once, and has every group "
            'inherit the result, which makes preprocessed data directly comparable '
            'across groups. "session" does the same within each session: one template '
            "per session, from that session's groups, each registered to the "
            'anatomical on its own. Data without sessions get a subject-level dwiref '
            'instead. A subject or session with a single distortion group uses that '
            "group's reference as its dwiref, with an identity transform. "
            '"subject" cannot be combined with --subject-anatomical-reference sessionwise.'
        ),
    )
    g_coreg.add_argument(
        '--dwiref-construction-iters',
        action='store',
        default=2,
        type=IterCount,
        help=(
            'Number of iterations for building a session- or subject-level dwiref '
            'template from the b=0 references of its DWI groups. Must be at least 2 '
            '(default: 2). Only used when --dwiref-definition is "session" or '
            '"subject", for a dwiref built from more than one DWI group.'
        ),
    )
    g_coreg.add_argument(
        '--dwiref-construction-transform',
        default='BSplineSyN',
        choices=['Rigid', 'Affine', 'BSplineSyN', 'SyN'],
        action='store',
        help=(
            'Transformation used for building a session- or subject-level dwiref '
            'template. Only used when --dwiref-definition is "session" or "subject".'
        ),
    )
    g_coreg.add_argument(
        '--dwi2anat-dof',
        action='store',
        type=int,
        choices=[6, 12],
        default=6,
        help=(
            'Degrees of freedom when registering the DWI reference to the '
            'anatomical images: 6 (rigid: rotation and translation) or 12 (affine). '
            '(default: 6)'
        ),
    )

    g_resource = parser.add_argument_group(
        'Resource management',
        description=(
            'CPU, memory and scheduler limits. These change how long a run takes, not what it '
            'produces.'
        ),
    )
    g_resource.add_argument(
        '--nprocs',
        '--nthreads',
        '--n-cpus',
        dest='nprocs',
        action='store',
        type=PositiveInt,
        metavar='N',
        help='Maximum number of threads across all processes.',
    )
    g_resource.add_argument(
        '--omp-nthreads',
        action='store',
        type=PositiveInt,
        metavar='N',
        help='Maximum number of threads per process.',
    )
    g_resource.add_argument(
        '--mem',
        '--mem-mb',
        dest='memory_gb',
        action='store',
        type=_to_gb,
        metavar='MEMORY_MB',
        help='Upper bound on the memory available to QSIPrep processes, in MB.',
    )
    g_resource.add_argument(
        '--low-mem',
        action='store_true',
        help='Attempt to reduce memory usage. This increases disk usage in the working directory.',
    )
    g_resource.add_argument(
        '--use-plugin',
        '--nipype-plugin-file',
        action='store',
        metavar='FILE',
        type=IsFile,
        help='Path to a Nipype plugin configuration file.',
    )

    g_gpu = parser.add_argument_group(
        'GPU acceleration',
        description=(
            'Run selected tasks on the GPU. GPU builds are not numerically identical to their CPU '
            'counterparts, so these options change results, not just runtime. The GPU must also '
            'be exposed to the container (docker run --gpus all or apptainer run --nv).'
        ),
    )
    g_gpu.add_argument(
        '--gpu',
        required=False,
        action='store',
        nargs='+',
        # None (not given) is distinct from ["none"] (explicitly off): when the
        # flag is absent, a legacy "use_cuda" in --eddy-config/--diffprep-config
        # still decides, so those runs do not silently drop to CPU.
        default=None,
        choices=sorted(GPU_TASKS) + list(GPU_ALIASES),
        help=(
            'Run selected tasks on the GPU (a space-delimited list). GPU memory is '
            'usually the binding constraint rather than the pipeline, so tasks are '
            'selected individually: an 8 GB card typically runs "eddy", "diffprep" and '
            '"drbuddi" but not "synthstrip" or "synthseg". "all" enables every task and '
            '"none" disables all of them. When given, this overrides "use_cuda" in '
            '--eddy-config and --diffprep-config; when omitted entirely, those keys '
            'still apply.'
        ),
    )
    g_gpu.add_argument(
        '--tortoise-gpu-cpu-ratio',
        action='store',
        type=int,
        default=None,
        metavar='N',
        help=(
            'How many volumes DIFFPREP gives the GPU per pass, against one per CPU '
            'thread, during motion and eddy correction. TORTOISE does not move the '
            'series onto the GPU the way eddy_cuda does: it treats the GPU as one more '
            'worker, so the number of passes is '
            'ceil(nvolumes / (ngpus * ratio + omp-nthreads - ngpus)). '
            'It describes the machine, not the data, and is roughly how many volumes '
            'the GPU gets through while one CPU core does one. It is only worth setting '
            'when the GPU is fast relative to the core count, since its influence falls '
            'as --omp-nthreads rises: about 68%% of volumes at 8 cores, and 19%% at 64. '
            'It requires the patched TORTOISE. Left unset, TORTOISE uses its own '
            'default of 15.'
        ),
    )

    g_exec = parser.add_argument_group(
        'Reports and execution',
        description=(
            'Where intermediate files and reports are written, and how the run reports on itself.'
        ),
    )
    g_exec.add_argument(
        '-w',
        '--work-dir',
        action='store',
        type=Path,
        default=Path('work').absolute(),
        metavar='PATH',
        help='Path where intermediate results should be stored.',
    )
    g_exec.add_argument(
        '--report-output-level',
        action='store',
        choices=['auto', 'root', 'subject', 'session'],
        default='auto',
        help=(
            'Where the HTML reports are written. '
            '"root" writes them to the output directory. '
            '"subject" writes them into each subject directory. '
            '"session" writes them into each session directory. '
            '"auto" resolves to "session" when --subject-anatomical-reference is '
            '"sessionwise", and to "root" otherwise. '
            'Reports that cover more than one session, and data without a session '
            'level, are written to the subject level instead of the session level, with '
            'a warning.'
        ),
    )
    g_exec.add_argument(
        '--config-file',
        action='store',
        metavar='FILE',
        help=(
            'Use a pre-generated configuration file. Values in the file are overridden '
            'by command-line arguments.'
        ),
    )
    g_exec.add_argument(
        '--stop-on-first-crash',
        action=BooleanOptionalAction,
        default=True,
        help=(
            'Stop at the first node that crashes. With --no-stop-on-first-crash, '
            'QSIPrep keeps running every node that does not depend on the crashed one.'
        ),
    )
    g_exec.add_argument(
        '--resource-monitor',
        action='store_true',
        default=False,
        help="Enable Nipype's resource monitoring, to keep track of memory and CPU usage.",
    )
    g_exec.add_argument(
        '--notrack',
        action='store_true',
        default=False,
        help=(
            'Opt out of sending tracking information for this run to the QSIPrep '
            'developers. This information helps to improve QSIPrep and provides an '
            'indicator of real-world usage, which is crucial for obtaining funding.'
        ),
    )
    g_exec.add_argument(
        '-v',
        '--verbose',
        dest='verbose_count',
        action='count',
        default=0,
        help='Increase log verbosity by one level for each occurrence. Debug level is -vvv.',
    )

    g_debug = parser.add_argument_group(
        'Debugging and developer options',
        description=(
            'For developing and debugging QSIPrep itself. --sloppy in particular produces '
            'results that are not fit for analysis.'
        ),
    )
    g_debug.add_argument(
        '--sloppy',
        action='store_true',
        default=False,
        help=(
            'Use low-quality, fast settings. FOR TESTING ONLY; the results are not fit '
            'for analysis.'
        ),
    )
    g_debug.add_argument(
        '--debug',
        action='store',
        nargs='+',
        choices=config.DEBUG_MODES + ('all',),
        help=(
            'Debug modes to enable (a space-delimited list). '
            '"fieldmaps" retains the intermediate fieldmap estimation files for '
            'inspection. '
            '"pdb" drops into the Python debugger when a node raises. '
            '"all" enables every mode.'
        ),
    )
    g_debug.add_argument(
        '--write-graph',
        action='store_true',
        default=False,
        help='Write out the workflow graph.',
    )

    g_help = parser.add_argument_group(
        'Help and version',
        description='Print information and exit.',
    )
    g_help.add_argument(
        '-h',
        '--help',
        action='help',
        default=SUPPRESS,
        help='show this help message and exit',
    )
    g_help.add_argument('--version', action='version', version=verstr)

    currentv = Version(config.environment.version)
    latest = check_latest()
    if latest is not None and currentv < latest:
        print(
            f"""\
You are using QSIPrep-{currentv}, and a newer version of QSIPrep is available: {latest}.
Please check out our documentation about how and when to upgrade:
https://qsiprep.readthedocs.io/en/latest/troubleshooting.html#version-warnings""",
            file=sys.stderr,
        )

    _blist = is_flagged()
    if _blist[0]:
        _reason = _blist[1] or 'unknown'
        print(
            f"""\
WARNING: Version {config.environment.version} of QSIPrep (current) has been FLAGGED
(reason: {_reason}).
That means some severe flaw was found in it and we strongly
discourage its usage.""",
            file=sys.stderr,
        )

    return parser


PATCH2SELF_WARNING = (
    'Patch2Self (--denoise-method patch2self) is not recommended in this version of QSIPrep. '
    'The DIPY release it is built on writes the wrong data into the last volumes of any '
    'series whose number of volumes is not a multiple of 5, without raising an error '
    '(https://github.com/PennLINC/qsiprep/issues/1213). '
    'Use "dwidenoise", "dwidenoise2" or "svht" instead. '
    'Patch2Self will be recommended again once a DIPY release includes the fix.'
)


def check_denoise_method(denoise_method):
    """Warn when the selected denoising method has a known defect.

    Patch2Self version 3 in DIPY 1.10.0 through 1.12.1 puts other volumes' output in the last
    ``n % 5`` volumes of a series (dipy/dipy#3968, fixed by dipy/dipy#3976 after 1.12.1).
    Remove this warning when the DIPY pin moves to a release that includes the fix.
    """
    if denoise_method == 'patch2self':
        config.loggers.cli.warning(PATCH2SELF_WARNING)


def check_denoise_window(denoise_method, dwidenoise_window):
    """Report a ``--dwidenoise-window`` that the selected denoising method will ignore.

    Only ``dwidenoise`` takes a window size. Leaving the others to silently ignore it would
    hide a request that never took effect.
    """
    if dwidenoise_window == 'auto':
        # The default, so an unused value is not a sign that anything was misunderstood
        return

    if denoise_method == 'patch2self':
        config.loggers.cli.error(
            'The --dwidenoise-window option is not used when --denoise-method=patch2self'
        )
    elif denoise_method == 'dwidenoise2':
        config.loggers.cli.warning(
            'The --dwidenoise-window option is not used when --denoise-method=dwidenoise2. '
            'dwidenoise2 sizes its patches per iteration from its multi-resolution schedule, '
            'which can be set with --denoise-config instead.'
        )
    elif denoise_method == 'svht':
        config.loggers.cli.warning(
            'The --dwidenoise-window option is not used when --denoise-method=svht. '
            'Set the svht patch size with "extent" in --denoise-config instead.'
        )
    elif denoise_method == 'none':
        config.loggers.cli.warning(
            'The --dwidenoise-window option is not used when --denoise-method=none'
        )


def _finalize_output_spaces(opts, parser=None):
    """Validate ``opts.output_spaces`` and store it in canonical form.

    Runs after the whole command line has been read, so the result does not depend
    on the order options were given in.
    """
    from qsiprep.utils.spaces import (
        ACPC,
        DEFAULT_OUTPUT_SPACES,
        INFANT_ANCHORS,
        OutputSpacesError,
        parse_output_spaces,
    )

    def fail(message):
        if parser is not None:
            parser.error(message)
        raise SystemExit(message)

    given = list(opts.output_spaces or DEFAULT_OUTPUT_SPACES)

    # Any infant template already anchors AC-PC (see INFANT_ANCHORS); only add the
    # default one when the request names none.
    if opts.infant and not any(s.split(':')[0] in INFANT_ANCHORS for s in given):
        given.append('MNIInfant:cohort-auto')

    try:
        specs = parse_output_spaces(given)
    except OutputSpacesError as exc:
        fail(str(exc))

    # A physical size on a template space parses but does nothing: nothing resamples
    # to it and no res- entity is written, so it lands on exactly the filenames the
    # bare template writes. Reject it rather than silently overwriting them.
    unimplemented = [
        str(spec)
        for spec in specs
        if spec.is_template and spec.resolution is not None and spec.resolution.kind == 'mm'
    ]
    if unimplemented:
        fail(
            f'Physical sizes on template spaces are not implemented: '
            f'{", ".join(unimplemented)}. QSIPrep writes template-space anatomicals on '
            "the template's own field of view, so use a TemplateFlow res- label (for "
            'example MNI152NLin2009cAsym:res-2) or drop the resolution.'
        )

    if not any(spec.space == ACPC for spec in specs):
        config.loggers.cli.warning(
            'No "acpc" output space was requested. QSIRecon reads only space-ACPC '
            'preprocessed DWI, so these outputs cannot be reconstructed with it.'
        )

    opts.output_spaces = [str(spec) for spec in specs]
    return opts


def parse_args(args=None, namespace=None):
    """Parse args and run further checks on the command line."""
    import logging

    from bids.layout import Query

    parser = _build_parser()
    opts = parser.parse_args(args, namespace)

    # A sessionwise workflow sees one session, so its "subject" dwiref could not
    # span the subject's sessions and would be misnamed. fMRIPrep rejects the
    # equivalent --bold-coreg-level subject the same way.
    if opts.dwiref_definition == 'subject' and opts.subject_anatomical_reference == 'sessionwise':
        parser.error(
            '--dwiref-definition subject is incompatible with '
            '--subject-anatomical-reference sessionwise: a sessionwise workflow processes '
            'a single session, so a subject-level dwiref cannot span sessions. '
            'Use --dwiref-definition session or distortion-group instead.'
        )

    # Reports follow the anatomical processing level unless the user asked for a specific one
    if opts.report_output_level == 'auto':
        opts.report_output_level = (
            'session' if opts.subject_anatomical_reference == 'sessionwise' else 'root'
        )

    _finalize_output_spaces(opts, parser)

    if opts.infant:
        config.loggers.cli.info(
            'Infant processing mode enabled. '
            "Inferring the subject's age and selecting the appropriate template cohort."
        )
        if opts.subject_anatomical_reference != 'sessionwise':
            config.loggers.cli.error(
                'Infant processing requires --subject-anatomical-reference sessionwise'
            )

    if opts.config_file:
        skip = {} if opts.reports_only else {'execution': ('run_uuid',)}
        config.load(opts.config_file, skip=skip, init=False)
        config.loggers.cli.info(f'Loaded previous configuration file {opts.config_file}')

    if opts.eddy_config:
        from ..utils.misc import validate_eddy_config

        validate_eddy_config(opts.eddy_config)

    if opts.diffprep_config:
        from ..utils.misc import validate_diffprep_config

        validate_diffprep_config(opts.diffprep_config)

    from ..utils.misc import validate_gradient_flags

    validate_gradient_flags(opts.gradient_file, opts.force, opts.ignore)

    if opts.gpu:
        from ..utils.gpu import check_gpu_available

        # Raises if no CUDA device is visible or a GPU build is missing. Doing
        # this here costs seconds; discovering it inside a node costs the whole
        # anatomical workflow.
        check_gpu_available(opts.gpu)

    config.execution.log_level = int(max(25 - 5 * opts.verbose_count, logging.DEBUG))
    config.from_dict(vars(opts), init=['nipype'])
    # The command line is authoritative for SHORELine settings, as it already is
    # for hmc_method. from_dict skips None values, so without this a --config-file
    # could leave a stale shoreline_config, hmc_transform or shoreline_iters behind.
    for key in ('shoreline_config', 'shoreline_model', 'shoreline_iters', 'hmc_transform'):
        setattr(config.workflow, key, getattr(opts, key))
    # As for SHORELine, the command line is authoritative. from_dict skips None, so a
    # --config-file could otherwise leave a stale denoise_config behind.
    config.workflow.denoise_config = opts.denoise_config

    if not config.execution.notrack:
        import importlib.util

        if importlib.util.find_spec('sentry_sdk') is None:
            config.execution.notrack = True
            config.loggers.cli.warning('Telemetry disabled because sentry_sdk is not installed.')
        else:
            config.loggers.cli.info(
                'Telemetry system to collect crashes and errors is enabled '
                '- thanks for your feedback! Use option ``--notrack`` to opt out.'
            )

    # Retrieve logging level
    build_log = config.loggers.cli

    # Load base plugin_settings from file if --use-plugin
    if opts.use_plugin is not None:
        import yaml

        with open(opts.use_plugin) as f:
            plugin_settings = yaml.safe_load(f)
        _plugin = plugin_settings.get('plugin')
        if _plugin:
            config.nipype.plugin = _plugin
            config.nipype.plugin_args = plugin_settings.get('plugin_args', {})
            config.nipype.nprocs = opts.nprocs or config.nipype.plugin_args.get(
                'n_procs', config.nipype.nprocs
            )

    # Resource management options
    # Note that we're making strong assumptions about valid plugin args
    # This may need to be revisited if people try to use batch plugins
    if 1 < config.nipype.nprocs < config.nipype.omp_nthreads:
        build_log.warning(
            f'Per-process threads (--omp-nthreads={config.nipype.omp_nthreads}) exceed '
            f'total threads (--nthreads/--n-cpus={config.nipype.nprocs})'
        )

    # Validate the tricky options here
    check_denoise_method(config.workflow.denoise_method)
    check_denoise_window(config.workflow.denoise_method, config.workflow.dwidenoise_window)

    bids_dir = config.execution.bids_dir
    output_dir = config.execution.output_dir
    work_dir = config.execution.work_dir
    version = config.environment.version

    # Update the config with an empty dict to trigger initialization of all config
    # sections (we used `init=False` above).
    # This must be done after cleaning the work directory, or we could delete an
    # open SQLite database
    config.from_dict({})

    # Ensure input and output folders are not the same
    if output_dir == bids_dir:
        rec_path = output_dir / 'derivatives' / f'qsiprep-{version.split("+")[0]}'
        parser.error(
            'The selected output folder is the same as the input BIDS folder. '
            f'Please modify the output path (suggestion: {rec_path}).'
        )

    if bids_dir in work_dir.parents:
        parser.error(
            'The selected working directory is a subdirectory of the input BIDS folder. '
            'Please modify the output path.'
        )

    # Validate inputs
    if not opts.skip_bids_validation:
        from ..utils.bids import validate_input_dir

        build_log.info(
            'Making sure the input data is BIDS compliant (warnings can be ignored in most cases).'
        )
        validate_input_dir(
            config.environment.exec_env,
            opts.bids_dir,
            opts.participant_label,
        )

    # Setup directories
    config.execution.log_dir = config.execution.output_dir / 'logs'
    # Check and create output and working directories
    config.execution.log_dir.mkdir(exist_ok=True, parents=True)
    work_dir.mkdir(exist_ok=True, parents=True)

    if config.workflow.gradient_file:
        # TORTOISE's Siemens reader parses comment lines as coefficients and has
        # no error handling, so a normalization header aborts the tool mid-run.
        # Swap in a sanitized copy (same basename, so the sidecar's
        # GradientCoefficientFile is unchanged) and reject a file whose *data*
        # lines would still abort, while the run has cost nothing.
        from ..utils.gradcal import sanitize_siemens_coefficients

        try:
            config.workflow.gradient_file = sanitize_siemens_coefficients(
                config.workflow.gradient_file, work_dir, logger=build_log
            )
        except ValueError as error:
            parser.error(str(error))

    # Force initialization of the BIDSLayout
    config.execution.init()
    all_subjects = config.execution.layout.get_subjects()
    if config.execution.participant_label is None:
        config.execution.participant_label = all_subjects

    participant_label = set(config.execution.participant_label)
    missing_subjects = participant_label - set(all_subjects)
    if missing_subjects:
        parser.error(
            'One or more participant labels were not found in the BIDS directory: '
            f'{", ".join(missing_subjects)}.'
        )

    # Determine which sessions to process and group them
    processing_groups = []

    # Determine any session filters
    session_filters = config.execution.session_label or []
    # if config.execution.bids_filters is not None:
    #     for _, filters in config.execution.bids_filters:
    #         ses_filter = filters.get("session")
    #         if isinstance(ses_filter, str):
    #             session_filters.append(ses_filter)
    #         elif isinstance(ses_filter, list):
    #             session_filters.extend(ses_filter)

    # Examine the available sessions for each participant.
    for subject_id in participant_label:
        sessions = config.execution.layout.get_sessions(
            subject=subject_id,
            session=session_filters or Query.OPTIONAL,
            suffix=['dwi'],
        )

        if session_filters and not sessions:
            parser.error(f'No DWI files found with session filter {session_filters}')

        # If there are no sessions, there is only one option:
        if not sessions:
            if config.workflow.subject_anatomical_reference == 'sessionwise':
                config.loggers.workflow.warning(
                    f'Subject {subject_id} had no sessions, '
                    'but --subject-anatomical-reference was set to "sessionwise". '
                    'Outputs will NOT appear in a session directory for '
                    f'{subject_id}.',
                )

            processing_groups.append([subject_id, []])
            continue

        if config.workflow.subject_anatomical_reference == 'sessionwise':
            for session in sessions:
                processing_groups.append([subject_id, [session]])
        else:
            # We can now use sessions that have anatomical data, but no DWI
            sessions = config.execution.layout.get_sessions(
                subject=subject_id,
                session=session_filters or Query.OPTIONAL,
                suffix=['dwi', 'T1w', 'T2w'],
            )
            processing_groups.append([subject_id, sessions])

    # Make a nicely formatted message showing what we will process
    def pretty_group(group_num, processing_group):
        participant_label, ses_labels = processing_group
        if ses_labels:
            session_txt = ', '.join(map(str, ses_labels))
        else:
            session_txt = 'No session level'

        return f'{group_num}\t{participant_label}\t{session_txt}'

    processing_msg = '\nGroup\tSubject\tSessions\n' + '\n'.join(
        [pretty_group(gnum, group) for gnum, group in enumerate(processing_groups)]
    )
    config.loggers.workflow.info(processing_msg)

    config.execution.participant_label = sorted(participant_label)
    config.execution.processing_list = processing_groups
