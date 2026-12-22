# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copied recent function write_bidsignore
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
"""Utilities to handle BIDS inputs.

Fetch some test data

    >>> import os
    >>> from niworkflows import data
    >>> data_root = data.get_bids_examples(variant='BIDS-examples-1-enh-ds054')
    >>> os.chdir(data_root)
"""

import json
import os
import sys
import typing as ty
import warnings
from pathlib import Path

import nibabel as nb
import numpy as np
import pandas as pd
from bids import BIDSLayout
from bids.layout import Query
from nipype.utils.filemanip import split_filename

from .. import config

IMPORTANT_DWI_FIELDS = [
    # From image headers:
    'Obliquity',
    'ImageOrientation',
    'NumVolumes',
    'Dim1Size',
    'Dim2Size',
    'Dim3Size',
    'VoxelSizeDim1',
    'VoxelSizeDim2',
    'VoxelSizeDim3',
    # From sidecars:
    'ParallelReductionFactorInPlane',
    'ParallelAcquisitionTechnique',
    'ParallelAcquisitionTechnique',
    'PartialFourier',
    'PhaseEncodingDirection',
    'EffectiveEchoSpacing',
    'TotalReadoutTime',
    'EchoTime',
    'SliceEncodingDirection',
    'DwellTime',
    'FlipAngle',
    'MultibandAccelerationFactor',
    'RepetitionTime',
]
SUPPORTED_AGE_UNITS = (
    'weeks',
    'months',
    'years',
)


class BIDSError(ValueError):
    def __init__(self, message, bids_root):
        indent = 10
        header = '{sep} BIDS root folder: "{bids_root}" {sep}'.format(
            bids_root=bids_root, sep=''.join(['-'] * indent)
        )
        self.msg = '\n{header}\n{indent}{message}\n{footer}'.format(
            header=header,
            indent=''.join([' '] * (indent + 1)),
            message=message,
            footer=''.join(['-'] * len(header)),
        )
        super().__init__(self.msg)
        self.bids_root = bids_root


class BIDSWarning(RuntimeWarning):
    pass


def _norm(path):
    """Return an absolute, lexically-normalized path that does *not* follow symlinks.

    ``Path.resolve()`` follows symlinks, which moves a git-annex/datalad data
    file (a symlink into ``.git/annex/objects``) out of its BIDS directory, so
    its JSON/bval/bvec sidecars -- which sit beside the *symlink*, not the annex
    object -- can no longer be found. Lexical normalization with
    :func:`os.path.abspath` keeps the file at its BIDS location while still
    resolving ``.`` and ``..``.
    """
    return Path(os.path.abspath(path))


def find_bids_root(path):
    """Locate the root of the BIDS dataset containing ``path``.

    Parameters
    ----------
    path : str or pathlib.Path
        A file inside a BIDS dataset.

    Returns
    -------
    pathlib.Path or None
        The closest ancestor directory holding a ``dataset_description.json``,
        or ``None`` if ``path`` is not inside a BIDS dataset.
    """
    for parent in _norm(path).parents:
        if (parent / 'dataset_description.json').is_file():
            return parent

    return None


def _parse_bids_name(path):
    """Split a BIDS filename into its entities, suffix and extension.

    Parameters
    ----------
    path : str or pathlib.Path
        A BIDS-style filename. It need not exist.

    Returns
    -------
    entities : dict
        Mapping of entity key to entity value, e.g. ``{'sub': '01', 'part': 'mag'}``.
    suffix : str or None
        The BIDS suffix, e.g. ``'dwi'``. ``None`` if the name carries no suffix.
    extension : str
        Everything from the first period of the filename onward, e.g. ``'.nii.gz'``.
    """
    name = Path(path).name
    stem, _, remainder = name.partition('.')
    extension = f'.{remainder}' if remainder else ''

    entities = {}
    suffix = None
    for chunk in stem.split('_'):
        key, sep, value = chunk.partition('-')
        if sep:
            entities[key] = value
        else:
            # The only chunk without a "-" is the suffix, which comes last.
            suffix = chunk

    return entities, suffix, extension


def _inheritance_levels(path):
    """List the directories that may hold files applicable to ``path``.

    The BIDS inheritance principle lets files sitting in a data file's ancestor
    directories apply to it. Directories are returned shallowest-first, so that
    values from more specific files can overwrite less specific ones.

    Files that are not inside a BIDS dataset -- for instance, images that have
    already been copied into a working directory -- only ever match files
    sitting beside them.
    """
    path = _norm(path)
    root = find_bids_root(path)
    if root is None:
        return [path.parent]

    # ``reversed(path.parents)`` runs shallowest-first and ends at ``path.parent``.
    return [root] + [parent for parent in reversed(path.parents) if root in parent.parents]


def find_associated_files(path, extension):
    """Find the files that apply to ``path`` under the BIDS inheritance principle.

    A file applies to ``path`` when it has the same suffix, the requested
    extension, and a set of entities that is a subset of ``path``'s entities
    with identical values. For example, ``sub-01_dwi.bval`` applies to both
    ``sub-01_part-mag_dwi.nii.gz`` and ``sub-01_part-phase_dwi.nii.gz``, while
    ``sub-01_part-mag_dwi.bval`` applies to neither of the other two.

    Parameters
    ----------
    path : str or pathlib.Path
        The data file whose associated files are wanted.
    extension : str
        The extension to look for, including the leading period, e.g. ``'.json'``.

    Returns
    -------
    list of pathlib.Path
        Applicable files ordered from the dataset root down to ``path``'s own
        directory, so the last element is the most specific one.

    Raises
    ------
    ValueError
        If more than one applicable file is found in a single directory, which
        the BIDS specification forbids.
    """
    target_entities, target_suffix, _ = _parse_bids_name(path)

    associated_files = []
    for level in _inheritance_levels(path):
        if not level.is_dir():
            continue

        matches = []
        for candidate in sorted(level.iterdir()):
            if not candidate.is_file():
                continue

            entities, suffix, candidate_extension = _parse_bids_name(candidate)
            if candidate_extension != extension or suffix != target_suffix:
                continue

            if all(target_entities.get(key) == value for key, value in entities.items()):
                matches.append(candidate)

        if len(matches) > 1:
            raise ValueError(
                f'Multiple {extension} files in {level} apply to {path}: '
                f'{", ".join(match.name for match in matches)}. '
                'The BIDS inheritance principle allows at most one per directory.'
            )

        associated_files.extend(matches)

    return associated_files


def load_sidecar(path):
    """Load the metadata that applies to a BIDS file, honoring the inheritance principle.

    All applicable JSON sidecars are merged key by key, with the most specific
    file taking precedence.

    Parameters
    ----------
    path : str or pathlib.Path
        The data file whose metadata is wanted.

    Returns
    -------
    dict
        The merged metadata. Empty if no sidecar applies.
    """
    metadata = {}
    for sidecar in find_associated_files(path, '.json'):
        metadata.update(json.loads(sidecar.read_text()))

    return metadata


def find_bval(path):
    """Find the b-value file that applies to a BIDS file.

    Parameters
    ----------
    path : str or pathlib.Path
        The data file whose b-values are wanted.

    Returns
    -------
    str or None
        Path to the most specific applicable ``.bval`` file, or ``None`` if
        there is not one.
    """
    bval_files = find_associated_files(path, '.bval')

    return str(bval_files[-1]) if bval_files else None


def find_bvec(path):
    """Find the b-vector file that applies to a BIDS file.

    Parameters
    ----------
    path : str or pathlib.Path
        The data file whose b-vectors are wanted.

    Returns
    -------
    str or None
        Path to the most specific applicable ``.bvec`` file, or ``None`` if
        there is not one.
    """
    bvec_files = find_associated_files(path, '.bvec')

    return str(bvec_files[-1]) if bvec_files else None


def _get_concatenated_bids_name(all_dwis):
    """Build a display name for a list of dwi files, for reportlet source files.

    Output naming proper lives in :func:`qsiplan.models.derive_output_name`;
    this common-prefix fallback only names reportlet source files when the
    caller has no output prefix (:func:`get_source_file`).
    """
    # If a single file, use its name, otherwise use the common prefix
    if len(all_dwis) > 1:
        no_runs = []
        for dwi in all_dwis:
            no_runs.append(
                '_'.join([part for part in dwi.split('_') if not part.startswith('run')])
            )

        input_fname = os.path.commonprefix(no_runs)
        fname = split_filename(input_fname)[1]
        parts = fname.split('_')
        full_parts = [part for part in parts if not part.endswith('-')]
        fname = '_'.join(full_parts)

    else:
        input_fname = all_dwis[0]
        fname = split_filename(input_fname)[1]

    if fname.endswith('_dwi'):
        fname = fname[:-4]

    return fname.replace('.', '').replace(' ', '')


def get_source_file(dwi_files, output_prefix=None, suffix=''):
    """Build the source file name the reportlets need.

    The reportlets need a source file. This file might not exist in the input data.
    """
    if output_prefix is None:
        output_prefix = _get_concatenated_bids_name(dwi_files)
    return str(Path(dwi_files[0]).parent / output_prefix) + suffix + '.nii.gz'


def check_output_names_are_bids_unique(preproc_units):
    """Fail when two units' derivatives would render to the same BIDS path.

    QSIPlan uniquifies same-named correction units with a ``+N`` suffix
    (``_unique_id``), which is an in-memory key rather than a BIDS entity, so
    ``sub-01`` and ``sub-01+2`` can parse identically and every per-unit
    derivative of the second silently overwrites the first.

    The path checked is the one the datasinks use, built with
    :func:`get_source_file`. That matters: the subject and session entity
    patterns are path-anchored, so parsing a synthetic probe directory gives a
    different, and under pybids >= 0.19 wrongly permissive, answer.

    Parameters
    ----------
    preproc_units : list of :class:`qsiplan.adapters.PreprocUnit`
        Every correction unit for one subject.

    Raises
    ------
    RuntimeError
        If two units' output names parse to the same entity set.

    Notes
    -----
    No rule about ``+`` is encoded. The installed pybids is asked what it actually
    does, so this stays correct across the 0.19 entity-pattern change and also
    catches collisions that have nothing to do with ``+``.
    """
    from bids.layout import parse_file_entities

    seen = {}
    for unit in preproc_units:
        source_file = get_source_file(list(unit.dwi_files), unit.output_name, suffix='_dwi')
        key = tuple(sorted(parse_file_entities(source_file).items()))
        if key in seen:
            raise RuntimeError(
                f'Output names {seen[key]!r} and {unit.output_name!r} render to the '
                f'same BIDS name ({key}), so their derivatives would overwrite each '
                'other. This is usually QSIPlan\'s "+N" uniquifier reaching a '
                'filename, where its distinguishing character is not a BIDS entity. '
                'Please report the dataset.'
            )
        seen[key] = unit.output_name


def collect_participants(bids_dir, participant_label=None, strict=False, bids_validate=True):
    """List the participants under the BIDS root and check the requested ones exist.

    List the participants under the BIDS root and check that participants
    designated with the participant_label argument exist in that folder.

    Returns the list of participants to be finally processed.

    Examples
    --------
    Requesting all subjects in a BIDS directory root:

    >>> collect_participants('ds114')
    ['01', '02', '03', '04', '05', '06', '07', '08', '09', '10']

    Requesting two subjects, given their IDs:

    >>> collect_participants('ds114', participant_label=['02', '04'])
    ['02', '04']

    Requesting two subjects, given their IDs (works with 'sub-' prefixes):

    >>> collect_participants('ds114', participant_label=['sub-02', 'sub-04'])
    ['02', '04']

    Requesting two subjects, but one does not exist:

    >>> collect_participants('ds114', participant_label=['02', '14'])
    ['02']

    >>> collect_participants('ds114', participant_label=['02', '14'],
    ...                      strict=True)  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    qsiprep.utils.bids.BIDSError:
    ...
    """
    if isinstance(bids_dir, BIDSLayout):
        layout = bids_dir
    else:
        raise Exception('A layout is required')

    all_participants = set(layout.get_subjects())

    # Error: bids_dir does not contain subjects
    if not all_participants:
        raise BIDSError(
            'Could not find participants. Please make sure the BIDS data '
            'structure is present and correct. Datasets can be validated '
            'online using the BIDS Validator '
            '(http://incf.github.io/bids-validator/).\n'
            'If you are using Docker for Mac or Docker for Windows, you '
            'may need to adjust your "File sharing" preferences.',
            bids_dir,
        )

    # No --participant-label was set, return all
    if not participant_label:
        return sorted(all_participants)

    if isinstance(participant_label, str):
        participant_label = [participant_label]

    # Drop sub- prefixes
    participant_label = [sub[4:] if sub.startswith('sub-') else sub for sub in participant_label]
    # Remove duplicates
    participant_label = sorted(set(participant_label))
    # Remove labels not found
    found_label = sorted(set(participant_label) & set(all_participants))
    if not found_label:
        raise BIDSError(
            'Could not find participants [{}]'.format(', '.join(participant_label)), bids_dir
        )

    # Warn if some IDs were not found
    notfound_label = sorted(set(participant_label) - set(all_participants))
    if notfound_label:
        exc = BIDSError(
            'Some participants were not found: {}'.format(', '.join(notfound_label)), bids_dir
        )
        if strict:
            raise exc
        warnings.warn(exc.msg, BIDSWarning, stacklevel=2)

    return found_label


def collect_data(
    bids_dir,
    participant_label,
    session_label=None,
    filters=None,
    bids_validate=True,
    ignore=None,
):
    """Use pybids to retrieve the input data for a given participant."""
    import yaml

    if isinstance(bids_dir, BIDSLayout):
        layout = bids_dir
    else:
        layout = BIDSLayout(str(bids_dir), validate=bids_validate)

    # Coerce to list
    ignore = ignore or []

    queries = {
        'fmap': {'datatype': 'fmap'},
        't2w': {'datatype': 'anat', 'suffix': 'T2w'},
        't1w': {'datatype': 'anat', 'suffix': 'T1w'},
        'roi': {'datatype': 'anat', 'suffix': 'roi'},
        # Collect every part; qsiplan's grouping performs the authoritative
        # split (a part-phase file becomes its magnitude's companion, real/imag
        # are dropped with a warning), so we must not pre-filter on part here.
        'dwi': {'datatype': 'dwi', 'suffix': 'dwi'},
    }
    bids_filters = filters or {}
    for acq in queries.keys():
        entities = bids_filters.get(acq, {})

        if ('session' in entities.keys()) and (session_label is not None):
            config.loggers.workflow.warning(
                'BIDS filter file value for session may conflict with values specified '
                'on the command line'
            )
        queries[acq]['session'] = session_label or Query.OPTIONAL
        queries[acq].update(entities)

    subj_data = {
        dtype: sorted(
            layout.get(
                return_type='file',
                subject=participant_label,
                extension=['nii', 'nii.gz'],
                **query,
            )
        )
        for dtype, query in queries.items()
    }
    # Remove data types that are in the ignore list (this will catch t2w)
    for dtype in subj_data.keys():
        if dtype in ignore:
            subj_data[dtype] = []

    config.loggers.workflow.log(
        25,
        f'Collected data:\n{yaml.dump(subj_data, default_flow_style=False, indent=4)}',
    )
    # Check that all DWI scans have at least 16 volumes
    bad_dwi_files = []
    for dwi_file in subj_data['dwi']:
        if os.stat(dwi_file).st_size == 0:
            # Skip empty files for testing purposes
            continue

        img = nb.load(dwi_file)
        if img.ndim != 4:
            raise RuntimeError(f'DWI file not 4D: {dwi_file}')
        elif img.shape[3] < 16:
            bad_dwi_files.append(dwi_file)

    if bad_dwi_files:
        config.loggers.workflow.warning(
            f'The following DWI scans have fewer than 16 volumes: {", ".join(bad_dwi_files)}. '
            'These are most likely short reverse-phase-encoded (RPE) scans meant for distortion '
            'correction. If so, please organize them as EPI field maps instead. '
            'Otherwise, you may ignore this warning.'
        )

    return subj_data, layout


def _generated_by(dataset_dir):
    """Describe the pipeline that wrote a derivatives dataset, e.g. ``sMRIPrep 0.21.0``."""
    description = Path(dataset_dir) / 'dataset_description.json'
    try:
        generated_by = json.loads(description.read_text()).get('GeneratedBy') or []
    except (OSError, ValueError):
        return None

    if not generated_by:
        return None

    name = generated_by[0].get('Name')
    version = generated_by[0].get('Version')
    return ' '.join(str(part) for part in (name, version) if part) or None


def _anatomical_reference_setting(subject_dir):
    """Read how fMRIPrep built a subject's anatomical reference from its run configuration.

    fMRIPrep leaves its settings in ``sub-<label>[/ses-<label>]/log/<run>/fmriprep.toml``.
    Releases with ``--subject-anatomical-reference`` record it in the ``workflow``
    section; older ones record ``longitudinal``, which became ``unbiased``.
    sMRIPrep writes no such file.

    Returns
    -------
    str or None
        ``first-lex``, ``unbiased`` or ``sessionwise``, or ``None`` when no run
        configuration records it or the recorded runs disagree.
    """
    import tomllib

    settings = set()
    for path in sorted(Path(subject_dir).glob('**/log/*/fmriprep.toml')):
        try:
            workflow = tomllib.loads(path.read_text()).get('workflow') or {}
        except (OSError, ValueError):
            continue

        setting = workflow.get('subject_anatomical_reference')
        if setting is None and 'longitudinal' in workflow:
            setting = 'unbiased' if workflow['longitudinal'] else 'first-lex'

        if setting is not None:
            settings.add(setting)

    return settings.pop() if len(settings) == 1 else None


def anatomical_reference_mismatch(precomputed, requested):
    """Explain when a precomputed reference was not built the way QSIPrep was asked to.

    With ``--derivatives``, *QSIPrep* reuses the derivatives' anatomical reference
    as it is, so ``--subject-anatomical-reference`` only selects a session's
    reference (``sessionwise``) and does not change how the reference was built.

    Parameters
    ----------
    precomputed : dict
        The output of :func:`collect_anatomical_derivatives`.
    requested : str
        *QSIPrep*'s ``--subject-anatomical-reference``.

    Returns
    -------
    str or None
        A warning message, or ``None`` when there is nothing to warn about.
    """
    used = precomputed.get('subject_anatomical_reference')
    source = precomputed.get('generated_by') or 'the derivatives pipeline'
    dataset = precomputed['dataset']
    if requested == 'sessionwise' and not precomputed.get('session'):
        # Needs no run configuration: the reference's name says it
        return (
            '--subject-anatomical-reference is "sessionwise", but the T1w reference in '
            f'derivatives dataset "{dataset}" has no session entity: it is one reference '
            'for the whole subject. Each session is processed separately, but all of them '
            f'use that reference. For a reference per session, rerun {source} with '
            '"--subject-anatomical-reference sessionwise" or drop --derivatives.'
        )

    if used is None:
        if requested != 'unbiased':
            return None

        return (
            '--subject-anatomical-reference unbiased is not applied to the T1w reference '
            f'from derivatives dataset "{dataset}": QSIPrep reuses that reference as it '
            f'is, and the dataset does not record how {source} built it. Check that it '
            'was run with "--subject-anatomical-reference unbiased" (or --longitudinal), '
            'or drop --derivatives to build the reference in QSIPrep.'
        )

    if used == requested:
        return None

    return (
        f'--subject-anatomical-reference is "{requested}", but {source} built the T1w '
        f'reference in derivatives dataset "{dataset}" with "{used}". QSIPrep reuses that '
        f'reference as it is, so its anatomical space follows "{used}". To get '
        f'"{requested}", rerun {source} with "--subject-anatomical-reference {requested}" '
        'or drop --derivatives.'
    )


def collect_anatomical_derivatives(
    derivatives,
    subject_id,
    anat_images,
    session_id=None,
    contrast='T1w',
):
    """Find a precomputed anatomical reference for one subject in sMRIPrep-style derivatives.

    sMRIPrep, and fMRIPrep's anatomical stage, write the preprocessed anatomical
    reference (``desc-preproc``), its brain mask (``desc-brain_mask``), the
    transforms from each input image to the reference (``from-orig_to-<contrast>``)
    and composite transforms to and from each template
    (``from-<contrast>_to-<template>_mode-image_xfm.h5`` and its inverse), plus
    the tissue classes on the reference's grid (``dseg``) and, when they ran
    FreeSurfer, its ``aseg`` (``desc-aseg_dseg``).

    Parameters
    ----------
    derivatives : dict
        Derivatives datasets to search, as ``{name: path}``.
    subject_id : str
        The participant label, without ``sub-``.
    anat_images : list of str
        The raw anatomical images of ``contrast`` that QSIPrep collected, in order.
        The returned ``template_transforms`` follow this order.
    session_id : str, optional
        With ``--subject-anatomical-reference sessionwise``, the session being
        processed. A reference from that session is preferred to one without a
        session entity.
    contrast : str, optional
        The anatomical contrast (``T1w`` or ``T2w``).

    Returns
    -------
    dict or None
        ``None`` when no dataset has a reference for the subject. Otherwise a
        dictionary with the keys ``dataset`` (the derivatives name),
        ``generated_by`` (e.g. ``sMRIPrep 0.21.0``, or ``None``),
        ``subject_anatomical_reference`` (how fMRIPrep built the reference, from
        its run configuration, or ``None``), ``anat_preproc``,
        ``anat_mask``, ``anat_dseg`` (the tissue classes, or ``None``),
        ``anat_aseg`` (FreeSurfer's ``aseg``, or ``None``), ``template_transforms``
        (one per entry of ``anat_images``),
        and ``transforms``, mapping each template name (with any cohort folded in
        as ``Template+cohort``) to its ``forward`` and ``reverse`` transform files.

    Raises
    ------
    ValueError
        If several datasets, or several references in one dataset, match.
    FileNotFoundError
        If a matched dataset lacks the brain mask or an input-to-reference
        transform, or a matched file cannot be read (e.g. it was not fetched).
    """
    from ..data import load as load_data

    found = []
    for name, root in (derivatives or {}).items():
        subject_dir = Path(root) / f'sub-{subject_id}'
        if not subject_dir.is_dir():
            continue

        files = []
        for path in sorted(subject_dir.rglob(f'sub-{subject_id}_*')):
            if path.parent.name != 'anat':
                continue
            entities, suffix, extension = _parse_bids_name(path)
            files.append((path, entities, suffix, extension))

        candidates = [
            (path, entities)
            for path, entities, suffix, extension in files
            if suffix == contrast
            and extension in ('.nii.gz', '.nii')
            and entities.get('desc') == 'preproc'
            and 'space' not in entities
        ]
        if session_id is not None:
            matched = [c for c in candidates if c[1].get('ses') == session_id] or [
                c for c in candidates if 'ses' not in c[1]
            ]
        else:
            # A session's reference only stands in for a subject-level one when that
            # session is among the ones being processed
            image_sessions = {_parse_bids_name(image)[0].get('ses') for image in anat_images}
            matched = [c for c in candidates if 'ses' not in c[1]] or [
                c for c in candidates if c[1].get('ses') in image_sessions
            ]

        if not matched:
            continue

        if len(matched) > 1:
            listing = ', '.join(str(path) for path, _ in matched)
            raise ValueError(
                f'Derivatives dataset "{name}" has more than one preprocessed {contrast} '
                f'reference for sub-{subject_id}: {listing}. Select one with '
                '--subject-anatomical-reference sessionwise or remove the others.'
            )
        found.append((name, root, files, *matched[0]))

    if not found:
        return None

    if len(found) > 1:
        names = ', '.join(f'"{name}"' for name, *_ in found)
        raise ValueError(
            f'More than one derivatives dataset ({names}) has a preprocessed {contrast} '
            f'reference for sub-{subject_id}. Pass only one of them to --derivatives.'
        )

    name, root, files, anat_preproc, preproc_entities = found[0]
    base = {key: value for key, value in preproc_entities.items() if key != 'desc'}

    def _strip(entities, *keys):
        return {key: value for key, value in entities.items() if key not in keys}

    anat_mask = None
    anat_dseg = anat_aseg = None
    forward, reverse, orig = {}, {}, {}
    for path, entities, suffix, extension in files:
        if (
            suffix == 'mask'
            and extension in ('.nii.gz', '.nii')
            and entities.get('desc') == 'brain'
            and 'space' not in entities
            and _strip(entities, 'desc') == base
        ):
            anat_mask = path
        elif (
            suffix == 'dseg'
            and extension in ('.nii.gz', '.nii')
            and entities.get('desc') in (None, 'aseg')
            and _strip(entities, 'desc') == base
        ):
            # The aseg has SynthSeg's labels; aparc+aseg adds cortical parcels
            if entities.get('desc') == 'aseg':
                anat_aseg = path
            else:
                anat_dseg = path
        elif suffix == 'xfm' and entities.get('mode') == 'image':
            source, target = entities.get('from'), entities.get('to')
            stripped = _strip(entities, 'from', 'to', 'mode')
            if extension == '.h5' and stripped == base:
                if source == contrast and target:
                    forward[target] = path
                elif target == contrast and source:
                    reverse[source] = path
            elif source == 'orig' and target == contrast:
                orig[tuple(sorted(stripped.items()))] = path

    if anat_mask is None:
        raise FileNotFoundError(
            f'Derivatives dataset "{name}" has the {contrast} reference {anat_preproc} '
            'but no brain mask (desc-brain_mask) next to it.'
        )

    # The input-to-reference transforms of this reference: a session's reference
    # was built from that session's images only
    if 'ses' in base:
        orig = {key: path for key, path in orig.items() if dict(key).get('ses') == base['ses']}

    kept_images, dropped_images, template_transforms = [], [], []
    for image in anat_images:
        key = tuple(sorted(_parse_bids_name(image)[0].items()))
        if key in orig:
            kept_images.append(image)
            template_transforms.append(orig[key])
        else:
            dropped_images.append(image)

    if not orig:
        if len(anat_images) != 1:
            raise FileNotFoundError(
                f'Derivatives dataset "{name}" has no from-orig_to-{contrast} transforms '
                f'for the {contrast} reference {anat_preproc}. With several {contrast} '
                'images, each one needs its transform to the reference.'
            )

        # A reference made from a single image is that image: nothing to align
        kept_images, dropped_images = list(anat_images), []
        template_transforms = [load_data('itkIdentityTransform.txt')]
    elif not kept_images:
        listing = ', '.join(str(image) for image in anat_images)
        raise FileNotFoundError(
            f'Derivatives dataset "{name}" has no from-orig_to-{contrast} transform for '
            f'any of the {contrast} images QSIPrep selected ({listing}), so its reference '
            f'{anat_preproc} was computed from other images. Check that the derivatives '
            'were computed from the same images, or drop --derivatives.'
        )

    transforms = {
        template: {'forward': forward[template], 'reverse': reverse[template]}
        for template in sorted(set(forward) & set(reverse))
    }

    needed = [anat_preproc, anat_mask, *template_transforms]
    needed += [path for path in (anat_aseg, anat_dseg) if path is not None]
    needed += [path for pair in transforms.values() for path in pair.values()]
    missing = [str(path) for path in needed if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(
            f'These files in derivatives dataset "{name}" cannot be read (if the dataset '
            f'is managed by DataLad, run "datalad get" on them): {", ".join(missing)}'
        )

    return {
        'dataset': name,
        'generated_by': _generated_by(root),
        'subject_anatomical_reference': _anatomical_reference_setting(
            Path(root) / f'sub-{subject_id}'
        ),
        'session': base.get('ses'),
        'anat_images': [str(image) for image in kept_images],
        'dropped_images': [str(image) for image in dropped_images],
        'anat_preproc': str(anat_preproc),
        'anat_mask': str(anat_mask),
        'anat_aseg': None if anat_aseg is None else str(anat_aseg),
        'anat_dseg': None if anat_dseg is None else str(anat_dseg),
        'template_transforms': [str(path) for path in template_transforms],
        'transforms': {
            template: {key: str(path) for key, path in pair.items()}
            for template, pair in transforms.items()
        },
    }


def write_derivative_description(bids_dir, deriv_dir):
    from qsiprep import __version__

    DOWNLOAD_URL = f'https://github.com/PennLINC/qsiprep/archive/{__version__}.tar.gz'

    desc = {
        'Name': 'qsiprep output',
        'BIDSVersion': '1.1.1',
        'DatasetType': 'derivative',
        'PipelineDescription': {
            'Name': 'qsiprep',
            'Version': __version__,
            'CodeURL': DOWNLOAD_URL,
        },
        'GeneratedBy': [
            {
                'Name': 'qsiprep',
                'Version': __version__,
                'CodeURL': DOWNLOAD_URL,
            }
        ],
        'CodeURL': 'https://github.com/pennlinc/qsiprep',
        'HowToAcknowledge': 'Please cite our paper '
        '(https://www.nature.com/articles/s41592-021-01185-5#citeas), and '
        'include the generated citation boilerplate within the Methods '
        'section of the text.',
    }

    # Keys that can only be set by environment
    if 'QSIPREP_DOCKER_TAG' in os.environ:
        desc['DockerHubContainerTag'] = os.environ['QSIPREP_DOCKER_TAG']
    if 'QSIPREP_SINGULARITY_URL' in os.environ:
        singularity_url = os.environ['QSIPREP_SINGULARITY_URL']
        desc['SingularityContainerURL'] = singularity_url
        try:
            desc['SingularityContainerMD5'] = _get_shub_version(singularity_url)
        except ValueError:
            pass
    if 'QSIPREP_APPTAINER_URL' in os.environ:
        apptainer_url = os.environ['QSIPREP_APPTAINER_URL']
        desc['ApptainerContainerURL'] = apptainer_url
        try:
            desc['ApptainerContainerMD5'] = _get_ahub_version(apptainer_url)
        except ValueError:
            pass

    # Keys deriving from source dataset
    fname = os.path.join(bids_dir, 'dataset_description.json')
    if os.path.exists(fname):
        with open(fname) as fobj:
            orig_desc = json.load(fobj)
    else:
        orig_desc = {}

    if 'DatasetDOI' in orig_desc:
        desc['SourceDatasetsURLs'] = ['https://doi.org/{}'.format(orig_desc['DatasetDOI'])]
    if 'License' in orig_desc:
        desc['License'] = orig_desc['License']

    with open(os.path.join(deriv_dir, 'dataset_description.json'), 'w') as fobj:
        json.dump(desc, fobj, indent=4)


def write_bidsignore(deriv_dir):
    bids_ignore = (
        '*.html',
        'logs/',
        'figures/',  # Reports
        '*_xfm.*',  # Unspecified transform files
        '*.surf.gii',  # Unspecified structural outputs
        # Unspecified functional outputs
        '*_boldref.nii.gz',
        '*_bold.func.gii',
        '*_mixing.tsv',
        '*_timeseries.tsv',
    )
    ignore_file = Path(deriv_dir) / '.bidsignore'

    ignore_file.write_text('\n'.join(bids_ignore) + '\n')


# Issues reported by the BIDS validator that do not stop QSIPrep. These are the
# issues QSIPrep ignored in the legacy validator (bids-validator 1.x), under the codes
# the schema-based validator gives them, and the warnings about recommended metadata.
# Each entry is a partial issue, as the validator's configuration file expects: an
# issue is ignored when it matches every field given. ``location`` is the path from
# the dataset root with a leading slash; without one it is a gitignore-style pattern.
BIDS_VALIDATOR_IGNORE = (
    # Missing recommended metadata. These are warnings, and there are hundreds of
    # them in a typical dataset.
    {'code': 'JSON_KEY_RECOMMENDED'},
    {'code': 'SIDECAR_KEY_RECOMMENDED'},
    # Dataset-level files
    {'code': 'MISSING_DATASET_DESCRIPTION'},
    {'location': '/README'},
    {'location': '/dataset_description.json'},
    {'location': '/participants.tsv'},
    {'code': 'PARTICIPANT_ID_MISMATCH'},
    {'code': 'PHENOTYPE_SUBJECTS_MISSING'},
    {'code': 'AGE_89'},
    # Tabular files. An empty or 'NA' cell is reported as a value of the wrong type.
    {'code': 'TSV_EQUAL_ROWS'},
    {'code': 'TSV_VALUE_INCORRECT_TYPE'},
    {'code': 'TSV_ADDITIONAL_COLUMNS_UNDEFINED'},
    {'code': 'TSV_COLUMN_MISSING', 'subCode': 'filename'},
    {'code': 'TSV_COLUMN_MISSING', 'location': '*_channels.tsv'},
    {'code': 'TSV_COLUMN_MISSING', 'location': '*_electrodes.tsv'},
    # Tasks, events and stimuli
    {'code': 'SIDECAR_KEY_REQUIRED', 'subCode': 'TaskName'},
    {'code': 'TSV_COLUMN_MISSING', 'location': '*_events.tsv'},
    {'code': 'EVENTS_TSV_MISSING'},
    {'code': 'STIMULUS_FILE_MISSING'},
    {'code': 'UNUSED_STIMULUS'},
    {'code': 'SUSPICIOUSLY_LONG_EVENT_DESIGN'},
    {'code': 'SUSPICIOUSLY_SHORT_EVENT_DESIGN'},
    # Number of volumes differing from the number of b-values or b-vectors
    {'code': 'VOLUME_COUNT_MISMATCH'},
)

# Exit status of the BIDS validator when the dataset has errors
BIDS_VALIDATOR_ERROR_STATUS = 16


def _find_bids_validator():
    """Find the ``bids-validator-deno`` command.

    The directory of the running interpreter is searched before ``PATH``, so that the
    validator installed with QSIPrep is found when its environment is not activated.

    Returns
    -------
    str or None
        Path to the command, or None if it is not installed.
    """
    import shutil

    search_path = os.pathsep.join(
        [str(Path(sys.executable).parent), os.environ.get('PATH', os.defpath)]
    )
    return shutil.which('bids-validator-deno', path=search_path)


def _link_participants(bids_dir, view_dir, participants):
    """Fill ``view_dir`` with links to ``bids_dir``, leaving out other participants.

    Every entry at the top of the dataset is linked, except the directories of
    participants that are not in ``participants``. The validator then reads no file
    of the other participants. Hidden entries are linked too: files tracked by
    git-annex are links into ``.git``, and the validator looks for it at the top of
    the dataset it is given.

    Parameters
    ----------
    bids_dir : :obj:`pathlib.Path`
        The BIDS dataset.
    view_dir : :obj:`pathlib.Path`
        An empty directory.
    participants : :obj:`set` of :obj:`str`
        Participant labels to keep, without the ``sub-`` prefix.

    Returns
    -------
    :obj:`list` of :obj:`pathlib.Path`
        The links that were created.
    """
    links = []
    for entry in sorted(bids_dir.absolute().iterdir()):
        if entry.name.startswith('sub-') and entry.is_dir():
            if entry.name[4:] not in participants:
                continue
        link = view_dir / entry.name
        link.symlink_to(entry)
        links.append(link)
    return links


def validate_input_dir(exec_env, bids_dir, participant_label):
    """Run the BIDS validator on the input dataset.

    The dataset is checked with the schema-based BIDS validator
    (``bids-validator-deno``). Issues listed in :data:`BIDS_VALIDATOR_IGNORE` are
    not reported. If participants are requested, the other participants are neither
    validated nor read.

    Parameters
    ----------
    exec_env : :obj:`str`
        Where QSIPrep is running, such as ``'docker'`` or ``'apptainer'``. It is
        used to explain why a participant's data may be missing.
    bids_dir : :obj:`str` or :obj:`pathlib.Path`
        The BIDS dataset.
    participant_label : :obj:`list` of :obj:`str` or None
        Labels of the requested participants, with or without the ``sub-`` prefix.
        All participants are validated if this is empty.

    Raises
    ------
    RuntimeError
        If a requested participant has no directory in ``bids_dir``, if the
        validator finds errors, or if the validator stops before finishing.

    Notes
    -----
    A message is printed, and nothing is validated, if the validator is not
    installed.
    """
    import subprocess
    import tempfile

    bids_dir = Path(bids_dir)
    selected_subs = set()
    ignored_subs = set()
    # Limit validation only to data from requested participants
    if participant_label:
        all_subs = {s.name[4:] for s in bids_dir.glob('sub-*')}
        selected_subs = {s[4:] if s.startswith('sub-') else s for s in participant_label}
        bad_labels = selected_subs.difference(all_subs)
        if bad_labels:
            error_msg = (
                'Data for requested participant(s) label(s) not found. Could '
                'not find data for participant(s): %s. Please verify the requested '
                'participant labels.'
            )
            if exec_env == 'docker':
                error_msg += (
                    ' This error can be caused by the input data not being '
                    'accessible inside the docker container. Please make sure all '
                    'volumes are mounted properly (see https://docs.docker.com/'
                    'engine/reference/commandline/run/#mount-volume--v---read-only)'
                )
            if exec_env == 'singularity':
                error_msg += (
                    ' This error can be caused by the input data not being '
                    'accessible inside the singularity container. Please make sure '
                    'all paths are mapped properly (see https://www.sylabs.io/'
                    'guides/3.0/user-guide/bind_paths_and_mounts.html)'
                )
            if exec_env == 'apptainer':
                error_msg += (
                    ' This error can be caused by the input data not being '
                    'accessible inside the Apptainer container. Please make sure '
                    'all paths are mapped properly (see https://apptainer.org/'
                    'docs/user/main/bind_paths_and_mounts.html)'
                )

            raise RuntimeError(error_msg % ','.join(sorted(bad_labels)))

        ignored_subs = all_subs.difference(selected_subs)

    validator = _find_bids_validator()
    if validator is None:
        print('bids-validator-deno does not appear to be installed', file=sys.stderr)
        return

    # Keep Deno from looking for a newer release of itself, and from waiting for an
    # answer on the terminal if it wants a permission it was not given.
    env = dict(os.environ, DENO_NO_UPDATE_CHECK='1', DENO_NO_PROMPT='1')

    with tempfile.TemporaryDirectory(prefix='qsiprep-bids-validator-') as tmp_dir:
        config_file = Path(tmp_dir) / 'config.json'
        config_file.write_text(json.dumps({'ignore': list(BIDS_VALIDATOR_IGNORE)}))

        dataset = bids_dir
        links = []
        if ignored_subs:
            dataset = Path(tmp_dir) / 'dataset'
            dataset.mkdir()
            links = _link_participants(bids_dir, dataset, selected_subs)

        try:
            status = subprocess.call(
                [validator, str(dataset), '--config', str(config_file)],
                env=env,
            )
        finally:
            # Remove the links here, so that deleting the temporary directory
            # cannot follow one of them into the dataset.
            for link in links:
                link.unlink()

    if status == BIDS_VALIDATOR_ERROR_STATUS:
        raise RuntimeError(
            f'The BIDS validator found errors in {bids_dir}; they are listed above. '
            'Fix them and run QSIPrep again. --skip-bids-validation runs QSIPrep '
            'without validating the dataset.'
        )
    if status != 0:
        raise RuntimeError(
            f'The BIDS validator stopped with exit status {status} before it finished '
            f'checking {bids_dir}. --skip-bids-validation runs QSIPrep without '
            'validating the dataset.'
        )


def _get_shub_version(singularity_url):
    raise ValueError('Not yet implemented')


def _get_ahub_version(apptainer_url):
    raise ValueError('Not yet implemented')


def update_metadata_from_nifti_header(metadata, nifti_file):
    """Update a BIDS metadata dictionary with info from a NIfTI header.

    Code borrowed from CuBIDS.
    """
    img = nb.load(nifti_file)
    # get important info from niftis
    obliquity = np.any(nb.affines.obliquity(img.affine) > 1e-4)
    voxel_sizes = img.header.get_zooms()
    matrix_dims = img.shape
    # add nifti info to corresponding sidecars​

    metadata['Obliquity'] = str(obliquity)
    metadata['VoxelSizeDim1'] = float(voxel_sizes[0])
    metadata['VoxelSizeDim2'] = float(voxel_sizes[1])
    metadata['VoxelSizeDim3'] = float(voxel_sizes[2])
    metadata['Dim1Size'] = matrix_dims[0]
    metadata['Dim2Size'] = matrix_dims[1]
    metadata['Dim3Size'] = matrix_dims[2]
    if img.ndim == 4:
        metadata['NumVolumes'] = matrix_dims[3]
    elif img.ndim == 3:
        metadata['NumVolumes'] = 1.0
    orient = nb.orientations.aff2axcodes(img.affine)
    metadata['ImageOrientation'] = ''.join(orient) + '+'


def parse_bids_for_age_months(
    bids_root: str | Path,
    subject_id: str,
    session_label: str | None = None,
) -> int | None:
    """Query the BIDS metadata files for participant age, in chronological months.

    Given a BIDS root, query the BIDS metadata files for participant age, and return in
    chronological months.

    The heuristic followed is:
    1) Check `sub-<subject>[/ses-<session>]/<sub-<subject>[_ses-<session>]_scans.tsv
    2) Check `sub-<subject>/sub-<subject>_sessions.tsv`
    3) Check `<root>/participants.tsv`

    Notes
    -----
    This function is derived from sources licensed under the Apache-2.0 terms.
    The original function this work derives from is found at:
    https://github.com/nipreps/nibabies/blob/7efc8c96d109cb755258209d83b1e164c481cf4e/
    nibabies/utils/bids.py#L218

    Copyright The NiPreps Developers <nipreps@gmail.com>

    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.

    We support and encourage derived works from this project, please read
    about our expectations at

        https://www.nipreps.org/community/licensing/
    """
    if subject_id.startswith('sub-'):
        subject_id = subject_id[4:]
    if session_label and session_label.startswith('ses-'):
        session_label = session_label[4:]

    # Play nice with sessions
    subject = f'sub-{subject_id}'
    session = f'ses-{session_label}' if session_label else ''
    prefix = f'{subject}' + (f'_{session}' if session else '')

    subject_level = session_level = Path(bids_root) / subject
    if session_label:
        session_level = subject_level / session

    age = None

    scans_tsv = session_level / f'{prefix}_scans.tsv'
    if scans_tsv.exists():
        age = _get_age_from_tsv(
            scans_tsv,
            index_column='filename',
            index_value=r'^anat.*',
        )

    if age is not None:
        return age

    sessions_tsv = subject_level / f'{subject}_sessions.tsv'
    if sessions_tsv.exists() and session_label is not None:
        age = _get_age_from_tsv(sessions_tsv, index_column='session_id', index_value=session)

    if age is not None:
        return age

    participants_tsv = Path(bids_root) / 'participants.tsv'
    if participants_tsv.exists() and age is None:
        age = _get_age_from_tsv(
            participants_tsv, index_column='participant_id', index_value=subject
        )

    return age


def _get_age_from_tsv(
    bids_tsv: Path,
    index_column: str | None = None,
    index_value: str | None = None,
) -> float | None:
    """Get age from TSV.

    Notes
    -----
    This function is derived from sources licensed under the Apache-2.0 terms.
    The original function this work derives from is found at:
    https://github.com/nipreps/nibabies/blob/7efc8c96d109cb755258209d83b1e164c481cf4e/
    nibabies/utils/bids.py#L275

    Copyright The NiPreps Developers <nipreps@gmail.com>

    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.

    We support and encourage derived works from this project, please read
    about our expectations at

        https://www.nipreps.org/community/licensing/
    """
    df = pd.read_csv(str(bids_tsv), sep='\t')
    age_col = None

    for column in ('age_weeks', 'age_months', 'age_years', 'age'):
        if column in df.columns:
            age_col = column
            break
    if age_col is None:
        return

    df = df[df[index_column].str.fullmatch(index_value)]

    # Multiple indices may be present after matching
    if len(df) > 1:
        warnings.warn(
            f'Multiple matches for {index_column}:{index_value} found in {bids_tsv.name}.',
            stacklevel=1,
        )

    try:
        # extract age value from row
        age = float(df.loc[df.index[0], age_col].item())
    except Exception:  # noqa: BLE001
        return

    if age_col == 'age':
        # verify age is in months
        bids_json = bids_tsv.with_suffix('.json')
        age_units = _get_age_units(bids_json)
        if age_units is False:
            raise FileNotFoundError(
                f'Could not verify age unit for {bids_tsv.name} - ensure a sidecar JSON '
                'describing column `age` units is available.'
            )
    else:
        age_units = age_col.split('_')[-1]

    age_months = age_to_months(age, units=age_units)
    return age_months


def _get_age_units(bids_json: Path) -> ty.Literal['weeks', 'months', 'years', False]:
    """Get age units.

    Notes
    -----
    This function is derived from sources licensed under the Apache-2.0 terms.
    The original function this work derives from is found at:
    https://github.com/nipreps/nibabies/blob/7efc8c96d109cb755258209d83b1e164c481cf4e/
    nibabies/utils/bids.py#L321

    Copyright The NiPreps Developers <nipreps@gmail.com>

    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.

    We support and encourage derived works from this project, please read
    about our expectations at

        https://www.nipreps.org/community/licensing/
    """
    try:
        data = json.loads(bids_json.read_text())
    except (json.JSONDecodeError, OSError):
        return False

    units = data.get('age', {}).get('Units', '')
    if not isinstance(units, str):
        # Multiple units consfuse us
        return False

    if units.lower() in SUPPORTED_AGE_UNITS:
        return units.lower()
    return False


def age_to_months(age: int | float, units: ty.Literal['weeks', 'months', 'years']) -> int:
    """Convert a given age, in either "weeks", "months", or "years", into months.

    Notes
    -----
    This function is derived from sources licensed under the Apache-2.0 terms.
    The original function this work derives from is found at:
    https://github.com/nipreps/nibabies/blob/7efc8c96d109cb755258209d83b1e164c481cf4e/
    nibabies/utils/bids.py#L337

    Copyright The NiPreps Developers <nipreps@gmail.com>

    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.

    We support and encourage derived works from this project, please read
    about our expectations at

        https://www.nipreps.org/community/licensing/

    Examples
    --------
    >>> age_to_months(1, "years")
    12
    >>> age_to_months(0.5, "years")
    6
    >>> age_to_months(2, "weeks")
    0
    >>> age_to_months(3, "weeks")
    1
    >>> age_to_months(8, "months")
    8
    """
    WEEKS_TO_MONTH = 0.230137
    YEARS_TO_MONTH = 12

    if units == 'weeks':
        age *= WEEKS_TO_MONTH
    elif units == 'years':
        age *= YEARS_TO_MONTH
    return int(round(age))


# Upper age bound in months for each cohort, in cohort order starting at 1.
COHORT_KEY = {
    'MNIInfant': (2, 5, 8, 11, 14, 17, 21, 27, 33, 44, 60),
    'UNCInfant': (8, 12, 24),
}


def cohort_by_months(template, months):
    """Produce a recommended cohort based on partipants age.

    Notes
    -----
    This function is derived from sources licensed under the Apache-2.0 terms.
    The original function this work derives from is found at:
    https://github.com/nipreps/nibabies/blob/7efc8c96d109cb755258209d83b1e164c481cf4e/
    nibabies/utils/misc.py#L50

    Copyright The NiPreps Developers <nipreps@gmail.com>

    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.

    We support and encourage derived works from this project, please read
    about our expectations at

        https://www.nipreps.org/community/licensing/
    """
    ages = COHORT_KEY.get(template)
    if ages is None:
        raise KeyError('Template cohort information does not exist.')

    for cohort, age in enumerate(ages, 1):
        if months <= age:
            return cohort
    raise KeyError('Age exceeds all cohorts!')
