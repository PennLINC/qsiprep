"""Multi-session anatomicals: the merge and the T2w are anchored, and checked.

A subject's anatomical images from different sessions can sit centimeters apart in
scanner coordinates. The merge registration used to start from the headers, and on
one participant (34 mm between sessions) it settled 114-156 mm away for 3 of 10
ANTs seeds, leaving a template with two heads. The T2w template went through the
same merge and then through a rotation search against the T1w, and the half-head
T2w that came out was DRBUDDI's structural target in every session.

The merge now starts from the centers of mass, which converged for all 10 seeds.
A T2w no longer has a merge of its own: each one starts from the transform of the
T1w from its session, which the T1w merge has already estimated. A merge whose
images disagree, and a T2w that does not cover the brain, stop the run.
"""

import shutil

import nibabel as nb
import numpy as np
import pytest
from nipype.interfaces.base import isdefined


def _config(reference='first-lex'):
    from qsiprep import config

    config.execution.sloppy = False
    config.nipype.omp_nthreads = 1
    config.workflow.anat_modality = 'T1w'
    config.workflow.anat_biascorrect = 'n4'
    config.workflow.subject_anatomical_reference = reference
    return config


def _node(wf, name):
    return next(n for n in wf._get_all_nodes() if n.name == name)


def _has(wf, name):
    return any(n.name == name for n in wf._get_all_nodes())


T1W = [
    '/data/sub-1/ses-01/anat/sub-1_ses-01_T1w.nii.gz',
    '/data/sub-1/ses-01/anat/sub-1_ses-01_run-2_T1w.nii.gz',
    '/data/sub-1/ses-03/anat/sub-1_ses-03_T1w.nii.gz',
]


def test_t2ws_pair_with_the_t1ws_of_their_session():
    from qsiprep.utils.bids import same_session_images

    t2w = [
        '/data/sub-1/ses-01/anat/sub-1_ses-01_T2w.nii.gz',
        '/data/sub-1/ses-02/anat/sub-1_ses-02_T2w.nii.gz',
        '/data/sub-1/ses-03/anat/sub-1_ses-03_acq-fast_T2w.nii.gz',
    ]
    assert same_session_images(t2w, T1W) == [
        (T1W[0], T1W[1]),
        (),
        (T1W[2],),
    ]


def test_without_sessions_every_image_shares_one_session():
    from qsiprep.utils.bids import same_session_images

    t1w = ['/data/sub-1/anat/sub-1_run-1_T1w.nii.gz', '/data/sub-1/anat/sub-1_run-2_T1w.nii.gz']
    t2w = ['/data/sub-1/anat/sub-1_T2w.nii.gz']
    assert same_session_images(t2w, t1w) == [tuple(t1w)]


def test_session_transform_takes_the_first_anchor_the_template_kept():
    from qsiprep.workflows.anatomical.volume import _session_transform

    valid = [T1W[1], T1W[2]]
    transforms = [['/x/reg_0.mat'], ['/x/reg_1.mat']]
    # T1W[0] was dropped by TemplateDimensions; the session's other T1w anchors it
    assert _session_transform([T1W[0], T1W[1]], valid, transforms) == '/x/reg_0.mat'
    assert _session_transform([T1W[2]], valid, transforms) == '/x/reg_1.mat'
    # A single-image template: nipype passes one-item lists as the item
    assert _session_transform([T1W[2]], T1W[2], '/x/identity.txt') == '/x/identity.txt'
    assert _session_transform([T1W[2]], T1W[2], ['/x/identity.txt']) == '/x/identity.txt'


def test_session_transform_stops_when_no_anchor_was_kept():
    from qsiprep.workflows.anatomical.volume import _session_transform

    with pytest.raises(RuntimeError, match='sub-1_ses-01_T1w.nii.gz'):
        _session_transform([T1W[0]], [T1W[2]], [['/x/reg_0.mat']])


def test_anchored_t2w_skips_the_rotation_search():
    from qsiprep.workflows.anatomical.volume import init_t2w_preproc_wf

    _config()
    wf = init_t2w_preproc_wf(num_t2ws=2, t2w_anchors=[(T1W[0],), ()], name='mixed_t2w')
    anchored = wf.get_node('t2w_to_acpc_0_wf')
    searched = wf.get_node('t2w_to_acpc_1_wf')

    assert _has(anchored, 'session_transform')
    assert not _has(anchored, 'rotation_search')
    assert _node(anchored, 'session_transform').inputs.anchors == [T1W[0]]
    assert _has(searched, 'rotation_search')
    assert not _has(searched, 'session_transform')

    # Neither falls back to affine.json's center-of-mass initialization
    for sub_wf in (anchored, searched):
        coreg = _node(sub_wf, 't2_brain_to_t1_brain')
        assert not isdefined(coreg.inputs.initial_moving_transform_com)

    # There is no T2w merge any more: each T2w is resampled into ACPC once
    assert not _has(wf, 'anat_merge_wf')
    assert _has(wf, 'average_t2w')
    assert _has(wf, 'average_unfatsat')
    assert 'from the same session or' in wf.__postdesc__


def test_initial_transforms_list_the_acpc_transform_first():
    """Test that ACPC -> T1w template is applied before template -> session T1w.

    antsRegistration applies the first-listed initial moving transform to a
    fixed-image point first (see the last test).
    """
    from qsiprep.workflows.anatomical.volume import init_t2w_to_acpc_wf

    _config()
    wf = init_t2w_to_acpc_wf(anchors=(T1W[0],), name='anchored')
    edges = {
        (src.name, dest.name): meta['connect'] for src, dest, meta in wf._graph.edges(data=True)
    }
    assert ('acpc_transform', 'in1') in edges[('inputnode', 'initial_transforms')]
    assert ('transform', 'in2') in edges[('session_transform', 'initial_transforms')]
    assert edges[('initial_transforms', 't2_brain_to_t1_brain')] == [
        ('out', 'initial_moving_transform')
    ]


def _rigid(angle_deg, translation, center=(0.0, 0.0, 0.0)):
    """Return a 4x4 point map: rotation about z around ``center``, then a translation."""
    theta = np.radians(angle_deg)
    rot = np.array(
        [[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]]
    )
    center = np.asarray(center)
    out = np.eye(4)
    out[:3, :3] = rot
    out[:3, 3] = center - rot @ center + np.asarray(translation)
    return out


def _write_transform(path, matrix):
    import SimpleITK as sitk

    from qsiprep.interfaces.itk import affine_from_matrix

    sitk.WriteTransform(affine_from_matrix(matrix), str(path))
    return str(path)


def test_one_t2w_is_not_averaged():
    from qsiprep.workflows.anatomical.volume import init_t2w_preproc_wf

    _config()
    wf = init_t2w_preproc_wf(num_t2ws=1, t2w_anchors=[(T1W[2],)], name='one_t2w')
    assert not _has(wf, 'average_t2w')
    assert 'same session.' in wf.__postdesc__
    assert 'averaged' not in wf.__postdesc__


def test_unanchored_t2ws_keep_the_rotation_search():
    from qsiprep.workflows.anatomical.volume import init_t2w_preproc_wf

    _config()
    wf = init_t2w_preproc_wf(num_t2ws=2, name='no_anchors')
    assert _has(wf.get_node('t2w_to_acpc_0_wf'), 'rotation_search')
    assert _has(wf.get_node('t2w_to_acpc_1_wf'), 'rotation_search')
    assert 'same session' not in wf.__postdesc__


def test_anchor_count_must_match_the_t2ws():
    from qsiprep.workflows.anatomical.volume import init_t2w_preproc_wf

    _config()
    with pytest.raises(ValueError, match='2 sets of T2w anchors for 3'):
        init_t2w_preproc_wf(num_t2ws=3, t2w_anchors=[(), ()])


@pytest.mark.parametrize('reference', ['first-lex', 'unbiased'])
def test_merge_starts_from_the_centers_of_mass_and_is_checked(reference):
    from qsiprep.workflows.anatomical.volume import init_anat_template_wf

    _config(reference)
    wf = init_anat_template_wf(num_images=2)
    for node in wf._get_all_nodes():
        if node.name.startswith('reg_'):
            assert node.inputs.initial_moving_transform_com == 1, node.fullname
    assert _has(wf, 'check_merge')
    assert 'centers of mass' in wf.__desc__

    edges = {
        (src.name, dest.name): meta['connect'] for src, dest, meta in wf._graph.edges(data=True)
    }
    # The template leaves the workflow only through the check
    assert ('out_file', 'template') in edges[('check_merge', 'outputnode')]
    assert ('out_file', 'bias_corrected') in edges[('check_merge', 'outputnode')]


def _write(path, data, affine=None):
    nb.Nifti1Image(data.astype('float32'), np.eye(4) if affine is None else affine).to_filename(
        str(path)
    )
    return str(path)


def _head(shape=(40, 48, 40), shift=0):
    """Make a textured ellipsoid, shifted along the first axis."""
    rng = np.random.default_rng(7)
    grid = np.indices(shape).astype('float32')
    center = np.array(shape)[:, None, None, None] / 2
    center[0] += shift
    inside = (((grid - center) / (np.array(shape)[:, None, None, None] / 3)) ** 2).sum(0) < 1
    texture = 100 + 40 * np.sin(grid[0] / 2) * np.cos(grid[1] / 3) + rng.normal(0, 2, shape)
    return np.where(inside, texture, 0)


def test_merge_check_passes_aligned_images(tmp_path):
    from qsiprep.interfaces.anatomical import CheckMergeAlignment

    first = _write(tmp_path / 'first.nii.gz', _head())
    second = _write(tmp_path / 'second.nii.gz', _head() * 1.3)
    mask = _write(tmp_path / 'mask.nii.gz', (_head() > 0).astype(float))
    result = CheckMergeAlignment(in_file=first, aligned_images=[first, second], mask=mask).run(
        cwd=str(tmp_path)
    )
    assert result.outputs.out_file == first
    assert result.outputs.correlations[1] > 0.95


def test_merge_check_stops_a_merge_with_two_heads(tmp_path):
    from qsiprep.interfaces.anatomical import CheckMergeAlignment

    first = _write(tmp_path / 'first.nii.gz', _head())
    moved = _write(tmp_path / 'moved.nii.gz', _head(shift=14))
    mask = _write(tmp_path / 'mask.nii.gz', (_head() > 0).astype(float))
    with pytest.raises(RuntimeError, match=r'sub-1_ses-03_T1w\.nii\.gz \(correlation'):
        CheckMergeAlignment(
            in_file=first,
            aligned_images=[first, moved],
            mask=mask,
            source_files=['/b/sub-1_ses-01_T1w.nii.gz', '/b/sub-1_ses-03_T1w.nii.gz'],
        ).run(cwd=str(tmp_path))


def test_t2w_check_passes_a_t2w_on_the_brain(tmp_path):
    from qsiprep.interfaces.anatomical import CheckT2wPlacement

    head = _head()
    brain = (head > 0).astype(float)
    t2w = _write(tmp_path / 't2w.nii.gz', head)
    result = CheckT2wPlacement(
        in_file=t2w,
        in_unfatsat=t2w,
        t2w_mask=_write(tmp_path / 't2w_mask.nii.gz', brain),
        anat_mask=_write(tmp_path / 'anat_mask.nii.gz', brain),
    ).run(cwd=str(tmp_path))
    assert result.outputs.coverage == pytest.approx(1.0)
    assert result.outputs.dice == pytest.approx(1.0)
    assert result.outputs.out_file == t2w


def test_t2w_check_stops_a_cut_off_t2w(tmp_path):
    """Test that a T2w missing part of the brain stops the run, as sub-19441's did."""
    from qsiprep.interfaces.anatomical import CheckT2wPlacement

    head = _head()
    brain = (head > 0).astype(float)
    cut = head.copy()
    cut[: head.shape[0] // 2] = 0
    t2w = _write(tmp_path / 't2w.nii.gz', cut)
    with pytest.raises(RuntimeError, match=r'sub-1_ses-03_T2w\.nii\.gz did not land'):
        CheckT2wPlacement(
            in_file=t2w,
            in_unfatsat=t2w,
            t2w_mask=_write(tmp_path / 't2w_mask.nii.gz', (cut > 0).astype(float)),
            anat_mask=_write(tmp_path / 'anat_mask.nii.gz', brain),
            source_file='/b/sub-1_ses-03_T2w.nii.gz',
        ).run(cwd=str(tmp_path))


def test_t2w_check_stops_a_t2w_beside_the_brain(tmp_path):
    from qsiprep.interfaces.anatomical import CheckT2wPlacement

    brain = (_head() > 0).astype(float)
    # Full coverage, but the T2w's own brain sits elsewhere
    t2w = _write(tmp_path / 't2w.nii.gz', np.full(brain.shape, 50.0))
    with pytest.raises(RuntimeError, match='Dice'):
        CheckT2wPlacement(
            in_file=t2w,
            in_unfatsat=t2w,
            t2w_mask=_write(tmp_path / 't2w_mask.nii.gz', (_head(shift=12) > 0).astype(float)),
            anat_mask=_write(tmp_path / 'anat_mask.nii.gz', brain),
        ).run(cwd=str(tmp_path))


def test_ants_applies_the_first_initial_transform_first(tmp_path):
    """Test that antsRegistration chains its initial moving transforms, first-listed first.

    nipype writes them all after one ``--initial-moving-transform`` flag. With zero
    iterations, the collapsed output is the initialization itself. Neither transform
    alone, nor the other order, comes within 3 mm of the expected map.

    Guarded with ``shutil.which``: skips locally, runs in CircleCI's ``unit_tests``
    job, which uses the ``pennlinc/qsiprep:test`` image.
    """
    if shutil.which('antsRegistration') is None:
        pytest.skip('antsRegistration required for this test')
    from nipype.interfaces import ants

    from qsiprep.interfaces.itk import linear_transform_matrix

    first = _rigid(12.0, (3.0, -26.0, 5.0), center=(0.0, 22.0, 10.0))
    second = _rigid(4.0, (20.0, -15.0, 25.0), center=(5.0, -18.0, 18.0))
    image = _write(tmp_path / 'image.nii.gz', _head())
    reg = ants.Registration(
        fixed_image=image,
        moving_image=image,
        initial_moving_transform=[
            _write_transform(tmp_path / 'first.txt', first),
            _write_transform(tmp_path / 'second.txt', second),
        ],
        transforms=['Rigid'],
        transform_parameters=[(0.1,)],
        metric=['MeanSquares'],
        metric_weight=[1.0],
        radius_or_number_of_bins=[32],
        number_of_iterations=[[0]],
        convergence_threshold=[1e-6],
        convergence_window_size=[10],
        smoothing_sigmas=[[0]],
        shrink_factors=[[1]],
        collapse_output_transforms=True,
        output_transform_prefix=str(tmp_path / 'out_'),
        dimension=3,
    )
    reg.terminal_output = 'allatonce'
    reg.resource_monitor = False
    result = reg.run(cwd=str(tmp_path))
    np.testing.assert_allclose(
        linear_transform_matrix(result.outputs.forward_transforms[0]), second @ first, atol=1e-3
    )


@pytest.mark.parametrize(
    ('num_t2ws', 'anchors'),
    [(1, [(T1W[0],)]), (1, None), (2, [(T1W[0],), ()])],
)
def test_t2ws_from_a_node_reach_their_registrations(num_t2ws, anchors, tmp_path):
    """Test that each T2w reaches its own registration when a node supplies the T2ws.

    The subject workflow feeds them from ``bidssrc``, which hands a single T2w
    over as a bare path rather than a one-item list. nipype removes the identity
    nodes between, refuses two inline connection functions in series, and
    evaluates the remaining one on what ``bidssrc`` gave.
    """
    import re
    from copy import deepcopy

    from nipype.interfaces import utility as niu
    from nipype.pipeline import engine as pe
    from nipype.pipeline.engine.utils import evaluate_connect_function, generate_expanded_graph

    from qsiprep.workflows.anatomical.volume import init_t2w_preproc_wf

    _config()
    paths = []
    for index in range(num_t2ws):
        path = tmp_path / f'sub-1_ses-0{index + 1}_T2w.nii.gz'
        path.touch()
        paths.append(str(path))

    outer = pe.Workflow(name=f'outer_{num_t2ws}_{anchors is None}')
    t2ws = pe.Node(niu.Merge(num_t2ws), name='t2ws')
    consumer = pe.Node(niu.IdentityInterface(fields=['t2_preproc', 't2w_unfatsat']), name='used')
    wf = init_t2w_preproc_wf(num_t2ws=num_t2ws, t2w_anchors=anchors)
    outer.connect([
        (t2ws, wf, [('out', 'inputnode.t2w_images')]),
        (wf, consumer, [
            ('outputnode.t2_preproc', 't2_preproc'),
            ('outputnode.t2w_unfatsat', 't2w_unfatsat'),
        ]),
    ])  # fmt:skip
    graph = generate_expanded_graph(deepcopy(outer._create_flat_graph()))

    fed = paths[0] if num_t2ws == 1 else paths
    feed = next(node for node in graph.nodes if node.name == 't2ws')
    reached = {}
    for _, node, data in graph.out_edges(feed, data=True):
        for source, field in data['connect']:
            value = (
                fed
                if isinstance(source, str)
                else evaluate_connect_function(source[1], source[2], fed)
            )
            node.set_input(field, value)
            if node.name == 'template_dimensions':
                index = int(re.search(r't2w_to_acpc_(\d+)_wf', node.fullname).group(1))
                reached[index] = list(node.inputs.t1w_list)
    assert reached == {index: [path] for index, path in enumerate(paths)}
