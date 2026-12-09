"""Multi-session anatomicals: the merge and the T2w are anchored, and checked.

A subject's anatomical images from different sessions can sit centimeters apart in
scanner coordinates. The merge registration used to start from the headers, and on
one participant (34 mm between sessions) it settled 114-156 mm away for 3 of 10
ANTs seeds, leaving a template with two heads. The T2w template went through the
same merge and then through a rotation search against the T1w, and the half-head
T2w that came out was DRBUDDI's structural target in every session.

The merge now starts from the centers of mass, which converged for all 10 seeds.
The T2w images are still merged with each other first, the way the T1w images are:
registered to the T1w one by one and averaged afterwards, two T2ws ended up to
0.8 mm apart in places. The registration of the T2w reference to the T1w starts
from the transform of the T1w from a T2w's session, which the T1w merge has
already estimated. Each T2w is then resampled into ACPC once, through both
transforms, and the results are averaged. A merge whose images disagree, and a
T2w that does not cover the brain, stop the run.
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


T2W = [
    '/data/sub-1/ses-01/anat/sub-1_ses-01_T2w.nii.gz',
    '/data/sub-1/ses-02/anat/sub-1_ses-02_T2w.nii.gz',
    '/data/sub-1/ses-03/anat/sub-1_ses-03_T2w.nii.gz',
]


def test_anchor_transforms_take_the_first_t2w_with_a_kept_t1w():
    from qsiprep.workflows.anatomical.volume import _anchor_transforms

    anchors = [[T1W[0]], [], [T1W[2]]]
    t2w_transforms = [['/t2/reg_0.mat'], ['/t2/reg_1.mat'], ['/t2/reg_2.mat']]
    t1w_transforms = [['/t1/reg_0.mat'], ['/t1/reg_1.mat'], ['/t1/reg_2.mat']]
    assert _anchor_transforms(T2W, anchors, T2W, t2w_transforms, T1W, t1w_transforms) == (
        '/t1/reg_0.mat',
        '/t2/reg_0.mat',
    )
    # The first session's T1w was dropped from the T1w template, and its T2w has
    # no other: the third session's pair anchors the registration
    assert _anchor_transforms(T2W, anchors, T2W, t2w_transforms, T1W[1:], t1w_transforms[1:]) == (
        '/t1/reg_2.mat',
        '/t2/reg_2.mat',
    )
    # The T2w reference dropped the first T2w: transforms follow the kept images
    assert _anchor_transforms(T2W, anchors, T2W[1:], t2w_transforms[:2], T1W, t1w_transforms) == (
        '/t1/reg_2.mat',
        '/t2/reg_1.mat',
    )


def test_anchor_transforms_take_a_single_t2w_as_a_bare_path():
    from qsiprep.workflows.anatomical.volume import _anchor_transforms

    # nipype hands one-item lists over as the item itself
    assert _anchor_transforms(
        T2W[0], [[T1W[0]]], T2W[0], '/t2/identity.txt', T1W[0], ['/t1/identity.txt']
    ) == ('/t1/identity.txt', '/t2/identity.txt')


def test_anchor_transforms_stop_when_no_session_has_both():
    from qsiprep.workflows.anatomical.volume import _anchor_transforms

    with pytest.raises(RuntimeError, match='sub-1_ses-03_T2w.nii.gz'):
        _anchor_transforms(
            T2W,
            [[T1W[0]], [], []],
            T2W[1:],
            [['/t2/a.mat'], ['/t2/b.mat']],
            T1W,
            [['/t1/a.mat']] * 3,
        )


def test_anchored_t2ws_skip_the_rotation_search():
    from qsiprep.workflows.anatomical.volume import init_t2w_preproc_wf

    _config()
    wf = init_t2w_preproc_wf(num_t2ws=2, t2w_anchors=[(T1W[0],), ()], name='mixed_t2w')

    # One anchored T2w is enough: its merge transform leads to the T2w reference
    assert _has(wf, 'anchor_transforms')
    assert not _has(wf, 'rotation_search')
    assert _node(wf, 'anchor_transforms').inputs.t2w_anchors == [[T1W[0]], []]

    # It does not fall back to affine.json's center-of-mass initialization
    coreg = _node(wf, 't2_brain_to_t1_brain')
    assert not isdefined(coreg.inputs.initial_moving_transform_com)

    # The T2ws are merged like the T1ws, and the merge is checked
    assert any('anat_merge_wf' in node.fullname for node in wf._get_all_nodes())
    assert _has(wf, 'check_merge')
    assert 'A T2w reference was computed from the 2 T2w images' in wf.visit_desc()
    assert 'The T2w reference was registered' in wf.__postdesc__
    assert 'same session.' in wf.__postdesc__


@pytest.mark.parametrize('num_t2ws', [1, 2])
def test_initial_transforms_list_the_acpc_transform_first(num_t2ws):
    """Test that the initial transforms lead from ACPC to the moving T2w, in order.

    antsRegistration applies the first-listed initial moving transform to a
    fixed-image point first (see the last test): ACPC -> T1w template, then
    T1w template -> session T1w. A merge of several T2ws adds its own transform
    to that session's T2w, inverted.
    """
    from qsiprep.workflows.anatomical.volume import init_t2w_preproc_wf

    _config()
    anchors = [(T1W[0],)] + [()] * (num_t2ws - 1)
    wf = init_t2w_preproc_wf(num_t2ws=num_t2ws, t2w_anchors=anchors, name=f'anchored_{num_t2ws}')
    edges = {
        (src.name, dest.name): meta['connect'] for src, dest, meta in wf._graph.edges(data=True)
    }
    assert ('acpc_transform', 'in1') in edges[('inputnode', 'initial_transforms')]
    assert ('session_transform', 'in2') in edges[('anchor_transforms', 'initial_transforms')]
    assert edges[('initial_transforms', 't2_brain_to_t1_brain')] == [
        ('out', 'initial_moving_transform')
    ]
    coreg = _node(wf, 't2_brain_to_t1_brain')
    if num_t2ws == 1:
        assert ('t2w_transform', 'in3') not in edges[('anchor_transforms', 'initial_transforms')]
        assert not isdefined(coreg.inputs.invert_initial_moving_transform)
    else:
        assert ('t2w_transform', 'in3') in edges[('anchor_transforms', 'initial_transforms')]
        assert coreg.inputs.invert_initial_moving_transform == [False, False, True]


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


def test_each_of_several_t2ws_is_resampled_into_acpc_once():
    """Test that the T2ws reach ACPC through their merge and registration transforms together.

    antsApplyTransforms applies the last-listed transform to the image first: the
    T2w's merge transform, then the registration of the T2w reference to the T1w.
    Resampling the merged reference would interpolate the T2ws twice.
    """
    from qsiprep.workflows.anatomical.volume import init_t2w_preproc_wf

    _config()
    wf = init_t2w_preproc_wf(num_t2ws=2, t2w_anchors=[(T1W[0],), ()], name='two_t2ws')
    edges = {
        (src.name, dest.name): meta['connect'] for src, dest, meta in wf._graph.edges(data=True)
    }
    assert edges[('t2_brain_to_t1_brain', 't2w_to_acpc_transforms')] == [
        ('forward_transforms', 'in1')
    ]
    assert edges[('t2w_template_wf', 't2w_to_acpc_transforms')] == [
        ('outputnode.template_transforms', 'in2')
    ]
    # The images that entered the merge, in the order of its transforms
    assert edges[('t2w_template_wf', 'rigid_resample_t2w')] == [
        ('outputnode.merged_images', 'input_image')
    ]
    resample = _node(wf, 'rigid_resample_t2w')
    assert resample.iterfield == ['input_image', 'transforms']
    assert _node(wf, 't2w_to_acpc_transforms').iterfield == ['in2']
    assert edges[('t2w_to_acpc_transforms', 'rigid_resample_t2w')] == [('out', 'transforms')]
    assert edges[('rigid_resample_t2w', 'average_t2w')] == [('output_image', 'images')]
    # AverageImages mode 2: each image divided by its mean, no Laplacian sharpening
    average = _node(wf, 'average_t2w').interface
    average.inputs.images = [__file__, __file__]
    assert average.cmdline.split()[:4] == ['AverageImages', '3', 'average.nii', '2']
    # The merged reference is only registered; nothing resamples it into ACPC
    assert not _has(wf, 'rigid_resample_unfatsat')
    assert edges[('average_t2w', 'desaturate_acpc_t2w')] == [
        ('output_average_image', 'skulled_t2w_image')
    ]
    assert ('output_average_image', 'in_file') in edges[('average_t2w', 'check_placement')]
    assert 'single interpolation' in wf.__postdesc__


def test_one_t2w_has_no_merge():
    from qsiprep.workflows.anatomical.volume import init_t2w_preproc_wf

    _config()
    wf = init_t2w_preproc_wf(num_t2ws=1, t2w_anchors=[(T1W[2],)], name='one_t2w')
    assert not _has(wf, 'check_merge')
    assert not _has(wf, 'average_t2w')
    assert 'single interpolation' not in wf.__postdesc__
    assert 'The T2w image was registered' in wf.__postdesc__
    assert 'same session.' in wf.__postdesc__


def test_unanchored_t2ws_keep_the_rotation_search():
    from qsiprep.workflows.anatomical.volume import init_t2w_preproc_wf

    _config()
    wf = init_t2w_preproc_wf(num_t2ws=2, name='no_anchors')
    assert _has(wf, 'rotation_search')
    assert not _has(wf, 'anchor_transforms')
    assert 'same session' not in wf.__postdesc__


def test_anchor_count_must_match_the_t2ws():
    from qsiprep.workflows.anatomical.volume import init_t2w_preproc_wf

    _config()
    with pytest.raises(ValueError, match='2 sets of T2w anchors for 3'):
        init_t2w_preproc_wf(num_t2ws=3, t2w_anchors=[(), ()])


@pytest.mark.parametrize(
    ('do_biascorr', 'source'), [(True, 'apply_bias'), (False, 'anat_conform')]
)
def test_merge_hands_out_the_images_it_merged(do_biascorr, source):
    from qsiprep.workflows.anatomical.volume import init_anat_template_wf

    _config()
    wf = init_anat_template_wf(num_images=2, do_biascorr=do_biascorr, contrast='T2w')
    edges = {
        (src.name, dest.name): meta['connect'] for src, dest, meta in wf._graph.edges(data=True)
    }
    assert ('out_file', 'merged_images') in edges[(source, 'outputnode')]
    assert ('out_file', 'inputnode.b0_images') in edges[(source, 'anat_merge_wf')]
    assert 'A T2w reference was computed from the 2 T2w images' in wf.__desc__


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
def test_t2ws_from_a_node_reach_their_merge(num_t2ws, anchors, tmp_path):
    """Test that the T2ws reach the T2w reference when a node supplies them.

    The subject workflow feeds them from ``bidssrc``, which hands a single T2w
    over as a bare path rather than a one-item list. nipype removes the identity
    nodes between, refuses two inline connection functions in series, and
    evaluates the remaining one on what ``bidssrc`` gave.
    """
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
            reached[node.name] = getattr(node.inputs, field)
    assert list(reached['template_dimensions']) == paths
    if anchors is not None:
        assert reached['anchor_transforms'] == fed
    if num_t2ws == 1:
        # The placement check names the T2w in its error message
        assert reached['check_placement'] == paths[0]
    else:
        assert 'check_placement' not in reached
