"""Multi-session anatomicals: the merge and the T2w registration, and their checks.

A subject's anatomical images can sit centimeters apart in scanner coordinates, and
the head can be turned between them. Merges start from the images' centers of mass.
The T2w images are merged with each other first, the way the T1w images are, and the
T2w reference is registered to the T1w from an ``antsAI`` rotation search. Each T2w
is then resampled into ACPC once, through both transforms, and the results are
averaged. A merge whose images disagree, and a T2w that does not cover the brain,
stop the run.
"""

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


@pytest.mark.parametrize('num_t2ws', [1, 2])
def test_t2w_registration_starts_from_the_rotation_search(num_t2ws):
    from qsiprep.workflows.anatomical.volume import init_t2w_preproc_wf

    _config()
    wf = init_t2w_preproc_wf(num_t2ws=num_t2ws, name=f'search_{num_t2ws}')
    edges = {
        (src.name, dest.name): meta['connect'] for src, dest, meta in wf._graph.edges(data=True)
    }
    assert edges[('rotation_search_wf', 't2_brain_to_t1_brain')] == [
        ('outputnode.initial_transform', 'initial_moving_transform')
    ]
    # It does not fall back to affine.json's center-of-mass initialization
    coreg = _node(wf, 't2_brain_to_t1_brain')
    assert not isdefined(coreg.inputs.initial_moving_transform_com)
    assert '`antsAI`' in wf.__postdesc__


def test_several_t2ws_are_merged_and_checked():
    from qsiprep.workflows.anatomical.volume import init_t2w_preproc_wf

    _config()
    wf = init_t2w_preproc_wf(num_t2ws=2, name='merged_t2w')
    assert any('anat_merge_wf' in node.fullname for node in wf._get_all_nodes())
    assert _has(wf, 'check_merge')
    assert 'A T2w reference was computed from the 2 T2w images' in wf.visit_desc()
    assert 'The T2w reference was registered' in wf.__postdesc__


def test_each_of_several_t2ws_is_resampled_into_acpc_once():
    """Test that the T2ws reach ACPC through their merge and registration transforms together.

    antsApplyTransforms applies the last-listed transform to the image first: the
    T2w's merge transform, then the registration of the T2w reference to the T1w.
    Resampling the merged reference would interpolate the T2ws twice.
    """
    from qsiprep.workflows.anatomical.volume import init_t2w_preproc_wf

    _config()
    wf = init_t2w_preproc_wf(num_t2ws=2, name='two_t2ws')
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
    wf = init_t2w_preproc_wf(num_t2ws=1, name='one_t2w')
    assert not _has(wf, 'check_merge')
    assert not _has(wf, 'average_t2w')
    assert 'single interpolation' not in wf.__postdesc__
    assert 'The T2w image was registered' in wf.__postdesc__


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


@pytest.mark.parametrize('num_t2ws', [1, 2])
def test_t2ws_from_a_node_reach_their_merge(num_t2ws, tmp_path):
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

    outer = pe.Workflow(name=f'outer_{num_t2ws}')
    t2ws = pe.Node(niu.Merge(num_t2ws), name='t2ws')
    consumer = pe.Node(niu.IdentityInterface(fields=['t2_preproc', 't2w_unfatsat']), name='used')
    wf = init_t2w_preproc_wf(num_t2ws=num_t2ws)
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
    if num_t2ws == 1:
        # The placement check names the T2w in its error message
        assert reached['check_placement'] == paths[0]
    else:
        assert 'check_placement' not in reached
