"""Paired object replay collection with a compact, legacy-compatible delivery.

Entry point: augmentation_cli.py replay-plus --help. Intermediate trials, failed
attempts and runtime caches stay under --work (which must be inside tmp/).
Only selected episodes are copied to --output/<object>/{replayed_demos,
video_datasets,force_plot_datasets}. One HDF5 contains both force conditions;
demo attributes identify mode and pair. Recorded commands and feedback are
copied unchanged. Existing HDF5, video and delivery directories are never reused.
"""
import collections
import copy
import fcntl
import hashlib
import json
import os
import resource
import shutil
import sys
import time
from pathlib import Path

import h5py
import numpy as np

from . import runner
from .geometry import build_overlay, collider_points, nested_rigid_bodies, pose_of, rotation_xyz
from .inputs import (
    AUGMENTATION_CONFIG,
    AUGMENTATION_SCENE_ID,
    PICK_AND_PLACE_SUITE,
    TABLE_HEIGHT_M,
    assembled_demos,
    get_scene,
    load_scene_config,
)
from .io import PROJECT_ROOT, asset_file, read_json, sha256, write_json
from .rendering import RIGHT_SURFACE_PROFILE

OBJECTS = {
    'snack048': ('怡口莲糖果盒', [.85, .85, .85], .08),
    # The 100 g full-section-centering pilot lost right optical contact. The
    # earlier bilateral depth control used 120 g and retained across clearance.
    'drink056': ('玻璃牛奶瓶', [.72, .72, .65], .12),
    'icecream002': ('冰淇淋盒', [.65, .75, .70], .08),
    'snack049': ('绿箭口香糖', [.70, .68, .70], .06),
    'icecream003': ('香蕉乳制甜点杯', [.75, .75, .80], .06),
    'snack037': ('Flora_Buttery盒', [.80, .80, .70], .12),
    'snack038': ('Flora_Light盒', [.80, .80, .70], .12),
    'instantbeverages011': ('浅蓝燕麦片盒', [.85, .85, .85], .10),
    'instantbeverages012': ('深蓝燕麦片盒', [.85, .85, .85], .10),
    'drink071': ('雪碧易拉罐', [.90, .90, .95], .10),
    'snack024': ('薯片袋', [.85, .85, .85], .08),
    'snack027': ('面包储物罐', [.80, .80, .80], .08),  # 旧展示名：面包袋；资产是带盖圆柱储物罐。
    'snack020': ('布朗尼烘焙粉盒', [.80, .85, .75], .10),
    'cup': ('带柄杯', [.65, .65, 1.05], .10),
    # Additional candidates are opt-in. YCB scans and the ordinary-size CAD
    # tumbler live in the separately prepared asset library, never main assets.
    'tumbler_plain': ('蓝色直筒水杯', [1., 1., 1.], .10),
    'ycb_025_mug': ('马克杯', [.83, .83, 1.05], .15),
    'ycb_006_mustard_bottle': ('芥末酱挤压瓶', [.90, .90, .90], .18),
    'ycb_005_tomato_soup_can': ('番茄汤罐头', [1., 1., 1.], .15),
    'ycb_013_apple': ('苹果', [1., 1., 1.], .12),
    'ycb_014_lemon': ('柠檬', [1., 1., 1.], .08),
    'ycb_021_bleach_cleanser': ('清洁剂瓶', [.70, .70, .70], .18),
    'drink025': ('酸奶塑料瓶', [.80, .80, .80], .10),
    'drink092': ('牛奶纸盒', [.80, .80, .80], .10),
    'snack031': ('消化饼干筒', [.30, .24, .24], .10),
}
# Prompt phrases are separate from display names used by existing delivery paths.
OBJECT_PROMPT_NAMES = {
    'snack048': 'Cadbury candy box',
    'drink056': 'glass milk bottle',
    'icecream002': 'ice cream container',
    'snack049': "Wrigley's Doublemint chewing gum pack",
    'icecream003': 'banana dairy dessert tub',
    'snack037': 'Flora Buttery spread tub',
    'snack038': 'Flora Light spread tub',
    'instantbeverages011': 'light blue oat flakes box',
    'instantbeverages012': 'dark blue oat flakes box',
    'drink071': 'Sprite soda can',
    'snack024': 'potato chip bag',
    'snack027': 'bread storage tin',
    'snack020': 'brownie baking mix box',
    'cup': 'cup with a handle',
    'tumbler_plain': 'blue tumbler',
    'ycb_025_mug': 'mug',
    'ycb_006_mustard_bottle': 'mustard squeeze bottle',
    'ycb_005_tomato_soup_can': 'tomato soup can',
    'ycb_013_apple': 'apple',
    'ycb_014_lemon': 'lemon',
    'ycb_021_bleach_cleanser': 'cleanser bottle',
    'drink025': 'yogurt drink bottle',
    'drink092': 'milk carton',
    'snack031': 'digestive biscuit tube',
}
SLOTS = {0: '牛奶位置', 2: '可乐位置', 4: '饼干位置'}
SCENE_LAYOUT = 'one-object-per-table-position-v1'
PAIRED_SOURCE = 'same-original-firm-actions-v1'
CONTEXT = [('snack037', .60, .10), ('snack038', .60, .10),
           ('snack049', .55, .06), ('icecream002', .45, .08),
           ('icecream003', .65, .06), ('drink056', .50, .10)]
GENTLE_SOURCE_HINTS = {
    0: 'pick_and_place_task1_milkg_taskmilkg3_eef_demo.hdf5',
    2: 'pick_and_place_task3_colog_taskcolog14_eef_demo.hdf5',
    4: 'pick_and_place_task5_cookieg_taskcookieg27_eef_demo.hdf5',
}


def _language_instruction(asset, mode=None):
    instruction = 'grasp the ' + OBJECT_PROMPT_NAMES[asset] + ' and place it in the basket'
    if mode is None:
        return instruction
    return {'firm': 'Firmly', 'gentle': 'Gently'}[mode] + ' ' + instruction


def _save(path, value, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        with path.open('x') as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
    else:
        temp = path.with_suffix(path.suffix + '.tmp')
        temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
        temp.replace(path)


def _fields(group):
    result = []
    group.visititems(lambda name, obj: result.append(name) if isinstance(obj, h5py.Dataset) else None)
    return sorted(result)


def _publish(staging, destination):
    """Linux atomic rename with RENAME_NOREPLACE, including an empty target."""
    import ctypes
    library = ctypes.CDLL(None, use_errno=True)
    result = library.renameat2(-100, os.fsencode(staging), -100, os.fsencode(destination), 1)
    if result:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))


def compare_forces(firm, gentle, require_bilateral=True):
    """Compare matching contact frames; require useful bilateral hold coverage."""
    assert np.array_equal(firm['_commands'], gentle['_commands']), 'Paired input commands differ'
    bilateral = firm['_contact'] & gentle['_contact']
    common = bilateral if require_bilateral or bilateral.any() else firm['_any_contact'] & gentle['_any_contact']
    count = int(common.sum())
    expected = max(int(firm['_lifted'].sum()), int(gentle['_lifted'].sum()))
    if count < (8 if require_bilateral else 1):
        return None, count, expected
    fm = np.median(firm['_force'][common], axis=0)
    gm = np.median(gentle['_force'][common], axis=0)
    ratios = fm / np.maximum(gm, .001)
    ratio = float(fm.sum() / max(gm.sum(), .001))
    difference = float(fm.sum() - gm.sum())
    bilateral_count = int(bilateral.sum())
    coverage = float(bilateral_count / max(expected, 1))
    edges = np.diff(np.pad(bilateral.astype(np.int8), (1, 1)))
    runs = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    longest = int(runs.max()) if len(runs) else 0
    coverage_passed = coverage >= .50 and longest >= 8
    return dict(common_lifted_bilateral_frames=bilateral_count, comparison_contact_frames=count,
        comparison_basis='matched lifted bilateral contact' if bilateral.any() else 'matched lifted contact with at least one active side',
        lifted_hold_frames=expected,
        bilateral_hold_coverage=coverage, longest_bilateral_hold_frames=longest,
        contact_coverage_passed=coverage_passed,
        firm_median_N=fm.tolist(), gentle_median_N=gm.tolist(), side_ratios=ratios.tolist(),
        combined_ratio=ratio, combined_difference_N=difference,
        passed=bool(coverage_passed and ratio >= 1.30 and ratios.min() >= 1.15 and difference >= 1.0),
        very_large_difference=ratio > 3.), bilateral_count, expected


def allocate_pairs(pools, per_object, position_targets, single_fraction=.10):
    """Integer flow: equal object quotas, position totals and few unilateral pairs."""
    capacities = collections.defaultdict(dict)
    source, sink = ('source',), ('sink',)
    def edge(left, right, count):
        capacities[left][right] = count
        capacities[right].setdefault(left, 0)
    groups = {}
    for asset, pairs in pools.items():
        obj = ('object', asset)
        edge(source, obj, per_object)
        for bilateral in (True, False):
            quality = ('quality', asset, bilateral)
            edge(obj, quality, per_object if bilateral else int(per_object * single_fraction))
            for position in position_targets:
                group = [p for p in pairs if p['source']['task_id'] == position
                         and bool(p.get('bilateral_usable', True)) == bilateral]
                groups[asset, position, bilateral] = group
                edge(quality, ('position_quality', position, bilateral), len(group))
    for position, target in position_targets.items():
        for bilateral in (True, False):
            edge(('position_quality', position, bilateral), ('position', position),
                 target if bilateral else int(target * single_fraction))
        edge(('position', position), sink, target)
    residual = {node: dict(edges) for node, edges in capacities.items()}
    total = 0
    while True:
        previous, queue = {source: None}, collections.deque([source])
        while queue and sink not in previous:
            node = queue.popleft()
            for target, count in residual[node].items():
                if count > 0 and target not in previous:
                    previous[target] = node
                    queue.append(target)
        if sink not in previous:
            break
        count, node = 10**9, sink
        while previous[node] is not None:
            parent = previous[node]
            count = min(count, residual[parent][node])
            node = parent
        node = sink
        while previous[node] is not None:
            parent = previous[node]
            residual[parent][node] -= count
            residual[node][parent] += count
            node = parent
        total += count
    allocation = {(a, p, both): len(group) - residual[('quality', a, both)][('position_quality', p, both)]
                  for (a, p, both), group in groups.items()}
    return total, allocation, groups


class Collection:
    def __init__(self, assets_root, demo_root, output, work, reference_root, gpu=0,
                 sim_python=None, objects=None, pairs=30, candidates=40,
                 max_attempts=180, prepare_only=False, resume=False,
                 acceptance_profile='strict-bilateral-v1', config=None, reference_replay=None):
        self.assets = Path(assets_root).resolve()
        self.demos = Path(demo_root).resolve()
        self.output = Path(output).absolute()
        self.work = Path(work).absolute()
        self.reference = Path(reference_root).resolve()
        self.gpu = gpu
        if acceptance_profile not in ('strict-bilateral-v1', 'basket-contact-v2'):
            raise ValueError(acceptance_profile)
        self.acceptance_profile = acceptance_profile
        self.flexible_contact = acceptance_profile == 'basket-contact-v2'
        self.python = str(sim_python or sys.executable)
        # Additional registry entries are opt-in experiments, keeping the
        # original seven-object CLI default intact.
        self.objects = objects or list(OBJECTS)[:7]
        if not self.objects or any(name not in OBJECTS for name in self.objects):
            raise ValueError('Unknown object; choose from ' + ', '.join(OBJECTS))
        if not 1 <= pairs <= candidates or max_attempts < candidates:
            raise ValueError('Require 1 <= pairs <= candidates <= max-attempts')
        for path in (self.output, self.work):
            if path.is_symlink() or path.resolve() != path:
                raise ValueError('Output/work must be real, non-symlink paths')
            if PROJECT_ROOT not in path.parents:
                raise ValueError('New outputs must stay in the augmentation checkout')
        if 'tmp' not in self.work.relative_to(PROJECT_ROOT).parts:
            raise ValueError('Intermediate work must be inside project tmp/')
        if self.work == self.output or self.work in self.output.parents or self.output in self.work.parents:
            raise ValueError('Work and final delivery directories must be separate')
        self.pairs, self.candidates, self.max_attempts = pairs, candidates, max_attempts
        self.prepare_only, self.resume = prepare_only, resume
        self.points_cache, self.pose_cache, self.source_actions = {}, {}, {}
        self.position_variants = {}
        self.layout_cache = {}
        self.layout_points = {}
        self.config_path = Path(
            config or self.reference / 'benchmarks/datasets/realworld/config' / f'{PICK_AND_PLACE_SUITE}.json'
        ).expanduser().resolve()
        self.reference_replay = Path(
            reference_replay
            or self.reference / 'benchmarks/datasets/replay/replay/replayed_demos/pick_and_place_task0_replayed_demo.hdf5'
        ).expanduser().resolve()
        self.config = load_scene_config(self.config_path)
        self.state = None
        with h5py.File(self.reference_replay, 'r') as file:
            self.reference_fields = _fields(file['data/demo_0'])

    def points(self, asset):
        if asset not in self.points_cache:
            self.points_cache[asset] = collider_points(asset_file(self.assets, asset))
        points, groups = self.points_cache[asset]
        return points.copy(), list(groups)

    def actions(self, source):
        if source['sha256'] not in self.source_actions:
            with h5py.File(source['copy']) as file:
                self.source_actions[source['sha256']] = file['data/demo_0/actions'][:]
        return self.source_actions[source['sha256']]

    def protect(self):
        import subprocess
        baseline = json.loads((self.work / 'BASELINE.json').read_text())
        assert subprocess.check_output(['git', '-C', str(self.reference), 'rev-parse', 'HEAD'], text=True).strip() == baseline['main_head']
        assert subprocess.check_output(['git', '-C', str(self.reference), 'status', '--porcelain'], text=True) == baseline['main_status']
        assert all(sha256(self.reference / name) == digest for name, digest in baseline['main_tracked'].items())
        assert all(sha256(name) == digest for name, digest in baseline['input_hashes'].items())
        assert all(sha256(name) == digest for name, digest in baseline['asset_hashes'].items())
        active = self.work / 'ACTIVE_CODE.json'
        expected_code = json.loads(active.read_text())['code'] if active.exists() else baseline['feature_code']
        assert runner.code_identity() == expected_code, 'Active replay code changed during collection'
        return dict(main_unchanged=True, source_files_unchanged=True, assets_unchanged=True,
                    main_files=len(baseline['main_tracked']), source_files=len(baseline['input_hashes']))

    def prepare(self):
        import subprocess
        if self.resume:
            self.state = json.loads((self.work / 'STATE.json').read_text())
            contract = json.loads((self.work / 'CONTRACT.json').read_text())
            assert contract['output'] == str(self.output) and contract['objects'] == self.objects
            assert contract['pairs'] == self.pairs and contract['candidates'] == self.candidates
            if (contract.get('scene_config'), contract.get('reference_replay')) != (
                str(self.config_path), str(self.reference_replay),
            ):
                raise ValueError('Resume requires the original scene config and reference replay')
            assert contract.get('acceptance_profile', 'strict-bilateral-v1') == self.acceptance_profile
            self.sources = json.loads((self.work / 'SOURCES.json').read_text())
            self.protect()
            for asset in self.objects:
                data = self.state['objects'][asset]
                if data.get('recipe') and not self.standalone_recipe(data['recipe']):
                    raise ValueError('Resume requires removal of stacked recipe from active selection: ' + asset)
                if any(not self.pair_layout_valid(p) for p in data['accepted']):
                    raise ValueError('Resume requires scene-layout re-review of accepted pairs: ' + asset)
            return
        if self.output.exists() or self.work.exists():
            raise FileExistsError('New collection requires fresh output AND work directories')
        reference_status = subprocess.check_output(
            ['git', '-C', str(self.reference), 'status', '--porcelain'], text=True,
        )
        if reference_status:
            raise ValueError(f'Reference checkout must be clean: {self.reference}')
        demo_paths = list(assembled_demos(self.demos))
        if not demo_paths:
            raise FileNotFoundError(f'No {PICK_AND_PLACE_SUITE} EEF trajectories in {self.demos}')
        self.work.mkdir(parents=True)
        self.output.mkdir(parents=True)
        (self.work / 'inputs').mkdir()
        self.sources = []
        hashes = {str(path): sha256(path) for path in (self.config_path, self.reference_replay)}
        for task, path in demo_paths:
            with h5py.File(path, 'r') as file:
                actions = file['data/demo_0/actions'][:]
            if actions.ndim != 2 or actions.shape[1] != 7 or not np.isfinite(actions).all():
                raise ValueError('Invalid assembled actions: ' + str(path))
            close = np.flatnonzero(actions[:, -1] < -.5)
            opening = np.flatnonzero(np.diff(actions[:, -1]) > .5) + 1
            if not len(close) or not len(opening) or opening[-1] <= close[0]:
                continue
            first = int(close[0])
            optical = actions[first, :3] + [-.5, 0, .728] + rotation_xyz(*actions[first, 3:6]) @ np.array([0, 0, .197175 - .232])
            digest = sha256(path)
            dest = self.work / 'inputs' / path.name
            with path.open('rb') as src, dest.open('xb') as out:
                shutil.copyfileobj(src, out)
            assert sha256(dest) == digest
            hashes[str(path)] = digest
            self.sources.append(dict(path=str(path), copy=str(dest), sha256=digest,
                actions_sha256=hashlib.sha256(actions.tobytes()).hexdigest(),
                source_task_id=task, task_id=task // 2 * 2, first_closed=first,
                optical_height_m=float(optical[2] - TABLE_HEIGHT_M), frames=len(actions),
                open_tail_steps=int(len(actions) - opening[-1])))
        if not self.sources:
            raise ValueError(f'No usable EEF trajectories with a close/open cycle in {self.demos}')
        names = subprocess.check_output(['git', '-C', str(self.reference), 'ls-files'], text=True).splitlines()
        baseline = dict(main_head=subprocess.check_output(['git', '-C', str(self.reference), 'rev-parse', 'HEAD'], text=True).strip(),
            main_status=reference_status,
            main_tracked={name: sha256(self.reference / name) for name in names if (self.reference / name).is_file()},
            input_hashes=hashes, asset_hashes={str(asset_file(self.assets, name)): sha256(asset_file(self.assets, name))
                for name in OBJECTS if name in self.objects or (self.assets / name).is_dir()},
            feature_code=runner.code_identity())
        shared_data = PROJECT_ROOT / 'source/tac_manip/tac_manip/assets/data'
        for name in ('Robots/xarm_umi/xarm_umi.usd',
                     'Sensors/Xense/calibs/OG001939/dataPack.npz',
                     'Sensors/Xense/calibs/OG001940/dataPack.npz'):
            path = shared_data / name
            baseline['asset_hashes'][str(path)] = sha256(path)
        _save(self.work / 'BASELINE.json', baseline, True)
        _save(self.work / 'SOURCES.json', self.sources, True)
        _save(self.work / 'CONTRACT.json', dict(output=str(self.output), work=str(self.work),
            objects=self.objects, pairs=self.pairs, candidates=self.candidates,
            scene_config=str(self.config_path), reference_replay=str(self.reference_replay),
            acceptance_profile=self.acceptance_profile,
            target_episodes_per_object=2 * self.pairs,
            paired_condition='Same original source actions, physical scene, object dimensions, mass and pose. Only S/D changes.',
            firm=dict(stiffness=1000, damping=100), gentle=dict(stiffness=500, damping=50),
            timing='one original source action per 20Hz environment step, no resampling or inserted actions',
            tactile='Latest reference lab0903, OG001939 left / OG001940 right, 220 markers',
            tactile_render_profile=RIGHT_SURFACE_PROFILE,
            scene_layout=SCENE_LAYOUT,
            saved_streams=['agentview_rgb', 'eye_in_hand_rgb', 'xense_left_tactile_rgb',
                          'xense_right_tactile_rgb', 'xense_left_markers_rgb', 'xense_right_markers_rgb'],
            selection='Physical/placement/neighbour checks, bilateral tactile, release, stable end, paired measured-force comparison; collect extras then select diverse pairs',
            final_layout='one semantic object task, one complete HDF5 and six legacy video streams per episode; formal outputs exclude trial workdirs'), True)
        self.state = dict(phase='prepared', started_unix=time.time(), output=str(self.output),
            objects={name: dict(name=OBJECTS[name][0], phase='tuning', attempts=[], accepted=[],
                                recipe=None, delivered=False) for name in self.objects})
        self.persist()

    def persist(self):
        self.state['updated_unix'] = time.time()
        _save(self.work / 'STATE.json', self.state)
        summary = dict(phase=self.state['phase'], target_pairs_per_object=self.pairs,
            candidate_pairs_per_object=self.candidates, objects={asset: dict(name=d['name'], phase=d['phase'],
            candidate_pairs=len(d['accepted']), attempts=len(d['attempts']),
            delivered_pairs=self.pairs if d['delivered'] else 0) for asset, d in self.state['objects'].items()})
        summary['target_total_episodes'] = 2 * self.pairs * len(self.objects)
        summary['acceptance_profile'] = self.acceptance_profile
        summary['globally_assignable_pairs'] = self.state.get('globally_assignable_pairs')
        summary['candidate_pairs_total'] = sum(len(d['accepted']) for d in self.state['objects'].values())
        summary['bilateral_candidate_pairs_total'] = sum(p.get('bilateral_usable', True)
            for d in self.state['objects'].values() for p in d['accepted'])
        if self.flexible_contact:
            summary['target_pairs_by_position'] = {SLOTS[p]: n for p, n in self.position_targets().items()}
            summary['candidate_pairs_by_position'] = dict(collections.Counter(SLOTS[p['source']['task_id']]
                for d in self.state['objects'].values() for p in d['accepted']))
            summary['minimum_bilateral_fraction_per_task_and_position'] = .90
        _save(self.output / 'STATUS.json', summary)

    def position_targets(self):
        count, extra = divmod(len(self.objects) * self.pairs, len(SLOTS))
        return {p: count + int(i < extra) for i, p in enumerate(SLOTS)}

    def allocation(self):
        return allocate_pairs({a: [p for p in self.state['objects'][a]['accepted']
                                  if self.pair_layout_valid(p)] for a in self.objects},
                              self.pairs, self.position_targets())

    @staticmethod
    def standalone_recipe(recipe):
        return not (recipe.get('support_height_m', 0.) or recipe.get('support_assets'))

    @staticmethod
    def firm_source(source):
        return (source.get('source_task_id') in (0, 2, 4)
                and source.get('task_id') == source['source_task_id'])

    def paired_source_check(self, cases):
        """Both modes replay one original Firm recording; only physical S/D differ."""
        if len(cases) != 2 or [c['force_mode'] for c in cases] != ['firm', 'gentle']:
            raise ValueError('Require exactly one Firm and one Gentle simulation')
        allowed = {'trial_id', 'force_mode', 'gripper_gains', 'replay_filename'}
        common = [{k: v for k, v in case.items() if k not in allowed} for case in cases]
        if common[0] != common[1] or not all(self.firm_source(case['source_demo']) for case in cases):
            raise ValueError('Both simulations must use the same original Firm actions, geometry and scene')
        for case in cases:
            source = case['source_demo']
            if sha256(case['demo_file']) != source['sha256']:
                raise ValueError('Original Firm source payload hash changed')
        expected = [dict(stiffness=1000., damping=100.), dict(stiffness=500., damping=50.)]
        if [c['gripper_gains'] for c in cases] != expected:
            raise ValueError('Paired simulations must differ only by Firm1000/100 and Gentle500/50')
        return dict(profile=PAIRED_SOURCE, source_task_id=cases[0]['source_demo']['source_task_id'],
                    source_sha256=cases[0]['source_demo']['sha256'], same_scene_and_geometry=True)

    def scene_layout(self, case, root_poses=None):
        """Inspect actual world geometry: three separate objects resting on table."""
        from scipy.spatial import ConvexHull
        result = dict(profile=SCENE_LAYOUT, valid=False, errors=[], objects={})
        if not self.standalone_recipe(case['recipe']) or any(c.get('support') for c in case.get('context', [])):
            result['errors'].append('stacked_or_supported_object')
            return result
        slots = [f'target_object_{i}' for i in range(1, 4)]
        expected_context = set(slots) - {case['grasp_slot']}
        context = [row['slot'] for row in case.get('context', [])]
        if len(context) != 2 or set(context) != expected_context:
            result['errors'].append('expected_one_target_and_two_distinct_context_slots')
            return result
        cfg_path = Path(case['config_dir']) / AUGMENTATION_CONFIG
        geometries = case['geometry_root_frame']
        paths = [cfg_path] + [Path(geometries[s]['asset_file']) for s in slots]
        key = (tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in paths),
               case['grasp_slot'], json.dumps(case['recipe'], sort_keys=True),
               json.dumps(root_poses, sort_keys=True))
        if key in self.layout_cache:
            return copy.deepcopy(self.layout_cache[key])
        scene = get_scene(read_json(cfg_path))
        original = get_scene(self.config)
        if set(scene['objects']) != set(slots + ['target_object_4']):
            result['errors'].append('unexpected_scene_object_count')
        anchors = np.array([pose_of(original, s)[0][:2] for s in slots])
        polygons = {}
        for i, slot in enumerate(slots):
            pos, rotation = pose_of(scene, slot)
            if root_poses is not None:
                from .validation import rotation as quaternion_rotation
                pose = np.array(root_poses[slot])
                pos, rotation = pose[:3], quaternion_rotation(pose[3:])
            geo = geometries[slot]
            path = Path(geo['asset_file'])
            point_key = (str(path), path.stat().st_mtime_ns, path.stat().st_size)
            if point_key not in self.layout_points:
                self.layout_points[point_key] = collider_points(path)[0]
            points = self.layout_points[point_key]
            world = (points * np.array(geo['scale'])) @ rotation.T + pos
            low, high = world.min(0), world.max(0)
            center = (low + high) / 2
            distances = np.linalg.norm(anchors - center[:2], axis=1)
            own_distance = float(distances[i])
            # Target offsets follow the unchanged real trajectory; neighbours
            # have only the original +/-12 mm in-slot jitter on each axis.
            limit = .060 if slot == case['grasp_slot'] else .025
            if int(distances.argmin()) != i or own_distance > limit:
                result['errors'].append(slot + ':outside_own_position')
            if abs(low[2] - TABLE_HEIGHT_M) > (.006 if root_poses is not None else .002):
                result['errors'].append(slot + ':not_resting_on_table')
            result['objects'][slot] = dict(center_m=center.tolist(), min_m=low.tolist(),
                max_m=high.tolist(), own_position_distance_m=own_distance,
                bottom_above_table_m=float(low[2] - TABLE_HEIGHT_M))
            xy = np.unique(world[:, :2], axis=0)
            polygons[slot] = xy[ConvexHull(xy).vertices]
        result['separation_m'] = {}
        for i, left in enumerate(slots):
            for right in slots[i + 1:]:
                a, b = polygons[left], polygons[right]
                gaps = []
                for polygon in (a, b):
                    edges = np.roll(polygon, -1, axis=0) - polygon
                    for dx, dy in edges:
                        axis = np.array([-dy, dx]) / np.hypot(dx, dy)
                        aa, bb = a @ axis, b @ axis
                        gaps.append(max(float(bb.min() - aa.max()), float(aa.min() - bb.max())))
                gap = max(gaps)
                result['separation_m'][left + '/' + right] = gap
                if gap < .005:
                    result['errors'].append(left + '/' + right + ':overlap_or_less_than_5mm_clearance')
        result['valid'] = not result['errors']
        self.layout_cache[key] = copy.deepcopy(result)
        return result

    def pair_layout_valid(self, pair):
        if (not pair.get('plan') or not self.standalone_recipe(pair['recipe'])
                or not self.firm_source(pair.get('source', {}))):
            return False
        cases = json.loads(Path(pair['plan']).read_text())['cases']
        self.paired_source_check(cases)
        if len(cases) != 2 or not all(self.scene_layout(c)['valid'] for c in cases):
            return False
        modes = {m['mode']: m for m in pair.get('modes', [])}
        for case in cases:
            mode = modes.get(case['force_mode'], {})
            if not mode.get('hdf5'):
                return False
            # Old trials need their recorded initial pose checked too. A
            # correct config is insufficient if physics displaced an object.
            with h5py.File(mode['hdf5']) as file:
                poses = {f'target_object_{i}':
                    file[f'data/demo_0/states/rigid_object/target_object_{i}/root_pose'][0].tolist()
                    for i in range(1, 4)}
            if not self.scene_layout(case, poses)['valid']:
                return False
        return True

    def position_recipe(self, asset, base, source):
        """Try positions independently while keeping target scale and mass fixed."""
        if not self.standalone_recipe(base):
            return None
        if not self.source_score(source, base)[0]:
            return base
        if source['task_id'] != 4:
            return None
        key = (asset, json.dumps(base, sort_keys=True))
        if key not in self.position_variants:
            points, _ = self.points(asset)
            variants = []
            for option in self.recipes(asset):
                if option.get('support_height_m'):
                    continue
                recipe = copy.deepcopy(base)
                recipe.update(rotation=option['rotation'], pose='cookie_' + option['pose'])
                dimensions = np.ptp(points * np.array(base['scale_xyz']) @ np.array(recipe['rotation']).T, axis=0)
                recipe.update(width_m=float(dimensions[0]), across_m=float(dimensions[1]), height_m=float(dimensions[2]))
                if recipe['width_m'] <= .079:
                    variants.append(recipe)
            self.position_variants[key] = variants
        # A different resting orientation is allowed; the physical object is
        # unchanged. For example, the same oat carton may stand on its tall face.
        for recipe in self.position_variants[key]:
            if not self.source_score(source, recipe)[0]:
                return recipe
        # Historical cookie fallback used a 0.90 Sprite can / 80 mm cube
        # underneath short targets (300 g support, 24 mm jaw clearance).
        # Rejected: each milk/cola/cookie position must hold ONE object.
        # An unreachable position is skipped; source actions are never changed.
        return None

    def choose_balanced_source(self, asset, base, used):
        _, allocation, _ = self.allocation()
        assigned = collections.Counter()
        for (_, position, _), count in allocation.items():
            assigned[position] += count
        target = self.position_targets()
        deficits = {p: target[p] - assigned[p] for p in target}
        total_candidates = collections.Counter(p['source']['task_id']
            for d in self.state['objects'].values() for p in d['accepted'])
        local = collections.Counter(p['source']['task_id'] for p in self.state['objects'][asset]['accepted']
                                    if p.get('bilateral_usable', True))
        options = []
        attempted_positions = collections.Counter(p['source']['task_id'] for p in self.state['objects'][asset]['attempts'] if p.get('source'))
        for source in self.sources:
            position = source['task_id']
            if local[position] >= self.pairs and any(deficits.values()):
                continue
            recipe = self.position_recipe(asset, base, source)
            if recipe is None:
                continue
            previous = [p for p in self.state['objects'][asset]['attempts']
                if p.get('source', {}).get('sha256') == source['sha256']
                and p.get('recipe', {}).get('support_height_m', 0.) == recipe.get('support_height_m', 0.)]
            failures = sum(not p.get('selection_accepted', p.get('accepted', False)) for p in previous)
            # Explore a position, then favor demonstrated feasibility. A
            # difficult object must not retry an unproven position endlessly.
            unproven_after_trials = attempted_positions[position] >= 4 and local[position] == 0
            options.append(((unproven_after_trials, -deficits[position], total_candidates[position], failures,
                             used[source['sha256']], self.source_score(source, recipe)), source, recipe))
        if not options:
            return None
        _, source, recipe = min(options, key=lambda row: row[0])
        return source, recipe

    def recipes(self, asset):
        """Rank CAD support poses and XYZ scales; live replay decides feasibility."""
        import trimesh
        if asset in self.pose_cache:
            return [r for r in self.pose_cache[asset] if self.standalone_recipe(r)]
        points, _ = self.points(asset)
        _, base, mass = OBJECTS[asset]
        thin, mid, long = np.argsort(np.ptp(points, axis=0))
        scales = [np.array(base), np.array(base) * .92, np.array(base) * 1.06]
        narrower = np.array(base)
        narrower[thin] *= .82
        scales.append(narrower)
        if asset == 'drink056':
            # A mildly broader cross-section can give both finite optical pads
            # sustained contact on a curved bottle; native Y remains closure.
            broader = np.array(base)
            broader[0] *= 1.12
            scales.append(broader)
        recipes = []
        for scale_index, scale in enumerate(scales):
            p = points * scale
            dimensions = np.ptp(p, axis=0)
            hull = trimesh.convex.convex_hull(p)
            poses, probs = hull.compute_stable_poses(n_samples=1, sigma=0, threshold=.015)
            candidates = [(matrix[:3, :3], float(prob), 'stable_' + str(i)) for i, (matrix, prob) in enumerate(zip(poses, probs))]
            # Broad packages can stand on a flat edge; test gravity in the replay.
            upright = np.zeros((3, 3))
            upright[:, thin], upright[:, long], upright[:, mid] = [1, 0, 0], [0, 0, 1], [0, -1, 0]
            if np.linalg.det(upright) < 0:
                upright[:, mid] *= -1
            if asset in ('snack048', 'snack024', 'snack027', 'snack020'):
                candidates.append((upright, .035, 'tall_edge'))
            if asset == 'drink056':
                candidates.insert(0, (rotation_xyz(0, 0, -np.pi / 2), .9, 'upright'))
            for rotation, probability, pose in candidates:
                rotated = p @ rotation.T
                height = np.ptp(rotated[:, 2])
                if not .085 <= height <= .185:
                    continue
                # Orient the smaller horizontal extent along the finger closure.
                if asset != 'drink056' and np.ptp(rotated[:, 0]) > np.ptp(rotated[:, 1]):
                    rotation = rotation_xyz(0, 0, np.pi / 2) @ rotation
                    rotated = p @ rotation.T
                width, across, height = np.ptp(rotated, axis=0)
                if not .022 <= width <= .092 or across > .205:
                    continue
                recipe = dict(scale_xyz=scale.tolist(), mass_kg=mass, rotation=rotation.tolist(),
                    asset=asset,
                    pose=pose, probability=probability, scale_index=scale_index,
                    height_m=float(height), width_m=float(width), across_m=float(across),
                    # OG001939/OG001940: bottle controls used +5 mm, with the
                    # across-finger CAD centre retained (not full XY centring).
                    # The failed generic pilots used +5/0/-5 mm with full XY.
                    optical_offset_m=.005 if asset == 'drink056' else 0. if asset == 'icecream003' else .010,
                    preserve_across_clearance=asset == 'drink056',
                    score=float(abs(height - (.140 if asset == 'drink056' else .112)) +
                                max(0., width - .064) * 2 + scale_index * .003 - probability * .005))
                if asset != 'drink056':
                    recipe.pop('preserve_across_clearance')
                recipes.append(recipe)
        # Historical stacked pilots (retained for parameter provenance only):
        # dessert cup XYZ [.60,.60,.80], Flora [.60,.65,.85], 0.60 Flora
        # support 45.48 mm / 250 g; alternate 0.60 candy-box tall-edge support.
        # Those scenes are invalid: target and both neighbours must each rest
        # directly on the table in their own milk/cola/cookie position.
        recipes.sort(key=lambda r: r['score'])
        if not recipes:
            raise ValueError('No geometrically plausible pose for ' + asset)
        self.pose_cache[asset] = recipes
        return recipes

    def source_score(self, source, recipe):
        height = source['optical_height_m']
        support = recipe.get('support_height_m', 0.)
        top_clearance = recipe['height_m'] + support - height
        invalid = (not self.firm_source(source) or not self.standalone_recipe(recipe) or top_clearance < .012 or height < .04 or source['open_tail_steps'] < recipe.get('minimum_open_tail_steps', 10)
                   or (support > 0 and (height - support < recipe.get('minimum_support_clearance_m', .022)
                       or height - support > recipe.get('maximum_support_clearance_m', float('inf')))))
        if recipe.get('minimum_release_optical_z_m') is not None:
            last = self.actions(source)[-1]
            end = last[:3] + [-.5, 0, .728] + rotation_xyz(*last[3:6]) @ np.array([0, 0, .197175 - .232])
            invalid = invalid or end[2] < recipe['minimum_release_optical_z_m']
        preferred_height = recipe.get('source_height_target_m', support + recipe['height_m'] * (.58 if recipe['asset'] == 'drink056' else .65 if support else .72))
        return (invalid, abs(height - preferred_height), -min(source['open_tail_steps'], 30),
                source['source_task_id'] % 2, source['path'])

    def wider_contact_recipe(self, asset, previous):
        """Broaden a real contact face while retaining the CAD support plane."""
        recipe = copy.deepcopy(previous)
        old_scale = np.array(recipe['scale_xyz'])
        old_rotation = np.array(recipe['rotation'])
        axis = int(np.argmax(np.abs(old_rotation[0])))
        scale = old_scale.copy()
        # The old fixed 8% increment skipped a cup already 75.7 mm wide.
        # Use the remaining safe jaw clearance for that last smaller step.
        factor = min(1.08, .0785 / previous['width_m'])
        if factor <= 1.002:
            return None
        scale[axis] = min(1., scale[axis] * factor)
        up = old_rotation[2] * old_scale / scale
        up /= np.linalg.norm(up)
        closing = old_rotation[0] - np.dot(old_rotation[0], up) * up
        closing /= np.linalg.norm(closing)
        rotation = np.vstack([closing, np.cross(up, closing), up])
        points, _ = self.points(asset)
        width, across, height = np.ptp(points * scale @ rotation.T, axis=0)
        if width > .079 or np.array_equal(scale, old_scale):
            return None
        recipe.update(previous_scale_xyz=old_scale.tolist(), scale_xyz=scale.tolist(),
            rotation=rotation.tolist(), width_m=float(width), across_m=float(across),
            height_m=float(height), contact_width_search_round=recipe.get('contact_width_search_round', 0) + 1,
            alignment_search_round=0,
            optical_offset_m=.005 if asset == 'drink056' else 0. if asset == 'icecream003' else .010)
        return recipe

    def make_plan(self, asset, recipe, source, index):
        import trimesh
        from pxr import Gf, Usd, UsdGeom, UsdPhysics
        if not self.firm_source(source):
            raise ValueError('Use original Firm recordings only: source task0/2/4 for BOTH modes')
        if not self.standalone_recipe(recipe):
            raise ValueError('Stacking/supports are forbidden: one object per table position')
        slot = f'target_object_{source["task_id"] // 2 + 1}'
        cfg = copy.deepcopy(self.config)
        scene = get_scene(cfg)
        name = f'{asset}_candidate_{index:04d}'
        folder = self.work / 'pairs' / name
        plan_path = folder / 'PLAN.json'
        if plan_path.exists():
            saved = json.loads(plan_path.read_text())
            case = saved['cases'][0]
            if (case['source_demo']['sha256'] == source['sha256'] and case['recipe'] == recipe
                    and case.get('render_profile') == RIGHT_SURFACE_PROFILE
                    and self.scene_layout(case)['valid']):
                return plan_path
        if folder.exists():
            attempt = 2
            while folder.with_name(folder.name + f'_prepare_attempt_{attempt:03d}').exists():
                attempt += 1
            folder = folder.with_name(folder.name + f'_prepare_attempt_{attempt:03d}')
            plan_path = folder / 'PLAN.json'
        folder.mkdir(parents=True)
        actions = self.actions(source)
        first = source['first_closed']
        tool_rotation = rotation_xyz(*actions[first, 3:6])
        direction = tool_rotation[:, 1].copy()
        direction[2] = 0
        direction /= np.linalg.norm(direction)
        cx, cy = direction[:2]
        heading = np.array([[cx, -cy, 0], [cy, cx, 0], [0, 0, 1.]])
        desired = heading @ np.array(recipe['rotation'])
        optical = actions[first, :3] + [-.5, 0, .728] + tool_rotation @ np.array([0, 0, .197175 - .232])
        target_xy = optical[:2] + (tool_rotation @ [0, 0, recipe['optical_offset_m']])[:2]
        region = scene['regions'][scene['objects'][slot]['initial_region']]['pose_range']
        for key, value in zip(('x', 'y'), target_xy):
            region[key] = [float(value)] * 2
        position, root_rotation = pose_of(scene, slot)
        points, groups = self.points(asset)
        scale = np.array(recipe['scale_xyz'])
        rotated = points * scale @ desired.T
        lo, hi = rotated.min(0), rotated.max(0)
        center = (lo + hi) / 2
        hull = trimesh.convex.convex_hull(rotated)
        support_height = 0.  # Each target rests directly on the table, never on another object.
        section = hull.section(plane_normal=[0, 0, 1], plane_origin=[0, 0, lo[2] + source['optical_height_m'] - support_height])
        if section is None:
            raise ValueError('Source closure is above/below target geometry')
        # Centre the actual cross-section in BOTH horizontal axes, not the global
        # object AABB. This matters for tapered cups and off-centre CAD origins.
        vertices = section.vertices
        section_center = (vertices.min(0) + vertices.max(0)) / 2
        section_width = np.ptp(vertices @ direction)
        if not .018 <= section_width <= .079:
            raise ValueError(f'Optical slice width {section_width:.3f} outside usable jaw range')
        if recipe.get('preserve_across_clearance'):
            correction = np.dot(section_center[:2] - center[:2], direction[:2])
            center[:2] += correction * direction[:2]
        else:
            center[:2] = section_center[:2]
        shift = np.array([-center[0], -center[1], TABLE_HEIGHT_M + support_height - position[2] - lo[2]])
        matrix = np.eye(4)
        matrix[:3, :3] = (root_rotation.T @ desired @ np.diag(scale)).T
        matrix[3, :3] = root_rotation.T @ shift
        overlay = folder / 'target.usda'
        original_path = asset_file(self.assets, asset)
        original = Usd.Stage.Open(str(original_path))
        root_path = original.GetDefaultPrim().GetPath()
        stage = Usd.Stage.CreateNew(str(overlay))
        root = UsdGeom.Xform.Define(stage, root_path).GetPrim()
        root.GetReferences().AddReference(str(original_path), str(root_path))
        stage.SetDefaultPrim(root)
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        for group in groups:
            assert group
            transform = UsdGeom.Xformable(stage.GetPrimAtPath(root_path.AppendPath(group)))
            old = transform.GetOrderedXformOps()
            op = transform.AddTransformOp(opSuffix='replayPlusPlacement')
            op.Set(Gf.Matrix4d(*matrix.flatten().tolist()))
            transform.SetXformOpOrder([op] + old)
        UsdPhysics.MassAPI.Apply(root).CreateMassAttr(recipe['mass_kg'])
        stage.GetRootLayer().Save()
        assert root.HasAPI(UsdPhysics.RigidBodyAPI) and not nested_rigid_bodies(overlay)
        alias = 'plus_' + asset
        scene['objects'][slot].update(type=alias, scale=[1., 1., 1.])
        overlays = {alias: str(overlay)}
        points2, _ = collider_points(overlay)
        assert abs((points2 @ root_rotation.T + position)[:, 2].min() - TABLE_HEIGHT_M - support_height) < 1e-5
        geometries = {}

        def geometry(path, multiplier):
            pp, _ = collider_points(path)
            pp *= np.array(multiplier)
            low, high = pp.min(0), pp.max(0)
            return dict(min=low.tolist(), max=high.tolist(), center=((low + high) / 2).tolist(),
                        asset_file=str(path), scale=multiplier)

        geometries[slot] = geometry(overlay, [1, 1, 1])
        neighbours = []
        rng = np.random.default_rng(20261020 + index * 17 + list(OBJECTS).index(asset) * 100003)
        others = [f'target_object_{k}' for k in range(1, 4) if f'target_object_{k}' != slot]
        pool = [row for row in CONTEXT if row[0] != asset]
        choice = rng.choice(len(pool), size=2, replace=False)
        for neighbour_index, (neighbour_slot, pick) in enumerate(zip(others, choice)):
            item, item_scale, mass = pool[int(pick)]
            region = scene['regions'][scene['objects'][neighbour_slot]['initial_region']]['pose_range']
            is_support = False  # Neighbours stay in their own original position.
            # Keep contextual objects clear of the approach/sweep, varying their
            # identity, in-plane angle and position. Pair members share this file.
            for key in ('x', 'y'):
                value = float(region[key][0]) + float(rng.uniform(-.012, .012))
                region[key] = [value] * 2
            region['yaw'] = [float(region['yaw'][0]) + float(rng.uniform(-.35, .35))] * 2
            path = folder / (neighbour_slot + '.usda')
            _save(folder / 'context_config.json', cfg)
            built = build_overlay(self.assets, folder / 'context_config.json', item, neighbour_slot, path,
                                  scale=item_scale, pose='upright' if item == 'drink056' else 'flat',
                                  support_z=TABLE_HEIGHT_M)
            usd = Usd.Stage.Open(str(path))
            UsdPhysics.MassAPI.Apply(usd.GetDefaultPrim()).CreateMassAttr(mass)
            usd.GetRootLayer().Save()
            alias2 = f'context_{neighbour_slot}_{item}'
            overlays[alias2] = str(path)
            scene['objects'][neighbour_slot].update(type=alias2, scale=[1., 1., 1.])
            geometries[neighbour_slot] = built['geometry_root_frame']
            neighbours.append(dict(slot=neighbour_slot, asset=item, scale=item_scale,
                                   mass_kg=mass, support=is_support))
        # The receptacle geometry and original goal are preserved.
        basket = scene['objects']['target_object_4']
        geometries['target_object_4'] = geometry(asset_file(self.assets, basket['type']), basket['scale'])
        scene['task_name'] = 'grasp_' + asset
        scene['language_instruction'] = _language_instruction(asset)
        _save(folder / AUGMENTATION_CONFIG, cfg, True)
        cases = []
        for mode, stiffness, damping in [('firm', 1000., 100.), ('gentle', 500., 50.)]:
            trial_id = name + '_' + mode
            cases.append(dict(trial_id=trial_id, task_id=source['task_id'], scene_task_id=AUGMENTATION_SCENE_ID,
                source_task_id=source['source_task_id'], force_mode=mode, asset=asset,
                grasp_slot=slot, scale=recipe['scale_xyz'], scale_xyz=recipe['scale_xyz'],
                demo_file=source['copy'], source_demo=source, config_dir=str(folder), overlays=overlays,
                geometry_root_frame=geometries, recipe=recipe, context=neighbours,
                gripper_gains=dict(stiffness=stiffness, damping=damping),
                replay_filename=trial_id + '.hdf5', source_actions=source['frames'],
                group='replay_plus', position_name=SLOTS[source['task_id']]))
            cases[-1]['render_profile'] = RIGHT_SURFACE_PROFILE
            cases[-1]['scene_layout_profile'] = SCENE_LAYOUT
            layout = self.scene_layout(cases[-1])
            if not layout['valid']:
                raise ValueError('Invalid scene layout: ' + ','.join(layout['errors']))
            cases[-1]['scene_layout_check'] = layout
        assert cases[0]['demo_file'] == cases[1]['demo_file'] and cases[0]['config_dir'] == cases[1]['config_dir']
        paired_source = self.paired_source_check(cases)
        _save(plan_path, dict(cases=cases), True)
        _save(folder / 'CONTRACT.json', dict(source_sha256=sha256(source['copy']),
            config_sha256=sha256(folder / AUGMENTATION_CONFIG),
            overlay_hashes={key: sha256(path) for key, path in overlays.items()},
            paired_source=paired_source,
            only_physical_condition_difference='gripper stiffness and damping'), True)
        return plan_path

    def quality(self, case, check_path, cached_quality=None):
        import cv2
        if not self.firm_source(case['source_demo']):
            return dict(mode=case['force_mode'], accepted=False, reason='source_is_not_original_firm', hdf5=None)
        layout = self.scene_layout(case)
        if not layout['valid']:
            return dict(mode=case['force_mode'], accepted=False, reason='invalid_scene_layout',
                        scene_layout=layout, hdf5=None)
        if check_path is None:
            return dict(mode=case['force_mode'], accepted=False, reason='missing_attempt_check', hdf5=None)
        check = json.loads(check_path.read_text())
        result = dict(mode=case['force_mode'], trial=str(check_path.parent), check=str(check_path),
            accepted=False, reason='incomplete_or_numeric_failure', hdf5=check.get('hdf5'))
        if not check.get('attempt_complete') or not result['hdf5']:
            return result
        payload_valid = bool(check.get('process_returncode') == 0
            and check.get('hdf5_check', {}).get('valid') and check.get('render_settings_valid')
            and len(check.get('videos', [])) == 2 and all(v.get('readable') for v in check['videos'])
            and len(check.get('tactile_videos', [])) == 4 and all(v.get('valid') for v in check['tactile_videos'])
            and not check.get('physics_error_lines')
            and (self.flexible_contact or all(v.get('within_15deg') for v in check.get('neighbour_orientation_checks', {}).values())))
        result['scene_layout'] = layout
        result.update(payload_valid=payload_valid, legacy_numeric_candidate=bool(check.get('numeric_candidate')))
        with h5py.File(result['hdf5']) as file:
            data = file['data/demo_0']
            initial_layout = self.scene_layout(case, {f'target_object_{i}':
                data[f'states/rigid_object/target_object_{i}/root_pose'][0].tolist()
                for i in range(1, 4)})
            result['initial_recorded_scene_layout'] = initial_layout
            commands = data['obs/actions'][:]
            forces = np.linalg.norm(data['obs/gripper_net_force'][:].reshape(-1, 2, 3), axis=-1)
            marker = data['obs/gripper_marker_motion'][:]
            motion = np.sqrt(np.mean((marker[:, :, 1] - marker[:, :, 0]) ** 2, axis=(-1, -2)))
            closed = commands[:, -1] < -.5
            contact = (forces > .2) & (motion > .15) & closed[:, None]
            free = (forces[:10] < .05).all(1)
            baseline = motion[:10][free]
            joints = data['states/articulation/robot/joint_position'][:]
            velocity = data[f'states/rigid_object/{case["grasp_slot"]}/root_velocity'][:]
            obj = data[f'states/rigid_object/{case["grasp_slot"]}/root_pose'][:]
            basket_history = data['states/rigid_object/target_object_4/root_pose'][:]
            basket = basket_history[-1]
            from .validation import rotation
            geo = case['geometry_root_frame'][case['grasp_slot']]
            points, _ = collider_points(Path(geo['asset_file']))
            points *= np.array(geo['scale'])
            in_basket = (points @ rotation(obj[-1, 3:]).T + obj[-1, :3] - basket[:3]) @ rotation(basket[3:])
            bounds = case['geometry_root_frame']['target_object_4']
            lower, upper = np.array(bounds['min']), np.array(bounds['max'])
            bottom_above_floor = float(in_basket[:, 2].min() - lower[2])
            inside_fraction = float(np.mean(((in_basket[:, :2] >= lower[:2] + .005)
                & (in_basket[:, :2] <= upper[:2] - .005)).all(1)))
            lifted = obj[:, 2] > obj[0, 2] + .03
            release = np.flatnonzero(np.diff(commands[:, -1]) > .5) + 1
            before_release = forces[max(0, int(release[-1]) - 6):max(0, int(release[-1]) - 1)] if len(release) else forces[:0]
            result.update(frames=len(commands), contact_frames=contact.sum(0).tolist(),
                bilateral_frames=int(contact.all(1).sum()), peak_force_N=forces.max(0).tolist(),
                peak_marker_px=motion.max(0).tolist(),
                baseline_valid=bool(len(baseline) >= 3 and baseline.max() < .1),
                release_valid=bool(len(release) and len(commands) - release[-1] >= 5
                    and (forces[-5:] < .15).all() and (motion[-5:] < .15).all()
                    and np.abs(joints[-1, 8:10]).max() < .001),
                retained_until_release=bool(((before_release > .2).all(1)).sum() >= 2),
                settled=bool(np.linalg.norm(velocity[-5:, :3], axis=1).mean() < .15
                             and np.linalg.norm(velocity[-1, :3]) < .12),
                tail_force_N=forces[-5:].max(0).tolist(),
                tail_speed_mps=float(np.linalg.norm(velocity[-5:, :3], axis=1).mean()),
                bottom_above_outer_basket_floor_m=bottom_above_floor,
                target_mesh_points_inside_basket_xy_fraction=inside_fraction,
                placement_geometry_valid=bool(-.008 <= bottom_above_floor <= .022 and inside_fraction >= .80),
                hdf5_fields=_fields(data))
            if self.flexible_contact:
                local_center = (points.min(0) + points.max(0)) / 2
                tail_centers = np.array([rotation(bq[3:]).T @
                    (oq[:3] + rotation(oq[3:]) @ local_center - bq[:3])
                    for oq, bq in zip(obj[-5:], basket_history[-5:])])
                centered = bool(((tail_centers[:, :2] >= lower[:2] + .005)
                    & (tail_centers[:, :2] <= upper[:2] - .005)).all())
                original_up = rotation(basket_history[0, 3:]).T @ np.array([0., 0., 1.])
                upright = np.array([(rotation(bq[3:]) @ original_up)[2] for bq in basket_history])
                result.update(basket_upright=bool(upright.min() >= np.cos(np.pi / 6)),
                    maximum_basket_tilt_deg=float(np.rad2deg(np.arccos(np.clip(upright.min(), -1, 1)))),
                    target_center_inside_basket_tail=centered,
                    # XY overlap alone admits a package hanging from an open
                    # finger above the basket. Its actual bottom must also
                    # reach the basket floor region, without a settling gate.
                    placed_in_basket=bool(centered and inside_fraction >= .50
                        and -.008 <= bottom_above_floor <= .030),
                    gripper_open_at_end=bool(len(release) and commands[-1, -1] > -.5
                        and np.abs(joints[-1, 8:10]).max() < .001))
            assert result['hdf5_fields'] == self.reference_fields, 'Recording fields differ from legacy replay'
        expected = (1000., 100.) if case['force_mode'] == 'firm' else (500., 50.)
        profile = json.loads((check_path.parent / 'REPLAY_PROFILE.json').read_text())
        assert (profile['gripper_stiffness'], profile['gripper_damping']) == expected
        if case.get('render_profile') == RIGHT_SURFACE_PROFILE:
            optics = json.loads((check_path.parent / 'TACTILE_OPTICAL_PROFILE.json').read_text())
            aligned = optics['alignment']
            assert aligned and aligned['applied'] and aligned['process_scoped']
            right = optics['sensors']['right']
            assert right['calibration_id'] == 'OG001940' and optics['sensors']['left']['calibration_id'] == 'OG001939'
            assert np.allclose(right['clipping_range_m'], aligned['corrected']['clipping_range'], atol=1e-6)
            assert abs(right['d_ref_m'] - right['clipping_range_m'][0]) < 1e-6
            assert abs(right['clipping_range_m'][1] - aligned['bounds']['right']['camera_to_outer_surface_m'] - aligned['allowance_m']) < 1e-6
            result['tactile_render_profile'] = RIGHT_SURFACE_PROFILE
        image_response = []
        # Re-review immutable old trials without encoding/decoding their media
        # again. Their CHECK already fully decoded all six streams. A later
        # artifact modification invalidates this cache and triggers a fresh scan.
        media = list((check_path.parent / 'video_datasets').rglob('*.mp4'))
        cached = (cached_quality and cached_quality.get('hdf5') == result['hdf5']
            and len(cached_quality.get('tactile_image_response_frames', [])) == 2
            and len(media) == 6 and all(0 < p.stat().st_size and p.stat().st_mtime <= check_path.stat().st_mtime for p in media))
        if cached:
            image_response = list(cached_quality['tactile_image_response_frames'])
        for side in (() if cached else ('left', 'right')):
            videos = list((check_path.parent / 'video_datasets').rglob(f'*xense_{side}_tactile_rgb.mp4'))
            assert len(videos) == 1
            cap = cv2.VideoCapture(str(videos[0]))
            count, active, first_image = 0, 0, None
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                small = cv2.resize(frame, (100, 175)).astype(np.float32)
                if first_image is None:
                    first_image = small
                    assert float(np.mean(small)) > 3 and float(np.std(small)) > 1
                if closed[min(count, len(closed) - 1)] and np.mean(np.abs(small - first_image)) > .10:
                    active += 1
                count += 1
            cap.release()
            assert count == len(commands)
            image_response.append(active)
        result['tactile_image_response_frames'] = image_response
        # Keep the native/physical/media checks, but replace the old rotated
        # AABB placement proxy with the actual mesh test below. A rotated cup
        # had a false -38 mm bbox floor even though its mesh was +6.3 mm.
        gates = dict(numeric=bool(payload_valid and check.get('automated_candidate')), baseline=result['baseline_valid'],
            each_side_contact=min(result['contact_frames']) >= 10,
            simultaneous_bilateral=result['bilateral_frames'] >= 8,
            tactile_images=min(image_response) >= 5,
            retained_until_release=result['retained_until_release'],
            release=result['release_valid'], settled=result['settled'],
            placement_geometry=result['placement_geometry_valid'],
            basket_stable=bool(check.get('audit', {}).get('receptacle_check', {}).get('within_limit')))
        support_slots = [row['slot'] for row in case.get('context', []) if row.get('support')]
        if support_slots:
            gates['support_stable'] = all(check.get('audit', {}).get('neighbour_checks', {}).get(slot, {}).get('max_displacement_m', 1.) <= .005 for slot in support_slots)
        if self.flexible_contact:
            usable = (contact.sum(0) >= 3) & (np.array(image_response) >= 3)
            result.update(usable_sides=usable.tolist(), bilateral_usable=bool(usable.all()),
                          acceptance_profile=self.acceptance_profile)
            gates = dict(numeric=payload_valid, tactile_response=bool(usable.any()),
                         placed_in_basket=result['placed_in_basket'],
                         basket_upright=result['basket_upright'],
                         released=result['gripper_open_at_end'])
        gates['scene_layout'] = layout['valid'] and initial_layout['valid']
        result['gates'] = gates
        result['accepted'] = all(gates.values())
        result['reason'] = 'passed' if result['accepted'] else ','.join(key for key, value in gates.items() if not value)
        result['_force'] = forces
        result['_contact'] = contact.all(1) & lifted
        result['_any_contact'] = contact.any(1) & lifted
        result['_all_contact'] = contact.any(1)
        result['_lifted'] = lifted & closed
        result['_commands'] = commands
        return result

    def assess_pair(self, plan_path, experiment, cached_modes=None):
        cases = json.loads(Path(plan_path).read_text())['cases']
        source_check = self.paired_source_check(cases)
        quality = [self.quality(c, runner.latest_trial_check(experiment / 'trials' / c['trial_id']),
                    next((q for q in (cached_modes or []) if q['mode'] == c['force_mode']), None)) for c in cases]
        pair = dict(plan=str(plan_path), experiment=str(experiment), source=cases[0]['source_demo'],
                    recipe=cases[0]['recipe'], context=cases[0]['context'], modes=quality,
                    accepted=False, force_comparison=None, acceptance_profile=self.acceptance_profile)
        pair['paired_source_check'] = source_check
        if all('_commands' in q for q in quality):
            firm, gentle = quality
            assert firm['hdf5_fields'] == gentle['hdf5_fields']
            comparison, shared, held = compare_forces(firm, gentle, not self.flexible_contact)
            if comparison is None and self.flexible_contact:
                # Still report actual forces, explicitly flagging unmatched
                # windows. Force ratios are review data, not an acceptance gate.
                medians = [np.median(q['_force'][q['_all_contact']], axis=0)
                           if q['_all_contact'].any() else np.zeros(2) for q in quality]
                fm, gm = medians
                ratios = fm / np.maximum(gm, .001)
                ratio = float(fm.sum() / max(gm.sum(), .001))
                comparison = dict(common_lifted_bilateral_frames=shared, lifted_hold_frames=held,
                    bilateral_hold_coverage=0., longest_bilateral_hold_frames=0, contact_coverage_passed=False,
                    firm_median_N=fm.tolist(), gentle_median_N=gm.tolist(), side_ratios=ratios.tolist(),
                    combined_ratio=ratio, combined_difference_N=float(fm.sum() - gm.sum()),
                    passed=False, very_large_difference=ratio > 3.,
                    comparison_basis='independent contact windows; no matched lifted contact')
            if comparison is not None:
                comparison.setdefault('comparison_basis', 'matched lifted bilateral contact' if not self.flexible_contact
                                      else 'matched lifted contact with at least one active side')
            pair.update(force_comparison=comparison, shared_lifted_bilateral_frames=shared,
                        lifted_hold_frames=held)
            pair['accepted'] = all(q['accepted'] for q in quality) and (self.flexible_contact
                or bool(comparison and comparison['passed']))
            pair['bilateral_usable'] = all(q.get('bilateral_usable', True) for q in quality)
        pair['reason'] = ('passed' if pair['accepted'] else 'mode_quality_failed'
                          if not all(q['accepted'] for q in quality) else
                          'insufficient_shared_lifted_contact' if pair['force_comparison'] is None
                          or not pair['force_comparison'].get('contact_coverage_passed', False)
                          else 'force_difference_insufficient')
        for q in quality:
            for key in list(q):
                if key.startswith('_'):
                    del q[key]
        return pair

    def run_pair(self, plan_path):
        plan = json.loads(plan_path.read_text())
        cases = plan['cases']
        self.paired_source_check(cases)
        for case in cases:
            layout = self.scene_layout(case)
            if not layout['valid']:
                raise ValueError('Replay refused invalid scene layout: ' + ','.join(layout['errors']))
        outcome = runner.run(plan_path, self.work / 'trials', self.assets, self.gpu,
            tactile_video=True, sim_python=self.python, force_profile='main', timeout=600,
            fit_contact_mesh=True, include_transparent_depth=True,
            runtime_cache=self.work / 'runtime/replay_cache_v1')
        experiment = Path(outcome['output'])
        for _ in range(2):
            checks = [runner.latest_trial_check(experiment / 'trials' / c['trial_id']) for c in cases]
            if all(path and json.loads(path.read_text()).get('attempt_complete') for path in checks):
                break
            runner.run(plan_path, experiment, self.assets, self.gpu, tactile_video=True,
                sim_python=self.python, force_profile='main', timeout=600, resume=True,
                fit_contact_mesh=True, include_transparent_depth=True,
                runtime_cache=self.work / 'runtime/replay_cache_v1')
        pair = self.assess_pair(plan_path, experiment)
        # Only caches created for this new, stopped experiment are removed.
        cleaned = []
        for path in experiment.glob('trials/*/attempt_*/runtime'):
            if path.is_symlink() or not path.is_relative_to(self.work):
                raise ValueError('Unexpected runtime cache path')
            shutil.rmtree(path)
            cleaned.append(str(path))
        _save(experiment / 'CACHE_CLEANUP.json', dict(only_current_experiment=True, removed=cleaned))
        _save(experiment / 'PAIR_CHECK.json', pair, True)
        return pair

    def attempt(self, asset, tuning=False):
        data = self.state['objects'][asset]
        index = len(data['attempts']) + 1
        if shutil.disk_usage(self.work).free < 4 * 2**30:
            raise RuntimeError('Less than 4 GiB free; preserve outputs and stop collecting')
        recipes = self.recipes(asset)
        if not recipes:
            raise ValueError('No standalone tabletop recipe for ' + asset)
        if data.get('recipe') and not self.standalone_recipe(data['recipe']):
            raise ValueError('Stored recipe uses forbidden support: ' + asset)
        data['pilot_seeds'] = [seed for seed in data.get('pilot_seeds', [])
                               if self.standalone_recipe(seed['recipe'])]
        base_cursor = data.get('base_trial_cursor', 0)
        if tuning:
            # Test two source positions per geometry before moving to another
            # support pose/XYZ scale. All source actions remain unchanged.
            recipe = recipes[(base_cursor // 2) % min(len(recipes), 16)]
        else:
            recipe = data['recipe']
        alignment_source = None
        if tuning and data['attempts']:
            previous = data['attempts'][-1]
            modes = previous.get('modes', [])
            round_index = previous.get('recipe', {}).get('alignment_search_round', 0)
            modes_numeric = len(modes) == 2 and all(q.get('payload_valid', q.get('gates', {}).get('numeric')) for q in modes)
            needs_contact = modes_numeric and (previous.get('force_comparison') is None
                or not previous['force_comparison'].get('contact_coverage_passed', False)
                or any(min(q.get('contact_frames', [0, 0])) < 10 for q in modes))
            source_recovery = None
            if (needs_contact and previous['source']['source_task_id'] % 2 == 0
                    and (previous['recipe'].get('contact_width_search_round', 0) >= 1
                         or previous['recipe'].get('support_height_m', 0))):
                options = [s for s in self.sources if s['source_task_id'] % 2
                           and not self.source_score(s, previous['recipe'])[0]]
                if options:
                    options.sort(key=lambda s: (s['task_id'] != previous['source']['task_id'],
                        Path(s['path']).name != GENTLE_SOURCE_HINTS.get(s['task_id']),
                        self.source_score(s, previous['recipe'])))
                    source_recovery = options[0]
            wider = (self.wider_contact_recipe(asset, previous['recipe'])
                     if needs_contact and previous['recipe'].get('contact_width_search_round', 0) < 3 else None)
            release_recovery = (asset == 'drink056' and (previous.get('force_comparison') or {}).get('contact_coverage_passed', False)
                and len(modes) == 2 and all(q.get('retained_until_release') for q in modes)
                and any(not q.get('release_valid') for q in modes)
                and previous['recipe'].get('release_mass_search_round', 0) < 2)
            longer_tail = []
            if (len(modes) == 2 and any(not q.get('settled') for q in modes)
                    and all(q.get('gates') and all(value for key, value in q['gates'].items() if key != 'settled') for q in modes)):
                longer_tail = [s for s in self.sources if s['task_id'] == previous['source']['task_id']
                    and s['open_tail_steps'] >= previous['source']['open_tail_steps'] + 5
                    and not self.source_score(s, previous['recipe'])[0]]
                longer_tail.sort(key=lambda s: (abs(s['optical_height_m'] - previous['source']['optical_height_m']),
                                               -s['open_tail_steps']))
            if longer_tail:
                # Select a longer ORIGINAL release tail; never insert or hold
                # actions to manufacture extra settling time.
                recipe = copy.deepcopy(previous['recipe'])
                alignment_source = longer_tail[0]
            elif release_recovery:
                # The 120 g bottle pilot had sustained bilateral touch but
                # remained on an open finger. Test a plausible filled mass;
                # both modes still share geometry, mass and original actions.
                recipe = copy.deepcopy(previous['recipe'])
                recipe['mass_kg'] = min(.25, recipe['mass_kg'] * (5. / 3.))
                recipe['release_mass_search_round'] = recipe.get('release_mass_search_round', 0) + 1
                alignment_source = previous['source']
            elif asset == 'drink056' and not previous['recipe'].get('preserve_across_clearance'):
                recipe = copy.deepcopy(recipes[0])
                alignment_source = previous['source']
            elif source_recovery is not None:
                recipe = copy.deepcopy(previous['recipe'])
                recipe['pilot_used_gentle_source'] = True
                alignment_source = source_recovery
            elif wider is not None:
                recipe, alignment_source = wider, previous['source']
            elif needs_contact and round_index < 4:
                recipe = copy.deepcopy(previous['recipe'])
                recipe['optical_offset_m'] = [0., -.005, .005, .010][round_index]
                recipe['alignment_search_round'] = round_index + 1
                if asset == 'drink056':
                    recipe['rotation'] = rotation_xyz(0, 0, -np.pi / 2).tolist()
                alignment_source = previous['source']
            elif (len(modes) == 2 and modes[0].get('accepted')
                    and not modes[1].get('gates', {}).get('numeric')
                    and min(modes[1].get('contact_frames', [0, 0])) >= 3
                    and previous['recipe'].get('mass_search_round', 0) < 2):
                recipe = copy.deepcopy(previous['recipe'])
                recipe['mass_kg'] = max(.035, recipe['mass_kg'] * .75)
                recipe['mass_search_round'] = recipe.get('mass_search_round', 0) + 1
                alignment_source = previous['source']
        seed = data.get('pilot_seeds', [None])[0] if tuning and data.get('pilot_seeds') else None
        if seed is not None:
            recipe = copy.deepcopy(seed['recipe'])
            alignment_source = seed['source']
        counts = collections.Counter(pair['source']['task_id'] for pair in data['accepted'])
        failures = collections.Counter()
        for attempt in data['attempts'][-8:]:
            if not attempt.get('accepted') and attempt.get('source'):
                failures[attempt['source']['task_id']] += 1
        ranked = sorted(self.sources, key=lambda source: self.source_score(source, recipe))
        ranked = [source for source in ranked if not self.source_score(source, recipe)[0]]
        if not ranked:
            raise ValueError('No source trajectory reaches this object safely')
        used = collections.Counter(pair['source']['sha256'] for pair in data['attempts'] if pair.get('source'))
        # Prefer a balanced position mix and unseen sources; if a position is
        # repeatedly infeasible, reuse proven sources with genuinely new scenes.
        proven = {pair['source']['sha256'] for pair in data['accepted']}
        fallback = len(data['attempts']) >= 12 and len(data['accepted']) / max(1, len(data['attempts'])) < .35 and proven
        if fallback:
            ranked = [source for source in ranked if source['sha256'] in proven]
        ranked.sort(key=lambda source: (failures[source['task_id']] >= 3,
            counts[source['task_id']], used[source['sha256']], self.source_score(source, recipe)))
        # First tuning attempts cover milk and cola rather than a too-high cookie.
        if tuning:
            first_task = 2 if asset in ('icecream002', 'snack049', 'snack037', 'snack038') else 0
            task = (first_task, 2 - first_task)[base_cursor % 2]
            preferred = [source for source in ranked if source['task_id'] == task]
            if preferred:
                ranked = preferred
        source = ranked[0]
        if tuning and index == 1 and asset in ('snack048', 'drink056'):
            source = next(
                (s for s in ranked if Path(s['path']).name == 'pick_and_place_task0_milkf_taskmilkf2_eef_demo.hdf5'), source,
            )
        if tuning and index <= 2 and asset in ('icecream002', 'snack049', 'snack037', 'snack038'):
            known = next(
                (s for s in self.sources if Path(s['path']).name == 'pick_and_place_task2_colof_taskcolof10_eef_demo.hdf5'), None,
            )
            if known is not None and not self.source_score(known, recipe)[0]:
                source = known
        if alignment_source is not None:
            source = alignment_source
        if self.flexible_contact and not tuning:
            selected = self.choose_balanced_source(asset, recipe, used)
            if selected is None:
                return False
            source, recipe = selected
        print('START', asset, index, 'tuning' if tuning else 'collecting', source['path'], recipe['pose'], recipe['scale_xyz'], flush=True)
        try:
            plan = self.make_plan(asset, recipe, source, index)
        except (ValueError, AssertionError) as error:
            pair = dict(accepted=False, preflight_error=str(error), source=source, recipe=recipe)
        else:
            pair = self.run_pair(plan)
        pair['candidate_index'] = index
        if tuning and alignment_source is None:
            data['base_trial_cursor'] = base_cursor + 1
        data['attempts'].append(pair)
        if seed is not None:
            data['pilot_seeds'].pop(0)
        if pair['accepted']:
            data['accepted'].append(pair)
            if tuning:
                data['recipe'] = recipe
                data['phase'] = 'collecting'
        self.persist()
        print('RESULT', asset, index, pair['accepted'], 'accepted_total', len(data['accepted']),
              'pair_reason', pair.get('reason', pair.get('preflight_error')),
              'force', pair.get('force_comparison'),
              'reasons', [q['reason'] for q in pair.get('modes', [])], flush=True)
        return True

    def select(self, accepted, count=None):
        # Preserve source/scene diversity while preferring sustained bilateral
        # contact, stable placement and a clear (non-impulse) force difference.
        remaining = [p for p in accepted if self.pair_layout_valid(p)]
        chosen, source_counts, position_counts = [], collections.Counter(), collections.Counter()
        while len(chosen) < (self.pairs if count is None else count):
            best = min(remaining, key=lambda p: (source_counts[p['source']['sha256']],
                position_counts[p['source']['task_id']],
                max(q['tail_speed_mps'] for q in p['modes']),
                -min(q['bilateral_frames'] for q in p['modes'])))
            remaining.remove(best)
            chosen.append(best)
            source_counts[best['source']['sha256']] += 1
            position_counts[best['source']['task_id']] += 1
        return chosen

    def deliver(self, asset):
        import cv2
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import csv
        data = self.state['objects'][asset]
        frozen = self.state.get('final_selection', {}).get(asset)
        chosen = ([next(p for p in data['accepted'] if p['candidate_index'] == index) for index in frozen]
                  if frozen is not None else self.select(data['accepted']))
        assert len(chosen) == self.pairs
        assert all(self.pair_layout_valid(p) for p in chosen), 'Refuse delivery of invalid scene layout'
        name = data['name']
        destination = self.output / name
        if destination.exists():
            raise FileExistsError('Delivery already exists; preserve it and use a fresh output root')
        # Build outside the final directory. Only a fully validated object is
        # published by rename; interrupted attempts stay in tmp/.
        staging = runner._new_attempt(self.work / 'delivery' / asset)
        hdfdir = staging / 'replayed_demos'
        hdfdir.mkdir()
        hdfpath = hdfdir / (name + '_replayed_demo.hdf5')
        videodir = staging / 'video_datasets' / name
        force_dir = staging / 'force_plot_datasets' / name / 'force_plots'
        force_dir.mkdir(parents=True)
        rows = []
        with h5py.File(hdfpath, 'x') as out:
            group = out.create_group('data')
            total = 0
            for pair_index, pair in enumerate(chosen):
                contract = json.loads((Path(pair['plan']).parent / 'CONTRACT.json').read_text())
                assert sha256(pair['source']['copy']) == contract['source_sha256']
                assert all(sha256(path) == digest for path, digest in
                    [(str(Path(pair['plan']).parent / AUGMENTATION_CONFIG), contract['config_sha256'])])
                config = json.loads(Path(pair['plan']).read_text())['cases'][0]
                assert all(sha256(config['overlays'][key]) == value for key, value in contract['overlay_hashes'].items())
                forces = {}
                for mode_index, mode in enumerate(('firm', 'gentle')):
                    index = pair_index * 2 + mode_index
                    quality = next(q for q in pair['modes'] if q['mode'] == mode)
                    with h5py.File(quality['hdf5']) as source:
                        if index == 0:
                            for key, value in source['data'].attrs.items():
                                group.attrs[key] = value
                        source.copy(source['data/demo_0'], group, name=f'demo_{index}')
                    demo = group[f'demo_{index}']
                    demo.attrs.update(pair_index=pair_index, force_mode=mode, object_type=asset,
                        object_task_id=self.objects.index(asset), object_task_name=name,
                        source_file=pair['source']['path'], source_sha256=pair['source']['sha256'],
                        source_task_id=pair['source']['source_task_id'], position_name=SLOTS[pair['source']['task_id']],
                        gripper_stiffness=1000. if mode == 'firm' else 500.,
                        gripper_damping=100. if mode == 'firm' else 50.,
                        scale_xyz=pair['recipe']['scale_xyz'], mass_kg=pair['recipe']['mass_kg'],
                        acceptance_profile=self.acceptance_profile,
                        tactile_usable_sides=quality.get('usable_sides', [True, True]),
                        paired_bilateral_usable=pair.get('bilateral_usable', True),
                        paired_command_dataset='obs/actions',
                        actions_semantics='Original executed feedback retained unchanged',
                        review_status='automatic_checks_passed; final visual review available in videos')
                    demo.attrs['language_instruction'] = _language_instruction(asset, mode)
                    # Keep reproduction metadata inside the existing HDF5, so
                    # compact delivery does not depend on loose tmp/ configs.
                    config_path = Path(pair['plan']).parent / AUGMENTATION_CONFIG
                    demo.attrs['scene_config_json'] = json.dumps(get_scene(read_json(config_path)))
                    demo.attrs['scene_overlay_layers_json'] = json.dumps({key: Path(path).read_text() for key, path in config['overlays'].items()})
                    optical_file = Path(quality['trial']) / 'TACTILE_OPTICAL_PROFILE.json'
                    if optical_file.exists():
                        demo.attrs['tactile_optical_profile_json'] = optical_file.read_text()
                    demo.attrs['contact_mesh_profile_json'] = (Path(quality['trial']) / 'assets/CONTACT_MESH_PROFILE.json').read_text()
                    n = len(demo['actions'])
                    total += n
                    source_videos = list((Path(quality['trial']) / 'video_datasets').rglob('*.mp4'))
                    assert len(source_videos) == 6
                    video_paths = []
                    for video in source_videos:
                        stem = video.name.split('_', 2)[-1]
                        category = 'tactile_outputs' if 'tactile_rgb' in stem else 'marker_outputs' if 'markers_rgb' in stem else 'videos'
                        target = videodir / category / f'demo_{index}_{stem}'
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with video.open('rb') as src, target.open('xb') as dst:
                            shutil.copyfileobj(src, dst)
                        assert sha256(target) == sha256(video)
                        cap = cv2.VideoCapture(str(target))
                        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == n and abs(cap.get(cv2.CAP_PROP_FPS) - 20) < .01
                        cap.release()
                        video_paths.append(str(target.relative_to(staging)))
                    forces[mode] = demo['obs/gripper_net_force'][:].reshape(-1, 2, 3)
                    row = dict(demo=f'demo_{index}', mode=mode, pair_index=pair_index,
                        source_candidate_index=pair['candidate_index'],
                        frames=n, source_file=pair['source']['path'], source_sha256=pair['source']['sha256'],
                        source_task_id=pair['source']['source_task_id'], context=pair['context'],
                        tactile_contact_frames=quality['contact_frames'],
                        bilateral_contact_frames=quality['bilateral_frames'],
                        tactile_usable_sides=quality.get('usable_sides', [True, True]),
                        paired_bilateral_usable=pair.get('bilateral_usable', True),
                        position=SLOTS[pair['source']['task_id']], videos=video_paths,
                        force_comparison=pair['force_comparison'])
                    rows.append(row)
                    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
                    for side, ax in enumerate(axes):
                        for coordinate in range(3):
                            ax.plot(np.arange(n) / 20, forces[mode][:, side, coordinate], label='XYZ'[coordinate], lw=1)
                        ax.set_ylabel(('Left' if side == 0 else 'Right') + ' force [N]')
                        ax.legend(loc='upper right')
                        ax.grid(alpha=.2)
                    axes[0].set_title(f'{asset} pair {pair_index:02d} {mode} | measured sensor-local force')
                    axes[-1].set_xlabel('Replay time [s]')
                    fig.tight_layout()
                    with (force_dir / f'demo_{index}_force_plot.png').open('xb') as image:
                        fig.savefig(image, format='png', dpi=130)
                    plt.close(fig)
                assert np.array_equal(group[f'demo_{pair_index*2}/obs/actions'][:], group[f'demo_{pair_index*2+1}/obs/actions'][:])
            group.attrs['total'] = total
            group.attrs['object_type'] = asset
            group.attrs['object_task_id'] = self.objects.index(asset)
            group.attrs['tactile_render_profile'] = RIGHT_SURFACE_PROFILE
            env = json.loads(group.attrs.get('env_args', '{}'))
            env.update(task_suite='replay_plus', task_id=self.objects.index(asset), task_name=name,
                       object_type=asset, force_modes=['firm', 'gentle'])
            group.attrs['env_args'] = json.dumps(env, ensure_ascii=False)
            assert len(group) == 2 * self.pairs
        ratios = np.array([p['force_comparison']['combined_ratio'] for p in chosen])
        _save(staging / 'manifest.json', dict(object_type=asset, task_name=name,
            tactile_render_profile=RIGHT_SURFACE_PROFILE,
            scene_metadata_storage='HDF5 demo attributes: scene_config_json, scene_overlay_layers_json, contact_mesh_profile_json, tactile_optical_profile_json',
            pairs=self.pairs, firm_episodes=self.pairs, gentle_episodes=self.pairs,
            hdf5=str(hdfpath.relative_to(staging)), fps=20, recipe=data['recipe'],
            collected_candidates=len(data['accepted']), attempts=len(data['attempts']),
            unique_source_trajectories=len({p['source']['sha256'] for p in chosen}),
            acceptance_profile=self.acceptance_profile,
            bilateral_usable_pairs=sum(p.get('bilateral_usable', True) for p in chosen),
            force_review=dict(all_pairs_passed=all(p['force_comparison']['passed'] for p in chosen),
                all_pairs_accepted=True, force_comparison_is_acceptance_gate=not self.flexible_contact,
                combined_force_ratio_median=float(np.median(ratios)),
                combined_force_ratio_min=float(ratios.min()), combined_force_ratio_max=float(ratios.max()),
                bilateral_hold_coverage_min=float(min(p['force_comparison']['bilateral_hold_coverage'] for p in chosen)),
                bilateral_hold_coverage_median=float(np.median([p['force_comparison']['bilateral_hold_coverage'] for p in chosen])),
                pairs_over_threefold=int(np.sum(ratios > 3.))),
            position_counts=dict(collections.Counter(SLOTS[p['source']['task_id']] for p in chosen)),
            entries=rows), True)
        with (staging / 'force_comparison.csv').open('x', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['pair', 'position', 'firm_left_N', 'firm_right_N', 'gentle_left_N',
                'gentle_right_N', 'left_ratio', 'right_ratio', 'combined_ratio', 'difference_N', 'common_frames', 'bilateral_hold_coverage'])
            for i, pair in enumerate(chosen):
                comp = pair['force_comparison']
                writer.writerow([i, SLOTS[pair['source']['task_id']], *comp['firm_median_N'],
                    *comp['gentle_median_N'], *comp['side_ratios'], comp['combined_ratio'],
                    comp['combined_difference_N'], comp['common_lifted_bilateral_frames'], comp['bilateral_hold_coverage']])
        fig, ax = plt.subplots(figsize=(10, 4))
        x = np.arange(self.pairs)
        ax.bar(x - .18, [sum(p['force_comparison']['firm_median_N']) for p in chosen], .36, label='Firm 1000/100')
        ax.bar(x + .18, [sum(p['force_comparison']['gentle_median_N']) for p in chosen], .36, label='Gentle 500/50')
        ax.set(xlabel='Paired replay', ylabel='Sum of left/right median force [N]', title=asset + ' | measured contact-window forces')
        ax.legend()
        fig.tight_layout()
        with (staging / 'force_comparison.png').open('xb') as image:
            fig.savefig(image, format='png', dpi=150)
        plt.close(fig)
        self.protect()
        # Same filesystem; refuse an existing destination even if it is empty.
        _publish(staging, destination)
        data.update(phase='complete', delivered=True, delivery=str(destination))
        self.persist()

    def run_balanced(self):
        """Freeze a globally feasible selection before publishing any object."""
        target = len(self.objects) * self.pairs
        while 'final_selection' not in self.state:
            total, allocation, groups = self.allocation()
            if total == target and all(len(self.state['objects'][a]['accepted']) >= self.candidates
                    or len(self.state['objects'][a]['attempts']) >= self.max_attempts for a in self.objects):
                selection = {a: [] for a in self.objects}
                for key, count in allocation.items():
                    selection[key[0]].extend(self.select(groups[key], count))
                positions, singles = collections.Counter(), collections.Counter()
                for asset, pairs in selection.items():
                    assert len(pairs) == self.pairs
                    assert sum(not p.get('bilateral_usable', True) for p in pairs) <= int(self.pairs * .10)
                    for pair in pairs:
                        position = pair['source']['task_id']
                        positions[position] += 1
                        singles[position] += int(not pair.get('bilateral_usable', True))
                assert dict(positions) == self.position_targets()
                assert all(singles[p] <= int(n * .10) for p, n in self.position_targets().items())
                self.state['final_selection'] = {a: [p['candidate_index'] for p in pairs]
                                                  for a, pairs in selection.items()}
                self.state['final_selection_audit'] = dict(pairs=target, episodes=target * 2,
                    pairs_by_position=dict(positions), unilateral_pairs_by_position=dict(singles),
                    minimum_bilateral_fraction_per_task_and_position=.90)
                self.state['phase'] = 'publishing'
                self.persist()
                break
            pending = [a for a in self.objects if self.state['objects'][a]['recipe'] is not None
                and len(self.state['objects'][a]['attempts']) < self.max_attempts
                and (total < target or len(self.state['objects'][a]['accepted']) < self.candidates)]
            if not pending:
                raise RuntimeError(f'Only {total}/{target} pairs satisfy equal task quotas, position totals and tactile coverage; retained all outputs')
            progressed = False
            for asset in pending:
                progressed = self.attempt(asset) or progressed
                total, _, _ = self.allocation()
                self.state['globally_assignable_pairs'] = total
                self.persist()
            if not progressed:
                raise RuntimeError('No feasible original trajectory for remaining position quotas; outputs retained')
        for asset in self.objects:
            if not self.state['objects'][asset]['delivered']:
                self.deliver(asset)
        self.protect()
        manifests = [json.loads((Path(self.state['objects'][a]['delivery']) / 'manifest.json').read_text())
                     for a in self.objects]
        assert all(m['pairs'] == self.pairs for m in manifests)
        positions = collections.Counter()
        for manifest in manifests:
            positions.update(manifest['position_counts'])
            assert manifest['bilateral_usable_pairs'] >= self.pairs - int(self.pairs * .10)
        assert dict(positions) == {SLOTS[p]: n for p, n in self.position_targets().items()}
        self.state['phase'] = 'complete'
        self.persist()
        return dict(complete=True, objects=len(self.objects), pairs_per_object=self.pairs,
                    episodes=target * 2, output=str(self.output))

    def run(self):
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        self.prepare()
        for key, leaf in {'XDG_CACHE_HOME': 'cache', 'MPLCONFIGDIR': 'mpl', 'TMPDIR': 'tmp'}.items():
            path = self.work / 'runtime' / leaf
            path.mkdir(parents=True, exist_ok=True)
            os.environ[key] = str(path)
        if self.prepare_only:
            return dict(prepared=True, output=str(self.output), work=str(self.work), sources=len(self.sources))
        lock = (self.work / 'collection.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.state['phase'] = 'running'
        self.state.pop('last_error', None)
        self.persist()
        # Obtain a verified paired pilot for every object before bulk collection.
        # Round-robin tuning keeps a difficult object from hiding all the others.
        for _ in range(64):
            pending = [asset for asset in self.objects if self.state['objects'][asset]['recipe'] is None]
            if not pending:
                break
            for asset in pending:
                self.attempt(asset, tuning=True)
        unresolved = [asset for asset in self.objects if self.state['objects'][asset]['recipe'] is None]
        if unresolved:
            for asset in unresolved:
                self.state['objects'][asset]['phase'] = 'needs_further_tuning'
            self.persist()
        if self.flexible_contact:
            if unresolved:
                raise RuntimeError('No valid paired pilot for ' + ', '.join(unresolved))
            return self.run_balanced()
        while True:
            pending = [asset for asset in self.objects if self.state['objects'][asset]['recipe'] is not None
                and not self.state['objects'][asset]['delivered']]
            if not pending:
                break
            for asset in pending:
                data = self.state['objects'][asset]
                if len(data['accepted']) >= self.candidates:
                    self.deliver(asset)
                elif len(data['attempts']) >= self.max_attempts:
                    if len(data['accepted']) >= self.pairs:
                        # Oversampling is desirable; the required delivery is
                        # still exactly 30 valid pairs, never failed filler.
                        self.deliver(asset)
                        continue
                    data['phase'] = 'candidate_budget_exhausted'
                    self.persist()
                    raise RuntimeError('Insufficient valid pairs for ' + asset + '; outputs retained')
                else:
                    self.attempt(asset)
        self.protect()
        complete = all(self.state['objects'][asset]['delivered'] for asset in self.objects)
        self.state['phase'] = 'complete' if complete else 'needs_further_tuning'
        self.persist()
        if not complete:
            raise RuntimeError('Some objects have no valid paired pilot; do not label collection complete')
        return dict(complete=True, objects=len(self.objects), pairs_per_object=self.pairs,
                    episodes=len(self.objects) * self.pairs * 2, output=str(self.output))


def collect(**kwargs):
    collection = Collection(**kwargs)
    try:
        return collection.run()
    except BlockingIOError:
        # A duplicate launcher must not write its stale snapshot over live state.
        raise
    except BaseException as error:
        if collection.state is not None:
            collection.state['last_error'] = repr(error)
            collection.state['phase'] = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed_preserving_outputs'
            collection.persist()
        raise
