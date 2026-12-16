"""Fixed source-ID background removal for an explicitly synthetic variant."""
from __future__ import annotations
from functools import lru_cache
from datasets.jh_legacy_performance import VectorizedReplayEnvironment


SOURCE_SCENE_UID='OnSiteVRU__JH__C00021__JH01__t129.08_182.48'


def excluded_ids(config,scene):
    ablation=config.get('background_ablation')
    if ablation is None:return frozenset()
    if (ablation.get('excluded_original_ids')!=['284'] or
        ablation.get('source_scene_uid')!=SOURCE_SCENE_UID or scene.uid!=SOURCE_SCENE_UID or
        ablation.get('selection_rule')!='FIXED_ORIGINAL_ID_FOR_ENTIRE_REPLAY'):
        raise ValueError('Only the frozen JH01 fixed-original-ID284 ablation is supported')
    if '284' not in scene.tracks:raise ValueError('Original participant284 missing; refuse a substitute identity')
    return frozenset(['284'])


class FixedIdAblationEnvironment(VectorizedReplayEnvironment):
    """Filter before sensing, occlusion geometry and full OBB evaluation."""
    def __init__(self,scene,ego_id,excluded_original_ids):
        super().__init__(scene,ego_id)
        self.excluded_original_ids=frozenset(str(x) for x in excluded_original_ids)
        if str(ego_id) in self.excluded_original_ids:raise ValueError('Cannot exclude the controlled ego')

    def background(self,step):
        return {key:agent for key,agent in super().background(step).items()
                if agent.body.original_id not in self.excluded_original_ids}

    @lru_cache(maxsize=96)
    def collision_background(self,time_s):
        return [item for item in super().collision_background(float(time_s))
                if item[0] not in self.excluded_original_ids]
