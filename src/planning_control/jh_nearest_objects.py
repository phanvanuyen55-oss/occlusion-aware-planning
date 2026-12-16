"""Deterministic nearest-object selection from lawful current CV states only."""
from __future__ import annotations

import math


def identity(prediction):
    return str(prediction['namespace']),str(prediction['original_id'])


class NearestLegalObjects:
    """Rank all classes by centre distance; rebuild rank slots every cycle."""
    def __init__(self,count=8,ego_original_id='276',ego_namespace=None):
        if count!=8:raise ValueError('The nearest-eight experiment requires exactly eight slots')
        self.count=count;self.ego_id=str(ego_original_id);self.ego_namespace=ego_namespace
        self.previous=[None]*count

    def select(self,predictions,ego):
        ranked=[];seen=set();excluded_self=[]
        for p in predictions:
            key=identity(p)
            if key in seen:raise ValueError('Duplicate lawful actor identity: '+repr(key))
            seen.add(key)
            if key[1]==self.ego_id and (self.ego_namespace is None or key[0]==self.ego_namespace):
                excluded_self.append(dict(namespace=key[0],original_id=key[1]));continue
            distance=math.hypot(p['x']-ego.x,p['y']-ego.y)
            if not math.isfinite(distance):raise ValueError('Nonfinite current actor distance: '+repr(key))
            ranked.append((distance,key,p))
        ranked.sort(key=lambda r:(r[0],r[1]))
        chosen=ranked[:self.count];current=[key for _,key,_ in chosen]
        current += [None]*(self.count-len(current))
        old_keys={key for key in self.previous if key is not None}
        new_keys={key for key in current if key is not None}
        slots=[]
        for i,key in enumerate(current):
            previous=self.previous[i]
            distance,p=(chosen[i][0],chosen[i][2]) if key is not None else (None,None)
            changed=key!=previous
            if not changed:kind='UNCHANGED' if key is not None else 'EMPTY'
            elif key is None:kind='CLEARED'
            elif previous is None:kind='ENTERED_EMPTY_SLOT'
            elif key in old_keys:kind='RANK_REORDER'
            else:kind='REPLACED'
            slots.append(dict(slot_index=i,mask=int(key is not None),
                namespace=key[0] if key else None,original_id=key[1] if key else None,
                distance_m=distance,agent_type=p['agent_type'] if p else None,
                x_m=p['x'] if p else None,y_m=p['y'] if p else None,
                vx_mps=p['vx'] if p else None,vy_mps=p['vy'] if p else None,
                previous_namespace=previous[0] if previous else None,
                previous_original_id=previous[1] if previous else None,
                changed=changed,change_kind=kind))
        def label(key):return dict(namespace=key[0],original_id=key[1])
        info=dict(mode='NEAREST_LEGAL_EUCLIDEAN_CENTRES',capacity=self.count,
            candidate_count=len(ranked),selected_count=len(chosen),
            omitted_count=max(0,len(ranked)-self.count),excluded_self=excluded_self,
            tie_break='namespace then original_id, lexical string order; no class priority',
            selected_ids=[label(key) for key in current if key is not None],
            entered_ids=[label(key) for key in current if key in new_keys-old_keys],
            departed_ids=[label(key) for key in self.previous if key in old_keys-new_keys],
            slot_changes=sum(s['changed'] for s in slots),slots=slots,
            omitted_ids=[label(key) for _,key,_ in ranked[self.count:]])
        self.previous=current
        return [p for _,_,p in chosen],info
