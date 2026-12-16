"""Read-only SinD source/history/causality checks over completed run logs."""
from pathlib import Path
import json
import math
import csv
from failure_analysis.jh_four_method_export import rows,lines
from scripts.audit_jh_original_scenes import save_json,save_csv


def audit(out,loaded,build):
    out=Path(out);case=loaded['config'];scene=build['scene'];target=case['roles']['target_id'];ego=case['roles']['ego_id']
    summaries=[];risk_error=0.;max_evidence=0.;checks=0
    for entry in json.loads((out/'run_index.json').read_text(encoding='utf-8')):
        p=Path(entry['result_source']);history=rows(p/'history_visibility.csv');hm=rows(p/'history_measurements.csv')
        start=case['time']['takeover_s'];hs=case['history']['start_time_s']
        expected=[f for f,t in sorted(scene.times.items()) if (hs is None or t>=hs-1e-8) and t<start-1e-8 and ego in scene.frames[f]]
        assert [int(r['original_frame_id']) for r in history]==expected
        target_h=[r for r in hm if r['original_id']==target]
        expected_target=[int(r['original_frame_id']) for r in history if int(r['visible_samples'] or 0)>0]
        assert [int(r['source_frame']) for r in target_h]==expected_target
        last_time=float(target_h[-1]['measurement_time_s']) if target_h else None
        last_count=len(target_h);hidden_controls=0;received=0
        for packet in lines(p/'controller_inputs.jsonl.gz'):
            checks+=1
            assert set(packet)=={'control_index','scene_uid','ego','source_time_s','sim_time_s','source_left_frame','current_measurements','tracks'}
            assert packet['scene_uid']==scene.uid
            assert packet['source_left_frame'] in scene.times
            current=packet['current_measurements'];new=[d for d in current if d['original_id']==target]
            assert all(d['measurement_time_s']<=packet['source_time_s']+1e-7 for d in current)
            assert all(d['namespace'] in ('vehicle','pedestrian') for d in current)
            assert not any(d['original_id']==ego for d in current)
            tracks=[t for t in packet['tracks'] if t['last_measurement']['original_id']==target]
            should_remember=last_time is not None and packet['source_time_s']-last_time<=case['history']['memory_ttl_s']+1e-8
            if not tracks:
                assert not new and not should_remember,'Legal unexpired target history discarded'
                continue
            assert len(tracks)==1
            tr=tracks[0];d=tr['last_measurement']
            assert tr['history_count']>=last_count
            if new:
                assert len(new)==1 and d==new[0];assert last_time is None or d['measurement_time_s']>last_time
                received+=1
            else:
                assert d['measurement_time_s']==last_time
                if last_time is not None and packet['source_time_s']>last_time+1e-7:hidden_controls+=1
            last_time=d['measurement_time_s'];last_count=tr['history_count']
        visibility=rows(p/'visibility_frames.csv')
        by_frame={int(v['original_frame_id']):v for v in visibility}
        measured=rows(p/'measurements.csv')
        for d in measured:
            if d['original_id']==target:assert int(by_frame[int(d['source_frame'])]['visible_samples'])>0
        for r in lines(p/'risk_inputs_and_updates.jsonl.gz'):
            cfg=loaded['resolved']['risk'];max_evidence=max(max_evidence,r['evidence_max'])
            for path in r['path_results']:
                prior=path['geometric_prior'];e=path['evidence_max'];dt=r['dt_s']
                lr=math.exp(cfg['lambda_e']*max(0.,e-cfg['evidence_threshold']))
                posterior=lr*prior/(lr*prior+1-prior);decay=2**(-dt/cfg['half_life_s'])*path['previous_final']
                final=max(posterior,decay) if path['effective_valid'] and path['blind_valid'] else 0.
                risk_error=max(risk_error,abs(lr-path['likelihood_ratio']),abs(posterior-path['instantaneous_posterior']),abs(decay-path['decayed_memory']),abs(final-path['final_belief']))
        assert risk_error<1e-10
        for r in rows(p/'background_consistency.csv'):
            frame=int(r['analysis_sample_index']);assert float(r['original_time_s'])==scene.times[frame]
            assert set(json.loads(r['active_original_ids_json']))==set(scene.frames[frame])-{ego}
            assert float(r['maximum_state_error'])==0.
        hooks=[]
        if entry['enable_hocbf']:
            hooks=list(lines(p/'hocbf_events.jsonl.gz'))
            assert all(h['designated_original_id']==target for h in hooks)
            assert all(not h['actual_constraint_ids'] or h['actual_constraint_ids']==[target] for h in hooks)
        events=json.loads((p/'occlusion_events.json').read_text(encoding='utf-8'))
        for e in events:
            if e['previously_visible']=='YES':
                assert any(float(d['measurement_time_s'])<e['start_time_s'] for d in target_h+measured if d['original_id']==target)
            if e['emergence_observed']:assert e['raw_first_visible_time_s'] is not None
        summaries.append(dict(method=entry['method'],source_uid=scene.uid,history_frames=len(history),
            pre_takeover_target_measurements=len(target_h),runtime_new_target_measurements=received,
            target_memory_retained_through_unmeasured_controls=hidden_controls,target_last_legal_measurement_s=last_time,
            hocbf_enabled=entry['enable_hocbf'],hocbf_designated_target=target,hocbf_hook_evaluations=len(hooks),
            qp_calls=sum(bool(h['hocbf_called']) for h in hooks),
            full_occlusion_event_count=len(events),observed_reappearances=sum(bool(e['emergence_observed']) for e in events),
            no_truth_status_or_future_tracks_in_controller_packet=True))
    result=dict(passed=True,methods=summaries,controller_packets_checked=checks,risk_formula_maximum_error=risk_error,
        maximum_recorded_abnormal_evidence=max_evidence,frozen_derivative_gap_s=loaded['resolved']['risk']['maximum_derivative_gap_s'],
        source_dt_s=scene.dt,interpretation='History and input causality/2D sampled template geometry only; no behavioural or physical safety guarantee')
    save_json(out/'sind_source_history_causality_validation.json',result)
    save_csv(out/'sind_source_history_causality_summary.csv',summaries,rename=False)
    return result
