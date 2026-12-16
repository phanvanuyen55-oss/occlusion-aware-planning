"""Original398 method switches at the existing causal JH risk interface.

No scene reader, actor truth or future trajectory is available here. The raw
Chapter3 diagnostic state is retained separately from the risk used for control.
Reactive exports a neutral clock without running hidden inference. The other
three methods retain their existing causal risk and evidence rules.
"""
from __future__ import annotations
from copy import deepcopy
from planning_control.paper_risk_inference import PaperRiskInference


METHODS = (
    ('reactive_only', 'Reactive-only'),
    ('worst_case_hidden', 'Worst-case hidden risk'),
    ('no_hocbf', 'Risk-aware w/o HOCBF'),
    ('full', 'Proposed full'),
)


def control_context(method, diagnostic, path_results):
    """398 joint_simulator._without/_with_worst_case_hidden_control_risk.

    JH blind_valid is the existing causal, finite hidden-conflict-path validity
    test. It replaces the template snapshot's active_path_indices contract.
    Worst-case removes abnormal evidence too; it is not unconditional B=1.
    """
    if method == 'reactive_only':
        # Canonical empty hidden input: even path names/validity must not leak
        # into the reactive planner when the hypothetical path set changes.
        return dict(source_time_s=diagnostic['source_time_s'],update_id=diagnostic['update_id'],
            final_belief=0.,evidence_max=0.,strongest_source=None,path_beliefs={},valid_hidden_path_ids=[])
    result = deepcopy(diagnostic)
    if method == 'worst_case_hidden':
        active = {r['path_id'] for r in path_results if r['blind_valid']}
        beliefs = {k: (1. if k in active else 0.) for k in diagnostic['path_beliefs']}
        result.update(final_belief=max(beliefs.values(), default=0.),
                      evidence_max=0., strongest_source=None, path_beliefs=beliefs)
    elif method not in ('no_hocbf', 'full'):
        raise ValueError('Unknown frozen method: ' + method)
    return result


class MethodRiskInference(PaperRiskInference):
    def __init__(self, config, paths, visibility, method, *, export_conflict_validity=False):
        self.method = method
        self.export_conflict_validity = export_conflict_validity
        if method == 'reactive_only':
            # Preserve the causal clock/logging API without constructing hidden
            # priors, path geometry, abnormal evidence or Bayesian memory.
            self.config=config;self.paths=[];self.visibility_config=visibility
            self.previous={};self.history={};self.records=[];self.latest=None;self.last_time=None
        else:super().__init__(config, paths, visibility)

    def update(self, packet, previous_plan=None, phase='runtime'):
        if self.method == 'reactive_only':
            import math
            now=float(packet.source_time_s)
            if not math.isfinite(now):raise ValueError('Nonfinite reactive clock')
            if self.last_time is not None:
                if now<self.last_time-1e-8:raise ValueError('Risk clock went backward')
                if abs(now-self.last_time)<1e-8:return self.latest
            used=control_context(self.method,dict(source_time_s=now,update_id=len(self.records)),())
            self.records.append(dict(scene_uid=packet.scene_uid,phase=phase,update_id=used['update_id'],
                source_time_s=now,dt_s=0. if self.last_time is None else now-self.last_time,
                final_belief=0.,evidence_max=0.,strongest_source=None,valid_path_count=0,evidence_set_count=0,
                inference_wall_s=0.,path_results=[],method_key=self.method,planner_context=deepcopy(used),
                control_risk_rule='REACTIVE_NORMAL_ONLY_NO_HIDDEN_INFERENCE',hidden_inference_called=False))
            self.latest=used;self.last_time=now
            return used
        diagnostic = super().update(packet, previous_plan, phase)
        row = self.records[-1]
        used = control_context(self.method, diagnostic, row['path_results'])
        if self.export_conflict_validity:
            used['valid_hidden_path_ids']=[r['path_id'] for r in row['path_results'] if r['blind_valid']]
        row.update(method_key=self.method, diagnostic_context=deepcopy(diagnostic),
                   diagnostic_final_belief=diagnostic['final_belief'],
                   diagnostic_evidence_max=diagnostic['evidence_max'],
                   control_risk_rule=('ZERO_HIDDEN_CONTROL_RISK' if self.method == 'reactive_only'
                       else 'ONE_ON_VALID_HIDDEN_PATHS_ELSE_ZERO' if self.method == 'worst_case_hidden'
                       else 'CAUSAL_CHAPTER3_MAX_PATH_BELIEF'),
                   planner_context=deepcopy(used), final_belief=used['final_belief'],
                   evidence_max=used['evidence_max'], strongest_source=used['strongest_source'])
        # PaperRiskInference.previous remains the diagnostic Bayesian memory;
        # do not feed a forced worst-case 1 back into its half-life recurrence.
        self.latest = used
        return used
