"""HOCBF wiring for frozen PHYSICAL_BRAKE_RECOVERY_V1, no new controller.

Normal commands pass through the existing original HOCBF coordinator. Recovery
uses the inherited, byte-unchanged V1 physical braking generator and is explicitly
unverified. No recovery QP, extra target, altered constraint or safety claim is
introduced. The no-HOCBF class is returned unchanged.
"""
from contextlib import contextmanager
from planning_control.jh_execution_validation import ExecutionCoordinator
from planning_control.jh_failure_recovery import RecoveryExecutionCoordinator as FrozenRecoveryCoordinator


class HOCBFRecoveryCoordinator(FrozenRecoveryCoordinator):
    def __init__(self,*args,**kwargs):
        # The frozen constructor intentionally allowed no-HOCBF only. Initialize
        # the same existing storage with its existing HOCBF hook instead.
        ExecutionCoordinator.__init__(self,*args,**kwargs)
        if not self.cfg.get('failure_recovery',{}).get('enabled'):
            raise ValueError('Frozen physical recovery must be enabled')
        if self.cfg['failure_recovery']['version']!='PHYSICAL_BRAKE_RECOVERY_V1':
            raise ValueError('Only frozen V1 recovery is supported')
        if not self.cfg.get('enable_hocbf') or self.proposal_filter is None:
            raise ValueError('HOCBF wiring requires the existing HOCBF bridge')

    def record_applied(self,before,command,after,dt,trace):
        if not trace.get('recovery_active'):
            return super().record_applied(before,command,after,dt,trace)
        # A discarded normal HOCBF proposal must never be counted as an applied
        # QP correction when independently recomputed V1 recovery was executed.
        bridge=self.proposal_filter
        self.proposal_filter=None
        try:super().record_applied(before,command,after,dt,trace)
        finally:self.proposal_filter=bridge
        trace.update(hocbf_called=False,hocbf_recovery_called=False,
            hocbf_scope_note='UNCHANGED_V1_RECOVERY_NOT_A_HOCBF_VERIFIED_ACTION')


def coordinator_factory(*args,**kwargs):
    cfg=args[4] if len(args)>4 else kwargs['config']
    cls=HOCBFRecoveryCoordinator if cfg.get('enable_hocbf') else FrozenRecoveryCoordinator
    return cls(*args,**kwargs)


@contextmanager
def hocbf_recovery_wiring(enabled):
    """Limit the enabled-only factory binding to one existing run() call."""
    if not enabled:
        yield
        return
    import planning_control.jh_failure_recovery as module
    previous=module.RecoveryExecutionCoordinator
    module.RecoveryExecutionCoordinator=coordinator_factory
    try:yield
    finally:module.RecoveryExecutionCoordinator=previous
