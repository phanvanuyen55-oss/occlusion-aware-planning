"""Read-only proof for the old entry after explicit case parameterization.

Never relax an algorithm hash or infer equivalence from a final metric alone.
The certificate binds exact current interface hashes and a detailed new-run
comparison. It must be regenerated and revalidated after interface changes.
"""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]


def certified_interfaces():
    path=ROOT/'configs/four_method_interface_compatibility.json'
    cert=json.loads(path.read_text(encoding='utf-8'))
    revision_path=ROOT/'configs/sind_case_interface_compatibility.json'
    revision=json.loads(revision_path.read_text(encoding='utf-8')) if revision_path.is_file() else None
    def check(p,h):
        p=Path(p);current=hashlib.sha256(p.read_bytes()).hexdigest()
        if current==h:return
        key=p.relative_to(ROOT).as_posix()
        assert revision is not None and key in revision['extensions'],str(p)
        change=revision['extensions'][key]
        assert change['historical_expected_sha256']==h and change['current_sha256']==current,str(p)
        for item in revision['evidence']:
            evidence=ROOT/item['path'];assert hashlib.sha256(evidence.read_bytes()).hexdigest()==item['sha256']
            assert json.loads(evidence.read_text(encoding='utf-8'))['passed']
    check(ROOT/cert['equivalence_report'],cert['equivalence_report_sha256'])
    report=json.loads((ROOT/cert['equivalence_report']).read_text(encoding='utf-8'))
    assert report['passed'] and len(report['methods'])==4
    assert all(m['passed'] and m['difference_count']==0 for m in report['methods'])
    for name,h in cert['current_interface_sha256'].items():check(ROOT/name,h)
    for name,h in cert['unchanged_numerical_algorithm_sha256'].items():check(ROOT/name,h)
    for name,h in cert['immutable_baseline_sha256'].items():check(ROOT/name,h)
    return dict(certificate=str(path),certificate_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                covered_checks=cert['covered_checks']+([] if revision is None else list(revision['extensions'])),four_new_equivalents=True,
                approved_baseline_sources=[str(Path(m['baseline_source']).resolve()) for m in report['methods']],
                later_adapter_revision=str(revision_path) if revision is not None else None,
                note='Historical four-new JH equivalence proof retained. Later SinD adapter extension, when present, uses separately hashed tests and exact temporal-interface AST proof; it does not claim a new four-method JH run.')
