"""Report only this bundle's observed counts, attempts, device and decisions."""
from datetime import datetime, timezone
import hashlib
import json


def write_report(root, analyses, destination, summary, windows):
    def read(path):
        return json.loads(path.read_bytes())

    independent = read(analyses/'independent_check.json')
    design = read(analyses/'design_check.json')
    if (independent.get('agreed') is not True or not design.get('verified') or
            independent['summary_sha256'] != hashlib.sha256((analyses/'summary.json').read_bytes()).hexdigest()):
        raise ValueError('bundle verification is incomplete or stale')
    stamp = datetime.fromtimestamp(min(float(w['utc_start']) for w in windows), timezone.utc)
    device = read(root/'results/gpu/environment.json')['device']
    lines = ['# G2 고정 유입 실행 결과', '', f'측정 시작 {stamp.isoformat()} · GPU {device}', '',
             '| 장치·부하·정책 | 정상 도착 | 완료 | 첫 기한 | 엄격 성공 | 용량 거절 | 시간초과 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for cell, counts in sorted(summary['totals'].items()):
        values = [counts.get(k,0) for k in ('normal','completed','first','strict','capacity','timeout')]
        lines.append('| ' + ' | '.join(str(v) for v in (cell,*values)) + ' |')
    lines.extend(['', '## 비교 결과', ''])
    for cell, comparison in sorted(summary['comparisons'].items()):
        effect = comparison['deltas']['strict']
        decision = {True:'충족', False:'미충족', None:'미평가'}[comparison.get('gate')]
        lines.append(f"- {cell} · 구간당 엄격 성공 차이 {effect['mean']:.2f} [{effect['low']:.2f}, {effect['high']:.2f}] · 채택 기준 {decision}")
    lines.extend(['', '## 시도별 분모', ''])
    for device, counts in sorted(summary['attempts'].items()):
        lines.append(f"- {device} · 예정 정상 요청 {counts['normal_offers']}건 · 중단 시도 {counts['interrupted']}회 · 미완료 시도 {counts['incomplete']}회")
    lines.extend(['',f"독립 검산 {independent['counts_independently_recomputed']}개 일치. 상세 집계는 `analysis_out/summary.json`에 있습니다."])
    with destination.open('x',encoding='utf-8') as output:
        output.write('\n'.join(lines)+'\n')
