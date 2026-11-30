import argparse
from eligibility import require, require_confirmatory
import csv
import json
import statistics as st
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--analysis-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
args=p.parse_args();root=args.root;analysis_dir=args.analysis_dir
s=json.loads((analysis_dir/'summary.json').read_text())
if s.get('partial') is not False:raise ValueError('partial or unspecified completeness cannot produce a confirmatory report')
with (analysis_dir/'windows.csv').open() as f:eligibility_windows=list(csv.DictReader(f))
require_confirmatory(s,eligibility_windows,json.loads((root/'data/protocol.json').read_text()))
if args.output.exists() or args.output.is_symlink():raise FileExistsError(args.output)
if (root/'bundle.json').is_file():
    from bundle_report import write_report
    write_report(root, analysis_dir, args.output, s, eligibility_windows)
    raise SystemExit(0)
tot=s['totals'];comp=s['comparisons'];micro=s['cpu_micro'];diag=s['diagnostic']
get=lambda p:json.loads((root/p).read_text())


def table(header, rows):
    return '\n'.join(['| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |', *['| '+' | '.join(str(c) for c in row)+' |' for row in rows]])


def ci(d):
    return f"{d['mean']:+.2f} [{d['low']:+.2f}, {d['high']:+.2f}]"


def eq(row):
    n=row.get('completed',0);return f"{n-row.get('finish_mismatch',0)}/{n}"


def parts(row):
    n=row.get('partial_evaluable',0);return f"{n-row.get('partial_mismatch',0)}/{n}"


def h2(x):return tu('\n## '+x)
def tu(x):text.append(x)

def holm(entries):
    ordered=sorted(entries,key=lambda k:entries[k]);result={};last=0.0
    for i,k in enumerate(ordered):
        last=max(last,min(1,(len(entries)-i)*entries[k]));result[k]=last
    return result


text=[]
a=tot['cpu/structured/full'];b=tot['cpu/structured/opt_full'];bc=tot['cpu/structured/opt_compact']
x=tot['gpu/structured/exact_scalar'];y=tot['gpu/structured/guard_verify'];base_gpu=tot['gpu/structured/e6_fcfs'];c=comp['gpu/structured/guard_verify-exact_scalar'];e=comp['gpu/structured/early_verify-chunk_verify'];strict=lambda r:r.get('strict',0)
q=get('results/gpu/qualification.json');meta=s['assertions'];cutoffs=s['diagnostic'];e6=get('data/protocol.json');raw=sum(t.get('seeds',0) for t in tot.values())

tu('# G2 E7 모델 서빙·스케줄링 실험 결과')
tu('2026년 11월 27일 미국 동부 시간 측정')
gpu_claim={True:'사전에 정한 채택 기준을 충족했다',False:'사전에 정한 채택 기준은 충족하지 못했다',None:'중단 또는 미완료 시도가 있어 채택 여부를 평가하지 않았다'}[c['gate']]
tu(f"GPU에서 수정한 폭 8 검증 디코딩은 같은 릴리스의 단일 토큰 FCFS에 비해 정상 요청 {x['normal']}건 중 엄격한 성공을 {strict(x)}건에서 {strict(y)}건으로 바꿨다. 18초 유입 구간당 차이는 {ci(c['deltas']['strict'])}건이다. 이 비교는 {gpu_claim}. CPU의 전체 입력에서는 원래 경로 {strict(a)}건, 접두부와 어댑터 전환을 개선한 경로 {strict(b)}건이 성공했다. 입력 단축까지 적용한 경로는 {strict(bc)}건이다.")
tu(f"실제 i9-13900HX와 RTX 4090 Laptop GPU에서 새 고정 유입 구간 {meta['complete_windows']}개, 예정 도착 {18*meta['complete_windows']:,}건을 처리했다. 이 중 정상 요청은 {meta['normal_request_decisions']:,}건이다. 독립 생성, 원인 재생, 개발 입력, 무부하 측정은 이 도착 수에서 제외했다.")
h2('실험 질문과 기준')
tu('E6의 GPU 정형 부하에서는 검증 디코딩으로 정상 요청의 기한·정답 성공이 45/256건에서 145/256건으로 늘었지만, 검증 경로에서 완료한 254건 중 3건의 토큰이 기준과 달랐다. CPU의 같은 비교에서는 정상 요청 128건 중 첫 토큰 기한을 지킨 요청이 없었다. E7은 이 두 결과를 각각 재검증했다.')
tu('정답과 서비스 기한을 동시에 만족하면서 기준 모델의 토큰을 보존하는지 평가했다. 엄격한 성공은 문자 그대로의 과제 정답, 첫 토큰 4.332초 이내, 응답별 토큰 간격 p95 0.722초 이내, 최종 응답 7.219초 이내, 독립 탐욕 생성과의 전체 토큰 일치를 모두 요구한다. 시간은 예정 도착 시각에서 시작한다. 거절·시간초과도 정상 요청 분모에 남겼다. 예정 취소와 권한 거절은 별도 대조로 세었다.')
tu('각 18초 구간에는 정상 요청 16개와 통제 요청 2개가 들어온다. 같은 시드의 정책들은 입력, 순서, 시각, 수용 한도 7을 공유한다. 하드웨어마다 새 정형 시드 8개를 사용했고, 공개 혼합 실험은 조합마다 새 시드 4개를 공유했다. 대괄호는 시드 단위 대응 부트스트랩 30,000회의 95% 구간이다. 정확 양측 p값은 시드별 부호 반전을 전수 열거했다. 같은 요청의 두 번째 도착은 독립 표본으로 세지 않았다.')
h2('GPU에서 출력이 달라진 이유')
tu(f"E6에서 차이가 관찰된 정형 입력 2개와 공개 산술 입력 9개를 한 건씩 재생했다. 독립 생성 두 번의 일치는 {diag['repeat_equal']}/{diag['n']}건, E6에 보존한 기준과의 일치는 {diag['archived_equal']}/{diag['n']}건이었다. 캐시 조건에서는 과거 같은 구간의 실제 선행 요청을 복구했고, 10개 입력의 접두 길이가 당시 기록과 맞았다.")
mode_names={'full':'원형 전체 프리필·폭 1','full_explicit':'전체 프리필·명시적 마스크와 위치','chunk32':'32토큰 분할·폭 1','verify8':'전체 프리필·검증 폭 8','prefix':'이전 요청의 접두 KV·폭 1','prefix_verify8':'접두 KV·검증 폭 8'};dr=get('results/diagnostic.json');tab=[]
for mode,label in mode_names.items():
    line=[label]
    for part in ('main','mixed'):
        ls=[v['variants'][mode] for k,v in dr.items() if k.startswith(part) and mode in v['variants']];line.append(f"{sum(z['parity'] for z in ls)}/{len(ls)}")
    tab.append(line)
tu(table(['재생 조건','정형 출력 일치','공개 산술 출력 일치'],tab));one=dr['main-265069-2']['variants']['chunk32']['divergence'];two=dr['main-265079-0']['variants']['chunk32']['divergence']
tu(f"정형 첫 사례의 {one['position']}번째 토큰에서 기준 후보 두 개의 점수는 {one['ref_scores'][0]:g}와 {one['ref_scores'][1]:g}였다. 분할 후 두 점수가 {one['served_logits'][0]:g}로 같아졌다. 둘째 사례의 {two['position']}번째 토큰에서는 기준 {two['ref_scores'][0]:g} 대 {two['ref_scores'][1]:g}가 분할 후 {two['served_logits'][0]:g} 대 {two['served_logits'][1]:g}로 뒤집혔다. 이 두 요청에서는 BF16 추론의 연산 형태가 토큰 선택을 바꾸는 지점을 관측했다. 공개 산술 입력에는 명시적 복사 필드가 없어 폭 8 설정에서도 검증 호출은 0회였다. 공개 입력의 일부는 해당 구성을 단독 재생했을 때 과거의 차이가 다시 나타나지 않았다.")
h2('GPU 수정과 새 정형 요청')
tu(f"단일 필드 숫자 복사에서만 폭 8 후보를 제안했다. 상위 두 후보 로짓 차이가 1.0 이하이면 기준 생성기로 전환해 이미 전달한 토큰을 확인했다. 두 필드 중 선택하는 문제와 일반 질문은 기준 생성기가 실제로 낸 토큰을 즉시 전달했다. 이 릴리스는 요청 간 KV 재사용을 끄고 각 요청의 마스크와 위치를 명시한다. 1.0은 이번 실험에서 고정한 운영점이다. 11개 과거 입력과 별도의 새 개발 입력 8개에 대한 검증은 {q['cases']}개 입력과 세 경로에서 {q['matched']}/{q['comparisons']}개 토큰열 일치였다.")
qual_rows=[get(f.relative_to(root)) for f in sorted((root/'results/gpu/qual').rglob('*.json'))]
if qual_rows:
    active=sum(z['runs']['guard_verify']['verified']>0 for z in qual_rows);calls=sum(z['runs']['guard_verify']['verified'] for z in qual_rows);tu(f'폭 8 FCFS 개발 검증에서 실제 블록 검증을 수행한 입력은 {active}개, 해당 호출은 {calls}회였다. 나머지 입력도 실제 기준 생성 경로로 평가했다.')
names={'e6_fcfs':'기존 E6 경로 FCFS','exact_scalar':'수정 릴리스 단일 토큰 FCFS','guard_verify':'수정 릴리스 폭 8 FCFS','chunk_verify':'폭 8과 분할 프리필','early_verify':'폭 8·분할·조기 스케줄링'}
tab=[]
for arm,label in names.items():
    z=tot['gpu/structured/'+arm];tab.append([label,z['normal'],z.get('first',0),z.get('final',0),z.get('good',0),strict(z),eq(z),parts(z)])
tu(table(['정책','정상 도착','첫 기한','최종 기한 내 정답','기한·정답','엄격한 성공','완료 토큰 일치','중단 토큰 접두 일치'],tab))
tu(f"폭 8과 수정 릴리스 단일 토큰을 짝지으면 신규 성공 {c['won']}건, 기존 성공 손실 {c['lost']}건이다. 전체 최종 기한 내 정답 차이는 {ci(c['deltas']['final'])}건, 긴 정형 입력에서의 차이는 {ci(c['deltas']['long_final'])}건이다. 주 비교의 정확 p값은 {c['deltas']['strict']['p_exact']:.4f}다. 기존 E6 경로를 이번 시각표에서 다시 측정한 엄격한 성공은 {strict(base_gpu)}/{base_gpu['normal']}건이다. 교차 요청 캐시와 기준 생성 경로가 달라지는 효과는 이 별도 대조에 포함된다.")
tu(f"새 정형 구간의 폭 8 FCFS에서 실제로 발행 결과에 사용한 검증 호출은 {y.get('verify_calls',0)}회였다. 로짓 차이가 작아 기준 생성기로 전환한 횟수는 {y.get('guard_fallbacks',0)}회, 선행 0 뒤에서 다시 정렬한 후 검증을 시도한 횟수는 {y.get('realigned_calls',0)}회였다. 이 횟수는 모델이 복사 제안을 얼마나 실제로 사용했는지 보여준다.")
tab=[]
for pair in ['guard_verify-exact_scalar','guard_verify-e6_fcfs','chunk_verify-guard_verify','early_verify-chunk_verify','early_verify-guard_verify']:
    z=comp['gpu/structured/'+pair];a1,b1=pair.split('-');tab.append([names[a1]+' 대 '+names[b1],z['won'],z['lost'],ci(z['deltas']['strict']),f"{z['deltas']['strict']['p_exact']:.4f}"])
tu(table(['대응 비교','신규 성공','기존 성공 손실','엄격한 성공 차이 [95%]','정확 p'],tab))
transfer_path=analysis_dir/'scheduling_transfers.csv';trans=[]
if transfer_path.exists():
    with transfer_path.open() as f:trans=list(csv.DictReader(f))
struct=[r for r in trans if r['group']=='structured'];role_rows=[]
for role,label in [('donor','먼저 계산하던 요청'),('recipient','먼저 할당받은 요청')]:
    distinct={(v['seed'],v[role]):v.get(role+'_strict_delta') for v in struct if v.get(role+'_strict_delta') not in ('',None)};cs=Counter(int(z) for z in distinct.values());role_rows.append([label,len(distinct),cs[1],cs[0],cs[-1]])
tu(f"정형 구간에서 다른 요청에 계산 순서를 양보한 연산은 {len(struct)}회였다. 분할만 적용한 대조와 비교한 신규 성공은 {e['won']}건, 손실은 {e['lost']}건이다. 아래 표는 같은 시드·요청을 역할별로 한 번만 세었다. 한 번의 양보가 개별 성패를 일으켰다고 식별할 수 있는 실험은 아니다.")
tu(table(['양보 시점의 역할','정상 요청 수','신규 성공','성공 여부 동일','기존 성공 손실'],role_rows))
if (root/'results/gpu/zero_probe.json').exists():
    tab=[]
    for dev in ('cpu','gpu'):
        if not (root/f'results/{dev}/zero_probe.json').exists():continue
        zero=get(f'results/{dev}/zero_probe.json')
        for tag in (False,True):
            sub=[z for z in zero if z['realign']==tag];tab.append([dev.upper(),'재시작 사용' if tag else '원래 제안 규칙',len(sub),sum(len(z['calls']) for z in sub),sum(k['width']>0 for z in sub for k in z['calls']),f"{st.median(z['elapsed'] for z in sub):.3f}",f"{sum(z['parity'] for z in sub)}/{len(sub)}",f"{sum(z['gold']==z['text'] for z in sub)}/{len(sub)}"])
    tu('선행 0을 생략했던 E6 입력 3개는 각 조건을 두 번씩 반대 순서로 재생했다. 이미 생성된 숫자가 원문의 선행 0을 제외한 자릿수와 일치할 때 다음 자리의 제안을 다시 시작했다. 이 작은 기전 시험의 벽시계 지연은 연구용 호스트에서 측정한 값이다.');tu(table(['장치','제안 경로','실행','모델 호출','실제 검증 호출','완료 중앙값 초','토큰 일치','문자열 정답'],tab))
h2('CPU 첫 토큰과 고정 유입')
labels={'full':'원래 전체 입력','compact':'입력 단축만','resident':'어댑터 상주만','prefix':'접두부만','opt_full':'접두부·어댑터 상주','opt_compact':'접두부·어댑터 상주·입력 단축'}
tab=[]
for k,label in labels.items():
    z=micro[k];tab.append([label,f"{z['median_ttft']:.3f}",f"{z['first_on_time']}/{z['n']}",f"{z['matched']}/{z['n']}",f"{z['median_prefill_tokens']:.1f}"])
tu(table(['대기열 없는 실제 CPU 경로','첫 토큰 중앙값 초','첫 기한 충족','같은 형식 기준과 일치','실제 프리필 길이 중앙값'],tab))
prime=get('results/cpu/environment.json');secs=sum(z['seconds'] for z in prime['priming']);ram=sum(z['bytes'] for z in prime['priming'])/2**20
tu(f"미리 계산한 공통 프롬프트는 31토큰이다. 테넌트·경로·출력 한도·형식별 {len(prime['priming'])}개 범위 준비에 {secs:.2f}초가 들었고, 저장 텐서는 총 {ram:.2f} MiB였다. 상주 어댑터는 {prime['adapter_bytes']/2**20:.1f} MiB이고 준비에 {sum(prime['staging_seconds'].values()):.2f}초가 들었다. 같은 프로세스에 준비한 후 조건별 사용 여부를 바꿨으므로 이 메모리 수치는 보관한 텐서의 크기다. 요청별 시간은 준비를 마친 뒤의 정상 상태에서 측정했다. 모델 가중치, 어댑터 및 논리 CPU 네 개는 모든 CPU 조건에서 동일했다. CPU 단독 요청 측정 일부는 같은 노트북의 GPU 정합성 진단과 시간이 겹쳤고, 서로 다른 논리 CPU 집합을 사용했다. CPU와 GPU의 고정 유입 성능 측정은 순차 실행했다.")
tab=[]
for arm in ('full','compact','opt_full','opt_compact'):
    z=tot['cpu/structured/'+arm];tab.append([labels[arm],z['normal'],z.get('first',0),z.get('final',0),strict(z),z.get('capacity',0),z.get('timeout',0),eq(z),parts(z)])
tu(table(['CPU 정책','정상 도착','첫 기한','최종 기한 내 정답','엄격한 성공','용량 거절','시간초과','완료 일치','중단 접두 일치'],tab))
cc=comp['cpu/structured/opt_full-full'];cp=comp['cpu/structured/opt_compact-full'];fch=s['oracle_form_changes']
tu(f"전체 입력으로 접두부·어댑터 상주를 평가한 주 비교는 구간당 엄격한 성공 {ci(cc['deltas']['strict'])}건이었다. 입력 단축까지 결합한 조건과 원래 조건의 차이는 {ci(cp['deltas']['strict'])}건, 첫 기한을 충족한 요청 차이는 {ci(cp['deltas']['first'])}건이었다. 단독 생성한 {sum(x['cases'] for x in fch)}개 고유 정형 과제에서 입력 단축으로 출력 토큰이 바뀐 과제는 {sum(x['changed'] for x in fch)}개였다. 단축형의 구현 일치는 단축형 기준 생성으로 검증했다.")
if (root/'results/cpu_parity/finished.json').exists():
    trouble=[get(p.relative_to(root)) for p in sorted((root/'results/cpu_parity').glob('*.json')) if p.name not in ('finished.json','identity.json')]
    tabs=[]
    for typ,label in [('service_disagreement','고정 유입 불일치 입력'),('independent_targeted_input','새 정정 덧셈 입력')]:
        cases_cpu=[z for z in trouble if z['role']==typ]
        tabs.append([label,len(cases_cpu)]+[f"{sum(z['runs'][arm]['parity'] for z in cases_cpu)}/{len(cases_cpu)}" for arm in ('original_full_prefill','resident_full_prefill','static_prefix_only','resident_static_prefix')])
    tu('CPU에서 완료·중단 토큰이 기준과 달랐던 모든 고유 입력을 분리하고, 별도의 새 덧셈 입력 4개를 추가했다. 표는 해당 입력 형식의 독립 탐욕 생성과 토큰이 일치한 건수다. 이는 원래 확증 결과를 보존한 후 실시한 원인 진단이다.')
    tu(table(['추가 CPU 진단','입력 수','원형 전체 프리필','어댑터 상주·전체 프리필','접두부만','접두부·어댑터 상주'],tabs))
    target=next((z for z in trouble if z['name']=='270127-4-compact'),None)
    if target:
        vals=target['runs']['resident_static_prefix'];replayed=sum(z['reproduced'] for z in target['live']);counts=len(target['live']);logits=vals.get('logits');info=(f" 기준 두 후보의 로짓은 {logits['reference_logits']}, 접두부 사용 시 로짓은 {logits['served_logits']}였다." if logits else '')
        readout='일치했다' if target['runs']['resident_full_prefill']['parity'] else '다시 달라졌다'
        tu(f"시드 270127에서는 수정된 두 번째 가수 4를 쓰는 67+4 문제의 정답이 {target['gold']}였다. 최적화·단축 경로의 실측 출력은 111, 기준 출력은 {target['reference_text']}이었다. 선행 캐시 이력까지 복구한 단독 재생에서 당시 출력이 {replayed}/{counts}회 재현됐고, 같은 어댑터를 상주시킨 채 전체 프롬프트를 처리했을 때는 기준과 {readout}.{info} 이 반환 경로의 추가 고정 유입 성능은 측정 범위 밖이다.")
h2('공개 산술과 정형 요청의 혼합')
rows=[];groups=sorted({k.split('/')[1] for k in tot if k.startswith('gpu/mix')},key=lambda a:(int(a.split('_')[0][3:]),int(a.split('cap')[1])))
hp=holm({g:comp[f'gpu/{g}/guard_verify-exact_scalar']['deltas']['strict']['p_exact'] for g in groups})
for g in groups:
    n=int(g.split('_')[0][3:]);cap=int(g.split('cap')[1]);z=[tot[f'gpu/{g}/{k}'] for k in ('exact_scalar','guard_verify','chunk_verify','early_verify')];d=comp[f'gpu/{g}/guard_verify-exact_scalar'];d2=comp[f'gpu/{g}/early_verify-chunk_verify'];rows.append([f'{n/8:.0%}',cap,z[0]['normal'],*[strict(v) for v in z],ci(d['deltas']['strict']),ci(d2['deltas']['strict']),f'{hp[g]:.3f}'])
tu(table(['정형 비율','산술 토큰 한도','정상 도착/정책','단일 토큰','폭 8','폭 8·분할','폭 8·분할·조기','폭 8 대 단일 [95%]','조기 대 분할 [95%]','폭 8 Holm p'],rows))
slice_rows=[]
for g in groups:
    n=int(g.split('_')[0][3:]);cap=int(g.split('cap')[1]);old=s['mixed_slices'][f'gpu/{g}/exact_scalar'];new=s['mixed_slices'][f'gpu/{g}/guard_verify'];slice_rows.append([f'{n/8:.0%}',cap,old['structured'].get('normal',0),f"{old['structured'].get('strict',0)} → {new['structured'].get('strict',0)}",old['public'].get('normal',0),f"{old['public'].get('strict',0)} → {new['public'].get('strict',0)}",eq(new['public'])])
tu(table(['정형 비율','산술 한도','정형 도착','정형 엄격 성공 단일 → 폭 8','공개 도착','공개 엄격 성공 단일 → 폭 8','공개 완료 토큰 일치 폭 8'],slice_rows))
public_ids=set();archive_public=set(z['example_id'] for z in get('data/public.json')[:32]);
for p in (root/'results/gpu/windows').glob('mix*/*-exact_scalar.json'):
    public_ids.update(z['public_id'] for z in get(p.relative_to(root))['rows'] if z.get('public_id'))
require(not (public_ids & archive_public), 'public splits overlap')
tu(f"공개 문항은 고정된 GSM8K 개발 자료에서 E6 혼합 평가에 쓰지 않았던 고유 문항 {len(public_ids)}개다. 비율·토큰 한도 조합별로 4개 시드를 사용했고 각 조합에서 네 서비스 정책을 같은 질문과 유입으로 비교했다. 4개 조건의 폭 8 대 단일 토큰 비교에는 Holm 보정 p값을 함께 표시했다. 출력을 그대로 숫자 정답과 대조하므로 토큰 한도를 늘렸을 때 풀이 문장이 추가되어 오답 처리될 수도 있다. 별도 운영 도착 시각·비식별 본문 자료는 제공되지 않아 측정 범위는 통제된 부하다.")
h2('채택 판단과 증거 범위')
gate_labels={True:'충족',False:'미충족',None:'미평가'}
label,cl,sl=(gate_labels[x['gate']] for x in (c,cc,e))
tu(table(['비교','사전 조건','판단에 사용한 비교 단위'],[['GPU 수정 폭 8 대 같은 릴리스 단일 토큰',label,'새 정형 시드 8개'],['CPU 접두부·어댑터 상주 대 원래 전체 입력',cl,'새 정형 시드 8개'],['GPU 조기 스케줄링 대 분할만 적용',sl,'새 정형 시드 8개, 추가 정책 비교']]))
tu('채택에는 엄격한 성공 차이의 하한이 0보다 크고, 전체 및 긴 입력의 최종 기한 내 정답 차이 하한이 0 이상이며, 관측한 정상 완료·중단 출력의 기준 일치가 필요하다. 새 시드 8개에서 성립하는 결과의 범위는 이 기기·모델·요청 분포다. 구간 차이가 모두 0이면 부트스트랩 구간도 0 한 점이 된다. 이것으로 다른 부하에서 효과가 정확히 0이라고 추정할 수 없다.')
with (analysis_dir/'windows.csv').open() as f:windows=list(csv.DictReader(f))
with (root/'results/host.csv').open() as f:host=list(csv.DictReader(f))
resource=[]
for device,label in [('cpu','CPU 고정 유입'),('gpu','GPU 고정 유입')]:
    spans=[(float(b['utc_start']),float(b['utc_end'])) for b in windows if b['device']==device]
    samples=[v for v in host if any(lo<=float(v['unix'])<=hi for lo,hi in spans)]
    coverage=sum(any(lo<=float(v['unix'])<=hi for v in samples) for lo,hi in spans)
    temp=[float(v['gpu_temp_c']) for v in samples if v.get('gpu_temp_c','').replace('.','',1).isdigit()]
    resource.append([label,f'{coverage}/{len(spans)}',len(samples),f"{st.median([float(v['load1']) for v in samples]):.2f}" if samples else '미측정',f'{min(temp):.0f}~{max(temp):.0f}' if temp else '미측정'])
tu(table(['시간대','호스트 표본이 있는 구간','20초 주기 표본 수','호스트 1분 부하 중앙값','GPU 온도 관측 범위 °C'],resource))
meta2=json.loads((analysis_dir/'independent_check.json').read_text());tu(f"요청별 시각과 토큰을 재조립해 {meta['normal_request_decisions']:,}개 정상 요청, 권한 거절 {meta['ACL_rejections']}건, 취소 대조 {meta['cancel_controls']}건을 검산했다. 별도 계산으로 {meta2['condition_groups']}개 조건의 집계 {meta2['counts_independently_recomputed']}개가 일치했다. `analysis_out/requests.csv`, `analysis_out/windows.csv`, `analysis_out/scheduling_transfers.csv`에서 개별 기록을 확인할 수 있다.")
if 'attempts' in s:
    attempts=s['attempts'].values()
    tu(f"중단 시도 {sum(a['interrupted'] for a in attempts)}회, 종료 기록이 없는 시도 {sum(a['incomplete'] for a in attempts)}회였다. 기록된 벽시계 시간의 합은 {sum(a['known_wall_seconds'] for a in attempts):.2f}초이고 시간이 미상인 시도는 {sum(a['unknown_duration_attempts'] for a in attempts)}회였다.")
    tu(f"전체 실행 시도 {sum(a['attempts'] for a in attempts)}회에 예정된 정상 요청은 {sum(a['normal_offers'] for a in attempts)}건이었다. 취소 대조는 용량 거절 {meta.get('cancel_capacity',0)}건, 대기 취소 {meta.get('cancel_queued',0)}건, 배정 후 취소 {meta.get('cancel_inflight',0)}건, 취소 전 완료 {meta.get('cancel_completed_before_cancel',0)}건, 별도 중단 {meta.get('cancel_aborted',0)}건이었다.")
tu('모델 및 정형 과제의 출처와 해시는 동봉한 E6 증거 묶음의 실행 명세에 있다. 공개 문항의 식별자는 `data/public.json`, E7 배치 순서는 `results/gpu/freeze.json`, 개별 로짓은 `results/diagnostic.json`에 있다. [ScaleForge 고정 리비전](https://github.com/ReviveCoding/scaleforge-ml/tree/6bf1b53b6b2fca7d65429e6b0eb1103848371b73) · [GSM8K 고정 리비전](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main)')
with args.output.open('x') as report:report.write('\n\n'.join(text)+'\n')
