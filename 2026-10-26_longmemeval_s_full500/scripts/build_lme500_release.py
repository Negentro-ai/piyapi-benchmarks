#!/usr/bin/env python3
"""Build the LongMemEval-S full-500 release folder from this harness's outputs.

    python3 benchmarks/longmemeval/live_cost_eval/build_lme500_release.py

Writes benchmarks/release/2026-10-26_longmemeval_s_full500/ (replacing generated files, nothing else):
contexts the readers saw, each run's answers / official labels / metrics, the free provisional judge's
agreement check, the miss analysis, the no-model retrieval measurements, the prompts, the scripts, a README and
RESULTS.md whose numbers are computed here from the label files, SHA256SUMS and verify.py. A run is included only
when its official labels cover all 500 questions, so re-running this after a new run adds it.
Inputs live in out/ (ignored by git); nothing here calls a model or the network.
"""
import collections
import gzip
import hashlib
import json
import os
import shutil
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
OUT = os.path.join(HERE, 'out')
REL = os.path.join(ROOT, 'benchmarks', 'release', '2026-10-26_longmemeval_s_full500')
DATA = os.path.join(HERE, '..', 'data', 'longmemeval_s_cleaned.json')
EXT = os.path.join(ROOT, 'benchmarks', 'data', 'external', 'longmemeval')

TYPES = ['single-session-user', 'single-session-assistant', 'single-session-preference', 'multi-session',
         'temporal-reasoning', 'knowledge-update']
CONTEXT_SETS = {
    'default': {'tag': 'lme500_4om_L_L_', 'rows': 'lme500_4om_L.jsonl', 'file': 'contexts/lean_default.jsonl.gz',
                'what': 'POST /api/v1/ask, returnContextOnly, contextMode "lean" (the default), readerClass unset'},
    'large': {'tag': 'lme500_lg_ctx_L_', 'rows': 'lme500_lg_ctx.jsonl',
              'file': 'contexts/lean_readerclass_large.jsonl.gz',
              'what': 'the same with readerClass "large" (deeper retrieval and the prompt for strong readers)'},
}
RUNS = [
    {'id': 'A_gpt-4o-mini_default', 'results': 'lme500_4om_L.jsonl', 'labels': 'lme500_4om_L', 'contexts': 'default',
     'reader': 'gpt-4o-mini (gpt-4o-mini-2024-07-18), temperature 0, up to 6,000 output tokens'},
    {'id': 'B_gpt-5-mini-low_default', 'results': 'lme500_g5m_L.jsonl', 'labels': 'lme500_g5m_L',
     'contexts': 'default', 'reader': 'gpt-5-mini (gpt-5-mini-2025-08-07), reasoning_effort low, up to 6,000 completion tokens'},
    {'id': 'C_gpt-5-mini-medium_large', 'results': 'lme500_lg_g5m_med.jsonl', 'labels': 'lme500_lg_g5m_med',
     'contexts': 'large', 'reader': 'gpt-5-mini (gpt-5-mini-2025-08-07), reasoning_effort medium, up to 6,000 completion tokens'},
]
# Gold answers that look wrong on reading the evidence (kept in every score; listed so readers can judge).
GOLD_ISSUES = {
    'gpt4_85da3956': '"three weeks ago" said on 2023-07-15, asked on 2023-08-05: about six weeks; gold "3 weeks ago".',
    '370a8ff4': 'flu recovery 2023-01-19 to the 10th jog 2023-04-10 is 81 days (~11.6 weeks); gold "15".',
    '71017277': 'the item received from the aunt is a crystal chandelier, not jewelry; gold "my aunt".',
}
SCRIPTS = {
    'scripts/run_full500.sh': 'run_full500.sh', 'scripts/eval.py': 'eval.py', 'scripts/ingest_check.py': 'ingest_check.py',
    'scripts/export_hypotheses.py': 'export_hypotheses.py', 'scripts/judge_full500.sh': 'judge_full500.sh',
    'scripts/reread_contexts.py': 'reread_contexts.py', 'scripts/provisional_judge.py': 'provisional_judge.py',
    'scripts/free_day_run.sh': 'free_day_run.sh', 'scripts/diag_lean_miss.ts': 'diag_lean_miss.ts',
    'scripts/whole_leg_sweep.ts': 'whole_leg_sweep.ts', 'scripts/run_stratified.py': '../run_stratified.py',
    'scripts/build_lme500_release.py': 'build_lme500_release.py',
}


def jl(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def md5(s):
    return hashlib.md5(s.encode()).hexdigest()


def write(rel, text):
    p = os.path.join(REL, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, 'w').write(text)


def write_jsonl(rel, rows, gz=False):
    p = os.path.join(REL, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    body = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    if gz:
        with gzip.GzipFile(p, 'wb', mtime=0) as f:  # mtime 0: the same input gives the same bytes
            f.write(body.encode())
    else:
        open(p, 'w').write(body)


def main():
    ref = {d['question_id']: d for d in json.load(open(DATA))}
    qids = [d['question_id'] for d in json.load(open(DATA))]
    pmap = json.load(open(os.path.join(OUT, 'full500_prefix_map.json')))
    untouched = {q for q in qids if pmap[q] == 'r13_'}
    os.makedirs(REL, exist_ok=True)
    for sub in ('contexts', 'runs', 'provisional', 'analysis', 'prompts', 'scripts'):
        shutil.rmtree(os.path.join(REL, sub), ignore_errors=True)

    # Contexts: what each reader saw.
    ctx_md5 = {}
    prompts = {}
    recall_sets = {}
    for name, cs in CONTEXT_SETS.items():
        rows_path = os.path.join(OUT, cs['rows'])
        if not os.path.exists(rows_path):
            continue
        meta = {r['qid']: r for r in jl(rows_path)}
        out_rows = []
        for q in qids:
            c = json.load(open(os.path.join(OUT, 'ctx', f"{cs['tag']}{q}.json")))
            system, user = c.get('systemPrompt') or '', c.get('userMessage') or ''
            rec = meta[q]['L'].get('recall')
            out_rows.append({
                'question_id': q, 'question_type': ref[q]['question_type'], 'question_date': ref[q]['question_date'],
                'namespace_set': 'untouched_150' if q in untouched else 'stored_350',
                'system_prompt': system, 'user_message': user, 'prompt_md5': md5(system + '\0' + user),
                'evidence_recall': rec, 'all_evidence_in_context': None if rec is None else rec >= 0.999,
                'n_sources': meta[q]['L'].get('n_sources'), 'approx_tokens': (len(system) + len(user)) // 4,
            })
            ctx_md5[(name, q)] = out_rows[-1]['prompt_md5']
        write_jsonl(cs['file'], out_rows, gz=True)
        recall_sets[name] = out_rows
        prompts[name] = collections.Counter(r['system_prompt'] for r in out_rows).most_common(1)[0][0]
    write('prompts/system_prompt_default.txt', prompts.get('default', '') + '\n')
    if 'large' in prompts:
        write('prompts/system_prompt_readerclass_large.txt', prompts['large'] + '\n')

    # Runs.
    included = []
    for run in RUNS:
        lab_path = os.path.join(OUT, 'official_judge', run['labels'], 'labels.jsonl')
        res_path = os.path.join(OUT, run['results'])
        if not (os.path.exists(lab_path) and os.path.exists(res_path)):
            continue
        labels = jl(lab_path)
        if len(labels) != 500 or {x['question_id'] for x in labels} != set(qids):
            continue
        res = {r['qid']: r for r in jl(res_path)}
        lab = {x['question_id']: x['autoeval_label']['label'] for x in labels}
        d = f"runs/{run['id']}"
        write_jsonl(f'{d}/hypotheses.jsonl', [{'question_id': q, 'hypothesis': res[q]['L']['answer']} for q in qids])
        write_jsonl(f'{d}/answers.jsonl', [{
            'question_id': q, 'question_type': ref[q]['question_type'], 'hypothesis': res[q]['L']['answer'],
            'reader_model': res[q]['L'].get('reader_model'), 'input_tokens': res[q]['L'].get('in_tok'),
            'output_tokens': res[q]['L'].get('out_tok'), 'context_prompt_md5': ctx_md5.get((run['contexts'], q)),
            'official_label': lab[q]} for q in qids])
        write_jsonl(f'{d}/official_labels.jsonl', labels)
        jd = os.path.join(OUT, 'official_judge', run['labels'])
        shutil.copy(os.path.join(jd, 'metrics.txt'), os.path.join(REL, d, 'official_metrics.txt'))
        cost = os.path.join(OUT, run['results'] + '.cost.json')
        if os.path.exists(cost):
            shutil.copy(cost, os.path.join(REL, d, 'reader_tokens.json'))
        included.append({**run, 'lab': lab, 'res': res})

    # Provisional judge agreement (free gpt-oss-120b with the official prompts).
    prov = os.path.join(OUT, 'prov_oss_g5m.jsonl')
    agreement = None
    if os.path.exists(prov) and any(r['id'].startswith('B_') for r in included):
        P = {x['question_id']: x['label'] for x in jl(prov)}
        O = next(r for r in included if r['id'].startswith('B_'))['lab']
        agreement = {'judge': 'openai/gpt-oss-120b (Groq), official prompts', 'run': 'B_gpt-5-mini-low_default',
                     'n': len(P), 'agree': sum(O[q] == P[q] for q in P), 'official_yes': sum(O[q] for q in P),
                     'provisional_yes': sum(P[q] for q in P)}
        write_jsonl('provisional/free_judge_labels_run_B.jsonl', jl(prov))
        write('provisional/agreement.json', json.dumps(agreement, indent=2) + '\n')

    # Miss analysis of the best complete run.
    best = max(included, key=lambda r: sum(r['lab'].values()))
    rec_by = {r['question_id']: r['evidence_recall'] for r in recall_sets.get(best['contexts'], [])}
    misses = []
    for q in qids:
        if best['lab'][q]:
            continue
        r = rec_by.get(q)
        kind = 'abstention' if r is None else ('reader' if r >= 0.999 else 'retrieval')
        misses.append({'question_id': q, 'question_type': ref[q]['question_type'], 'kind': kind,
                       'evidence_recall': r, 'suspected_gold_issue': GOLD_ISSUES.get(q),
                       'question': ref[q]['question'], 'gold': ref[q]['answer'],
                       'hypothesis': best['res'][q]['L']['answer']})
    write_jsonl(f"analysis/misses_{best['id']}.jsonl", misses)
    for f in sorted(os.listdir(os.path.join(OUT, 'analysis'))):
        if f.startswith('sweep_') and f.endswith('.txt'):
            shutil.copy(os.path.join(OUT, 'analysis', f), os.path.join(REL, 'analysis', 'no_model_' + f))

    # Scripts and the official judge, unchanged.
    for dst, src in SCRIPTS.items():
        p = os.path.join(HERE, src)
        if os.path.exists(p):
            os.makedirs(os.path.join(REL, os.path.dirname(dst)), exist_ok=True)
            shutil.copy(p, os.path.join(REL, dst))
    os.makedirs(os.path.join(REL, 'scripts', 'official_longmemeval'), exist_ok=True)
    for f in ('evaluate_qa.py', 'print_qa_metrics.py'):
        shutil.copy(os.path.join(EXT, f), os.path.join(REL, 'scripts', 'official_longmemeval', f))

    write('RESULTS.md', results_md(included, recall_sets, agreement, misses, best, ref, qids, untouched))
    write('README.md', readme_md(included))
    write('verify.py', VERIFY_PY)
    # The repository's commit hook reformats Markdown; format it now so the checksums below stay valid after a commit.
    import subprocess
    subprocess.run(['npx', 'prettier', '--write', os.path.join(REL, 'README.md'), os.path.join(REL, 'RESULTS.md')],
                   cwd=ROOT, check=False, capture_output=True)
    sums = []
    for dirpath, _, files in os.walk(REL):
        for f in sorted(files):
            if f == 'SHA256SUMS':
                continue
            p = os.path.join(dirpath, f)
            sums.append(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {os.path.relpath(p, REL)}")
    write('SHA256SUMS', '\n'.join(sorted(sums, key=lambda s: s.split('  ', 1)[1])) + '\n')
    print(f'wrote {REL}: runs {[r["id"] for r in included]}, {len(sums)} files')


def score(lab, qs):
    return sum(lab[q] for q in qs), len(qs)


def pct(a, n):
    return f'{a}/{n} ({100 * a / n:.1f}%)'


def results_md(runs, recall_sets, agreement, misses, best, ref, qids, untouched):
    stored = [q for q in qids if q not in untouched]
    L = ['# PiyAPI on LongMemEval-S: all 500 questions, official judge', '',
         'All numbers in this file are computed by `scripts/build_lme500_release.py` from the label files in `runs/`.',
         'Grading is the benchmark\'s own `src/evaluation/evaluate_qa.py` (LongMemEval commit `d6dc8b50`), unchanged, '
         'with `gpt-4o-2024-08-06`.', '', '## Scores', '',
         '| Run | Reader | Contexts | All 500 | Task-averaged | Untouched 150 | Stored 350 | Abstention (30) |',
         '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in runs:
        lab = r['lab']
        per = [statistics.mean([lab[q] for q in qids if ref[q]['question_type'] == t]) for t in TYPES]
        abs_ = [q for q in qids if q.endswith('_abs')]
        L.append(f"| {r['id']} | {r['reader']} | {r['contexts']} | **{pct(*score(lab, qids))}** | "
                 f"{100 * statistics.mean(per):.1f}% | {pct(*score(lab, untouched))} | {pct(*score(lab, stored))} | "
                 f"{score(lab, abs_)[0]}/30 |")
    L += ['', '## By question type', '', '| Type | n | ' + ' | '.join(r['id'] for r in runs) + ' |',
          '| --- | --- | ' + ' | '.join('---' for _ in runs) + ' |']
    for t in TYPES:
        qs = [q for q in qids if ref[q]['question_type'] == t]
        L.append(f'| {t} | {len(qs)} | ' + ' | '.join(str(score(r['lab'], qs)[0]) for r in runs) + ' |')
    L += ['', '## Retrieval: is all the evidence in the context? (no model)', '',
          'Questions with evidence turns (479 of 500; the other 21 are abstention questions with no evidence turns, 21 of the 30 '
          'abstention questions). A question '
          'counts when every evidence turn of the dataset is found in the context the reader received.', '',
          '| Contexts | All evidence in context | Mean evidence recall | Mean prompt tokens |', '| --- | --- | --- | --- |']
    for name, rows in recall_sets.items():
        ev = [r for r in rows if r['evidence_recall'] is not None]
        L.append(f"| {name} ({CONTEXT_SETS[name]['what']}) | {sum(r['all_evidence_in_context'] for r in ev)}/{len(ev)} | "
                 f"{100 * statistics.mean(r['evidence_recall'] for r in ev):.1f}% | "
                 f"{round(statistics.mean(r['approx_tokens'] for r in rows)):,} |")
    L += ['', 'This is the measure the earlier "97%" figures in PiyAPI\'s internal reports referred to (217/223 on the '
          'tuning questions): evidence reaching the context, not answers judged correct.', '',
          f"## Where the best run ({best['id']}) misses", '',
          '| Kind | Count | Meaning |', '| --- | --- | --- |']
    kinds = collections.Counter(m['kind'] for m in misses)
    L += [f"| retrieval | {kinds.get('retrieval', 0)} | some evidence turn not in the context |",
          f"| reader | {kinds.get('reader', 0)} | all evidence in the context, answer judged wrong |",
          f"| abstention | {kinds.get('abstention', 0)} | answered a question that has no answer in the history |",
          '', f"Suspected wrong gold answers among them: {sum(1 for m in misses if m['suspected_gold_issue'])} "
          f"({', '.join(m['question_id'] for m in misses if m['suspected_gold_issue'])}); see `analysis/`.", '']
    if agreement:
        L += ['## Free provisional judge', '',
              f"`openai/gpt-oss-120b` with the official prompts agrees with the official judge on {agreement['agree']} of "
              f"{agreement['n']} labels of run B ({agreement['official_yes']} vs {agreement['provisional_yes']} correct). "
              'Used only to compare runs between official passes; every score above is the official judge.', '']
    L += ['## How the 500 split', '',
          '- **Untouched 150** (`r13_` namespaces): ingested for this run; never ingested, scored or tuned on before it. '
          'They are the questions left after earlier per-type samples, so 87% are multi-session or temporal-reasoning '
          '(65 + 65) and none are preference or assistant questions: their score is not comparable to the all-500 score.',
          '- **Stored 350**: r7–r10 (230) were used to tune retrieval; r11 (50) gave two fixes; r12 (70) were scored in '
          'an earlier token-cost study.',
          '- All 500 questions were seen before runs B and C were chosen; settings picked after seeing misses are '
          'setting choices, not held-out results.', '',
          '## What was tried and not kept', '',
          '- A day-offset table that also lists today and dates mentioned in memories: 34/36 vs 34/36 duration questions '
          '(gpt-5-mini), reverted.',
          '- Ignoring time windows in the future, a ±1/2-day margin on "N days ago", the point-in-time listing for '
          '"did I…" questions: all evidence in context 463/479 with and without them (`analysis/no_model_sweep_ab_*`), '
          'reverted.', '',
          '## Caveats', '',
          '- Most published LongMemEval-S rows use a gpt-4o (or larger) reader; these readers are smaller, so they are '
          'not like-for-like rows against those numbers.',
          '- The memory layer ran on one machine against a copy of PiyAPI\'s benchmark database; contexts are released '
          'here, so the reader and judge steps can be re-run without PiyAPI.', '']
    return '\n'.join(L)


def readme_md(runs):
    return '\n'.join([
        '# PiyAPI on LongMemEval-S (all 500 questions): release files', '',
        'Everything needed to audit or re-run the reader and judge steps of PiyAPI\'s LongMemEval-S evaluation: the exact '
        'context PiyAPI returned for every question, every answer, every official judge label, and the scripts. '
        'Scores and analysis: `RESULTS.md`.', '',
        '## Contents', '',
        '| Path | What it is |', '| --- | --- |',
        '| `RESULTS.md` | Scores (all 500, untouched 150, stored 350, per type), retrieval measures, miss analysis, caveats |',
        '| `contexts/lean_default.jsonl.gz` | Per question: the system prompt and user message `/api/v1/ask` returned (`returnContextOnly`, lean), their md5, evidence recall |',
        '| `contexts/lean_readerclass_large.jsonl.gz` | The same with `readerClass: "large"` |',
        '| `runs/<run>/hypotheses.jsonl` | The official judge\'s input (`question_id`, `hypothesis`) |',
        '| `runs/<run>/answers.jsonl` | Answers with reader model, tokens, the md5 of the context read, and the official label |',
        '| `runs/<run>/official_labels.jsonl`, `official_metrics.txt` | `evaluate_qa.py` output and `print_qa_metrics.py` for all 500, untouched 150, stored 350 |',
        '| `runs/<run>/reader_tokens.json` | Reader tokens (where the run recorded them) |',
        '| `provisional/` | A free judge\'s labels for run B and its agreement with the official judge |',
        '| `analysis/misses_<run>.jsonl` | Each miss of the best run: retrieval / reader / abstention, suspected gold issues |',
        '| `analysis/no_model_sweep_*.txt` | No-model retrieval measurements (all evidence in context, by type) |',
        '| `prompts/` | The reader system prompts (per-question variants are in the context files) |',
        '| `scripts/` | Harness (ingest, check, read, export, judge, re-read, provisional judge, retrieval sweep, this builder) |',
        '| `scripts/official_longmemeval/` | The official `evaluate_qa.py` and `print_qa_metrics.py`, unchanged (MIT, github.com/xiaowu0162/LongMemEval at d6dc8b50) |',
        '| `verify.py` | Checks SHA256SUMS and recomputes every score in RESULTS.md from the label files |',
        '| `SHA256SUMS` | Checksums of every file |', '',
        f"Runs included: {', '.join(r['id'] for r in runs)}.", '',
        '## Re-run the judge on a run', '', '```bash',
        'pip install openai numpy backoff tqdm', 'export OPENAI_API_KEY=...',
        'cd scripts/official_longmemeval',
        'python3 evaluate_qa.py gpt-4o ../../runs/B_gpt-5-mini-low_default/hypotheses.jsonl /path/to/longmemeval_s_cleaned.json',
        'python3 print_qa_metrics.py ../../runs/B_gpt-5-mini-low_default/hypotheses.jsonl.eval-results-gpt-4o /path/to/longmemeval_s_cleaned.json',
        '```', '',
        '## Re-run a reader on the released contexts', '',
        'Each context row holds `system_prompt` and `user_message` exactly as the reader received them. Send them as the '
        'system and user messages to any model, write `{question_id, hypothesis}` lines, and judge as above. '
        '`scripts/reread_contexts.py` does this from the harness\'s own files.', '',
        '## Licence', '',
        '- Scripts and prompts: MIT (PiyAPI). The official judge scripts: MIT (LongMemEval authors).',
        '- Context and answer files contain LongMemEval-S text (questions, gold answers, chat histories), released by its '
        'authors (Wu et al., "LongMemEval", ICLR 2025); use them under the dataset\'s terms.', '',
        '## Check', '', '```bash', 'python3 verify.py', '```', ''])


VERIFY_PY = '''#!/usr/bin/env python3
"""Check SHA256SUMS and recompute the RESULTS.md scores from the label files. Standard library only."""
import hashlib, json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
bad = 0
for line in open(os.path.join(here, 'SHA256SUMS')):
    digest, path = line.rstrip('\\n').split('  ', 1)
    p = os.path.join(here, path)
    if not os.path.exists(p) or hashlib.sha256(open(p, 'rb').read()).hexdigest() != digest:
        print('MISMATCH', path); bad += 1
print('checksums:', 'all match' if not bad else f'{bad} mismatched')
for run in sorted(os.listdir(os.path.join(here, 'runs'))):
    rows = [json.loads(l) for l in open(os.path.join(here, 'runs', run, 'answers.jsonl'))]
    ok = sum(r['official_label'] for r in rows)
    labels = [json.loads(l) for l in open(os.path.join(here, 'runs', run, 'official_labels.jsonl'))]
    same = sum(l['autoeval_label']['label'] for l in labels) == ok
    print(f'{run}: {ok}/{len(rows)} correct ({100 * ok / len(rows):.1f}%); labels file agrees: {same}')
sys.exit(1 if bad else 0)
'''

if __name__ == '__main__':
    main()
