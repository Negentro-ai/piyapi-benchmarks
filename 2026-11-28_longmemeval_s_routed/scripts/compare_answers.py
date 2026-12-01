#!/usr/bin/env python3
"""Do several reader runs give the same final answer? A gold-free agreement check, for "escalate when unsure".

    python3 compare_answers.py OUT.jsonl RUN1.jsonl RUN2.jsonl RUN3.jsonl      (run files in out/)

For each question a free grader (COMPARE_MODEL, default openai/gpt-oss-120b on Groq, round-robin over COMPARE_KEYS)
sees the question and the runs' answers, never the gold answer, and states each run's final answer in a few words
and which runs agree. The result decides which questions go to a stronger reader, so it must not use the answer key.
Resumable; each row is saved as it arrives.
"""
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI, APIStatusError, APIConnectionError, APITimeoutError

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
ref = {d['question_id']: d for d in json.load(open(os.path.join(HERE, '..', 'data', 'longmemeval_s_cleaned.json')))}

dst = os.path.join(OUT, sys.argv[1])
runs = sys.argv[2:]
names = 'abcdefgh'[:len(runs)]
answers = []
for r in runs:
    answers.append({x['qid']: x['L']['answer'] for x in map(json.loads, open(os.path.join(OUT, r)))})
qids = [q for q in answers[0] if all(q in a for a in answers)]
model = os.environ.get('COMPARE_MODEL', 'openai/gpt-oss-120b')
base = os.environ.get('COMPARE_BASE_URL', 'https://api.groq.com/openai/v1')
keys = [k.strip() for k in os.environ['COMPARE_KEYS'].split(',') if k.strip()]
clients = [OpenAI(api_key=k, base_url=base, max_retries=0, timeout=120) for k in keys]
alive = list(range(len(clients)))
lock = threading.Lock()
rr = [0]
done = {json.loads(line)['qid'] for line in open(dst)} if os.path.exists(dst) else set()
todo = [q for q in qids if q not in done]

PROMPT = """Several assistants answered the same question about a user, each from the user's stored memories. \
Do NOT decide which answer is correct, and do not use your own knowledge. Only compare what they say.

Question (asked on {date}): {question}

{blocks}

For each answer, write its final answer in at most 12 words (a number, name, list, yes/no, or "ABSTAIN" if it says \
it does not know or the information is not available; if it gives a final answer but also hedges, write the \
final answer). Then say which answers give the same final answer: same number, same entity, same set of items or \
same order; ignore wording, extra detail and explanations.

Reply with JSON only: {{{fields}, "groups": [[letters that agree], ...]}}
Every letter appears in exactly one group, e.g. [["a","b","c"]] if all agree, [["a","c"],["b"]] if b differs."""


def clip(t, n=3000):
    t = t or ''
    return t if len(t) <= n else t[:800] + '\n[...]\n' + t[-(n - 800):]


def ask(prompt):
    delay = 2.0
    last = None
    for _ in range(30):
        with lock:
            if not alive:
                raise RuntimeError('no usable keys')
            i = alive[rr[0] % len(alive)]
            rr[0] += 1
        try:
            r = clients[i].chat.completions.create(
                model=model, messages=[{'role': 'user', 'content': prompt}], temperature=0, max_tokens=3000,
                response_format={'type': 'json_object'})
            return (r.choices[0].message.content or '').strip()
        except APIStatusError as e:
            last = f'{e.status_code} {str(e)[:160]}'
            if e.status_code in (401, 403) or (e.status_code == 400 and 'restricted' in str(e).lower()):
                with lock:
                    if i in alive:
                        alive.remove(i)
                continue
            if e.status_code in (400, 413, 429, 500, 502, 503, 504):
                ra = e.response.headers.get('retry-after') if getattr(e, 'response', None) else None
                time.sleep(min(float(ra), 60) if ra and ra.replace('.', '', 1).isdigit() else delay)
                delay = min(delay * 2, 60)
                continue
            raise
        except (APIConnectionError, APITimeoutError):
            time.sleep(delay)
            delay = min(delay * 2, 60)
    raise RuntimeError(f'giving up after 30 attempts; last error: {last}')


def one(q):
    d = ref[q]
    blocks = '\n\n'.join(f'Answer {n}:\n"""\n{clip(a[q])}\n"""' for n, a in zip(names, answers))
    fields = ', '.join(f'"{n}": "final answer"' for n in names)
    prompt = PROMPT.format(date=d.get('question_date', ''), question=d['question'], blocks=blocks, fields=fields)
    for attempt in range(3):
        try:
            j = json.loads(ask(prompt))
        except RuntimeError as e:  # keys busy or out: skip this question, a re-run picks it up
            print(f'{q}: {e}', flush=True)
            return
        try:
            groups = [sorted(g) for g in j['groups']]
            if sorted(x for g in groups for x in g) == list(names):
                break
        except (ValueError, KeyError, TypeError):
            pass
    else:
        print(f'{q}: unusable reply, skipped', flush=True)
        return
    row = {'qid': q, 'runs': dict(zip(names, runs)), 'final': {n: j.get(n) for n in names},
           'groups': groups, 'all_agree': len(groups) == 1, 'compare_model': model}
    with lock:
        with open(dst, 'a') as f:
            f.write(json.dumps(row) + '\n')


print(f'{len(qids)} questions, {len(todo)} to compare with {model} over {len(keys)} keys', flush=True)
with ThreadPoolExecutor(int(os.environ.get('QPAR', '4'))) as ex:
    list(ex.map(one, todo))
rows = [json.loads(line) for line in open(dst)]
print(f'compared {len(rows)}: all agree {sum(r["all_agree"] for r in rows)}', flush=True)
