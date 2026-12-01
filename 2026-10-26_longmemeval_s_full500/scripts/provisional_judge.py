#!/usr/bin/env python3
"""Provisional LongMemEval grading with a free model: the official judge's own prompts, another grader.

    python3 provisional_judge.py out/lme500_g5m_L.jsonl out/prov_g5m.jsonl

Prompts come from the official src/evaluation/evaluate_qa.py (get_anscheck_prompt, imported unchanged from
benchmarks/data/external/longmemeval/); the grader is JUDGE_MODEL (default openai/gpt-oss-120b) at JUDGE_BASE_URL
(default Groq), round-robin over JUDGE_KEYS. A label is "yes" in the reply, as in the official script. This is NOT
the official score (that is gpt-4o-2024-08-06): use it to compare runs between official passes, after checking its
agreement with official labels on a run that has both. Resumable; each label is saved as it arrives.
"""
import importlib.util
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI, APIStatusError, APIConnectionError, APITimeoutError

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    'evaluate_qa', os.path.join(HERE, '..', '..', 'data', 'external', 'longmemeval', 'evaluate_qa.py'))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
ref = {d['question_id']: d for d in json.load(open(os.path.join(HERE, '..', 'data', 'longmemeval_s_cleaned.json')))}

src, dst = sys.argv[1], sys.argv[2]
model = os.environ.get('JUDGE_MODEL', 'openai/gpt-oss-120b')
base = os.environ.get('JUDGE_BASE_URL', 'https://api.groq.com/openai/v1')
keys = [k.strip() for k in os.environ['JUDGE_KEYS'].split(',') if k.strip()]
clients = [OpenAI(api_key=k, base_url=base, max_retries=0, timeout=120) for k in keys]
alive = list(range(len(clients)))
lock = threading.Lock()
rr = [0]
done = {json.loads(line)['question_id'] for line in open(dst)} if os.path.exists(dst) else set()
rows = [json.loads(line) for line in open(src)]
todo = [r for r in rows if r['qid'] not in done]


def grade(prompt):
    delay = 2.0
    for _ in range(12):
        with lock:
            if not alive:
                raise RuntimeError('no usable judge keys')
            i = alive[rr[0] % len(alive)]
            rr[0] += 1
        try:
            r = clients[i].chat.completions.create(
                model=model, messages=[{'role': 'user', 'content': prompt}], temperature=0, max_tokens=2000)
            return (r.choices[0].message.content or '').strip()
        except APIStatusError as e:
            if e.status_code in (400, 401, 403) and ('restricted' in str(e).lower() or e.status_code != 400):
                with lock:
                    if i in alive:
                        alive.remove(i)
                continue
            if e.status_code in (429, 500, 502, 503, 504):
                ra = e.response.headers.get('retry-after') if getattr(e, 'response', None) else None
                time.sleep(min(float(ra), 60) if ra and ra.replace('.', '', 1).isdigit() else delay)
                delay = min(delay * 2, 60)
                continue
            raise
        except (APIConnectionError, APITimeoutError):
            time.sleep(delay)
            delay = min(delay * 2, 60)
    raise RuntimeError('giving up')


def one(r):
    q = r['qid']
    d = ref[q]
    prompt = ev.get_anscheck_prompt(d['question_type'], d['question'], d['answer'], r['L']['answer'],
                                    abstention='_abs' in q)
    reply = grade(prompt)
    out = {'question_id': q, 'label': 'yes' in reply.lower(), 'judge': model}
    with lock:
        with open(dst, 'a') as f:
            f.write(json.dumps(out) + '\n')


print(f'{len(rows)} answers, {len(todo)} to grade with {model}', flush=True)
with ThreadPoolExecutor(int(os.environ.get('QPAR', '4'))) as ex:
    list(ex.map(one, todo))
labels = [json.loads(line) for line in open(dst)]
print(f'graded {len(labels)}: {sum(x["label"] for x in labels)} yes', flush=True)
