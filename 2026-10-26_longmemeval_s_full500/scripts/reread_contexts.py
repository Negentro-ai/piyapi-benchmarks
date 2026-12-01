#!/usr/bin/env python3
"""Re-read saved /ask contexts with another reader model: same retrieval, different reader, no server needed.

    python3 reread_contexts.py SRC_RESULTS OUT_RESULTS [--limit N]
    e.g. python3 reread_contexts.py lme500_4om_L.jsonl lme500_g5m_L.jsonl      (files in out/)

Reads each question's saved context (out/ctx/<src tag>_L_<qid>.json: systemPrompt + userMessage, exactly what the
first reader got) and asks READER_MODEL (default gpt-5-mini) through the OpenAI API, round-robin over the keys in
OPENAI_KEYS (comma list). Every answer is appended to OUT_RESULTS as it arrives (resumable: done questions are
skipped), in eval.py's row shape, so export_hypotheses.py and judge_full500.sh read it unchanged.

Cost cap: every token is counted as if billed at the model's list price (PRICE_IN / PRICE_OUT, $ per 1M tokens)
and the run stops before the next question could take the total past COST_CAP_USD, whether or not the tokens are
actually drawn from a free daily pool. The running total is written to OUT_RESULTS.cost.json.

Env: OPENAI_KEYS, READER_BASE_URL (another OpenAI-compatible endpoint, e.g. Gemini's
https://generativelanguage.googleapis.com/v1beta/openai/; there the output limit is sent as max_tokens), READER_MODEL, REASONING_EFFORT (default low; reasoning models only), MAX_COMPLETION_TOKENS
(default 6000), QPAR (default 6), COST_CAP_USD (default 1.60), PRICE_IN (0.25), PRICE_OUT (2.00).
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
DATA = os.path.join(HERE, '..', 'data', 'longmemeval_s_cleaned.json')

src, dst = sys.argv[1], sys.argv[2]
limit = int(sys.argv[sys.argv.index('--limit') + 1]) if '--limit' in sys.argv else None
model = os.environ.get('READER_MODEL', 'gpt-5-mini')
effort = os.environ.get('REASONING_EFFORT', 'low')
max_out = int(os.environ.get('MAX_COMPLETION_TOKENS', '6000'))
cap = float(os.environ.get('COST_CAP_USD', '1.60'))
p_in, p_out = float(os.environ.get('PRICE_IN', '0.25')) / 1e6, float(os.environ.get('PRICE_OUT', '2.00')) / 1e6
keys = [k.strip() for k in os.environ['OPENAI_KEYS'].split(',') if k.strip()]
base_url = os.environ.get('READER_BASE_URL') or None
clients = [OpenAI(api_key=k, base_url=base_url, max_retries=0, timeout=300) for k in keys]
src_tag = src.rsplit('.', 1)[0] + '_'
dst_path = os.path.join(OUT, dst)
cost_path = dst_path + '.cost.json'

types = {d['question_id']: d['question_type'] for d in json.load(open(DATA))}
qids = [json.loads(line)['qid'] for line in open(os.path.join(OUT, src))]
done = {json.loads(line)['qid'] for line in open(dst_path)} if os.path.exists(dst_path) else set()
spent = json.load(open(cost_path)) if os.path.exists(cost_path) else {'in': 0, 'out': 0, 'calls': 0}
todo = [q for q in qids if q not in done][:limit]
lock = threading.Lock()
rr = [0]
stop = threading.Event()


def usd(s):
    return s['in'] * p_in + s['out'] * p_out


def call(messages):
    """One chat completion, rotating keys; 429/5xx/network back off and retry."""
    delay = 2.0
    for attempt in range(10):
        with lock:
            client = clients[rr[0] % len(clients)]
            rr[0] += 1
        kw = {'model': model, 'messages': messages}
        kw['max_tokens' if base_url else 'max_completion_tokens'] = max_out
        if model.startswith(('gpt-5', 'o', 'gemini-3')):
            kw['reasoning_effort'] = effort
        try:
            return client.chat.completions.create(**kw)
        except APIStatusError as e:
            # A spent quota or plan limit (OpenAI "insufficient_quota", a provider's daily cap) will not recover
            # within the run, and on some accounts the next call would be billed: stop instead of retrying.
            body = str(e).lower()
            if e.status_code == 429 and ('insufficient_quota' in body or 'exceeded your current quota' in body
                                         or 'per day' in body or 'billing' in body):
                stop.set()
                raise RuntimeError(f'quota exhausted, stopping: {str(e)[:200]}')
            if e.status_code in (429, 500, 502, 503, 504):
                ra = getattr(e, 'response', None) and e.response.headers.get('retry-after')
                time.sleep(float(ra) if ra and ra.replace('.', '', 1).isdigit() else delay)
                delay = min(delay * 2, 60)
                continue
            raise
        except (APIConnectionError, APITimeoutError):
            time.sleep(delay)
            delay = min(delay * 2, 60)
    raise RuntimeError('giving up after 10 attempts')


def one(q):
    if stop.is_set():
        return
    try:
        _one(q)
    except RuntimeError as e:
        print(f'{q}: {e}', flush=True)
        stop.set()


def _one(q):
    with lock:
        # Worst case for one more question (a full-size prompt and the whole output budget) must still fit.
        if usd(spent) + 12000 * p_in + max_out * p_out > cap:
            stop.set()
            print(f'COST CAP: stopping at ${usd(spent):.3f} of ${cap:.2f}', flush=True)
            return
    c = json.load(open(os.path.join(OUT, 'ctx', f'{src_tag}L_{q}.json')))
    messages = [{'role': 'system', 'content': c.get('systemPrompt') or ''},
                {'role': 'user', 'content': c.get('userMessage') or ''}]
    t0 = time.time()
    answer, tin, tout, tries = '', 0, 0, 0
    for tries in range(1, 3):  # an empty reply (reasoning used the budget) is retried once
        r = call(messages)
        tin += r.usage.prompt_tokens
        tout += r.usage.completion_tokens
        answer = (r.choices[0].message.content or '').strip()
        if answer:
            break
    row = {'qid': q, 'type': types[q], 'L': {
        'answer': answer, 'in_tok': tin, 'out_tok': tout, 'reader_empty': not answer,
        'reader_model': f"{'openai' if not base_url else base_url.split('/')[2]}:{model} (reasoning_effort={effort})", 'latency_s': round(time.time() - t0, 2),
        'tries': tries, 'correct': None, 'context_from': src}}
    with lock:
        spent['in'] += tin
        spent['out'] += tout
        spent['calls'] += tries
        with open(dst_path, 'a') as f:
            f.write(json.dumps(row) + '\n')
        json.dump({**spent, 'usd_if_billed': round(usd(spent), 4), 'model': model}, open(cost_path, 'w'))
        n = len(done) + sum(1 for _ in open(dst_path)) - len(done)
    print(f'{q} {types[q]} in={tin} out={tout} total=${usd(spent):.3f}', flush=True)


print(f'{len(qids)} questions, {len(todo)} to read with {model} (effort {effort}); spent so far ${usd(spent):.3f}', flush=True)
with ThreadPoolExecutor(int(os.environ.get('QPAR', '6'))) as ex:
    list(ex.map(one, todo))
print(f'done: {spent} -> ${usd(spent):.3f} if billed at list price', flush=True)
