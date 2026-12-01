#!/usr/bin/env python3
"""Check that ingested LongMemEval namespaces hold every chunk the harness posts, and optionally repair them.

    QIDS=$(cat out/r12_qids.txt) NS_PREFIX=r12_ python3.13 ingest_check.py            # read-only report
    QIDS=... NS_PREFIX=... PIY_BASE=http://localhost:8016 python3.13 ingest_check.py --repair

Why: eval.py skips any namespace that already has memories, so a chunk that failed to post (on 2026-10-18,
21 chunks were lost to client timeouts on a loaded machine) leaves the question scored on a partial history
on every later run. Comparing only row counts is not enough, because the server deduplicates some content.

Method: rebuild the chunks with eval.py's own chunker (run_stratified.build_chunks) and match them against
the stored rows (memory_type conversation / chunked_parent) as a multiset. First by (session_id, md5 of the
whitespace-normalised content); then, for chunks the server stored in altered form (long chunks), by
(session_id, first 80 characters).

--repair posts exactly the missing chunks through POST /api/v1/memories with eval.py's payload. That writes to
the database behind PIY_BASE; run it only when that is intended. A chunk the server drops on every post
(deduplication, e.g. a repeated one-line greeting) stays missing: compare with another copy of the question.
Reads the database with psql (DATABASE_URL, or the DATABASE_URL line of the repo's .env); prints no secrets.
"""

import collections
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'benchmarks/longmemeval'))
from run_stratified import build_chunks  # noqa: E402  (eval.py's chunker)

DATA = os.path.join(ROOT, 'benchmarks/longmemeval/data/longmemeval_s_cleaned.json')
# The server strips invisible characters on write (src/services/contentSanitizer: INVISIBLE_CHARACTERS and
# stripInvisibleCharacters), so they are dropped here the same way; otherwise a stored chunk counts as missing and
# --repair posts a duplicate (r9_69fee5aa session 19 has a U+200B after "User:"). Like the server, a zero-width
# joiner or non-joiner between two visible non-ASCII characters is kept: it is part of an emoji or a word
# (r13_157a136e session 36 has the emoji heart-on-fire, U+2764 U+FE0F U+200D U+1F525).
_INVISIBLE = ('\u200b\u200c\u200d\u200e\u200f\u2060\u2061\u2062\u2063\u2064\u202a\u202b\u202c\u202d\u202e'
              '\u2066\u2067\u2068\u2069\ufeff\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180e\u3164\uffa0')
_INVISIBLE_RE = re.compile(f'[{_INVISIBLE}]')


def strip_invisible(t):
    def visible_non_ascii(c):
        return bool(c) and ord(c) > 0x7F and c not in _INVISIBLE

    def keep(m):
        i, ch = m.start(), m.group()
        if ch in '\u200c\u200d' and visible_non_ascii(t[i - 1] if i else '') and visible_non_ascii(t[i + 1:i + 2]):
            return ch
        return ''
    return _INVISIBLE_RE.sub(keep, t)


def norm(t):
    return re.sub(r'\s+', ' ', strip_invisible(t))


def db_url():
    if os.environ.get('DATABASE_URL'):
        return os.environ['DATABASE_URL']
    for line in open(os.path.join(ROOT, '.env')):
        if line.startswith('DATABASE_URL='):
            return line.split('=', 1)[1].strip().strip('"')
    sys.exit('no DATABASE_URL')


def stored_rows(db, ns):
    q = ("select coalesce(metadata->>'session_id',''), md5(regexp_replace(content,'\\s+',' ','g')), "
         "left(regexp_replace(content,'\\s+',' ','g'),80) from memories where namespace = :'ns' "
         "and deleted_at is null and memory_type in ('conversation','chunked_parent')")
    out = subprocess.run(['psql', db, '-At', '-v', f'ns={ns}', '-f', '-'], input=q, capture_output=True, text=True)
    if out.returncode:
        sys.exit(out.stderr.strip()[:300])
    return [r.split('|', 2) for r in out.stdout.splitlines() if r.count('|') >= 2]


def missing_chunks(chunks, recs):
    # The server keeps one copy of identical content in a namespace (r10_75499fd8 session 40 has the same greeting
    # chunk twice), so a repeated chunk is expected once; counting it twice reports a chunk that can never be stored.
    seen, uniq = set(), []
    for c in chunks:
        k = (str(c[2]), norm(c[0]))
        if k not in seen:
            seen.add(k)
            uniq.append(c)
    chunks = uniq
    by_md5 = collections.Counter((r[0], r[1]) for r in recs)
    by_pre = collections.Counter((r[0], r[2]) for r in recs)
    left = []
    for c in chunks:
        k = (str(c[2]), hashlib.md5(norm(c[0]).encode()).hexdigest())
        if by_md5[k] > 0:
            by_md5[k] -= 1
            by_pre[(str(c[2]), norm(c[0])[:80])] -= 1
        else:
            left.append(c)
    miss = []
    for c in left:
        k = (str(c[2]), norm(c[0])[:80])
        if by_pre[k] > 0:
            by_pre[k] -= 1
        else:
            miss.append(c)
    return miss


def repair(item, ns, miss):
    import requests

    base = os.environ.get('PIY_BASE', 'http://localhost:8000')
    key = json.load(open(os.path.join(HERE, 'out', 'key.json')))['key']
    for content, event_time, sidx in miss:
        p = {'content': content, 'namespace': ns, 'memory_type': 'conversation',
             'metadata': {'session_id': str(sidx), 'date': item['haystack_dates'][sidx]}}
        if event_time:
            p['event_time'] = event_time
        r = requests.post(base + '/api/v1/memories', json=p, timeout=60 + len(content) // 250,
                          headers={'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'})
        print(f'    posted session {sidx} ({len(content):,} chars) -> {r.status_code}')


def main():
    qids = [q for q in os.environ.get('QIDS', '').replace(',', ' ').split() if q]
    prefix = os.environ.get('NS_PREFIX', '')
    if not qids or not prefix:
        sys.exit(__doc__)
    fix = '--repair' in sys.argv
    want = set(qids)
    items = {x['question_id']: x for x in json.load(open(DATA)) if x['question_id'] in want}
    db = db_url()
    incomplete = 0
    for q in qids:
        item, ns = items[q], prefix + q
        chunks = list(build_chunks(item['haystack_sessions'], item['haystack_dates'], 2))
        recs = stored_rows(db, ns)
        miss = missing_chunks(chunks, recs)
        if not recs:
            print(f'{ns}: not ingested')
            incomplete += 1
            continue
        if miss:
            incomplete += 1
            print(f'{ns}: {len(chunks)} chunks, {len(recs)} stored, {len(miss)} missing: '
                  + ', '.join(f'session {c[2]} ({len(c[0]):,} chars)' for c in miss))
            if fix:
                repair(item, ns, miss)
    print(f'checked {len(qids)} namespaces; {incomplete} incomplete' + (' (repair attempted)' if fix and incomplete else ''))


if __name__ == '__main__':
    main()
