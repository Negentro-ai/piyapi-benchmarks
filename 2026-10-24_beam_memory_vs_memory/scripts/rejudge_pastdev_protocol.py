"""Grade stored answers the way past.dev's published BEAM run grades them: ExaBase's per-item rubric prompt, one
model call per rubric item, the same rubric items past.dev's run used, judged by the same model.

Usage: OPENAI_KEY_FOR_RUN=... python3 -I rejudge_pastdev_protocol.py <past.dev results.jsonl> <our lean_recall_X.json> <out.json>
  The first file is `beam/results/10m/results.jsonl` from github.com/pastdotdev/benchmarks (data, not code: download it
  into its own folder). JUDGE_MODEL defaults to gpt-5.6-luna with reasoning off, as in that run.
The judge prompt below is ExaBase's, reproduced unchanged so that scores compare with the published ones; credit for it
belongs to ExaBase (source https://fabric.so/p/beam-3VjBcqEVRofZyA5CeazeX)."""
import json, os, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

KEY = os.environ["OPENAI_KEY_FOR_RUN"]
MODEL = os.environ.get("JUDGE_MODEL", "gpt-5.6-luna")


def rubric_item_prompt(query, answer, rubric_item):
    return f"""You are an expert evaluator tasked with judging whether the LLM's response demonstrates compliance with the specified RUBRIC CRITERION.

## QUESTION:
{query}

## LLM RESPONSE:
{answer}

## RUBRIC CRITERION:
{rubric_item}

## SCORING:
- **1.0** = Fully satisfied: The response clearly and completely addresses this rubric criterion.
- **0.5** = Partially satisfied: The response addresses this criterion but is incomplete, vague, or only partially correct.
- **0.0** = Not satisfied: The response does not address this criterion at all, or is incorrect.

Evaluate the response against ONLY this specific rubric criterion. Provide your score and a brief reason."""


SCHEMA = {"name": "rubric_verdict", "strict": True, "schema": {"type": "object", "additionalProperties": False,
          "properties": {"score": {"type": "number"}, "reason": {"type": "string"}}, "required": ["score", "reason"]}}


def judge(query, answer, item):
    body = {"model": MODEL, "messages": [{"role": "user", "content": rubric_item_prompt(query, answer, item)}],
            "reasoning_effort": "none", "temperature": 0, "max_completion_tokens": 400,
            "response_format": {"type": "json_schema", "json_schema": SCHEMA}}
    for attempt in range(6):
        req = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                j = json.load(r)
            v = json.loads(j["choices"][0]["message"]["content"])
            s = float(v["score"])
            return {"score": 1.0 if s >= 0.75 else 0.5 if s >= 0.25 else 0.0, "reason": v.get("reason", "")[:300],
                    "tokens": j.get("usage", {}).get("total_tokens", 0)}
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                time.sleep(2 + 2 * attempt)
                continue
            return {"error": f"HTTP {e.code} {e.read().decode(errors='ignore')[:200]}"}
        except Exception:  # noqa: BLE001
            time.sleep(2 + 2 * attempt)
    return {"error": "gave up"}


def main():
    past = {}
    for line in open(sys.argv[1]):
        r = json.loads(line)
        past[(int(r["conversationId"]), r["category"], int(r["questionId"].rsplit("_", 1)[1]))] = r
    ours = {(r["chatId"], r["cat"], r["qIdx"]): r for r in json.load(open(sys.argv[2]))["rows"] if r.get("answer")}
    # REJUDGE_CATS=a,b grades only those abilities (to re-grade what changed between two runs and spend nothing twice).
    only = {c.strip() for c in os.environ.get("REJUDGE_CATS", "").split(",") if c.strip()}
    jobs = []
    for k, p in past.items():
        if k not in ours or p["judge"].get("method") != "rubric" or (only and k[1] not in only):
            continue
        for it in p["judge"]["items"]:
            jobs.append((k, it["rubricItem"], p["question"], ours[k]["answer"]))
    print(f"{len(jobs)} rubric items to grade", flush=True)
    with ThreadPoolExecutor(6) as ex:
        verdicts = list(ex.map(lambda j: judge(j[2], j[3], j[1]), jobs))
    by = {}
    for (k, item, _, _), v in zip(jobs, verdicts):
        by.setdefault(k, []).append({"item": item, **v})
    out = {}
    for k, items in by.items():
        ok = [i for i in items if "score" in i]
        out["|".join(map(str, k))] = {"category": k[1], "score": sum(i["score"] for i in ok) / len(ok) if ok else None,
                                      "errors": len(items) - len(ok), "items": items}
    json.dump(out, open(sys.argv[3], "w"), indent=1)
    print("tokens used", sum(i.get("tokens", 0) for v in by.values() for i in v), "| errors", sum(v["errors"] for v in out.values()))


if __name__ == "__main__":
    main()
