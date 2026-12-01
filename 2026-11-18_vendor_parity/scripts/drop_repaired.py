"""Drop judged rows whose answer was repaired (re-asked after stopping at max_tokens) or that have no verdict, so the
next judge stage judges them again. Usage: drop_repaired.py <answers.jsonl> <judged.jsonl> <key[,key2]>"""
import json, sys
from pathlib import Path
ans, jud, keys = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].split(",")
k = lambda r: tuple(r.get(x) for x in keys)
rep = {k(r) for r in map(json.loads, (l for l in ans.read_text().split("\n") if l.strip())) if r.get("repaired")} if ans.exists() else set()
if jud.exists():
    rows = [json.loads(l) for l in jud.read_text().split("\n") if l.strip()]
    keep = [r for r in rows if k(r) not in rep and r.get("correct", r.get("score")) is not None]
    jud.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep))
    print(f"{jud.name}: dropped {len(rows) - len(keep)} of {len(rows)}")
