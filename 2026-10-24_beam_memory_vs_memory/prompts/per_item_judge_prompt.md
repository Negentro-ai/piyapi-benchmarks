# Per-item judge (comparison B, section 5.2)

Our port of the protocol past.dev's published run grades with: one call per rubric item on gpt-5.6-luna with
reasoning off, temperature 0, 400 output tokens, a JSON schema reply `{score, reason}`; the question score is the
mean over its items and the ability score the mean over its questions. Event ordering is not graded this way but
by rank correlation between the given topics' order and the answer's (`scripts/beam_ordering_tau.py`).
Source: `benchmarks/harness/rejudge_pastdev_protocol.py` (also in `scripts/`). The prompt text follows the
structure of Exabase's published judge prompt, which past.dev's harness uses; see that harness for the original.

## User message (template; no system message)

```
You are an expert evaluator tasked with judging whether the LLM's response demonstrates compliance with the specified RUBRIC CRITERION.

## QUESTION:
{question}

## LLM RESPONSE:
{answer}

## RUBRIC CRITERION:
{rubric item}

## SCORING:
- **1.0** = Fully satisfied: The response clearly and completely addresses this rubric criterion.
- **0.5** = Partially satisfied: The response addresses this criterion but is incomplete, vague, or only partially correct.
- **0.0** = Not satisfied: The response does not address this criterion at all, or is incorrect.

Evaluate the response against ONLY this specific rubric criterion. Provide your score and a brief reason.
```
