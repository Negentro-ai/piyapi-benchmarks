// All-evidence-in-context for every scored question under whole-memory-leg modes (production
// buildLeanContext, no LLM). Usage: npx tsx benchmarks/longmemeval/live_cost_eval/whole_leg_sweep.ts
// The lines before "--- userMessage" read `context` (the memories only). The lines after it read `userMessage`,
// which also holds the note blocks (update hints, stated facts, quantity ledger, fact records, date offsets,
// profile, standing instructions): mean tokens, questions carrying each block, and gold answer visibility.
// Questions with no evidence turns are not scored above but are counted in the userMessage lines.
import fs from 'fs';
import path from 'path';
import { pathToFileURL } from 'url';
import Redis from 'ioredis';
import { getAIConfig } from '../../../src/config/env';
import { db } from '../../../src/database/connection';
import { MemoryRepository } from '../../../src/repositories/memory.repository';
import { EmbeddingService } from '../../../src/services/embedding.service';
import { buildLeanContext } from '../../../src/services/retrieval/leanContext';
import { initMemoryUnitsService } from '../../../src/services/retrieval/memoryUnits.service';
import { SearchService } from '../../../src/services/search.service';

const norm = (s: string) => s.toLowerCase().replace(/\s+/g, ' ').trim();
// Date notes the packer adds after relative expressions: "today [2023-03-15]", "last week [≈2023-03-08]".
const DATE_NOTE = /\s*\[(?:≈[^\]]*|\d{4}-\d{2}-\d{2})\]/g;
const MODES = (process.env.MODES || 'off,on,strict-window,unwindowed').split(',');
// VARIANTS="base=;tail15=LEAN_COUNTING_TAIL:15;rec=LEAN_RECENCY_LEG:on" compares arbitrary env variants
// (each on top of the production defaults) instead of whole-leg modes. Evidence is then also checked in
// the packed context with relative-date annotations removed, so compaction effects are visible.
const VARIANTS: Array<[string, Record<string, string>]> = (process.env.VARIANTS || '')
  .split(';')
  .filter(Boolean)
  .map((v) => {
    const [name, envs] = v.split('=');
    return [
      name,
      Object.fromEntries(
        (envs || '')
          .split(',')
          .filter(Boolean)
          .map((e) => e.split(':') as [string, string])
      ),
    ];
  });
// Every key any variant sets is cleared before each variant, so one variant never leaks into the next.
const VARIANT_KEYS = [
  ...new Set([
    'LEAN_EXCERPTS',
    'LEAN_COUNTING_TAIL',
    'LEAN_KEEP_FULL_TOP',
    'LEAN_ASSISTANT_QUESTION_FULL_TOP',
    'LEAN_ASSISTANT_CAP',
    'LEAN_AGGREGATION_TOP_K',
    'LEAN_LOOKUP_TOP_K',
    ...VARIANTS.flatMap((v) => Object.keys(v[1])),
  ]),
];
type LeanOut = Awaited<ReturnType<typeof buildLeanContext>>;
// The blocks buildLeanContext adds to `userMessage` around the memories (`context`). Each is found by its header
// line (leanHints.ts, leanContext.ts) and, where the result carries it, checked against the structured field, so a
// reworded header shows up as a BLOCK-MISMATCH line instead of a silent zero.
const MESSAGE_BLOCKS: Array<[string, RegExp, ((o: LeanOut) => boolean) | undefined]> = [
  ['profile', /^User profile \(/m, undefined],
  [
    'instructions',
    /^Standing instructions the user gave earlier/m,
    (o) => o.standingInstructions.length > 0,
  ],
  [
    'ledger',
    /^Quantities the user stated that match the question/m,
    (o) => o.quantityLedger.length > 0,
  ],
  [
    'stated facts',
    /^Statements by the user that mention a value related to the question/m,
    (o) => o.steps.includes('stated_facts'),
  ],
  [
    'fact records',
    /^Records of what the user stated, one per line/m,
    (o) => o.factRecords.length > 0,
  ],
  ['update hints', /^Statements that may revise each other/m, (o) => o.updateHints.length > 0],
  [
    'date offsets',
    /^Dates of the memories above, counted in days/m,
    (o) => o.steps.includes('date_offsets'),
  ],
];
// The message minus its closing "Current date: …\nQuestion: …" lines: the question's own words are not evidence.
const withoutQuestion = (s: string) => {
  const i = s.lastIndexOf('Current date: ');
  return i < 0 ? s : s.slice(0, i);
};
(async () => {
  await db.initialize();
  const redis = new Redis(process.env.REDIS_URL || 'redis://localhost:6379');
  const ai = getAIConfig();
  const emb = new EmbeddingService({
    openaiApiKey: '',
    openaiBaseUrl: ai.openaiBaseUrl,
    model: ai.embeddingModel,
    redis,
    cacheEnabled: false,
  });
  const search = new SearchService(new MemoryRepository(), emb);
  initMemoryUnitsService(emb);
  // LEAN_BUILDER_MODULE=<file>: measure the buildLeanContext of a patched copy of leanContext.ts (imports made absolute)
  // instead of the checkout's, e.g. a change that cannot be applied to the shared file yet.
  const builderOverride: typeof buildLeanContext | null = process.env.LEAN_BUILDER_MODULE
    ? (await import(pathToFileURL(path.resolve(process.env.LEAN_BUILDER_MODULE)).href))
        .buildLeanContext
    : null;
  const data: any[] = JSON.parse(
    fs.readFileSync(path.join(__dirname, '../data/longmemeval_s_cleaned.json'), 'utf8')
  );
  const byId = new Map(data.map((x) => [x.question_id, x]));
  const userId = JSON.parse(fs.readFileSync(path.join(__dirname, 'out/key.json'), 'utf8')).userId;
  const tally: Record<string, Record<string, [number, number, number, number, number]>> = {};
  // Model-free proxy for "the reader can still see the answer": questions whose short gold answer
  // appears verbatim in an evidence turn; counted as visible when it survives in the packed context.
  const answerSeen: Record<string, Record<string, [number, number]>> = {};
  // Per key and variant: questions, userMessage characters, characters outside the memories, and how many
  // questions carry each block (MESSAGE_BLOCKS).
  const messageTally: Record<
    string,
    Record<string, { n: number; chars: number; noteChars: number; blocks: Record<string, number> }>
  > = {};
  // Same gold-literal rule as answerSeen, read in userMessage (question lines removed) instead of context;
  // the second counter is the questions where only the note blocks show the answer, not the memories.
  const messageAnswer: Record<string, Record<string, [number, number, number]>> = {};
  // Production buildLeanContext for one question under one mode or variant (the environment is reset first).
  const buildFor = (
    mode: string,
    variantEnv: Record<string, string> | undefined,
    query: string,
    namespace: string
  ) => {
    if (variantEnv) {
      delete process.env.LEAN_WHOLE_LEG;
      for (const k of VARIANT_KEYS) delete process.env[k];
      Object.assign(process.env, variantEnv);
    } else {
      process.env.LEAN_WHOLE_LEG = mode;
    }
    // SWEEP_MAX_CONTEXT_TOKENS=2000 measures a caller's ceiling (a small local reader), with SWEEP_READER_CLASS.
    const ceiling = Number(process.env.SWEEP_MAX_CONTEXT_TOKENS) || undefined;
    const readerClass =
      process.env.SWEEP_READER_CLASS === 'large'
        ? 'large'
        : process.env.SWEEP_READER_CLASS === 'small'
          ? 'small'
          : undefined;
    return (builderOverride ?? buildLeanContext)({
      userId,
      query,
      namespace,
      searchService: search,
      skipPhiSanitization: true,
      maxContextTokens: ceiling,
      readerClass,
    });
  };
  // Adds one question's userMessage to the tallies under each key; reports a header that disagrees with the
  // structured result.
  const tallyMessage = (out: LeanOut, keys: string[], mode: string, qid: string) => {
    const present = MESSAGE_BLOCKS.filter(([, header]) => header.test(out.userMessage));
    for (const [label, header, structured] of MESSAGE_BLOCKS) {
      if (structured && structured(out) !== header.test(out.userMessage))
        console.log(
          `BLOCK-MISMATCH ${mode} ${qid} ${label}: header ${header.test(out.userMessage)} structured ${structured(out)}`
        );
    }
    for (const key of keys) {
      const m = ((messageTally[key] ??= {})[mode] ??= {
        n: 0,
        chars: 0,
        noteChars: 0,
        blocks: {},
      });
      m.n += 1;
      m.chars += out.userMessage.length;
      m.noteChars += out.userMessage.length - out.context.length;
      for (const [label] of present) m.blocks[label] = (m.blocks[label] ?? 0) + 1;
    }
  };
  // SPECS="results_r10.jsonl:r10_" runs other ingested samples (comma-separated file:namespace-prefix pairs).
  for (const spec of (
    process.env.SPECS || 'results_r9.jsonl:r9_,results_heldout.jsonl:r8_,results_v2.jsonl:r7_'
  ).split(',')) {
    const [file, prefix] = spec.split(':');
    for (const line of fs
      .readFileSync(path.join(__dirname, 'out', file), 'utf8')
      .trim()
      .split('\n')) {
      const r = JSON.parse(line);
      const it = byId.get(r.qid);
      const ev: string[] = it.haystack_sessions.flatMap((s: any[]) =>
        s.filter((t) => t.has_answer).map((t) => norm(t.content).slice(0, 120))
      );
      const d = (it.question_date || '').slice(0, 10).replace(/\//g, '-');
      const query = (d ? `Today is ${d}. ` : '') + it.question;
      if (!ev.length) {
        // No evidence turns (abstention): not scored above, but its userMessage is still measured.
        for (const mode of VARIANTS.length ? VARIANTS.map((v) => v[0]) : MODES) {
          const out = await buildFor(
            mode,
            VARIANTS.find((v) => v[0] === mode)?.[1],
            query,
            prefix + r.qid
          );
          tallyMessage(out, ['ALL incl. unscored', 'unscored (no evidence turns)'], mode, r.qid);
        }
        continue;
      }
      const row: string[] = [];
      for (const mode of VARIANTS.length ? VARIANTS.map((v) => v[0]) : MODES) {
        const variantEnv = VARIANTS.find((v) => v[0] === mode)?.[1];
        const out = await buildFor(mode, variantEnv, query, prefix + r.qid);
        // Match on the source texts: relative-date annotations in the context break substring matches.
        const blob = variantEnv
          ? norm(out.context.replace(DATE_NOTE, ''))
          : norm(out.sources.map((x) => x.content).join('\n'));
        const found = ev.filter((e) => blob.includes(e)).length;
        // Retrieved (in sources) vs still readable after packing: a gap between the two is a packing
        // loss (caps, dedup, annotations), not a retrieval loss.
        const srcBlob = norm(out.sources.map((x) => x.content).join('\n'));
        const foundSrc = ev.filter((e) => srcBlob.includes(e)).length;
        for (const key of ['ALL', r.type]) {
          const t = ((tally[key] ??= {})[mode] ??= [0, 0, 0, 0, 0]);
          t[0] += found === ev.length ? 1 : 0;
          t[1] += found / ev.length;
          t[2] += 1;
          t[3] += out.context.length / 4;
          t[4] += foundSrc === ev.length ? 1 : 0;
        }
        tallyMessage(out, ['ALL', 'ALL incl. unscored', r.type], mode, r.qid);
        if (process.env.PRINT_MISS && variantEnv && foundSrc !== found)
          console.log(
            `PACKING-LOSS ${mode} ${r.qid} ${r.type} context ${found}/${ev.length} sources ${foundSrc}/${ev.length}`
          );
        // Stricter than the 120-character evidence check: is each evidence turn readable up to 600
        // characters? A 300-character assistant cap fails this for long assistant evidence turns.
        if (variantEnv) {
          const packedFull = norm(out.context.replace(DATE_NOTE, ''));
          for (const t of it.haystack_sessions.flatMap((ss: any[]) =>
            ss.filter((x) => x.has_answer)
          )) {
            const head = norm(t.content).slice(0, Number(process.env.EVIDENCE_CHARS || 600));
            const key = `evidence readable to ${process.env.EVIDENCE_CHARS || 600} chars (${t.role} turns)`;
            const a3 = ((answerSeen[key] ??= {})[mode] ??= [0, 0]);
            a3[0] += packedFull.includes(head) ? 1 : 0;
            if (
              process.env.PRINT_EVIDENCE_LOST &&
              t.role === 'assistant' &&
              !packedFull.includes(head)
            )
              console.log(
                `EVIDENCE-CUT ${mode} ${r.qid} ${r.type} src=${out.sources.length} | ${it.question.slice(0, 110)}`
              );
            a3[1] += 1;
          }
        }
        const gold = norm(String(it.answer ?? ''));
        const evTurns: Array<{ role: string; text: string }> = it.haystack_sessions.flatMap(
          (ss: any[]) =>
            ss.filter((t) => t.has_answer).map((t) => ({ role: t.role, text: norm(t.content) }))
        );
        const literalIn =
          gold.length >= 1 && gold.length <= 60 ? evTurns.filter((t) => t.text.includes(gold)) : [];
        if (literalIn.length) {
          const where = literalIn.some((t) => t.role === 'assistant')
            ? 'answer in assistant turn'
            : 'answer in user turn';
          const packed = norm(out.context.replace(DATE_NOTE, ''));
          for (const key of ['answer visible (all)', where]) {
            const a2 = ((answerSeen[key] ??= {})[mode] ??= [0, 0]);
            a2[0] += packed.includes(gold) ? 1 : 0;
            a2[1] += 1;
          }
          if (process.env.PRINT_ANSWER_LOST && !packed.includes(gold))
            console.log(`ANSWER-LOST ${mode} ${r.qid} ${r.type} | ${it.question.slice(0, 90)}`);
          const inMessage = norm(withoutQuestion(out.userMessage).replace(DATE_NOTE, '')).includes(
            gold
          );
          for (const key of ['answer visible (all)', where]) {
            const a4 = ((messageAnswer[key] ??= {})[mode] ??= [0, 0, 0]);
            a4[0] += inMessage ? 1 : 0;
            a4[1] += 1;
            a4[2] += inMessage && !packed.includes(gold) ? 1 : 0;
          }
          if (process.env.PRINT_ANSWER_LOST && !inMessage)
            console.log(
              `ANSWER-LOST-IN-MESSAGE ${mode} ${r.qid} ${r.type} | ${it.question.slice(0, 90)}`
            );
        }
        row.push(`${mode}=${found}/${ev.length}`);
        if (process.env.PRINT_MISS && found < ev.length)
          console.log(
            `MISS ${r.qid} ${r.type} ${found}/${ev.length} src=${out.sources.length} | ${it.question}`
          );
      }
      if (new Set(row.map((x) => x.split('=')[1])).size > 1)
        console.log(`DIFF ${r.qid} ${r.type} ${row.join(' ')}`);
    }
  }
  delete process.env.LEAN_WHOLE_LEG;
  for (const [key, modes] of Object.entries(tally)) {
    console.log(
      key.padEnd(26) +
        Object.entries(modes)
          .map(
            ([m, [all, rec, n, tok, src]]) =>
              `${m} ${all}/${n}${VARIANTS.length ? ` (retrieved ${src}/${n})` : ''} rec ${(rec / n).toFixed(3)} ~${Math.round(tok / n)}t`
          )
          .join(' | ')
    );
  }
  for (const [key, modes] of Object.entries(answerSeen)) {
    console.log(
      key.padEnd(26) +
        Object.entries(modes)
          .map(([m, [seen, n]]) => `${m} ${seen}/${n}`)
          .join(' | ')
    );
  }
  // What the reader gets in `userMessage` (memories plus the note blocks), which the lines above do not see:
  // mean tokens (chars/4; "notes" = everything outside the memories), and how many questions carry each block.
  console.log('--- userMessage (memories + note blocks) ---');
  for (const [key, modes] of Object.entries(messageTally)) {
    console.log(
      `userMessage ${key}`.padEnd(38) +
        Object.entries(modes)
          .map(
            ([m, s]) =>
              `${m} ~${Math.round(s.chars / 4 / s.n)}t (notes ~${Math.round(s.noteChars / 4 / s.n)}t) blocks ` +
              MESSAGE_BLOCKS.map(([label]) => `${label} ${s.blocks[label] ?? 0}`).join(', ')
          )
          .join(' | ')
    );
  }
  for (const [key, modes] of Object.entries(messageAnswer)) {
    console.log(
      `userMessage ${key}`.padEnd(38) +
        Object.entries(modes)
          .map(([m, [seen, n, onlyNotes]]) => `${m} ${seen}/${n} (${onlyNotes} only in notes)`)
          .join(' | ')
    );
  }
  await redis.quit();
  process.exit(0);
})();
