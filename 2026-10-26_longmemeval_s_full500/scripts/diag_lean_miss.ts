// Why a question's evidence is missing from its lean context: the parsed time window, and the rank of each evidence
// memory in every retrieval list (dense units, whole-memory, lexical, fused) and whether it was chosen.
// No LLM. Usage (DATABASE_URL of the database the namespaces live in):
//   QIDS=gpt4_8279ba03,9a707b82 PREFIX_MAP=out/full500_prefix_map.json npx tsx benchmarks/longmemeval/live_cost_eval/diag_lean_miss.ts
// SWEEP_READER_CLASS=large measures the deeper retrieval for strong readers.
import fs from 'fs';
import path from 'path';
import Redis from 'ioredis';
import { getAIConfig } from '../../../src/config/env';
import { db } from '../../../src/database/connection';
import { MemoryRepository } from '../../../src/repositories/memory.repository';
import { EmbeddingService } from '../../../src/services/embedding.service';
import { buildLeanContext } from '../../../src/services/retrieval/leanContext';
import { initMemoryUnitsService } from '../../../src/services/retrieval/memoryUnits.service';
import { SearchService } from '../../../src/services/search.service';
import { logger } from '../../../src/utils/logger';

const norm = (s: string) => s.toLowerCase().replace(/\s+/g, ' ').trim();

(async () => {
  process.env.LEAN_TRACE = 'true';
  let trace: any = null;
  const info = logger.info.bind(logger);
  (logger as any).info = (msg: string, meta?: any) => {
    if (msg === 'Lean trace') {
      trace = meta;
      return logger;
    }
    return info(msg, meta);
  };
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
  const here = __dirname;
  const data: any[] = JSON.parse(
    fs.readFileSync(path.join(here, '../data/longmemeval_s_cleaned.json'), 'utf8')
  );
  const byId = new Map(data.map((x) => [x.question_id, x]));
  const userId = JSON.parse(fs.readFileSync(path.join(here, 'out/key.json'), 'utf8')).userId;
  const prefixMap = JSON.parse(
    fs.readFileSync(path.resolve(process.env.PREFIX_MAP || 'out/full500_prefix_map.json'), 'utf8')
  );
  const readerClass = process.env.SWEEP_READER_CLASS === 'large' ? 'large' : undefined;
  for (const qid of (process.env.QIDS || '').split(',').filter(Boolean)) {
    const it = byId.get(qid);
    const namespace = prefixMap[qid] + qid;
    const d = (it.question_date || '').slice(0, 10).replace(/\//g, '-');
    const query = (d ? `Today is ${d}. ` : '') + it.question;
    trace = null;
    const out = await buildLeanContext({
      userId,
      query,
      namespace,
      searchService: search,
      skipPhiSanitization: true,
      readerClass,
    } as any);
    const ev: string[] = it.haystack_sessions.flatMap((s: any[]) =>
      s.filter((t) => t.has_answer).map((t) => norm(t.content).slice(0, 80))
    );
    const rows = await db.query<{ id: string; content: string; date: string }>(
      `select id, content, to_char(coalesce(event_time, created_at), 'YYYY-MM-DD') as date from memories
       where user_id = $1 and namespace = $2 and deleted_at is null`,
      [userId, namespace]
    );
    const evMem = rows.rows.filter((r) => ev.some((e) => norm(r.content).includes(e.slice(0, 60))));
    const rank = (list: string[] | undefined, id: string) => {
      const i = (list ?? []).indexOf(id);
      return i < 0 ? '-' : String(i + 1);
    };
    console.log(`\n### ${qid} [${it.question_type}] ${it.question}`);
    console.log(
      `   topK=${trace?.topK} window=${JSON.stringify(trace?.window)} chosen=${trace?.chosen?.length} ` +
        `tokens~${Math.round(out.userMessage.length / 4)} chosenDates=${[...new Set((trace?.chosen ?? []).map((c: any) => c.date))].join(',')}`
    );
    for (const m of evMem) {
      const chosen = (trace?.chosen ?? []).some((c: any) => c.id === m.id);
      console.log(
        `   evidence ${m.id.slice(0, 8)} ${m.date} chosen=${chosen} dense#${rank(trace?.legs?.dense, m.id)} ` +
          `whole#${rank(trace?.legs?.whole, m.id)} lexical#${rank(trace?.legs?.lexical, m.id)} fused#${rank(trace?.fused, m.id)}` +
          ` | ${norm(m.content).slice(0, 110)}`
      );
    }
    if (!evMem.length) console.log('   (no stored memory matched the evidence turns)');
  }
  await db.close?.();
  redis.disconnect();
  process.exit(0);
})();
