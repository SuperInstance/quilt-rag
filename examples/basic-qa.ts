/**
 * Basic Q&A example — load documents, embed, store, retrieve, generate.
 *
 * Usage:
 *   OPENAI_API_KEY=sk-... npx tsx examples/basic-qa.ts
 * Add ZAI_API_KEY=... to answer with z.ai instead.
 */
import { RAGPipeline, OpenAIEmbedder, OpenAIGenerator, ZaiGenerator } from '../src/index.js';

async function main() {
  const openaiKey = process.env.OPENAI_API_KEY;
  if (!openaiKey) {
    console.error('Set OPENAI_API_KEY (embeddings and answers)');
    process.exit(1);
  }
  // There is no z.ai embedder, so ZAI_API_KEY only swaps the generator.
  const zaiKey = process.env.ZAI_API_KEY;

  const pipeline = new RAGPipeline({
    embedder: new OpenAIEmbedder(openaiKey),
    generator: zaiKey ? new ZaiGenerator(zaiKey) : new OpenAIGenerator(openaiKey),
  });

  // Ingest a small corpus
  const docs = [
    {
      id: 'quilt-intro',
      text: 'Quilt is a reactive, typed, cellular runtime. A spreadsheet where every cell is a live, addressable capability. The grid is the runtime. The cell is the universal IO primitive.',
    },
    {
      id: 'quilt-cells',
      text: 'There are 9 cell kinds in Quilt: value, formula, api, program, sensor, listener, router, io, and ai. Each cell has a kind, a value, and dependencies on other cells.',
    },
    {
      id: 'quilt-federation',
      text: 'Quilt sheets can federate across tiers: ESP32, Jetson, Codespace, Cloudflare Worker, and Server. The same cell graph runs everywhere. Cells are addressable by URI like quilt://instance/sheet#cell.',
    },
    {
      id: 'rag-intro',
      text: 'RAG stands for Retrieval-Augmented Generation. It combines a retriever (which finds relevant documents) with a generator (which produces an answer using those documents).',
    },
  ];

  console.log('Ingesting documents...');
  const count = await pipeline.ingest(docs);
  console.log(`Ingested ${count} chunks.`);

  // Query
  const questions = [
    'What is Quilt?',
    'How many cell kinds does Quilt have?',
    'What does RAG stand for?',
  ];

  for (const q of questions) {
    console.log(`\nQ: ${q}`);
    const result = await pipeline.query(q);
    console.log(`A: ${result.answer}`);
    console.log(`Citations: ${result.citations.map((c) => c.id).join(', ')}`);
    console.log(`Latency: ${result.latencyMs}ms`);
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
