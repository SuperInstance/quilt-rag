# ◳ quilt-rag

> **The 17th Quilt repo.** Production RAG where every component is a cell. Loader, chunker, embedder, vector store, retriever, reranker, generator, evaluator — composable, addressable, swappable.

```
 ██████╗ ██╗   ██╗██╗██╗     ████████╗     ██████╗  █████╗  ██████╗ 
██╔═══██╗██║   ██║██║██║     ╚══██╔══╝     ██╔══██╗██╔══██╗██╔════╝ 
██║   ██║██║   ██║██║██║        ██║        ██████╔╝███████║██║  ███╗
██║▄▄ ██║██║   ██║██║██║        ██║        ██╔══██╗██╔══██║██║   ██║
╚██████╔╝╚██████╔╝██║███████╗   ██║        ██║  ██║██║  ██║╚██████╔╝
 ╚══▀▀═╝  ╚═════╝ ╚═╝╚══════╝   ╚═╝        ╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝ 

 Cells-as-pipeline · 5 stores · 5 embedders · 3 rerankers
```

[![license](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](./LICENSE)
[![typescript](https://img.shields.io/badge/TypeScript-strict-blue.svg)](./tsconfig.json)
[![node](https://img.shields.io/badge/node-%3E%3D18-green.svg)](./package.json)
[![version](https://img.shields.io/badge/version-0.1.0-orange.svg)](./package.json)

---

## ✦ What is `quilt-rag`?

> **Status, honestly:** today this is a small TypeScript library of swappable parts with one `RAGPipeline` class that wires them. It does not yet load Quilt sheets or depend on the Quilt engine, it is not on npm, and the network-backed stores, embedders and generators have not been tested against their services. The MMR retriever penalizes by score, not by similarity, so it is not yet real MMR.

I built `@quilt/rag` to stop wrestling with spaghetti code whenever I needed to swap a vector store or an embedder. I chose cells over classes because classes lock you into rigid inheritance chains, whereas cells are isolated, composable blocks that you can mix and match freely. The plan is for your entire pipeline to become a "sheet," connecting eight specific cell kinds: loaders, chunkers, embedders, vector stores, retrievers, rerankers, context builders, and generators. It ships classes for five vector stores (including Pinecone and Qdrant), five embedders (like OpenAI and local ONNX), and three rerankers. 

**Why cells?** Because RAG is fundamentally a graph: loaders feed chunkers, chunkers feed embedders, embedders feed stores, queries flow back through retrievers and rerankers to a generator. Modeling that as a graph — with reactive propagation — is meant to let you:
- A/B test retrievers in production by swapping one cell
- Track which chunks the generator actually used (each chunk is a cell with provenance)
- Federate across tiers (chunk on Jetson, embed on Cloudflare, store in Vectorize)
- Compose RAG with the rest of your app (an `ai` cell right next to your `api` cell)

## ✦ 8 cell kinds

| Cell | What it does | Implementations |
|---|---|---|
| `loader` | Loads documents from a source | file, URL, S3, R2 |
| `chunker` | Splits documents into chunks | sentence, paragraph, token-window, semantic |
| `embedder` | Vectorizes chunks | Workers AI, OpenAI, Cohere, Voyage, local ONNX |
| `vector_store` | Stores + queries vectors | memory, Vectorize, Pinecone, Qdrant, pgvector |
| `retriever` | Top-K by similarity | cosine, MMR, hybrid BM25+vector |
| `reranker` | Re-scores top-K | Workers AI BGE, Cohere, local cross-encoder |
| `context` | Builds the prompt context | token-budget |
| `generator` | Calls the LLM | OpenAI, z.ai, Workers AI |
| `evaluator` | Scores the result | relevance, faithfulness, hallucination, context-precision |

Parts of the same kind share an interface, so one swaps for another.

## ✦ Install

Not on npm yet, so clone it:

```bash
git clone https://github.com/SuperInstance/quilt-rag
cd quilt-rag
npm install
npm test
```

## ✦ Quick start

No API key: a toy embedder (letter counts) and a generator that just echoes, to show the plumbing. Save as `demo.ts` in the repo root and run `npx tsx demo.ts`.

```ts
import { RAGPipeline, type Embedder, type Generator } from './src/index.js';

const letters: Embedder = {
  model: 'letters', dimensions: 26,
  async embed(text) {
    return [text].flat().map((t) => {
      const v = new Array(26).fill(0);
      for (const c of t.toLowerCase()) { const i = c.charCodeAt(0) - 97; if (i >= 0 && i < 26) v[i]++; }
      return v;
    });
  },
};
const echo: Generator = { async generate(prompt) { return { text: prompt }; } };

const pipeline = new RAGPipeline({ embedder: letters, generator: echo });
await pipeline.ingest([
  { id: 'quilt', text: 'Quilt is a spreadsheet where every cell is live.' },
  { id: 'fish', text: 'Sockeye run up Bristol Bay in summer.' },
]);

const result = await pipeline.query('Where do sockeye run?', { k: 1 });
console.log(result.citations.map((c) => c.id));
```

With real services, see [`examples/basic-qa.ts`](./examples/basic-qa.ts) (needs `OPENAI_API_KEY`).

## ✦ Where it is going

None of this is built yet.

**1. Cells are addressable.** `quilt://rag/corpus#chunks.42` is a real, subscribable cell. You can:
- Subscribe to a chunk and watch it update when re-embedded
- Pull a specific chunk from a federation
- Trace the entire pipeline through the cell graph

**2. Cells are pluggable.** Want to try Cohere embeddings instead of Workers AI? Change one cell. Want to add a reranker? Add a cell. Want to test top-K=5 vs top-K=20? Change one number.

**3. Cells compose with the rest of Quilt.** An `ai` cell in a sheet can call into the RAG pipeline as a cell. A `listener` can fire when a chunk is added. An `api` cell can ingest a URL into the corpus.

**4. Cells federate.** The loader can run on a Codespace, the embedder on Cloudflare Workers, the store in Vectorize, the retriever on a server. Same cell graph, distributed execution.

**5. Cells are auditable.** Every cell has a value history. Replay the entire pipeline deterministically. Diff the result between two runs.

## ✦ Vector store comparison

| Store | When to use | Persistence | Federation |
|---|---|---|---|
| `memory` | Tests, ephemeral | None | Local |
| `vectorize` | Cloudflare-native, global | R2-backed | Yes (Workers) |
| `pinecone` | Managed, scale | Pinecone cloud | Yes (HTTP) |
| `qdrant` | Self-hosted, fast | Disk or memory | Yes (gRPC) |
| `pgvector` | Already using Postgres | Postgres | Yes (SQL) |

All expose the same `VectorStore` interface. Same code, different backend.

## ✦ Embedder comparison

| Embedder | Model | Dimensions | Cost | Speed |
|---|---|---|---|---|
| `workers-ai` | `@cf/baai/bge-small-en-v1.5` | 384 | Free | Fast |
| `workers-ai-large` | `@cf/baai/bge-large-en-v1.5` | 1024 | Free | Medium |
| `openai-small` | `text-embedding-3-small` | 1536 | $0.02/1M tokens | Fast |
| `openai-large` | `text-embedding-3-large` | 3072 | $0.13/1M tokens | Medium |
| `cohere-v3` | `embed-english-v3.0` | 1024 | $0.10/1M tokens | Fast |
| `voyage-3` | `voyage-3` | 1024 | $0.06/1M tokens | Fast |
| `local-bge` | Transformers.js ONNX | 384-1024 | Free | Slow (one-time setup) |

## ✦ The Quilt ecosystem

The sibling repos are listed in [quilt's README](https://github.com/SuperInstance/quilt#-the-repos).

## ✦ License

Apache 2.0. See [LICENSE](./LICENSE).
