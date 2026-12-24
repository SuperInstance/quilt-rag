import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';

// tsx and tsc order class fields differently, so check the built package.
test('the built OpenAIEmbedder knows its model', () => {
  execFileSync('npx', ['tsc'], { stdio: 'inherit' });
  const out = execFileSync('node', ['--input-type=module', '-e',
    "import { OpenAIEmbedder } from './dist/cells/embedder.js'; process.stdout.write(String(new OpenAIEmbedder('k').model))"]);
  assert.equal(String(out), 'text-embedding-3-small');
});
