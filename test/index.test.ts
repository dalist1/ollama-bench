import { afterEach, describe, expect, test } from 'bun:test';

import { canonicalModelRef, modelRefMatches, parseArgs } from '../src/index.ts';
import { isDirectCloudHost, normalizeHost, OllamaClient, readJsonl } from '../src/ollama.ts';

const FINAL_CHUNK = {
  response: '',
  done: true,
  total_duration: 30_000_000,
  load_duration: 10_000_000,
  prompt_eval_count: 4,
  prompt_eval_duration: 5_000_000,
  eval_count: 2,
  eval_duration: 10_000_000,
};
const INSTALLED = {
  name: 'qwen3:latest',
  model: 'qwen3:latest',
  size: 1000,
  details: { parameter_size: '1B', quantization_level: 'Q4_K_M' },
};

const servers: Bun.Server<undefined>[] = [];
afterEach(async () => {
  await Promise.all(servers.splice(0).map((server) => server.stop(true)));
});

/** A fake Ollama server that records what the client sends. */
function fakeOllama(
  generate: () => Response,
  loaded: object[] = [],
  pull: () => Response = () => new Response('{"status":"pulling manifest"}\n{"status":"success"}\n'),
) {
  const requests: string[] = [];
  const bodies: unknown[] = [];
  const server = Bun.serve({
    port: 0,
    hostname: '127.0.0.1',
    async fetch(request) {
      const { pathname } = new URL(request.url);
      requests.push(`${request.method} ${pathname}`);
      if (pathname === '/api/version') return Response.json({ version: 'test' });
      if (pathname === '/api/tags') return Response.json({ models: [INSTALLED] });
      if (pathname === '/api/ps') return Response.json({ models: loaded });
      if (pathname === '/api/pull') return pull();
      if (pathname === '/api/generate') {
        const body = (await request.json()) as { keep_alive?: unknown };
        bodies.push(body);
        if (body.keep_alive === 0) return Response.json({ done: true, done_reason: 'unload' });
        return generate();
      }
      return new Response(null, { status: 404 });
    },
  });
  servers.push(server);
  return { url: `http://127.0.0.1:${server.port}`, requests, bodies };
}

const ndjson = (...lines: object[]) => new Response(lines.map((line) => `${JSON.stringify(line)}\n`).join(''));

async function runCli(...args: string[]) {
  const cli = Bun.spawn([process.execPath, `${import.meta.dir}/../src/index.ts`, ...args], {
    stdout: 'pipe',
    stderr: 'pipe',
  });
  const [stdout, stderr, exitCode] = await Promise.all([cli.stdout.text(), cli.stderr.text(), cli.exited]);
  return { stdout, stderr, exitCode };
}

describe('arguments', () => {
  test('parses current thinking levels and reproducibility options', () => {
    const options = parseArgs([
      '--think=max',
      '--runs=3',
      '--tokens',
      '128',
      '--seed=-7',
      '--keep-alive=10m',
      'qwen3',
      'qwen3',
    ]);
    expect(options).toMatchObject({
      think: 'max',
      runs: 3,
      numPredict: 128,
      seed: -7,
      keepAlive: '10m',
      models: ['qwen3'],
    });
  });

  test('uses model defaults unless thinking is explicitly configured', () => {
    const options = parseArgs(['gemma3:1b']);
    expect(options.think).toBeUndefined();
    expect(options.numPredict).toBe(256);
    expect(options.seed).toBe(42);
  });

  test('rejects invalid and conflicting thinking options', () => {
    expect(() => parseArgs(['--think=ultra', 'qwen3'])).toThrow(/--think must be/);
    expect(parseArgs(['--think=false', 'qwen3']).noThink).toBe(true);
    expect(() => parseArgs(['--think', '--no-think', 'qwen3'])).toThrow(/cannot be used together/);
  });
});

test('normalizes Ollama latest tags without confusing registry ports', () => {
  expect(canonicalModelRef('qwen3')).toBe('qwen3:latest');
  expect(canonicalModelRef('team/qwen3')).toBe('team/qwen3:latest');
  expect(canonicalModelRef('registry.example:5000/team/qwen3')).toBe('registry.example:5000/team/qwen3:latest');
  expect(canonicalModelRef('qwen3:8b')).toBe('qwen3:8b');
  expect(modelRefMatches('QWEN3', 'qwen3:latest')).toBe(true);
  expect(modelRefMatches('qwen3:8b', 'qwen3:latest')).toBe(false);
});

describe('hosts', () => {
  test.each([
    [undefined, 'http://127.0.0.1:11434'],
    [':8080', 'http://127.0.0.1:8080'],
    ['box.local', 'http://box.local:11434'],
    ['box.local:80', 'http://box.local'],
    ['box.local:9000/', 'http://box.local:9000'],
    ['https://box.local/ollama/', 'https://box.local/ollama'],
    ['http://box.local', 'http://box.local'],
  ])('%p becomes %s', (host, expected) => {
    expect(normalizeHost(host)).toBe(expected);
  });

  test.each(['ollama.com', 'http://ollama.com', 'https://OLLAMA.com/'])('%s always uses TLS', (host) => {
    expect(isDirectCloudHost(host)).toBe(true);
    expect(normalizeHost(host)).toBe('https://ollama.com');
  });

  test('look-alike hosts are not treated as ollama.com', () => {
    expect(isDirectCloudHost('ollama.com.example.org')).toBe(false);
    expect(isDirectCloudHost('http://localhost:11434')).toBe(false);
  });
});

describe('streaming', () => {
  function split(text: string, size: number): ReadableStream<Uint8Array> {
    const bytes = new TextEncoder().encode(text);
    return new ReadableStream({
      start(controller) {
        for (let i = 0; i < bytes.length; i += size) controller.enqueue(bytes.subarray(i, i + size));
        controller.close();
      },
    });
  }
  const lines = [{ response: 'Zażółć' }, { response: '日本 🚀' }, { done: true }];
  const text = lines.map((line) => `${JSON.stringify(line)}\n`).join('');

  test.each([1, 2, 3, 7, 1000])('reassembles JSON lines from %d-byte pieces', async (size) => {
    expect(await Array.fromAsync(readJsonl<object>(split(text, size)))).toEqual(lines);
  });

  test('reports a stream cut off mid-message', async () => {
    await expect(Array.fromAsync(readJsonl(split(text.slice(0, -5), 4)))).rejects.toThrow(/mid-message/);
  });

  test('surfaces errors sent before and during the stream', async () => {
    const request = { model: 'qwen3', prompt: 'Hi', keep_alive: '5m', options: { num_predict: 1, seed: 1 } };
    const missing = fakeOllama(() => Response.json({ error: 'model not found' }, { status: 404 }));
    using first = new OllamaClient(missing.url);
    await expect(Array.fromAsync(first.generate(request))).rejects.toThrow('model not found');

    const crashed = fakeOllama(() => ndjson({ response: 'Hi', done: false }, { error: 'runner crashed' }));
    using second = new OllamaClient(crashed.url);
    await expect(Array.fromAsync(second.generate(request))).rejects.toThrow('runner crashed');
  });
});

describe('command line', () => {
  test('uses the documented API shape and skips pulls for installed models', async () => {
    const server = fakeOllama(() => ndjson({ response: 'Hi', done: false }, FINAL_CHUNK));
    const { stdout, exitCode } = await runCli(
      '--json',
      '--think=max',
      '--tokens=32',
      '--seed=-7',
      '--host',
      server.url,
      'qwen3',
    );

    expect(exitCode).toBe(0);
    expect(server.requests).not.toContain('POST /api/pull');
    expect(server.bodies).toEqual([
      {
        model: 'qwen3',
        prompt: 'Explain the theory of relativity in simple terms.',
        think: 'max',
        stream: true,
        keep_alive: '5m',
        options: { num_predict: 32, seed: -7 },
      },
      { model: 'qwen3', keep_alive: 0, stream: false },
    ]);
    const output = JSON.parse(stdout) as { server: string; results: object[] };
    expect(output.server).toBe('test');
    expect(output.results[0]).toMatchObject({ ok: true, tokensPerSecond: 200 });
  });

  test('pulls before benchmarking when --pull is given', async () => {
    const server = fakeOllama(() => ndjson({ response: 'Hi', done: false }, FINAL_CHUNK));
    const { exitCode } = await runCli('--json', '--pull', '--host', server.url, 'qwen3');
    expect(exitCode).toBe(0);
    expect(server.requests.indexOf('POST /api/pull')).toBeGreaterThan(-1);
    expect(server.requests.indexOf('POST /api/pull')).toBeLessThan(server.requests.indexOf('POST /api/generate'));
  });

  test('does not benchmark when the pull stream ends without success', async () => {
    // A proxy or server that closes the stream at a line boundary mid-pull
    // sends neither an error nor the final { status: 'success' } line.
    const server = fakeOllama(
      () => ndjson({ response: 'Hi', done: false }, FINAL_CHUNK),
      [],
      () => ndjson({ status: 'pulling manifest' }),
    );
    const { stdout, exitCode } = await runCli('--json', '--pull', '--host', server.url, 'qwen3');
    expect(exitCode).toBe(1);
    expect(server.requests).toContain('POST /api/pull');
    expect(server.requests).not.toContain('POST /api/generate');
    const output = JSON.parse(stdout) as { results: { ok: boolean; error?: string }[] };
    expect(output.results[0]).toMatchObject({ ok: false, error: "failed to pull model 'qwen3'" });
  });

  test('leaves the model loaded when it already was, or when --keep-alive is given', async () => {
    const reply = () => ndjson({ response: 'Hi', done: false }, FINAL_CHUNK);
    const busy = fakeOllama(reply, [INSTALLED]);
    await runCli('--json', '--threads=4', '--host', busy.url, 'qwen3');
    expect(busy.bodies).toHaveLength(1);
    expect(busy.bodies[0]).toMatchObject({ options: { num_thread: 4 } });

    const kept = fakeOllama(reply);
    await runCli('--json', '--keep-alive=1m', '--host', kept.url, 'qwen3');
    expect(kept.bodies).toHaveLength(1);
  });

  test('unloads the model when interrupted', async () => {
    const server = fakeOllama(
      () =>
        new Response(
          new ReadableStream({ start: (c) => c.enqueue(new TextEncoder().encode('{"response":"Hi","done":false}\n')) }),
        ),
    );
    const cli = Bun.spawn([process.execPath, `${import.meta.dir}/../src/index.ts`, '--host', server.url, 'qwen3'], {
      stdout: 'ignore',
      stderr: 'ignore',
    });
    while (server.bodies.length === 0) await Bun.sleep(5);
    cli.kill('SIGINT');
    expect(await cli.exited).toBe(130);
    expect(server.bodies.at(-1)).toEqual({ model: 'qwen3', keep_alive: 0, stream: false });
  });

  test('exits with 1 when every model fails', async () => {
    const server = fakeOllama(() => Response.json({ error: 'out of memory' }, { status: 500 }));
    const { stdout, exitCode } = await runCli('--json', '--host', server.url, 'qwen3');
    expect(exitCode).toBe(1);
    const output = JSON.parse(stdout) as { results: object[] };
    expect(output.results[0]).toMatchObject({ ok: false, error: 'out of memory' });
  });
});
