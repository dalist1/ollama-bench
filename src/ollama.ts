/** Minimal Ollama API client built only on Bun's own fetch and JSONL parser. */

const DEFAULT_PORT = '11434';

export type ThinkLevel = 'low' | 'medium' | 'high' | 'max';
export type ThinkOption = boolean | ThinkLevel | undefined;

export interface ModelInfo {
  name: string;
  model: string;
  size: number;
  size_vram?: number;
  context_length?: number;
  details?: { parameter_size?: string; quantization_level?: string };
}

export interface PullProgress {
  error?: string;
  status: string;
  total?: number;
  completed?: number;
}

export interface GenerateRequest {
  model: string;
  prompt: string;
  think?: ThinkOption;
  keep_alive: string;
  options: { num_predict: number; seed: number; num_thread?: number };
}

export interface GenerateChunk {
  error?: string;
  response?: string;
  thinking?: string;
  done: boolean;
  total_duration?: number;
  load_duration?: number;
  prompt_eval_count?: number;
  prompt_eval_duration?: number;
  eval_count?: number;
  eval_duration?: number;
}

/** True when the host is ollama.com itself, the only host that may receive the API key. */
export function isDirectCloudHost(host?: string): boolean {
  if (!host) return false;
  const url = URL.parse(host.includes('://') ? host : `http://${host}`);
  return url?.hostname.toLowerCase() === 'ollama.com';
}

/** True when the server runs on this computer, so that its memory is our memory. */
export function isLocalHost(host?: string): boolean {
  return ['127.0.0.1', 'localhost', '[::1]', '0.0.0.0'].includes(new URL(normalizeHost(host)).hostname);
}

/** Turns an OLLAMA_HOST-style value into a base URL, with Ollama's default port for bare hosts. */
export function normalizeHost(host?: string): string {
  if (!host) return `http://127.0.0.1:${DEFAULT_PORT}`;
  // The API key travels in a header, so ollama.com is always reached over TLS.
  if (isDirectCloudHost(host)) return 'https://ollama.com';

  const explicitProtocol = host.includes('://');
  const url = URL.parse(explicitProtocol ? host : `http://${host.startsWith(':') ? '127.0.0.1' : ''}${host}`);
  if (!url) throw new Error(`Invalid host: ${host}`);
  // URL drops a port that equals the protocol default, so look for it in the original text.
  if (!explicitProtocol && !url.port && !/:80(?:\/|$)/.test(host)) url.port = DEFAULT_PORT;
  return url.href.replace(/\/+$/, '');
}

/** Yields each JSON line as soon as it is complete, however the network splits the bytes. */
export async function* readJsonl<T>(body: AsyncIterable<Uint8Array>): AsyncGenerator<T> {
  let pending: Uint8Array = new Uint8Array(0);
  for await (const chunk of body) {
    pending = pending.length > 0 ? Buffer.concat([pending, chunk]) : chunk;
    const { values, read, error } = Bun.JSONL.parseChunk(pending);
    yield* values as T[];
    if (error) throw new Error(`Invalid JSON from server: ${error.message}`);
    pending = pending.subarray(read);
  }
  if (new TextDecoder().decode(pending).trim()) throw new Error('The server closed the stream mid-message');
}

export class OllamaClient implements Disposable {
  // One keep-alive pool for the whole benchmark, so no run pays for a new connection.
  readonly #session = new Bun.FetchSession();
  readonly #base: string;
  readonly #headers: Record<string, string>;

  constructor(host?: string, apiKey?: string) {
    this.#base = normalizeHost(host);
    this.#headers = apiKey ? { Authorization: `Bearer ${apiKey}` } : {};
  }

  [Symbol.dispose](): void {
    this.#session.close();
  }

  async version(): Promise<string> {
    const response = await this.#request('/api/version', { signal: AbortSignal.timeout(15_000) });
    return ((await response.json()) as { version: string }).version;
  }

  async list(): Promise<ModelInfo[]> {
    return ((await (await this.#request('/api/tags')).json()) as { models: ModelInfo[] }).models;
  }

  async ps(): Promise<ModelInfo[]> {
    return ((await (await this.#request('/api/ps')).json()) as { models: ModelInfo[] }).models;
  }

  pull(model: string): AsyncGenerator<PullProgress> {
    return this.#stream<PullProgress>('/api/pull', { model, stream: true });
  }

  /** Asks the server to free the model's memory now. */
  async unload(model: string): Promise<void> {
    const response = await this.#request('/api/generate', {
      method: 'POST',
      headers: { ...this.#headers, 'Content-Type': 'application/json' },
      body: JSON.stringify({ model, keep_alive: 0, stream: false }),
      signal: AbortSignal.timeout(15_000),
    });
    await response.arrayBuffer();
  }

  generate(request: GenerateRequest): AsyncGenerator<GenerateChunk> {
    return this.#stream<GenerateChunk>('/api/generate', { ...request, stream: true });
  }

  async #request(path: string, init: BunFetchRequestInit = {}): Promise<Response> {
    // Bun's fetch gives up after 5 idle minutes by default. Loading a large model or
    // evaluating a long prompt on a CPU can be silent for longer than that.
    const response = await this.#session.fetch(this.#base + path, { timeout: false, headers: this.#headers, ...init });
    if (response.ok) return response;

    const text = await response.text();
    let message = text.trim();
    try {
      message = (JSON.parse(text) as { error?: string }).error ?? message;
    } catch {
      /* not JSON: report the body as it is */
    }
    throw new Error(message || `HTTP ${response.status} ${response.statusText}`);
  }

  async *#stream<T extends { error?: string }>(path: string, body: object): AsyncGenerator<Awaited<T>> {
    const response = await this.#request(path, {
      method: 'POST',
      headers: { ...this.#headers, 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!response.body) throw new Error('No response received from server');
    for await (const message of readJsonl<Awaited<T>>(response.body)) {
      // Ollama reports failures after the headers as an { error } line.
      if (message.error) throw new Error(message.error);
      yield message;
    }
  }
}
