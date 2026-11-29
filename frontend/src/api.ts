import type { components } from './api-schema'

type Schemas = components['schemas']

export interface BackendConfig {
  url: string
  token: string
}

export type JobStatus = Schemas['JobStatus']
export type StageTiming = Schemas['StageOut']
export type JobNote = Schemas['NoteOut']
export type Job = Schemas['JobOut']
export type SceneSummary = Schemas['SceneOut']
export type BackendOptions = Schemas['OptionsOut']
export type InstanceInfo = Schemas['InstanceOut']
export type AnchorInfo = Schemas['AnchorOut']
export type MatchInfo = Schemas['MatchOut']
export type Aspect = Schemas['Aspect']
export type QueryResult = Schemas['QueryOut']

export class ApiError extends Error {
  readonly status: number

  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function request(
  cfg: BackendConfig,
  path: string,
  init: RequestInit = {},
): Promise<Response> {
  const base = cfg.url.replace(/\/+$/, '')
  const resp = await fetch(`${base}${path}`, {
    ...init,
    headers: { ...(init.headers ?? {}), Authorization: `Bearer ${cfg.token}` },
  })
  if (!resp.ok) {
    const body = await resp.json().catch(() => null)
    const detail = typeof body?.detail === 'string' ? body.detail : resp.statusText
    throw new ApiError(resp.status, detail)
  }
  return resp
}

const PING_TIMEOUT_MS = 10_000

export type BackendHealth =
  | { state: 'online'; latencyMs: number; jobRunning: boolean }
  | { state: 'unauthorized' }
  | { state: 'offline'; reason: string }

export async function pingBackend(cfg: BackendConfig): Promise<BackendHealth> {
  const startedAt = performance.now()
  try {
    const resp = await request(cfg, '/health', { signal: AbortSignal.timeout(PING_TIMEOUT_MS) })
    const body = (await resp.json()) as Schemas['HealthOut']
    return {
      state: 'online',
      latencyMs: Math.round(performance.now() - startedAt),
      jobRunning: body.job_running,
    }
  } catch (err) {
    if (err instanceof ApiError) {
      return err.status === 401
        ? { state: 'unauthorized' }
        : { state: 'offline', reason: `HTTP ${err.status}` }
    }
    const timedOut = err instanceof DOMException && err.name === 'TimeoutError'
    return { state: 'offline', reason: timedOut ? 'no answer in time' : 'unreachable' }
  }
}

export async function getOptions(cfg: BackendConfig): Promise<BackendOptions> {
  return (await request(cfg, '/options')).json()
}

const VIEW_CONCURRENCY = 8
const VIEW_ATTEMPTS = 5
const RETRY_BASE_MS = 500

export interface UploadProgress {
  viewsDone: number
  viewsTotal: number
  bytesDone: number
  bytesTotal: number
  bytesPerSecond: number
}

function isRetryable(err: unknown): boolean {
  if (err instanceof DOMException && err.name === 'AbortError') return false
  if (err instanceof ApiError) return err.status === 408 || err.status === 429 || err.status >= 500
  return true
}

function wait(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(resolve, ms)
    signal.addEventListener('abort', () => {
      clearTimeout(timer)
      reject(signal.reason)
    })
  })
}

async function sendView(
  cfg: BackendConfig,
  captureId: string,
  index: number,
  image: File,
  signal: AbortSignal,
): Promise<void> {
  const form = new FormData()
  form.append('index', String(index))
  form.append('image', image, image.name)
  for (let attempt = 1; ; attempt++) {
    try {
      await request(cfg, `/captures/${captureId}/views`, { method: 'POST', body: form, signal })
      return
    } catch (err) {
      if (attempt >= VIEW_ATTEMPTS || !isRetryable(err)) throw err
      const backoff = RETRY_BASE_MS * 2 ** (attempt - 1)
      await wait(backoff + Math.random() * backoff, signal)
    }
  }
}

export async function createScene(
  cfg: BackendConfig,
  name: string,
  images: File[],
  onProgress?: (progress: UploadProgress) => void,
): Promise<Schemas['SceneCreatedOut']> {
  const { capture_id: captureId } = (await (
    await request(cfg, '/captures', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ view_count: images.length } satisfies Schemas['CaptureIn']),
    })
  ).json()) as Schemas['CaptureOut']

  const bytesTotal = images.reduce((sum, img) => sum + img.size, 0)
  const startedAt = performance.now()
  const controller = new AbortController()
  let next = 0
  let viewsDone = 0
  let bytesDone = 0

  async function worker(): Promise<void> {
    while (next < images.length && !controller.signal.aborted) {
      const index = next++
      const image = images[index]
      await sendView(cfg, captureId, index, image, controller.signal)
      viewsDone += 1
      bytesDone += image.size
      const seconds = (performance.now() - startedAt) / 1000
      onProgress?.({
        viewsDone,
        viewsTotal: images.length,
        bytesDone,
        bytesTotal,
        bytesPerSecond: seconds > 0 ? bytesDone / seconds : 0,
      })
    }
  }

  const workers = Array.from({ length: Math.min(VIEW_CONCURRENCY, images.length) }, () => worker())
  try {
    await Promise.all(workers)
  } catch (err) {
    controller.abort()
    await Promise.allSettled(workers)
    throw err
  }

  return (
    await request(cfg, '/scenes', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, capture_id: captureId } satisfies Schemas['SceneIn']),
    })
  ).json()
}

export async function getJob(cfg: BackendConfig, jobId: string): Promise<Job> {
  return (await request(cfg, `/jobs/${jobId}`)).json()
}

export async function cancelJob(cfg: BackendConfig, jobId: string): Promise<void> {
  await request(cfg, `/jobs/${jobId}/cancel`, { method: 'POST' })
}

export async function listScenes(cfg: BackendConfig): Promise<SceneSummary[]> {
  return (await request(cfg, '/scenes')).json()
}

export async function getPointCloud(cfg: BackendConfig, sceneId: string): Promise<ArrayBuffer> {
  return (await request(cfg, `/scenes/${sceneId}/points`)).arrayBuffer()
}

export async function deleteScene(cfg: BackendConfig, sceneId: string): Promise<void> {
  await request(cfg, `/scenes/${sceneId}`, { method: 'DELETE' })
}

export async function getInstanceIds(cfg: BackendConfig, sceneId: string): Promise<Int32Array> {
  const buf = await (await request(cfg, `/scenes/${sceneId}/instance-ids`)).arrayBuffer()
  return new Int32Array(buf)
}

export async function getInstances(cfg: BackendConfig, sceneId: string): Promise<InstanceInfo[]> {
  return (await request(cfg, `/scenes/${sceneId}/instances`)).json()
}

export async function queryScene(
  cfg: BackendConfig,
  sceneId: string,
  text: string,
  topK?: number,
): Promise<QueryResult> {
  return (
    await request(cfg, `/scenes/${sceneId}/query`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(
        (topK === undefined ? { text } : { text, top_k: topK }) satisfies Schemas['QueryIn'],
      ),
    })
  ).json()
}
