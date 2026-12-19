type Model = { id: string; label: string }
export type Models = {
  baseline: Model | null
  candidate: Model | null
  endpoint: '/api/compare' | '/api/transcribe'
}
export type Transcript = { text: string; model_id: string; inference_ms: number }
export type Result = {
  baseline: Transcript
  candidate: Transcript | null
  duration_seconds: number
  partial: boolean
}

export const LIMIT = 5 * 1024 * 1024

export async function getModels(signal: AbortSignal): Promise<Models> {
  try {
    const response = await fetch('/api/comparison', { signal })
    if (response.ok) {
      const data = await response.json()
      if ('baseline' in data) {
        return { baseline: data.baseline, candidate: data.candidate, endpoint: '/api/compare' }
      }
    }
  } catch (error) {
    if (signal.aborted) throw error
  }
  // Older deployments expose only the single-model API.
  const response = await fetch('/api/model', { signal })
  if (!response.ok) throw new Error('Transcription offline')
  const model = await response.json()
  return { baseline: model.status === 'ready' ? model : null, candidate: null, endpoint: '/api/transcribe' }
}

export class TranscriptionError extends Error {
  constructor(message: string, readonly status: number, readonly retryAfter = 0) {
    super(message)
  }
}

function isTranscript(value: Transcript | null) {
  return typeof value?.text === 'string' && Number.isFinite(value.inference_ms)
}

export async function transcribe(
  clip: File, endpoint: Models['endpoint'], signal: AbortSignal, partial: boolean,
): Promise<Result> {
  const body = new FormData()
  body.append('file', clip)
  const timeout = AbortSignal.timeout(partial ? 12000 : 60000)
  try {
    const response = await fetch(endpoint, {
      method: 'POST', body, signal: AbortSignal.any([signal, timeout]),
    })
    const data = await response.json().catch(() => null)
    if (!response.ok) {
      const message = typeof data?.detail === 'string' ? data.detail : 'Transcription failed. Try again shortly.'
      throw new TranscriptionError(message, response.status, Number(response.headers.get('Retry-After')))
    }
    const baseline = endpoint === '/api/compare' ? data?.baseline : data
    const candidate = endpoint === '/api/compare' ? data?.candidate ?? null : null
    if (!isTranscript(baseline) || (candidate !== null && !isTranscript(candidate)) || !Number.isFinite(data?.duration_seconds)) {
      throw new Error('Invalid response')
    }
    return { baseline, candidate, duration_seconds: data.duration_seconds, partial }
  } catch (error) {
    if (signal.aborted || error instanceof TranscriptionError) throw error
    throw new TranscriptionError(timeout.aborted ? 'Transcription timed out. Try a shorter clip.'
      : 'Could not reach the transcription service. Try again shortly.', 0)
  }
}

export async function finishRecording(clip: File, endpoint: Models['endpoint'], signal: AbortSignal) {
  try {
    return await transcribe(clip, endpoint, signal, false)
  } catch (error) {
    if (!(error instanceof TranscriptionError) || ![0, 429, 502, 503, 504].includes(error.status)
      || error.retryAfter > 5 || signal.aborted) throw error
    // Retry a transient failure once. Never resubmit through a long rate limit.
    await new Promise(resolve => setTimeout(resolve, (error.retryAfter || 2) * 1000))
    signal.throwIfAborted()
    return transcribe(clip, endpoint, signal, false)
  }
}
