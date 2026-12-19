import { LIMIT, transcribe, TranscriptionError, type Models, type Result } from './transcription'

type Capture = {
  endpoint?: Models['endpoint']
  signal: AbortSignal
  onPartial: (result: Result) => void
  onNotice: (notice: string) => void
  onStop: (clip: File, pending?: Promise<void>) => void
  onFailure: (message: string) => void
}

export function record(stream: MediaStream, capture: Capture) {
  const { endpoint, signal, onPartial, onNotice, onStop, onFailure } = capture
  const mimeType = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4']
    .find(type => MediaRecorder.isTypeSupported(type))
  const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined)
  const type = recorder.mimeType || mimeType || 'audio/webm'
  const webm = type.startsWith('audio/webm')
  const chunks: Blob[] = []
  let size = 0
  let failure = ''
  let stopping = false
  let pending: Promise<void> | undefined
  let nextAttempt = 0
  // The legacy endpoint allows five requests per minute. Reserve a final pass.
  let remaining = endpoint === '/api/transcribe' ? 4 : Infinity
  const file = () => new File(chunks, webm ? 'recording.webm' : 'recording.m4a', { type })
  const stop = () => {
    stopping = true
    if (recorder.state === 'recording') recorder.stop()
  }

  recorder.ondataavailable = event => {
    if (signal.aborted || failure || !event.data.size) return
    size += event.data.size
    if (size > LIMIT) {
      failure = 'That recording is over 5 MB. Try a shorter clip.'
      stop()
      return
    }
    // WebM's header is in the first chunk. Send complete prefixes, skipping
    // intermediate requests while a previous one is still running.
    chunks.push(event.data)
    if (!endpoint || !webm || stopping || recorder.state !== 'recording'
      || pending || !remaining || Date.now() < nextAttempt) return
    remaining--
    pending = transcribe(file(), endpoint, signal, true)
      .then(result => {
        if (signal.aborted || failure || stopping) return
        onPartial(result)
        onNotice(remaining ? 'Live text may change as you speak.' : 'The full clip will be transcribed on stop.')
      })
      .catch(error => {
        if (signal.aborted || failure || stopping) return
        if (error instanceof TranscriptionError && [400, 415, 422].includes(error.status)) {
          remaining = 0
          onNotice('Live decoding unavailable. Transcribing on stop.')
        } else {
          if (error instanceof TranscriptionError) nextAttempt = Date.now() + error.retryAfter * 1000
          onNotice('Live update delayed. Recording continues.')
        }
      })
      .finally(() => { pending = undefined })
  }
  recorder.onerror = () => {
    failure = 'Recording stopped unexpectedly. Please try again or upload a clip.'
    stop()
  }
  recorder.onstop = () => {
    clearTimeout(timer)
    signal.removeEventListener('abort', stop)
    stream.getTracks().forEach(track => track.stop())
    if (signal.aborted) return
    if (failure || !size) onFailure(failure || 'No audio captured. Try recording again.')
    else onStop(file(), pending)
  }
  recorder.start(webm && endpoint ? 3500 : undefined)
  signal.addEventListener('abort', stop, { once: true })
  // Leave room for the encoder's last packet under the server's 30 s limit.
  const timer = setTimeout(stop, 29000)
  onNotice(!endpoint ? 'Recording locally. Transcription is offline.'
    : webm ? 'Listening. Live text updates every few seconds.' : 'This browser sends the full clip on stop.')
  return stop
}
