import { useEffect, useRef, useState } from 'react'
import { ArrowRight, ArrowUpRight, Check, Copy, FileAudio, LockKeyhole, Mic, Plus, RefreshCw, Square, Upload, X } from 'lucide-react'

import { record } from './capture'
import { finishRecording, getModels, LIMIT, transcribe, type Models, type Result, type Transcript } from './transcription'

const EXAMPLE = 'Later we go makan first, then take the MRT home lah. Can or not?'

function SpeakingProfile({ recording }: { recording: boolean }) {
  return (
    <svg className={recording ? 'profile speaking' : 'profile'} viewBox="0 0 360 240" aria-hidden="true">
      <path fill="var(--accent)" d="M120 0a120 120 0 0 0 0 240Z" />
      <path fill="currentColor" d="M120 0a96 96 0 0 1 96 96l28 42h-28v18h-42v14h42v6a64 64 0 0 1-64 64h-32Z" />
      <circle fill="var(--paper)" cx="177" cy="96" r="13" />
      <g fill="none" stroke="currentColor" strokeWidth="15">
        <path d="M267 134a41 41 0 0 1 0 58" />
        <path d="M289 112a72 72 0 0 1 0 102" />
        <path d="M311 90a103 103 0 0 1 0 146" />
      </g>
    </svg>
  )
}

function CopyButton({ text, label }: { text?: string; label: string }) {
  const [copied, setCopied] = useState(false)
  const [error, setError] = useState(false)
  useEffect(() => { setCopied(false); setError(false) }, [text])
  async function copy() {
    if (!text) return
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
      setError(false)
    } catch { setError(true) }
  }
  return (
    <>
      <button className="copy" disabled={!text} onClick={() => void copy()}
        aria-label={`${copied ? 'Copied' : 'Copy'} ${label}`}>
        {copied ? <Check size={17} /> : <Copy size={17} />}
        <span>{copied ? 'Copied' : 'Copy'}</span>
      </button>
      {error && <p role="alert">Select the text to copy it manually.</p>}
    </>
  )
}

type PaneProps = {
  title: string
  label: string
  output?: Transcript | null
  result: Result | null
  placeholder: string
}

function TranscriptPane({ title, label, output, result, placeholder }: PaneProps) {
  return (
    <section className="transcript-panel" aria-label={label}>
      <div className="panel-heading">
        <h2>{title}</h2>
        <CopyButton text={output?.text} label={label} />
      </div>
      <p className="model-label">{label}</p>
      <div className="transcript-body" aria-live="polite" aria-atomic="true">
        {output && result ? (
          <>
            <p className="transcript-text">{output.text || (result.partial ? 'Listening…' : 'No speech detected.')}</p>
            <span>{result.partial ? 'Partial' : 'Final'} · {result.duration_seconds.toFixed(1)}s audio · {Math.round(output.inference_ms)} ms inference</span>
          </>
        ) : <p>{placeholder}</p>}
      </div>
    </section>
  )
}

export default function App() {
  const [models, setModels] = useState<Models | null>(null)
  const [checking, setChecking] = useState(true)
  const [live, setLive] = useState(true)
  const [file, setFile] = useState<File | null>(null)
  const [url, setUrl] = useState('')
  const [recording, setRecording] = useState(false)
  const [requestingMic, setRequestingMic] = useState(false)
  const [seconds, setSeconds] = useState(0)
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState('')
  const [error, setError] = useState('')
  const [result, setResult] = useState<Result | null>(null)
  const [preview, setPreview] = useState(false)
  const stop = useRef<() => void>(undefined)
  const session = useRef<AbortController | null>(null)
  const availability = useRef<AbortController | null>(null)

  async function refreshModels() {
    availability.current?.abort()
    const controller = new AbortController()
    availability.current = controller
    setChecking(true)
    try {
      const next = await getModels(AbortSignal.any([controller.signal, AbortSignal.timeout(10000)]))
      if (!controller.signal.aborted) setModels(next)
    } catch {
      if (!controller.signal.aborted) setModels(null)
    } finally {
      if (!controller.signal.aborted) setChecking(false)
    }
  }

  useEffect(() => {
    void refreshModels()
    return () => {
      availability.current?.abort()
      session.current?.abort()
    }
  }, [])
  useEffect(() => {
    if (!file) return
    const local = URL.createObjectURL(file)
    setUrl(local)
    return () => URL.revokeObjectURL(local)
  }, [file])
  useEffect(() => {
    if (!recording) return
    const tick = setInterval(() => setSeconds(n => n + 1), 1000)
    return () => clearInterval(tick)
  }, [recording])

  function resetClip() {
    setError('')
    setResult(null)
    setPreview(false)
    setFile(null)
  }

  function chooseFile(next: File) {
    resetClip()
    setLive(false)
    if (next.size > LIMIT) setError('That file is over 5 MB. Choose a smaller audio clip.')
    else if (!next.size) setError('That file is empty. Choose an audio clip with speech.')
    else setFile(next)
  }

  async function submit(clip: File, signal: AbortSignal, automatic: boolean, pending?: Promise<void>) {
    if (!models?.baseline) return
    setBusy(true)
    setError('')
    setPreview(false)
    try {
      // Let the server finish the partial before submitting the full clip.
      await pending
      if (signal.aborted) return
      const final = automatic ? await finishRecording(clip, models.endpoint, signal)
        : await transcribe(clip, models.endpoint, signal, false)
      if (!signal.aborted) setResult(final)
    } catch (error) {
      if (!signal.aborted) setError(error instanceof Error ? error.message : 'Could not transcribe this clip.')
    } finally {
      if (!signal.aborted) setBusy(false)
    }
  }

  function newSession() {
    session.current?.abort()
    session.current = new AbortController()
    return session.current.signal
  }

  async function startRecording() {
    const signal = newSession()
    setError('')
    setRequestingMic(true)
    let stream: MediaStream | undefined
    try {
      if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
        throw new Error('Recording is unavailable. Use HTTPS or localhost, or upload a file.')
      }
      stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      signal.throwIfAborted()
      stop.current = record(stream, {
        signal,
        endpoint: models?.baseline ? models.endpoint : undefined,
        onPartial: setResult,
        onNotice: setNotice,
        onStop(clip, pending) {
          setRecording(false)
          setFile(clip)
          void submit(clip, signal, true, pending)
        },
        onFailure(message) {
          session.current?.abort()
          setRecording(false)
          setResult(null)
          setError(message)
        },
      })
      resetClip()
      setSeconds(0)
      setRecording(true)
    } catch (error) {
      stream?.getTracks().forEach(track => track.stop())
      if (!signal.aborted) setError(error instanceof Error && error.name !== 'NotAllowedError'
        ? error.message : 'Microphone access was denied. Allow access in your browser, or upload a file.')
    } finally {
      if (!signal.aborted) setRequestingMic(false)
    }
  }

  const ready = Boolean(models?.baseline)
  const comparing = ready && Boolean(models?.candidate)
  const locked = busy || recording || requestingMic
  const status = checking ? 'Checking models…' : comparing ? 'Both models ready'
    : ready ? 'Baseline only' : models ? 'Models unavailable' : 'Transcription offline'
  const placeholder = busy ? 'Transcribing…' : recording ? 'Listening…' : 'Waiting for audio.'
  const local = ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname)
  const message = busy ? 'Transcribing the full clip…' : recording ? notice
    : checking ? 'Checking transcription availability…'
    : !ready ? 'Transcription is offline. You can still record and listen locally.'
    : live ? 'After Start, audio is sent for transcription as you speak.'
    : 'Your file is sent only when you press Transcribe.'

  return (
    <div className="shell">
      <header>
        <a className="brand" href="/" aria-label="Singlish ASR home">
          <img src={new URL('./mark.svg', import.meta.url).href} alt="" width="36" height="32" />
          Singlish ASR
        </a>
        <div className="availability">
          <span className={ready ? 'ready' : ''} role="status">{status}</span>
          <button className="icon-button" onClick={() => void refreshModels()} disabled={checking || locked}
            aria-label="Refresh model availability" title="Refresh model availability">
            <RefreshCw size={16} className={checking ? 'spin' : ''} />
          </button>
        </div>
      </header>

      <main>
        <section className="intro">
          <h1>Can hear<br />or not?</h1>
          <p>Singlish speech to text, lah and all.</p>
          <SpeakingProfile recording={recording} />
        </section>

        <section className="recorder" aria-label="Audio">
          <div className="sources" role="radiogroup" aria-label="Audio source">
            <label><input type="radio" name="source" checked={live} disabled={locked} onChange={() => setLive(true)} /> Live microphone</label>
            <label><input type="radio" name="source" checked={!live} disabled={locked} onChange={() => setLive(false)} /> Upload audio</label>
            {recording ? <time>0:{String(seconds).padStart(2, '0')} / 0:30</time> : <span>30 sec max · 5 MB</span>}
          </div>
          <div className="controls">
            {live && (
              <button className="record-button" disabled={busy || requestingMic || checking}
                aria-describedby="notice" onClick={() => recording ? stop.current?.() : void startRecording()}>
                <span className="mic">
                  {recording ? <Square size={24} fill="currentColor" strokeWidth={0} /> : <Mic size={30} />}
                </span>
                {recording ? 'Stop recording' : requestingMic ? 'Waiting for mic…' : 'Start recording'}
              </button>
            )}
            <label className="upload" hidden={live} title="WAV, MP3, M4A, WebM, OGG or FLAC">
              <Upload size={20} /> {file ? 'Replace file' : 'Choose file'}
              <input type="file" accept="audio/*,.wav,.webm,.mp3,.m4a,.ogg,.flac" disabled={locked}
                onChange={e => {
                  const clip = e.target.files?.[0]
                  if (clip) chooseFile(clip)
                  e.target.value = ''
                }} />
            </label>
            <p id="notice" role="status">{message}</p>
            <button className="preview" disabled={locked} onClick={() => setPreview(!preview)}>
              {preview ? <>{result ? 'Back to transcript' : 'Close example'} <X size={17} /></>
                : <>Preview example text <ArrowUpRight size={18} /></>}
            </button>
          </div>
          {(file || !live) && (
            <div className="audio-review">
              {file && <>
                <div className="file-line">
                  <FileAudio size={18} />
                  <span title={file.name}>{file.name}</span>
                  <button className="icon-button" disabled={busy} aria-label="Remove audio" onClick={resetClip}>
                    <X size={18} />
                  </button>
                </div>
                <audio controls src={url} aria-label="Review your recording"
                  onLoadedMetadata={e => {
                    const duration = e.currentTarget.duration
                    if (!live && Number.isFinite(duration) && duration > 30) {
                      resetClip()
                      setError('Choose a clip of 30 seconds or less.')
                    }
                  }} />
              </>}
              {(!live || !result || result.partial || busy) && (
                <button className="primary" disabled={!file || locked || !ready || checking}
                  onClick={() => file && void submit(file, newSession(), false)}>
                  {busy ? 'Transcribing…' : 'Transcribe my audio'} <ArrowRight size={20} />
                </button>
              )}
            </div>
          )}
          {error && <p className="error" role="alert">{error}</p>}
        </section>

        {preview ? (
          <section className="example" aria-label="Example">
            <div className="panel-heading">
              <h2>Illustrative text · not model output</h2>
              <CopyButton text={EXAMPLE} label="example" />
            </div>
            <p className="transcript-text">{EXAMPLE}</p>
          </section>
        ) : (
          <div className="workspace">
            <TranscriptPane title={models?.baseline?.label || 'Baseline'}
              label="Baseline" result={result} output={result?.baseline}
              placeholder={ready || checking ? placeholder : 'Baseline offline.'} />
            <TranscriptPane title={models?.candidate?.label || 'Singlish fine-tune'} label="Experimental" result={result} output={result?.candidate}
              placeholder={result && !result.candidate ? 'No fine-tune output for this clip.'
                : comparing || checking ? placeholder : 'Fine-tune coming soon'} />
          </div>
        )}
      </main>

      <footer>
        <p><LockKeyhole size={15} /> Audio and transcripts aren’t saved.</p>
        <details>
          <summary>About this demo <Plus size={17} /></summary>
          <div className="about">
            <div>
              <h3>Try saying</h3>
              <p>“Later we go makan first, then take the MRT home lah.”</p>
              <p>Recognition may vary when switching languages.</p>
            </div>
            <div>
              <h3>Audio guidelines</h3>
              <p>Up to 30 seconds and 5 MB. WAV, MP3, M4A, WebM, OGG or FLAC. Only share speech you have permission to use.</p>
              <p>{local ? 'Audio goes to the local demo server.' : 'Audio goes to the demo server on Daytona.'} Live mode sends audio while you speak and the full clip when you stop. Some browsers only support the final pass.</p>
            </div>
            <div>
              <h3>Singlish ASR adaptation arena</h3>
              <p>IMDA National Speech Corpus via <a href="https://huggingface.co/datasets/MERaLiON/Multitask-National-Speech-Corpus-v1">MERaLiON Part 3</a>, accessed 19 December 2026. <a href="https://data.gov.sg/open-data-licence">Singapore Open Data Licence</a>.</p>
              {(result?.baseline.model_id || models?.baseline?.id) && <p className="model-id">Baseline · {result?.baseline.model_id || models?.baseline?.id}</p>}
              {(result?.candidate?.model_id || models?.candidate?.id) && <p className="model-id">Experimental · {result?.candidate?.model_id || models?.candidate?.id}</p>}
            </div>
          </div>
        </details>
      </footer>
    </div>
  )
}
