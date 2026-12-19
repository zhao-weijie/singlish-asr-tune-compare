import { test, expect, type Page } from '@playwright/test'

const baseline = { id: 'test-base', label: 'Whisper tiny' }
const candidate = { id: 'test-candidate', label: 'Singlish fine-tune' }
const result = (name: string) => ({
  baseline: { text: name + ' baseline text', model_id: baseline.id, inference_ms: 123 },
  candidate: { text: name + ' experimental text', model_id: candidate.id, inference_ms: 256 },
  duration_seconds: 3.5,
})

async function open(page: Page, both = true) {
  await page.route('**/api/comparison', r => r.fulfill({ json: {
    ready: both, baseline, candidate: both ? candidate : null,
  }}))
  await page.goto('/')
  await expect(page.getByText(both ? 'Both models ready' : 'Baseline only')).toBeVisible()
}

test('live is opt-in to capture, sends cumulative WebM, then waits for a pending update before finalizing', async ({page}) => {
  await page.addInitScript(() => {
    const original = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices)
    navigator.mediaDevices.getUserMedia = constraints => {
      document.body.dataset.mic = 'requested'
      return original(constraints)
    }
  })
  const audio: Buffer[] = []
  let release!: () => void
  const held = new Promise<void>(resolve => { release = resolve })
  await page.route('**/api/compare', async r => {
    const body = r.request().postDataBuffer()!
    const start = body.indexOf(Buffer.from([0x1a, 0x45, 0xdf, 0xa3]))
    expect(start).toBeGreaterThan(0)
    audio.push(body.subarray(start, body.lastIndexOf('\r\n--')))
    const n = audio.length
    if (n === 2) await held
    await r.fulfill({json:result('Pass ' + n)})
  })
  await open(page)
  await expect(page.getByRole('radio',{name:'Live microphone'})).toBeChecked()
  await expect(page.getByText(/audio is sent for transcription as you speak/)).toBeVisible()
  expect(await page.locator('body').getAttribute('data-mic')).toBeNull()
  expect(audio).toHaveLength(0)
  await page.getByRole('button',{name:'Start recording'}).click()
  await expect(page.getByText('Pass 1 baseline text')).toBeVisible({timeout:8000})
  await expect(page.getByText('Pass 1 experimental text')).toBeVisible()
  await expect(page.getByText(/^Partial/)).toHaveCount(2)
  await expect.poll(() => audio.length, {timeout:8000}).toBe(2)
  await page.getByRole('button',{name:'Stop recording'}).click()
  await expect(page.locator('audio')).toBeVisible()
  expect(audio).toHaveLength(2)
  release()
  await expect(page.getByText('Pass 3 experimental text')).toBeVisible()
  await expect(page.getByText(/^Final/)).toHaveCount(2)
  expect(audio[1].length).toBeGreaterThan(audio[0].length)
  expect(audio[1].subarray(0,audio[0].length).equals(audio[0])).toBeTruthy()
  expect(audio[2].subarray(0,audio[1].length).equals(audio[1])).toBeTruthy()
  expect(audio[2].length).toEqual(await page.locator('audio').evaluate(async el => (await (await fetch(el.src)).blob()).size))
})

test('baseline-only live mode shows partials, retries a busy final once and never fills the experimental pane', async ({page}) => {
  let posts = 0
  await page.route('**/api/compare', r => {
    posts++
    if (posts === 2) return r.fulfill({status:429,headers:{'Retry-After':'1'},json:{detail:'Busy'}})
    return r.fulfill({json:{...result('Pass ' + posts),candidate:null}})
  })
  await open(page,false)
  await page.getByRole('button',{name:'Start recording'}).click()
  await expect(page.getByText('Pass 1 baseline text')).toBeVisible({timeout:8000})
  await page.getByRole('button',{name:'Stop recording'}).click()
  await expect(page.getByText('Pass 3 baseline text')).toBeVisible()
  await expect(page.getByRole('button',{name:'Copy Experimental'})).toBeDisabled()
  await expect(page.getByText('No fine-tune output for this clip.')).toBeVisible()
  expect(posts).toBe(3)
})

test('a rejected live prefix falls back to a full clip and stops retrying after one busy retry', async ({page}) => {
  let posts = 0
  await page.route('**/api/compare', r => {
    if (++posts === 1) return r.fulfill({status:422,json:{detail:'Incomplete audio'}})
    return r.fulfill({status:429,headers:{'Retry-After':'1'},json:{detail:'Server busy. Try again.'}})
  })
  await open(page)
  await page.getByRole('button',{name:'Start recording'}).click()
  await expect(page.getByText(/Live decoding unavailable/)).toBeVisible({timeout:8000})
  await page.getByRole('button',{name:'Stop recording'}).click()
  await expect(page.getByRole('alert')).toContainText('Server busy')
  await expect(page.getByRole('button',{name:'Transcribe my audio'})).toBeEnabled()
  expect(posts).toBe(3)
})

test('an oversized duration is rejected before sending a WAV', async ({page}) => {
  // 31 seconds of synthetic PCM silence, mono, 8 kHz, 16 bits.
  const wav = Buffer.alloc(44 + 31 * 16000)
  wav.write('RIFF')
  wav.writeUInt32LE(wav.length - 8, 4)
  wav.write('WAVEfmt ', 8)
  wav.writeUInt32LE(16, 16)
  wav.writeUInt16LE(1, 20)
  wav.writeUInt16LE(1, 22)
  wav.writeUInt32LE(8000, 24)
  wav.writeUInt32LE(16000, 28)
  wav.writeUInt16LE(2, 32)
  wav.writeUInt16LE(16, 34)
  wav.write('data', 36)
  wav.writeUInt32LE(wav.length - 44, 40)
  await open(page)
  await page.getByRole('radio',{name:'Upload audio'}).check()
  await page.locator('input[type=file]').setInputFiles({name:'long.wav',mimeType:'audio/wav',buffer:wav})
  await expect(page.getByRole('alert')).toContainText('30 seconds')
  await expect(page.getByRole('button',{name:'Transcribe my audio'})).toBeDisabled()
})

test('upload compares on demand with separate copy controls, timings and mobile columns', async ({page,context}) => {
  await context.grantPermissions(['clipboard-read','clipboard-write'])
  let posts = 0
  await page.route('**/api/compare', r => { posts++; return r.fulfill({json:result('Test')}) })
  await open(page)
  await page.getByRole('radio',{name:'Upload audio'}).check()
  const file = page.locator('input[type=file]')
  await file.setInputFiles({name:'too-big.wav',mimeType:'audio/wav',buffer:Buffer.alloc(5*1024*1024+1)})
  await expect(page.getByRole('alert')).toContainText('5 MB')
  await file.setInputFiles({name:'test.wav',mimeType:'audio/wav',buffer:Buffer.alloc(100)})
  expect(posts).toBe(0)
  await page.getByRole('button',{name:'Transcribe my audio'}).click()
  for (const [model,ms] of [['Baseline',123],['Experimental',256]] as const) {
    const pane = page.getByRole('region',{name:model})
    await expect(pane).toContainText(ms + ' ms inference')
    await pane.getByRole('button',{name:/Copy/}).click()
    await expect(pane.getByRole('button',{name:/Copied/})).toBeVisible()
    expect(await page.evaluate(() => navigator.clipboard.readText())).toBe('Test ' + model.toLowerCase() + ' text')
  }
  await page.setViewportSize({width:320,height:720})
  const panels = await page.locator('.transcript-panel').evaluateAll(nodes => nodes.map(el => el.getBoundingClientRect().top))
  expect(panels[0]).toBe(panels[1])
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBeTruthy()
  expect(posts).toBe(1)
})
