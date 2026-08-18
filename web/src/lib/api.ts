// Typed client. Same origin in production — this API serves the bundle.
//
// Anything that changes state needs the API key. It is held in localStorage and
// asked for once, because this service can rewrite who the household believes
// is speaking and that should not be a thing any tab can do by accident.

const KEY = 'voiceApiKey'

export function getApiKey(): string {
  return localStorage.getItem(KEY) || ''
}

export function setApiKey(k: string) {
  localStorage.setItem(KEY, k.trim())
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const key = getApiKey()
  const r = await fetch(path, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(key ? { 'X-API-Key': key } : {}),
      ...(init?.headers || {}),
    },
  })
  if (!r.ok) {
    // Distinguishable so callers can prompt rather than show a footnote: a
    // wizard that silently refuses every click is worse than one that stops.
    if (r.status === 401) throw new Error('NO_API_KEY')
    if (r.status === 403) throw new Error('NO_API_KEY')
    if (r.status === 503) throw new Error('this service has no API key configured')
    let detail = `HTTP ${r.status}`
    try {
      detail = JSON.stringify(await r.json())
    } catch {
      /* body was not JSON; the status is all we have */
    }
    throw new Error(detail)
  }
  return r.status === 204 ? (undefined as T) : ((await r.json()) as T)
}

export const api = {
  health: () => req<{ status: string; store: { reachable: boolean } }>('/api/health'),
  pipeline: () => req<PipelineStatus>('/api/pipeline'),
  pipelineRun: () => req<Record<string, unknown>>('/api/admin/pull', { method: 'POST' }),
  digest: () => req<Record<string, unknown>>('/api/digest'),
  evaluate: () => req<EvaluateResult>('/api/admin/evaluate', { method: 'POST' }),

  voices: {

  overview: () => req<VoiceOverview>('/api/voices/overview'),
  sync: () => req<{ state: string; step?: string }>('/api/voices/sync', { method: 'POST' }),
  reindex: () =>
    req<{ state: string }>('/api/voices/reindex', { method: 'POST' }),
  importLogs: (limit = 0, force = false) =>
    req<{ state: string; log_dir?: string }>(
      `/api/voices/import?limit=${limit}&force=${force}`,
      { method: 'POST' },
    ),
  importStatus: () =>
    req<{
      log_dir: string
      readable_here: boolean
      sessions: number
      newest_session: string | null
      hours_since_newest: number | null
    }>('/api/voices/import/status'),
  status: () => req<VoiceJob>('/api/voices/status'),
  clusters: (minSize = 2, only: 'all' | 'new' | 'known' = 'all', session?: string) =>
    req<{ items: VoiceCluster[] }>(
      `/api/voices/clusters?min_size=${minSize}&only=${only}` +
        (session ? `&session=${encodeURIComponent(session)}` : ''),
    ),
  sessions: () => req<{ items: VoiceSession[] }>('/api/voices/sessions'),
  queue: (
    limit = 200,
    session?: string,
    minDur = 0,
    source: 'unrated' | 'auto' | 'flagged' = 'unrated',
    speakerId?: string,
  ) =>
    req<{ items: VoiceQueueItem[]; total: number }>(
      `/api/voices/queue?limit=${limit}&min_dur=${minDur}&source=${source}` +
        (session ? `&session=${encodeURIComponent(session)}` : '') +
        (speakerId ? `&speaker_id=${encodeURIComponent(speakerId)}` : ''),
    ),
  speakers: () => req<{ items: Speaker[] }>('/api/voices/speakers'),
  addSpeaker: (name: string) =>
    req<{ speaker_id: string }>('/api/voices/speakers', {
      method: 'POST',
      body: JSON.stringify({ name }),
    }),
  deleteSpeaker: (id: string) =>
    req<void>(`/api/voices/speakers/${id}`, { method: 'DELETE' }),
  assign: (body: {
    speaker_id: string
    reviewer: string
    cluster_id?: number
    utterance_ids?: string[]
    session?: string
  }) =>
    req<{ assigned: number; follow_on: { assigned: number } }>('/api/voices/assign', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  split: (body: { utterance_id: string; reviewer: string }) =>
    req<{ split: number; reason?: string; pieces?: Array<{ utterance_id: string }> }>(
      '/api/voices/split',
      { method: 'POST', body: JSON.stringify(body) },
    ),
  flag: (body: { utterance_id: string; flagged: boolean; reviewer: string; note?: string }) =>
    req<{ utterance_id: string; flagged: boolean }>('/api/voices/flag', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  unassign: (body: { utterance_ids?: string[]; speaker_id?: string; reviewer: string }) =>
    req<{ unassigned: number }>('/api/voices/unassign', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  utterances: (params: Record<string, string>) =>
    req<{ items: Utterance[] }>('/api/voices/utterances?' + new URLSearchParams(params)),
  publishGallery: () =>
    req<{ rev: number; speakers: number }>('/api/voices/gallery', { method: 'POST' }),
  gallery: () =>
    req<{ rev: number; built_at?: string; speakers: Array<Record<string, unknown>> }>(
      '/api/voices/gallery',
    ),
  },
}

export interface EvaluateResult {
  clips: number
  per_speaker: Record<string, number>
  right_person: Record<string, number>
  wrong_person: Record<string, number>
  wrong_wins: number
  closest_pair: { a: string; b: string; similarity: number } | null
  widest_clean_gates: { hi: number; margin: number; auto_share: number } | null
}

export interface PipelineStatus {
  interval_min: number
  auto: {
    running: boolean
    last_tick_at: string | null
    ticks: number
    last_error: string | null
    added: number
    assigned: number
    binned: number
  }
  utterances: number
  sessions: number
  newest_session: string | null
  hours_since_newest: number | null
  to_review: number
  log_dir: string
  log_dir_readable_here: boolean
}

export interface Speaker {
  speaker_id: string
  name: string
  kind: 'person' | 'background'
  n_utterances: number
  n_enrolling: number
  seconds: number
  sessions: number
  days: number
  auto_share: number | null
  f0_hz: number | null
  cohesion: number | null
  nearest_speaker: string | null
  nearest_similarity: number | null
  enrolled: boolean
  progress: number
  needs: string[]
}

export interface VoiceSample {
  utterance_id: string
  dur_s: number
  transcript: string
  f0_hz: number | null
  session: string
  // Set when this clip was cut out of a longer one that held several people.
  parent_id: string | null
  start_in_parent_s: number | null
  // True when this clip holds more than one person. Shown, never enrolled.
  mixed: boolean
}

export interface VoiceCluster {
  cluster_id: number
  n: number
  seconds: number
  sessions: number
  days: number
  f0_hz: number | null
  background_session: boolean
  cohesion: number
  worst_purity: number | null
  n_slices: number
  n_mixed: number
  // True when the gallery already recognises this group as someone named.
  recognised: boolean
  suggestion: string | null
  suggestion_score: number | null
  samples: VoiceSample[]
}

export interface Utterance {
  utterance_id: string
  session: string
  idx: number
  dur_s: number
  transcript: string
  f0_hz: number | null
  speaker_id: string | null
  assign_source: 'auto' | 'human' | null
  assign_score: number | null
  cluster_id: number | null
  captured_at: string | null
  background_session: number
}

export interface VoiceQueueItem {
  utterance_id: string
  session: string
  idx: number
  dur_s: number
  transcript: string
  parent_transcript?: string
  f0_hz: number | null
  cluster_id: number | null
  parent_id: string | null
  start_in_parent_s: number | null
  purity: number | null
  mixed: boolean
  background_session: number
  captured_at: string | null
  suggestion: string | null
  suggestion_name: string | null
  suggestion_kind: 'person' | 'background' | null
  suggestion_score: number | null
  flagged?: boolean
  flag_note?: string | null
  // Set in the audit queue: this attribution was made by the machine, and the
  // "suggestion" fields carry its claim rather than a guess.
  filed_by_machine?: boolean
}

export interface VoiceSession {
  session: string
  unknown: number
  seconds: number
  groups: number
  background: boolean
  captured_at: string | null
  duty: number | null
  mean_utt_s: number | null
}

export interface VoiceJob {
  state: 'idle' | 'running'
  step: string
  result: Record<string, number> | null
  error: string | null
}

export interface VoiceOverview {
  speakers: Speaker[]
  totals: {
    utterances: number
    unknown: number
    auto_assigned: number
    human_assigned: number
    seconds: number
    sessions: number
    clusters_pending: number
    mixed: number
    slices: number
    flagged: number
    to_review: number
    auto_share: number | null
  }
  gallery_rev: number
  job: VoiceJob
  thresholds: { assign_hi: number; assign_margin: number; cluster_distance: number }
}


export const voiceClipUrl = (utteranceId: string) => `/api/voices/clip/${utteranceId}.wav`
export const voiceReelUrl = (clusterId: number) => `/api/voices/cluster/${clusterId}/reel.wav`
