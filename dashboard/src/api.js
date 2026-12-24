const AUTH_KEY = 'bikeflow_auth'

export function getStoredAuth() {
  try {
    const raw = window.localStorage.getItem(AUTH_KEY)
    if (!raw) return null
    const parsed = JSON.parse(raw)
    return parsed && parsed.token ? parsed : null
  } catch {
    return null
  }
}

export function setStoredAuth(auth) {
  if (!auth) window.localStorage.removeItem(AUTH_KEY)
  else window.localStorage.setItem(AUTH_KEY, JSON.stringify(auth))
}

async function getJson(path, options = {}) {
  const auth = getStoredAuth()
  const headers = { Accept: 'application/json', ...(options.headers || {}) }
  if (auth?.token) headers.Authorization = `Bearer ${auth.token}`
  const response = await fetch(path, { ...options, headers })
  if (!response.ok) {
    let detail
    try {
      detail = (await response.json()).detail
    } catch {
      // non-JSON error
    }
    const error = new Error(
      Array.isArray(detail)
        ? detail.map((item) => item.msg || JSON.stringify(item)).join('; ')
        : detail || `Request failed: HTTP ${response.status}`,
    )
    error.status = response.status
    throw error
  }
  return response.json()
}

export const api = {
  login: (username, password) =>
    getJson('/auth/token', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password }),
    }),
  me: () => getJson('/auth/me'),
  health: () => getJson('/health'),
  freshness: () => getJson('/freshness'),
  map: (horizon) => getJson(`/map?horizon=${horizon}`),
  station: (id) => getJson(`/stations/${encodeURIComponent(id)}`),
  history: (id, { minutes = 60, pollId = null } = {}) => {
    const suffix = pollId ? `&poll_id=${encodeURIComponent(pollId)}` : ''
    return getJson(`/stations/${encodeURIComponent(id)}/history?minutes=${minutes}${suffix}`)
  },
  replayMoments: (limit = 40) => getJson(`/replay?limit=${limit}`),
  replay: (pollId, horizon) => getJson(`/replay/${encodeURIComponent(pollId)}?horizon=${horizon}`),
}

export const STATE_COLORS = {
  normal: '#2e7d32',
  warning: '#ef8a00',
  critical: '#c62828',
  degraded: '#6d4c41',
  unavailable: '#757575',
  unknown: '#90a4ae',
}

export const STATE_LABELS = {
  normal: 'Normal',
  warning: 'Warning',
  critical: 'Critical',
  degraded: 'Degraded (inspect)',
  unavailable: 'Unavailable',
  unknown: 'No prediction',
}

export const RECOMMENDATION_LABELS = {
  add_bikes: 'Add bikes',
  remove_bikes: 'Remove bikes',
  monitor: 'Monitor',
  inspect: 'Inspect station',
  unavailable: 'Unavailable',
}

export function formatQuantity(row) {
  if (!row || !row.suggested_bikes) return '—'
  const count = Math.abs(row.suggested_bikes)
  const noun = count === 1 ? 'bike' : 'bikes'
  return row.suggested_bikes > 0 ? `+${count} ${noun}` : `−${count} ${noun}`
}

export function formatUtc(iso) {
  if (!iso) return '—'
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return iso
  return `${date.toISOString().slice(11, 19)} UTC`
}

export function formatLocal(iso) {
  if (!iso) return '—'
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return iso
  return date.toLocaleString()
}

export function formatNumber(value, digits = 2) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—'
  return Number(value).toFixed(digits)
}

export function formatPercent(value, digits = 0) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—'
  return `${(Number(value) * 100).toFixed(digits)}%`
}
