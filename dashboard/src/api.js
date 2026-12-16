async function getJson(path) {
  const response = await fetch(path, { headers: { Accept: 'application/json' } })
  if (!response.ok) {
    let detail
    try {
      detail = (await response.json()).detail
    } catch {
      // non-JSON error
    }
    throw new Error(detail || `Request failed: HTTP ${response.status}`)
  }
  return response.json()
}

export const api = {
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
