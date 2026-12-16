import { useMemo, useState } from 'react'
import {
  STATE_COLORS,
  RECOMMENDATION_LABELS,
  formatNumber,
  formatQuantity,
} from '../api.js'

const DEFAULT_LIMIT = 20

export default function QueuePanel({ stations, selectedId, onSelect, horizon }) {
  const [limit, setLimit] = useState(DEFAULT_LIMIT)
  const ranked = useMemo(
    () =>
      [...(stations || [])]
        .filter(
          (row) =>
            row.risk_score !== null &&
            row.risk_score !== undefined &&
            (row.suggested_bikes !== 0 ||
              row.risk_score >= 0.01 ||
              row.recommendation === 'inspect'),
        )
        .sort(
          (a, b) =>
            (b.priority_score ?? 0) - (a.priority_score ?? 0) ||
            b.risk_score - a.risk_score,
        ),
    [stations],
  )
  const counts = useMemo(() => {
    const result = { critical: 0, warning: 0, degraded: 0, normal: 0, unavailable: 0, unknown: 0 }
    for (const row of stations || []) result[row.state] = (result[row.state] || 0) + 1
    return result
  }, [stations])
  const visible = ranked.slice(0, limit)

  return (
    <aside className="panel queue-panel" aria-label="Ranked rebalancing queue">
      <header className="panel-header">
        <h2>Rebalancing queue</h2>
        <span className="muted">{horizon} min · priority = risk + imbalance</span>
      </header>
      <div className="state-summary">
        <span><i style={{ background: STATE_COLORS.critical }} /> {counts.critical} critical</span>
        <span><i style={{ background: STATE_COLORS.warning }} /> {counts.warning} warning</span>
        {counts.degraded ? (
          <span><i style={{ background: STATE_COLORS.degraded }} /> {counts.degraded} degraded</span>
        ) : null}
        <span><i style={{ background: STATE_COLORS.normal }} /> {counts.normal} normal</span>
        {counts.unknown ? <span><i style={{ background: STATE_COLORS.unknown }} /> {counts.unknown} no forecast</span> : null}
      </div>
      <ol className="queue-list">
        {visible.map((row, index) => {
          const selected = row.station_id === selectedId
          const recommendation = row.recommendation
          return (
            <li key={row.station_id}>
              <button
                type="button"
                className={`queue-row${selected ? ' selected' : ''}`}
                onClick={() => onSelect(row.station_id)}
                title={row.station_id}
              >
                <span className="rank">{index + 1}</span>
                <span className="queue-main">
                  <span className="station-name">
                    <i style={{ background: STATE_COLORS[row.state] || STATE_COLORS.unknown }} />
                    {row.name || row.station_id.slice(0, 12)}
                  </span>
                  <span className="queue-meta">
                    {RECOMMENDATION_LABELS[recommendation] || recommendation || '—'} ·{' '}
                    {['add_bikes', 'remove_bikes'].includes(recommendation)
                      ? `target ${row.target_bikes} bikes · risk ${formatNumber(row.risk_score, 2)}`
                      : row.recommendation === 'inspect'
                        ? `${row.current_bikes ?? '—'} bikes, ${row.current_docks ?? '—'} docks`
                        : `risk ${formatNumber(row.risk_score, 2)}`}
                  </span>
                </span>
                <span
                  className="score-cell"
                  title={`Suggested move ${row.suggested_bikes} bikes · priority ${formatNumber(row.priority_score, 2)} · risk ${formatNumber(row.risk_score, 2)}`}
                >
                  <span
                    className={`score${row.suggested_bikes > 0 ? ' move-add' : row.suggested_bikes < 0 ? ' move-remove' : ''}`}
                  >
                    {row.suggested_bikes > 0
                      ? `+${row.suggested_bikes}`
                      : row.suggested_bikes < 0
                        ? `−${Math.abs(row.suggested_bikes)}`
                        : '—'}
                  </span>
                  <span className="score-unit">{row.suggested_bikes ? 'bikes' : ''}</span>
                </span>
              </button>
            </li>
          )
        })}
      </ol>
      {ranked.length > limit ? (
        <button type="button" className="link-button" onClick={() => setLimit((value) => value + 30)}>
          Show more ({ranked.length - limit} remaining)
        </button>
      ) : null}
      {ranked.length === 0 ? (
        <p className="muted padded">No station has risk or an action in this window.</p>
      ) : null}
    </aside>
  )
}
