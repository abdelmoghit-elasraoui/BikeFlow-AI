import { useMemo, useState } from 'react'
import {
  STATE_COLORS,
  RECOMMENDATION_LABELS,
  formatNumber,
  formatPercent,
} from '../api.js'

const DEFAULT_LIMIT = 20

function FailureRow({ row, index, selectedId, onSelect }) {
  const selected = row.station_id === selectedId
  const probability = row.p_new_any
  const outage = row.expected_outage_minutes_4h
  return (
    <li>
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
            {probability !== null && probability !== undefined
              ? `P(new failure) ${formatPercent(probability, 1)}${outage !== null && outage !== undefined ? ` · est. outage ${Math.round(outage)} min/4h` : ''}`
              : `boundary closeness ${formatNumber(row.failure_priority, 2)} · risk ${formatNumber(row.risk_score, 2)}`}
            {' · '}
            {row.current_bikes ?? '—'} bikes / {row.current_docks ?? '—'} docks
          </span>
        </span>
        <span className="score-cell" title={`Suggested move ${row.suggested_bikes} bikes`}>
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
}

export default function QueuePanel({ stations, selectedId, onSelect, horizon }) {
  const [limit, setLimit] = useState(DEFAULT_LIMIT)
  const { working, alreadyFailed } = useMemo(() => {
    const all = stations || []
    const failed = all.filter((row) => row.queue_bucket === 'already_failed')
    const active = all
      .filter(
        (row) =>
          row.queue_bucket !== 'already_failed' &&
          row.risk_score !== null &&
          row.risk_score !== undefined &&
          (row.p_new_any !== null && row.p_new_any !== undefined
            ? true
            : row.suggested_bikes !== 0 ||
              row.risk_score >= 0.01 ||
              row.recommendation === 'inspect' ||
              (row.failure_priority !== null && row.failure_priority !== undefined)),
      )
      .sort(
        (a, b) =>
          (b.p_new_any ?? b.failure_priority ?? b.priority_score ?? 0) -
            (a.p_new_any ?? a.failure_priority ?? a.priority_score ?? 0) ||
          (b.expected_outage_minutes_4h ?? 0) - (a.expected_outage_minutes_4h ?? 0) ||
          (b.risk_score ?? 0) - (a.risk_score ?? 0),
      )
    failed.sort((a, b) => (b.risk_score ?? 0) - (a.risk_score ?? 0))
    return { working: active, alreadyFailed: failed }
  }, [stations])
  const counts = useMemo(() => {
    const result = { critical: 0, warning: 0, degraded: 0, normal: 0, unavailable: 0, unknown: 0 }
    for (const row of stations || []) result[row.state] = (result[row.state] || 0) + 1
    return result
  }, [stations])
  const visible = working.slice(0, limit)

  return (
    <aside className="panel queue-panel" aria-label="Ranked rebalancing queue">
      <header className="panel-header">
        <h2>Rebalancing queue</h2>
        <span className="muted">{horizon} min · working stations about to fail</span>
      </header>
      <div className="state-summary">
        <span><i style={{ background: STATE_COLORS.critical }} /> {counts.critical} critical</span>
        <span><i style={{ background: STATE_COLORS.warning }} /> {counts.warning} warning</span>
        {counts.degraded ? (
          <span><i style={{ background: STATE_COLORS.degraded }} /> {counts.degraded} degraded</span>
        ) : null}
        <span><i style={{ background: STATE_COLORS.normal }} /> {counts.normal} normal</span>
        {alreadyFailed.length ? (
          <span><i style={{ background: STATE_COLORS.unavailable }} /> {alreadyFailed.length} already failed</span>
        ) : null}
      </div>
      <h3 className="section-title">About to fail (working stations)</h3>
      <ol className="queue-list">
        {visible.map((row, index) => (
          <FailureRow
            key={row.station_id}
            row={row}
            index={index}
            selectedId={selectedId}
            onSelect={onSelect}
          />
        ))}
      </ol>
      {working.length > limit ? (
        <button type="button" className="link-button" onClick={() => setLimit((value) => value + 30)}>
          Show more ({working.length - limit} remaining)
        </button>
      ) : null}
      {working.length === 0 ? (
        <p className="muted padded">No working station has failure risk in this window.</p>
      ) : null}
      {alreadyFailed.length ? (
        <>
          <h3 className="section-title">Already empty / full now</h3>
          <ol className="queue-list">
            {alreadyFailed.slice(0, 10).map((row, index) => (
              <li key={row.station_id}>
                <button
                  type="button"
                  className={`queue-row${row.station_id === selectedId ? ' selected' : ''}`}
                  onClick={() => onSelect(row.station_id)}
                  title={row.station_id}
                >
                  <span className="rank">{index + 1}</span>
                  <span className="queue-main">
                    <span className="station-name">
                      <i style={{ background: STATE_COLORS.unavailable }} />
                      {row.name || row.station_id.slice(0, 12)}
                    </span>
                    <span className="queue-meta">
                      {row.already_empty ? 'Empty now (0 bikes)' : ''}
                      {row.already_empty && row.already_full ? ' · ' : ''}
                      {row.already_full ? 'Full now (0 docks)' : ''}
                      {' · '}
                      {RECOMMENDATION_LABELS[row.recommendation] || row.recommendation || '—'}
                    </span>
                  </span>
                  <span className="score-cell">
                    <span className="score">{row.current_bikes ?? 0}</span>
                    <span className="score-unit">bikes</span>
                  </span>
                </button>
              </li>
            ))}
          </ol>
        </>
      ) : null}
    </aside>
  )
}
