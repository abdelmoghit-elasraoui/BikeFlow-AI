import {
  STATE_COLORS,
  STATE_LABELS,
  RECOMMENDATION_LABELS,
  formatNumber,
  formatPercent,
  formatQuantity,
  formatUtc,
  formatLocal,
} from '../api.js'

function Sparkline({ points }) {
  if (!points || points.length === 0) return null
  const width = 280
  const height = 70
  const padding = 6
  const values = points.flatMap((point) => [point.bikes || 0, point.docks || 0])
  const max = Math.max(1, ...values)
  const x = (index) => padding + (index * (width - 2 * padding)) / Math.max(1, points.length - 1)
  const y = (value) => height - padding - (value * (height - 2 * padding)) / max
  const line = (key) =>
    points.map((point, index) => `${index === 0 ? 'M' : 'L'}${x(index).toFixed(1)},${y(point[key] || 0).toFixed(1)}`).join(' ')
  return (
    <div className="sparkline">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Recent bikes and docks">
        <path d={line('docks')} fill="none" stroke="#1565c0" strokeWidth="2" strokeDasharray="4 3" />
        <path d={line('bikes')} fill="none" stroke="#2e7d32" strokeWidth="2.5" />
      </svg>
      <div className="sparkline-legend">
        <span><i style={{ background: '#2e7d32' }} /> bikes</span>
        <span><i style={{ background: '#1565c0' }} /> docks</span>
        <span className="muted">{points.length} polls · max {max}</span>
      </div>
    </div>
  )
}

function ForecastCard({ horizon, forecast, active }) {
  if (!forecast) {
    return (
      <section className={`forecast-card${active ? ' active' : ''}`}>
        <header>
          <h3>Next {horizon} min</h3>
        </header>
        <p className="muted">No recorded prediction for this horizon at this moment.</p>
      </section>
    )
  }
  const state = forecast.state || 'unknown'
  return (
    <section className={`forecast-card${active ? ' active' : ''}`}>
      <header>
        <h3>Next {horizon} min</h3>
        <span className="state-pill" style={{ background: STATE_COLORS[state] || STATE_COLORS.unknown }}>
          {STATE_LABELS[state] || state}
        </span>
      </header>
      <div className="recommendation-line">
        <strong>{RECOMMENDATION_LABELS[forecast.recommendation] || forecast.recommendation || '—'}</strong>
        <span className="quantity">{formatQuantity(forecast)}</span>
      </div>
      <dl className="metrics">
        <div><dt>Departures</dt><dd>{formatNumber(forecast.forecast_departures, 2)}</dd></div>
        <div><dt>Arrivals</dt><dd>{formatNumber(forecast.forecast_arrivals, 2)}</dd></div>
        <div><dt>Bikes after</dt><dd>{formatNumber(forecast.expected_bikes_after, 1)}</dd></div>
        <div><dt>Docks after</dt><dd>{formatNumber(forecast.expected_docks_after, 1)}</dd></div>
        <div><dt>Risk (blocked trips)</dt><dd>{formatNumber(forecast.risk_score, 2)}</dd></div>
        <div><dt>Target bikes</dt><dd>{forecast.target_bikes ?? '—'}</dd></div>
        <div><dt>P(empty at end)</dt><dd>{formatPercent(forecast.p_empty)}</dd></div>
        <div><dt>P(full at end)</dt><dd>{formatPercent(forecast.p_full)}</dd></div>
        <div><dt>P(new failure)</dt><dd>{formatPercent(forecast.p_new_any, 1)}</dd></div>
        <div><dt>P(new empty)</dt><dd>{formatPercent(forecast.p_new_empty, 1)}</dd></div>
        <div><dt>P(new full)</dt><dd>{formatPercent(forecast.p_new_full, 1)}</dd></div>
        <div><dt>Est. outage / 4h</dt><dd>{forecast.expected_outage_minutes_4h !== null && forecast.expected_outage_minutes_4h !== undefined ? `${Math.round(forecast.expected_outage_minutes_4h)} min` : '—'}</dd></div>
        <div><dt>Off balance</dt><dd>{formatPercent(forecast.imbalance_ratio)}</dd></div>
        <div><dt>Priority</dt><dd>{formatNumber(forecast.failure_priority ?? forecast.priority_score, 2)}</dd></div>
      </dl>
      <p className="meta-line">
        Model <code>{forecast.model_version || '—'}</code> · issued {formatUtc(forecast.issued_at)} · target{' '}
        {formatUtc(forecast.target_window_utc)}
      </p>
    </section>
  )
}

export default function StationDetail({ detail, history, replay, activeHorizon }) {
  if (!detail) {
    return (
      <section className="panel detail-panel" aria-label="Station detail">
        <header className="panel-header"><h2>Station detail</h2></header>
        <p className="muted padded">
          Select a station on the map or in the queue to see its current state, both horizons and recent
          availability.
        </p>
      </section>
    )
  }
  const { station, forecasts = {} } = detail
  const active = forecasts[String(activeHorizon)] || forecasts[30] || forecasts[60] || null
  const state = active?.state || 'unknown'
  return (
    <section className="panel detail-panel" aria-label="Station detail">
      <header className="panel-header detail-header">
        <h2>{station.name || station.station_id.slice(0, 12)}</h2>
        <span className="state-pill" style={{ background: STATE_COLORS[state] || STATE_COLORS.unknown }}>
          {STATE_LABELS[state] || state}
        </span>
      </header>
      <p className="station-id muted">{station.station_id}</p>
      <div className="current-state">
        <div><span className="big">{station.bikes}</span> bikes now</div>
        <div><span className="big">{station.docks}</span> docks now</div>
        <div><span className="big">{station.capacity ?? '—'}</span> capacity</div>
      </div>
      <div className="forecast-grid">
        <ForecastCard horizon={30} forecast={forecasts['30'] || forecasts[30]} active={activeHorizon === 30} />
        <ForecastCard horizon={60} forecast={forecasts['60'] || forecasts[60]} active={activeHorizon === 60} />
      </div>

      <h3 className="section-title">Recent availability (60 min)</h3>
      {history && history.points && history.points.length ? (
        <>
          <Sparkline points={history.points} />
          <p className="meta-line muted">
            {formatLocal(history.points[0].retrieved_at)} → {formatLocal(history.points[history.points.length - 1].retrieved_at)}
          </p>
        </>
      ) : (
        <p className="muted">No archived availability points for this station.</p>
      )}
      <p className="note muted">
        Availability history is read from archived raw snapshots. Trip-derived arrivals/departures history is
        not available per station in this deployment, so only live availability is shown.
      </p>

      <h3 className="section-title">Forecast assumptions</h3>
      <ul className="assumptions">
        <li>Each forecast targets the next full 30- or 60-minute UTC window, not “now”.</li>
        <li>Features: calendar, archived hourly weather forecast, US federal holidays and station context.</li>
        <li>
          Risk = expected blocked departures plus blocked arrivals in the window, from independent Poisson
          models of the forecast flows (Skellam net change). It is a number of trips per window, not a capped score.
        </li>
        <li>
          Target bikes is the centre of the 95% Poisson service range for the next window (half the active
          slots when flows are near zero); suggested quantity = target − current bikes. Degraded stations are
          marked inspect instead.
        </li>
        <li>
          Priority = risk + off-balance fraction (|move| / active slots). States: critical at risk ≥ 0.5 or
          off-balance ≥ 50%; warning at risk ≥ 0.05 or off-balance ≥ 25%.
        </li>
        <li>
          v8 risk model: calibrated probability that a currently working station becomes empty or full at any
          time in the horizon; already empty/full stations are listed separately and never counted as new
          failures. Estimated outage is failed minutes in the next 4 hours.
        </li>
        {replay ? <li>Replay view: the numbers are recorded predictions, not a live recomputation.</li> : null}
      </ul>
    </section>
  )
}
