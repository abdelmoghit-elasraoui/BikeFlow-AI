import { useCallback, useEffect, useMemo, useState } from 'react'
import { api, formatLocal, formatUtc, getStoredAuth, setStoredAuth } from './api.js'
import StationMap from './components/StationMap.jsx'
import QueuePanel from './components/QueuePanel.jsx'
import StationDetail from './components/StationDetail.jsx'

const REFRESH_MS = 60000

export default function App() {
  const initial = new URLSearchParams(window.location.search)
  const [mode, setMode] = useState(initial.get('mode') === 'replay' ? 'replay' : 'live')
  const [horizon, setHorizon] = useState(initial.get('horizon') === '60' ? 60 : 30)
  const [health, setHealth] = useState(null)
  const [freshness, setFreshness] = useState(null)
  const [liveMap, setLiveMap] = useState(null)
  const [replayMoments, setReplayMoments] = useState([])
  const [replayPoll, setReplayPoll] = useState(() => new URLSearchParams(window.location.search).get('poll') || null)
  const [replayData, setReplayData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [selectedId, setSelectedId] = useState(
    () => new URLSearchParams(window.location.search).get('station') || null,
  )
  const [detail, setDetail] = useState(null)
  const [history, setHistory] = useState(null)
  const [lastUpdated, setLastUpdated] = useState(null)
  const [tick, setTick] = useState(0)
  const [auth, setAuth] = useState(() => getStoredAuth())
  const [authRequired, setAuthRequired] = useState(null)
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [authError, setAuthError] = useState(null)
  const [loggingIn, setLoggingIn] = useState(false)

  const signOut = useCallback((message = null) => {
    setStoredAuth(null)
    setAuth(null)
    setLiveMap(null)
    setReplayData(null)
    setDetail(null)
    setHistory(null)
    setAuthError(message)
  }, [])

  useEffect(() => {
    let active = true
    api
      .health()
      .then((payload) => {
        if (active) setAuthRequired(Boolean(payload.auth_enabled))
      })
      .catch(() => {
        if (active) setAuthRequired(true)
      })
    return () => {
      active = false
    }
  }, [])

  async function handleLogin(event) {
    event.preventDefault()
    setLoggingIn(true)
    setAuthError(null)
    try {
      const response = await api.login(username, password)
      const nextAuth = {
        token: response.access_token,
        username: response.username,
        role: response.role,
        expiresAt: Date.now() + (response.expires_in || 3600) * 1000,
      }
      setStoredAuth(nextAuth)
      setAuth(nextAuth)
      setPassword('')
      setTick((value) => value + 1)
    } catch (err) {
      setAuthError(err.message || 'Login failed')
    } finally {
      setLoggingIn(false)
    }
  }

  // Live fetch and replay fetch share one effect; tick is the manual/auto refresh.
  useEffect(() => {
    let active = true
    async function run() {
      if (authRequired === null) return
      if (authRequired && !auth?.token) {
        setLoading(false)
        return
      }
      if ((mode === 'live' && !liveMap) || (mode === 'replay' && !replayData)) setLoading(true)
      try {
        if (mode === 'live') {
          const healthData = await api.health()
          if (!active) return
          setHealth(healthData)
          if (!healthData.has_snapshot) {
            setError('No collected snapshots are available yet. The collector has not archived a poll.')
            setLiveMap(null)
            setFreshness(null)
            return
          }
          const [fresh, map] = await Promise.all([api.freshness(), api.map(horizon)])
          if (!active) return
          setFreshness(fresh)
          setLiveMap(map)
          setError(null)
          setLastUpdated(new Date())
        } else {
          const { moments = [] } = await api.replayMoments()
          if (!active) return
          setReplayMoments(moments)
          if (moments.length === 0) {
            setError('No recorded replay moments yet. Open the live view first so predictions are logged.')
            setReplayData(null)
            return
          }
          // Prefer a recorded moment that actually covers the selected horizon
          // (a moment can carry a single stray prediction for the other one).
          const withHorizon = moments.filter(
            (moment) => ((moment.by_horizon || {})[String(horizon)] || 0) >= 50,
          )
          const pool = withHorizon.length ? withHorizon : moments
          const chosen =
            replayPoll && pool.some((moment) => moment.poll_id === replayPoll)
              ? replayPoll
              : pool[0].poll_id
          if (chosen !== replayPoll) setReplayPoll(chosen)
          const [r30, r60] = await Promise.all([api.replay(chosen, 30), api.replay(chosen, 60)])
          if (!active) return
          setReplayData({ 30: r30, 60: r60 })
          setError(null)
          setLastUpdated(new Date())
        }
      } catch (err) {
        if (active) {
          if (err.status === 401 || err.status === 403) {
            signOut('Your session expired or access was denied. Please sign in again.')
          } else {
            setError(err.message || String(err))
          }
        }
      } finally {
        if (active) setLoading(false)
      }
    }
    run()
    return () => {
      active = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, horizon, replayPoll, tick, auth, authRequired])

  useEffect(() => {
    if (mode !== 'live' || authRequired === null || (authRequired && !auth?.token)) return undefined
    const timer = setInterval(() => setTick((value) => value + 1), REFRESH_MS)
    return () => clearInterval(timer)
  }, [mode, auth, authRequired])

  useEffect(() => {
    if (authRequired === null || (authRequired && !auth?.token) || !selectedId) {
      setDetail(null)
      setHistory(null)
      return undefined
    }
    let active = true
    async function load() {
      try {
        if (mode === 'live') {
          const [stationDetail, stationHistory] = await Promise.all([
            api.station(selectedId),
            api.history(selectedId, { minutes: 60 }),
          ])
          if (!active) return
          setDetail(stationDetail)
          setHistory(stationHistory)
        } else {
          if (!replayData || !replayPoll) return
          const row30 = replayData[30]?.stations?.find((row) => row.station_id === selectedId)
          const row60 = replayData[60]?.stations?.find((row) => row.station_id === selectedId)
          const base = row30 || row60
          if (!base) {
            setDetail(null)
            setHistory(null)
            return
          }
          const view = {
            station: {
              station_id: base.station_id,
              name: base.name,
              latitude: base.latitude,
              longitude: base.longitude,
              capacity: base.capacity,
              bikes: base.current_bikes,
              docks: base.current_docks,
            },
            forecasts: { 30: row30 || null, 60: row60 || null },
            model_version: replayData[horizon]?.model_version,
          }
          const stationHistory = await api
            .history(selectedId, { minutes: 60, pollId: replayPoll })
            .catch(() => null)
          if (!active) return
          setDetail(view)
          setHistory(stationHistory)
        }
      } catch {
        if (active) {
          setDetail(null)
          setHistory(null)
        }
      }
    }
    load()
    return () => {
      active = false
    }
  }, [selectedId, mode, horizon, replayPoll, replayData, tick, auth, authRequired])

  const currentMap = mode === 'live' ? liveMap : replayData ? replayData[horizon] : null
  const stations = currentMap?.stations || []
  const snapshot = currentMap?.snapshot || freshness || null
  const modelVersion = currentMap?.model_version || health?.model_version
  const stale = mode === 'live' && Boolean(freshness?.stale)
  const fallback = Boolean(currentMap?.model_fallback || health?.model_fallback)
  const replayTarget = useMemo(
    () =>
      mode === 'replay' && currentMap
        ? { issued_at: currentMap.issued_at, target_window_utc: currentMap.target_window_utc }
        : null,
    [mode, currentMap],
  )
  const handleSelect = useCallback((stationId) => setSelectedId(stationId), [])

  useEffect(() => {
    const url = new URL(window.location.href)
    if (selectedId) url.searchParams.set('station', selectedId)
    else url.searchParams.delete('station')
    if (mode === 'replay') url.searchParams.set('mode', 'replay')
    else url.searchParams.delete('mode')
    url.searchParams.set('horizon', String(horizon))
    if (replayPoll) url.searchParams.set('poll', replayPoll)
    else url.searchParams.delete('poll')
    window.history.replaceState(null, '', url)
  }, [selectedId, mode, horizon, replayPoll])

  if (authRequired === null) {
    return (
      <div className="app">
        <div className="placeholder">Checking sign-in configuration…</div>
      </div>
    )
  }

  if (authRequired && !auth?.token) {
    return (
      <div className="app">
        <header className="app-header">
          <div className="brand">
            <h1>BikeFlow AI</h1>
            <p>Citi Bike NYC · short-horizon rebalancing</p>
          </div>
          <div className="header-badges">
            <span className="badge">Sign in required</span>
          </div>
        </header>
        <main className="login-panel">
          <form className="login-card" onSubmit={handleLogin}>
            <h2>Operator sign in</h2>
            <p className="muted">Use the operator or admin account configured on the API host.</p>
            {authError ? (
              <div className="banner banner-error login-error" role="alert">
                {authError}
              </div>
            ) : null}
            <label>
              Username
              <input
                type="text"
                autoComplete="username"
                value={username}
                onChange={(event) => setUsername(event.target.value)}
                required
              />
            </label>
            <label>
              Password
              <input
                type="password"
                autoComplete="current-password"
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                required
              />
            </label>
            <button type="submit" className="login-submit" disabled={loggingIn}>
              {loggingIn ? 'Signing in…' : 'Sign in'}
            </button>
          </form>
        </main>
      </div>
    )
  }

  return (
    <div className="app">
      <header className="app-header">
        <div className="brand">
          <h1>BikeFlow AI</h1>
          <p>Citi Bike NYC · short-horizon rebalancing</p>
        </div>
        <div className="header-badges">
          <span className={`badge mode-${mode}`}>{mode === 'replay' ? 'RECORDED REPLAY' : 'LIVE'}</span>
          <span className="badge">Model {modelVersion || '…'}</span>
          {snapshot ? <span className="badge">Snapshot {formatUtc(snapshot.retrieved_at)}</span> : null}
          {freshness && mode === 'live' ? (
            <span className={`badge${freshness.stale ? ' badge-warn' : ''}`}>
              Age {Math.round(freshness.age_seconds)} s
            </span>
          ) : null}
          {auth?.username ? (
            <span className="badge user-badge">
              {auth.username} · {auth.role}
            </span>
          ) : null}
          {authRequired ? (
            <button type="button" className="logout-button" onClick={() => signOut()}>
              Sign out
            </button>
          ) : null}
        </div>
      </header>

      <div className="controls">
        <div className="segmented" role="group" aria-label="Forecast horizon">
          <button type="button" className={horizon === 30 ? 'active' : ''} onClick={() => setHorizon(30)}>
            30 min
          </button>
          <button type="button" className={horizon === 60 ? 'active' : ''} onClick={() => setHorizon(60)}>
            60 min
          </button>
        </div>
        <div className="segmented" role="group" aria-label="View mode">
          <button type="button" className={mode === 'live' ? 'active' : ''} onClick={() => setMode('live')}>
            Live
          </button>
          <button type="button" className={mode === 'replay' ? 'active' : ''} onClick={() => setMode('replay')}>
            Replay
          </button>
        </div>
        <button type="button" className="refresh" onClick={() => setTick((value) => value + 1)}>
          Refresh
        </button>
        {mode === 'replay' && replayMoments.length ? (
          <label className="moment-picker">
            Recorded moment{' '}
            <select value={replayPoll || ''} onChange={(event) => setReplayPoll(event.target.value)}>
              {replayMoments.map((moment) => (
                <option key={moment.poll_id} value={moment.poll_id}>
                  {formatLocal(moment.retrieved_at)} · {moment.predictions} predictions ·{' '}
                  {(moment.horizons || []).join('/')}m · {moment.model_version}
                </option>
              ))}
            </select>
          </label>
        ) : null}
        {lastUpdated ? <span className="muted updated">fetched {formatUtc(lastUpdated.toISOString())}</span> : null}
      </div>

      {error ? (
        <div className="banner banner-error" role="alert">
          <strong>Unavailable:</strong> {error}
          <button type="button" className="banner-action" onClick={() => setTick((value) => value + 1)}>
            Retry
          </button>
        </div>
      ) : null}
      {mode === 'replay' && currentMap ? (
        <div className="banner banner-replay" role="status">
          <strong>Recorded replay</strong> — snapshot {formatUtc(snapshot?.retrieved_at)} · predictions issued{' '}
          {formatUtc(replayTarget?.issued_at)} · target {formatUtc(replayTarget?.target_window_utc)}. Not live data.
        </div>
      ) : null}
      {stale ? (
        <div className="banner banner-stale" role="status">
          <strong>Stale snapshot</strong> — the newest poll is {Math.round(freshness?.age_seconds || 0)} s old. Forecasts
          may be outdated.
        </div>
      ) : null}
      {fallback ? (
        <div className="banner banner-fallback" role="status">
          <strong>Fallback model</strong> — the historical baseline is serving at least one flow because its booster is
          unavailable.
        </div>
      ) : null}

      <main className="layout">
        <section className="map-column" aria-label="Station map">
          {!currentMap && loading ? (
            <div className="placeholder">Loading station map…</div>
          ) : !currentMap && !loading ? (
            <div className="placeholder">No snapshot data available. Check the banner above and retry.</div>
          ) : (
            <StationMap stations={stations} selectedId={selectedId} onSelect={handleSelect} />
          )}
        </section>
        <div className="side-column">
          <StationDetail
            detail={detail}
            history={history}
            replay={mode === 'replay'}
            activeHorizon={horizon}
          />
          <QueuePanel stations={stations} selectedId={selectedId} onSelect={handleSelect} horizon={horizon} />
        </div>
      </main>
    </div>
  )
}
