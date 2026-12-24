import { useEffect, useRef } from 'react'
import L from 'leaflet'
import 'leaflet/dist/leaflet.css'
import { STATE_COLORS, STATE_LABELS, RECOMMENDATION_LABELS } from '../api.js'
import boroughs from '../nyc_boroughs.json'

const NYC = [40.73, -73.95]

export default function StationMap({ stations, selectedId, onSelect, height = '100%' }) {
  const containerRef = useRef(null)
  const mapRef = useRef(null)
  const layerRef = useRef(null)
  const selectRef = useRef(onSelect)
  selectRef.current = onSelect

  useEffect(() => {
    if (mapRef.current) return undefined
    const map = L.map(containerRef.current, { preferCanvas: true, zoomControl: true }).setView(NYC, 12)
    const tileUrl = import.meta.env.VITE_BASEMAP_URL
    if (tileUrl) {
      L.tileLayer(tileUrl, {
        maxZoom: 19,
        attribution: '&copy; OpenStreetMap contributors',
      }).addTo(map)
    } else {
      // Locally bundled NYC borough boundaries: no tile-provider API keys,
      // watermarks or volunteer-server blocking on the public demo.
      L.geoJSON(boroughs, {
        interactive: false,
        style: {
          color: '#94a3b8',
          weight: 1,
          fillColor: '#f8fafc',
          fillOpacity: 1,
        },
      }).addTo(map)
      map.attributionControl.addAttribution('Borough boundaries &copy; NYC Open Data')
    }
    layerRef.current = L.layerGroup().addTo(map)
    mapRef.current = map
    return () => {
      map.remove()
      mapRef.current = null
      layerRef.current = null
    }
  }, [])

  useEffect(() => {
    const map = mapRef.current
    const layer = layerRef.current
    if (!map || !layer) return
    layer.clearLayers()
    const renderer = L.canvas({ padding: 0.5 })
    let selectedPoint = null
    for (const station of stations || []) {
      if (station.latitude == null || station.longitude == null) continue
      const selected = station.station_id === selectedId
      const state = station.state || 'unknown'
      const marker = L.circleMarker([station.latitude, station.longitude], {
        renderer,
        radius: selected ? 8 : state === 'critical' ? 6 : 4.5,
        color: selected ? '#111111' : '#ffffff',
        weight: selected ? 2 : 1,
        fillColor: STATE_COLORS[state] || STATE_COLORS.unknown,
        fillOpacity: 0.9,
      })
      const tooltip = [
        station.name || station.station_id.slice(0, 10),
        `${station.current_bikes ?? '—'} bikes · ${station.current_docks ?? '—'} docks`,
      ]
      if (station.recommendation) tooltip.push(RECOMMENDATION_LABELS[station.recommendation] || station.recommendation)
      marker.bindTooltip(tooltip.join('<br/>'), { direction: 'top', sticky: true })
      marker.on('click', () => selectRef.current(station.station_id))
      marker.addTo(layer)
      if (selected) selectedPoint = [station.latitude, station.longitude]
    }
    if (selectedPoint) map.panTo(selectedPoint, { animate: false })
  }, [stations, selectedId])

  return (
    <div className="map-wrap" style={{ height }}>
      <div ref={containerRef} className="map-canvas" />
      <div className="legend" aria-label="Station state legend">
        {Object.entries(STATE_LABELS).map(([key, label]) => (
          <span key={key} className="legend-item">
            <i style={{ background: STATE_COLORS[key] }} />
            {label}
          </span>
        ))}
      </div>
    </div>
  )
}
