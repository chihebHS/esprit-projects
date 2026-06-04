const API_BASE = import.meta.env.VITE_API_BASE ?? 'http://127.0.0.1:8000'

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, options)
  if (!res.ok) {
    const body = await res.text()
    throw new Error(body || `Request failed: ${res.status}`)
  }

  if (res.status === 204) {
    return null
  }

  return res.json()
}

export const api = {
  base: API_BASE,
  health: () => request('/health'),
  startStream: (params = {}) => {
    const search = new URLSearchParams()
    if (params.rows_per_second) search.set('rows_per_second', String(params.rows_per_second))
    if (params.max_rows) search.set('max_rows', String(params.max_rows))
    if (typeof params.loop === 'boolean') search.set('loop', String(params.loop))
    return request(`/api/stream/start?${search.toString()}`, { method: 'POST' })
  },
  stopStream: () => request('/api/stream/stop', { method: 'POST' }),
  status: () => request('/api/stream/status'),
  metrics: (limit = 120) => request(`/api/stream/metrics?limit=${limit}`),
  anomalies: () => request('/api/anomalies'),
  anomaly: (id) => request(`/api/anomalies/${encodeURIComponent(id)}`),
  dailyReports: () => request('/api/daily-reports'),
  dailyReport: (id) => request(`/api/daily-reports/${encodeURIComponent(id)}`),
  streamEventsUrl: () => `${API_BASE}/api/stream/events`,
}
