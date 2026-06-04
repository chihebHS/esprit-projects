// ============================================================================
// App.jsx - QoS Buddy Dashboard
// Features: Real-time monitoring, AI forecasting, anomaly detection, daily reports
// Dark mode support via Tailwind CSS
// Last updated: Integrated forecasting with daily reports
// ============================================================================

import { useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  Bell,
  FileCheck,
  Gauge,
  ListChecks,
  Moon,
  Search,
  Settings,
  Signal,
  Sun,
  Target,
  Text,
  TrendingUp,
  Users,
  X,
  Zap,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import MetricCard from './components/MetricCard'
import SeverityPill from './components/SeverityPill'
import { useTheme } from './context/ThemeContext'
import { api } from './lib/api'
import { cn } from './lib/utils'
import logo from './assets/logo.png'

// ============================================================================
// CONSTANTS AND UTILITIES
// ============================================================================

const DEFAULT_SLA_THRESHOLDS = {
  latency_ms: 120,
  jitter_ms: 30,
  throughput_mbps: 25,
  packet_loss_rate: 0.8,
  error_rate: 0.6,
  signal_strength_dbm: -95,
}

const PREFERRED_NETWORK_ORDER = ['2G', '3G', '4G', '5G']
const FORECAST_API_URL = 'http://localhost:8000'
const HORIZON_STEP_SEC = 60

const METRIC_LABELS = {
  latency_ms: 'Latency',
  throughput_mbps: 'Throughput',
  jitter_ms: 'Jitter',
  packet_loss_rate: 'Packet Loss',
  error_rate: 'Error Rate',
  signal_strength_dbm: 'Signal Strength',
}

// Format number to fixed decimal places
function fmt(value, digits = 2) {
  const n = Number(value)
  if (Number.isNaN(n)) return '0'
  return n.toFixed(digits)
}

// Determine root cause of anomaly based on metric thresholds
function getRootCause(anomaly, thresholds) {
  if (!anomaly?.payload) return { metric: 'N/A', explanation: 'No anomaly payload available yet.' }
  const t = thresholds || DEFAULT_SLA_THRESHOLDS
  const p = anomaly.payload
  const candidates = [
    { key: 'latency_ms', value: p.latency_ms ?? 0, score: (p.latency_ms ?? 0) / t.latency_ms, note: 'Latency is above SLA expectation.' },
    { key: 'jitter_ms', value: p.jitter_ms ?? 0, score: (p.jitter_ms ?? 0) / t.jitter_ms, note: 'Jitter volatility increased.' },
    { key: 'packet_loss_rate', value: p.packet_loss_rate ?? 0, score: (p.packet_loss_rate ?? 0) / t.packet_loss_rate, note: 'Packet loss spikes correlate with anomaly.' },
    { key: 'error_rate', value: p.error_rate ?? 0, score: (p.error_rate ?? 0) / t.error_rate, note: 'Error rate exceeded expected baseline.' },
    { key: 'throughput_mbps', value: p.throughput_mbps ?? 0, score: p.throughput_mbps ? t.throughput_mbps / Math.max(1, p.throughput_mbps) : 0, note: 'Throughput degradation likely contributes to QoS drop.' },
  ]
  candidates.sort((a, b) => b.score - a.score)
  return { metric: candidates[0].key, explanation: `${candidates[0].note} Current value: ${fmt(candidates[0].value, 3)}.` }
}

// Get color for signal strength indicator
function getSignalColor(v) {
  if (v >= -75) return '#4ADE80'
  if (v >= -90) return '#FACC15'
  return '#F87171'
}

// Convert timestamp to epoch seconds
function toEpochSeconds(t) {
  if (t == null || t === '') return null
  const raw = typeof t === 'string' ? t.trim().replace(' ', 'T') : t
  const ms = new Date(raw).getTime()
  return Number.isNaN(ms) ? null : Math.floor(ms / 1000)
}

// Format timestamp to HH:MM:SS format
function formatTimeOnly(ts) {
  if (ts == null || ts === '') return ''
  const d = ts instanceof Date ? ts : new Date(typeof ts === 'string' ? ts.trim().replace(' ', 'T') : ts)
  if (Number.isNaN(d.getTime())) return String(ts)
  return d.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false })
}

// ============================================================================
// QOS BUDDY LOGO COMPONENT
// ============================================================================

function QoSBuddyIcon({ size = 32, className = '' }) {
  return (
    <img
      src={logo}
      width={size}
      height={size}
      className={className}
      alt="QoSBuddy Logo"
      style={{ objectFit: 'contain' }}
    />
  )
}

// ============================================================================
// FORECAST HOOK - MANAGES FORECAST STREAM AND PREDICTIONS
// ============================================================================

function useForecast(network, isMonitoring) {
  const [forecastRunning, setForecastRunning] = useState(false)
  const [predictions, setPredictions] = useState(null)
  const [forecastTimestamps, setForecastTimestamps] = useState([])
  const [forecastAnomalies, setForecastAnomalies] = useState([])
  const pollRef = useRef(null)
  const sourceRef = useRef(null)

  // Check forecast service status
  async function checkStatus() {
    try {
      const res = await fetch(`${FORECAST_API_URL}/api/forecast-stream/status`)
      const data = await res.json()
      setForecastRunning(data.running)
    } catch {
      // Silent failure on status check
    }
  }

  // Fetch latest predictions for specific network
  async function fetchPrediction(net) {
    try {
      const res = await fetch(`${FORECAST_API_URL}/api/forecast-stream/latest-prediction/${net}`)
      if (!res.ok) return
      const data = await res.json()
      
      const toNumArr = (arr) =>
        (Array.isArray(arr) ? arr : []).map((v) => {
          const n = typeof v === 'number' ? v : Number(v)
          return Number.isFinite(n) ? n : null
        })
      
      if (data.predictions) {
        setPredictions({
          latency_ms: toNumArr(data.predictions.latency_ms),
          throughput_mbps: toNumArr(data.predictions.throughput_mbps),
          jitter_ms: toNumArr(data.predictions.jitter_ms),
          packet_loss_rate: toNumArr(data.predictions.packet_loss_rate),
        })
      }
      setForecastTimestamps(Array.isArray(data.timestamps) ? data.timestamps : [])
    } catch (e) {
      console.error('[Forecast] fetchPrediction error:', e)
    }
  }

  // SSE connection for forecast anomaly events
  useEffect(() => {
    if (!isMonitoring) return
    if (sourceRef.current) return
    
    const source = new EventSource(`${FORECAST_API_URL}/api/forecast-stream/events`)
    sourceRef.current = source
    
    source.onmessage = (e) => {
      try {
        const ev = JSON.parse(e.data)
        if (ev.type === 'forecast_anomaly') {
          setForecastAnomalies((prev) => [
            { 
              ...ev, 
              forecastIndex: ev.forecastIndex || 1
            },
            ...prev
          ].slice(0, 300))
          
          console.log('[Forecast] Anomaly event:', {
            network: ev.network,
            forecastIndex: ev.forecastIndex,
            timestamp: ev.timestamp,
            severity: ev.severity_score,
            metric: ev.metric
          })
        }
      } catch {
        // Silent failure on event parsing
      }
    }
    
    source.onerror = () => {
      // Error handling for SSE
    }
    
    return () => {
      if (sourceRef.current) {
        sourceRef.current.close()
        sourceRef.current = null
      }
    }
  }, [isMonitoring])

  // Poll for predictions at regular intervals
  useEffect(() => {
    if (!isMonitoring) return
    
    checkStatus()
    fetchPrediction(network)
    pollRef.current = setInterval(() => fetchPrediction(network), 4000)
    
    return () => {
      clearInterval(pollRef.current)
    }
  }, [network, isMonitoring])

  // Start forecast stream
  async function startForecast() {
    try {
      await fetch(`${FORECAST_API_URL}/api/forecast-stream/start`, { method: 'POST' })
      await new Promise(r => setTimeout(r, 500))
      await checkStatus()
    } catch {
      // Silent failure
    }
  }

  // Stop forecast stream
  async function stopForecast() {
    try {
      await fetch(`${FORECAST_API_URL}/api/forecast-stream/stop`, { method: 'POST' })
      await new Promise(r => setTimeout(r, 500))
      await checkStatus()
    } catch {
      // Silent failure
    }
  }

  return { 
    forecastRunning, 
    predictions, 
    forecastTimestamps, 
    forecastAnomalies, 
    startForecast, 
    stopForecast 
  }
}

// ============================================================================
// CHART RENDERING COMPONENTS
// ============================================================================

function SeriesDot(props) {
  const { cx, cy, payload, stroke } = props
  if (!Number.isFinite(cx) || !Number.isFinite(cy)) return null
  if (payload?.isPredictedAnomaly) return null
  const fill = stroke || '#3B82F6'
  const r = payload?.isForecast ? 2.5 : 2
  return <circle cx={cx} cy={cy} r={r} fill={fill} stroke="#FFFFFF" strokeWidth={0.5} opacity={payload?.isForecast ? 0.9 : 0.85} />
}

function PredictedAnomalyMarker(props) {
  const { cx, cy, payload, stroke } = props
  if (!Number.isFinite(cx) || !Number.isFinite(cy) || !payload?.isPredictedAnomaly) return null
  const fill = stroke || '#2563EB'
  const s = 7
  return (
    <g className="recharts-layer">
      <line x1={cx} y1={cy - 14} x2={cx} y2={cy + 14} stroke="#DC2626" strokeWidth={1.5} strokeDasharray="3 2" opacity={0.85} />
      <path d={`M${cx},${cy - s} L${cx + s},${cy} L${cx},${cy + s} L${cx - s},${cy} Z`} fill="#FEE2E2" stroke="#DC2626" strokeWidth={2} />
      <circle cx={cx} cy={cy} r={2.5} fill={fill} />
    </g>
  )
}

function CombinedDot(props) {
  if (props.payload?.isPredictedAnomaly) return <PredictedAnomalyMarker {...props} />
  return <SeriesDot {...props} />
}

function ForecastTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null
  const row = payload[0]?.payload
  const displayLabel = row?.label ?? (label != null && !Number.isNaN(Number(label)) ? `Step ${label}` : label)
  
  return (
    <div className="bg-white dark:bg-gray-800 border border-gray-200 dark:border-gray-700 rounded-xl p-3 text-xs shadow-xl">
      <div className="text-gray-400 dark:text-gray-500 mb-2 font-mono">{displayLabel ?? ''}</div>
      {payload.map((entry) => {
        if (entry.value === null || entry.value === undefined) return null
        const isForecast = Boolean(row?.isForecast)
        const isCI = entry.name?.includes('CI') || entry.name?.includes('conf')
        if (isCI) return null
        
        return (
          <div key={entry.name} className="flex items-center gap-2 mb-1">
            <span className="w-2 h-2 rounded-full inline-block" style={{ background: entry.color }} />
            <span className="text-gray-500 dark:text-gray-400">{entry.name}:</span>
            <span className={cn('font-bold', isForecast ? 'text-blue-600 dark:text-blue-400' : 'text-gray-900 dark:text-gray-100')}>
              {Number(entry.value).toFixed(2)}
            </span>
            {isForecast && <span className="text-[10px] text-blue-700 dark:text-blue-300 font-mono font-semibold">PRED</span>}
          </div>
        )
      })}
      {payload[0]?.payload?.isPredictedAnomaly && (
        <div className="mt-2 pt-2 border-t border-gray-100 dark:border-gray-700 flex items-center gap-1 text-red-600 dark:text-red-400 font-bold">
          <AlertTriangle className="w-3 h-3 shrink-0" /> Predicted anomaly
        </div>
      )}
    </div>
  )
}

// Build merged chart data combining actual and forecasted values
function buildMergedData(metrics, predictions, forecastAnomalies, forecastNetwork, forecastTimestamps, currentTime, windowSize = 30) {
  if (!metrics || metrics.length === 0) return []
  
  const actual = metrics.slice(-windowSize)
  const lastActual = actual[actual.length - 1]
  
  // Create data points from actual metrics
  const actualPoints = actual.map((m, i) => ({
    chartIndex: i,
    label: formatTimeOnly(m.timestamp) || String(i),
    timestamp: m.timestamp,
    latency_ms: m.latency_ms,
    throughput_mbps: m.throughput_mbps,
    jitter_ms: m.jitter_ms,
    packet_loss_rate: m.packet_loss_rate,
    latency_combined: m.latency_ms,
    throughput_combined: m.throughput_mbps,
    jitter_combined: m.jitter_ms,
    packet_loss_combined: m.packet_loss_rate,
    isForecast: false,
    isStitch: false,
    forecastSubIndex: null,
    isPredictedAnomaly: false,
  }))
  
  if (!predictions) return actualPoints
  
  const fcstLatency = predictions.latency_ms || []
  const fcstThroughput = predictions.throughput_mbps || []
  const fcstJitter = predictions.jitter_ms || []
  const fcstLoss = predictions.packet_loss_rate || []
  
  const steps = Math.max(fcstLatency.length, fcstThroughput.length, fcstJitter.length, fcstLoss.length)
  if (steps === 0) return actualPoints
  
  const stitchLatency = lastActual?.latency_ms
  const stitchThroughput = lastActual?.throughput_mbps
  const stitchJitter = lastActual?.jitter_ms
  const stitchLoss = lastActual?.packet_loss_rate
  
  const seriesLatency = Number.isFinite(stitchLatency) ? [stitchLatency, ...fcstLatency] : [...fcstLatency]
  const seriesThroughput = Number.isFinite(stitchThroughput) ? [stitchThroughput, ...fcstThroughput] : [...fcstThroughput]
  const seriesJitter = Number.isFinite(stitchJitter) ? [stitchJitter, ...fcstJitter] : [...fcstJitter]
  const seriesLoss = Number.isFinite(stitchLoss) ? [stitchLoss, ...fcstLoss] : [...fcstLoss]
  
  const forecastLen = Math.max(seriesLatency.length, seriesThroughput.length, seriesJitter.length, seriesLoss.length)
  const offset = actualPoints.length
  const baseTime = toEpochSeconds(lastActual?.timestamp) ?? Math.floor(Date.now() / 1000)
  
  // Create forecast data points
  const forecastPoints = Array.from({ length: forecastLen }, (_, j) => {
    let ts
    if (j === 0) ts = lastActual?.timestamp
    else if (forecastTimestamps && forecastTimestamps[j - 1]) ts = forecastTimestamps[j - 1]
    else ts = new Date((baseTime + j * HORIZON_STEP_SEC) * 1000).toISOString()
    
    const latV = seriesLatency[j] ?? seriesLatency[seriesLatency.length - 1]
    const thrV = seriesThroughput[j] ?? seriesThroughput[seriesThroughput.length - 1]
    const jitV = seriesJitter[j] ?? seriesJitter[seriesJitter.length - 1]
    const lossV = seriesLoss[j] ?? seriesLoss[seriesLoss.length - 1]
    
    const isStitch = j === 0
    const horizonStep = j
    const anomalyEligible = !isStitch && horizonStep >= 1 && horizonStep <= 3
    
    const isPredictedAnomaly = anomalyEligible && forecastAnomalies.some((a) => {
      return (
        a.network === forecastNetwork &&
        a.forecastIndex === horizonStep &&
        horizonStep >= 1 && 
        horizonStep <= 3
      )
    })
    
    return {
      chartIndex: offset + j,
      label: j === 0 ? 'NOW' : `+${j * HORIZON_STEP_SEC}s`,
      timestamp: ts,
      latency_ms: null,
      throughput_mbps: null,
      jitter_ms: null,
      packet_loss_rate: null,
      latency_combined: latV,
      throughput_combined: thrV,
      jitter_combined: jitV,
      packet_loss_combined: lossV,
      isForecast: true,
      isStitch,
      forecastSubIndex: j,
      isPredictedAnomaly,
    }
  })
  
  return [...actualPoints, ...forecastPoints]
}

// Forecast engine chart component
function ForecastEngineChart({ mergedChartData, nowChartIndex, activeMetric, liveChartAnimationEnabled, liveChartAnimationDuration }) {
  const metricMap = {
    'Latency': { key: 'latency_combined', stroke: '#F59E0B', label: 'Latency (ms)' },
    'Throughput': { key: 'throughput_combined', stroke: '#2563EB', label: 'Throughput (Mbps)' },
    'Jitter': { key: 'jitter_combined', stroke: '#10B981', label: 'Jitter (ms)' },
    'Packet Loss': { key: 'packet_loss_combined', stroke: '#EF4444', label: 'Packet Loss (%)' },
  }
  const cfg = metricMap[activeMetric] || metricMap['Latency']
  const empty = !mergedChartData?.length

  return (
    <div className="h-[380px] w-full">
      {empty ? (
        <div className="h-full flex items-center justify-center text-sm text-gray-400 dark:text-gray-500 border border-dashed border-gray-200 dark:border-gray-700 rounded-xl">
          Start monitoring to see live forecast data
        </div>
      ) : (
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={mergedChartData} margin={{ top: 12, right: 16, left: 0, bottom: 40 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#F1F5F9" strokeOpacity={0.4} vertical={false} />
            <XAxis
              type="number"
              dataKey="chartIndex"
              domain={['dataMin', 'dataMax']}
              allowDecimals={false}
              tick={{ fill: '#94A3B8', fontSize: 10 }}
              angle={-20}
              textAnchor="end"
              height={50}
              interval="preserveStartEnd"
              tickFormatter={(v) => mergedChartData.find((d) => d.chartIndex === v)?.label ?? String(v)}
            />
            <YAxis tick={{ fill: '#94A3B8', fontSize: 10 }} width={36} axisLine={false} tickLine={false} />
            <Tooltip content={<ForecastTooltip />} />
            {nowChartIndex != null && (
              <ReferenceLine
                x={nowChartIndex}
                stroke="#EF4444"
                strokeDasharray="4 4"
                strokeWidth={1.5}
                label={{
                  value: 'NOW',
                  position: 'insideTopRight',
                  fill: '#FFFFFF',
                  fontSize: 10,
                  fontWeight: 700,
                  background: '#EF4444',
                  content: ({ viewBox }) => {
                    const { x, y } = viewBox
                    return (
                      <g>
                        <rect x={x - 4} y={y} width={36} height={18} rx={4} fill="#EF4444" />
                        <text x={x + 14} y={y + 13} textAnchor="middle" fill="white" fontSize={10} fontWeight={700}>NOW</text>
                      </g>
                    )
                  }
                }}
              />
            )}
            <Line
              type="monotone"
              dataKey={cfg.key}
              name={cfg.label}
              stroke={cfg.stroke}
              strokeWidth={2.5}
              dot={<CombinedDot stroke={cfg.stroke} />}
              activeDot={{ r: 5, stroke: '#FFFFFF', strokeWidth: 2 }}
              connectNulls
              isAnimationActive={liveChartAnimationEnabled}
              animationDuration={liveChartAnimationDuration}
            />
          </ComposedChart>
        </ResponsiveContainer>
      )}
    </div>
  )
}

// ============================================================================
// SLA STATUS COMPONENTS
// ============================================================================

function slaStatus(value, threshold, higherIsWorse) {
  if (value == null || threshold == null) return { ok: true, pct: 0, label: 'N/A' }
  const v = Number(value)
  const t = Number(threshold)
  if (!Number.isFinite(v) || !Number.isFinite(t) || t === 0) return { ok: true, pct: 0, label: 'OK' }
  const ok = higherIsWorse ? v <= t : v >= t
  const pct = Math.min(100, Math.round((higherIsWorse ? Math.min(1, t / Math.max(v, 1e-6)) : Math.min(1, v / t)) * 100))
  return { ok, pct, label: ok ? 'Within SLA' : 'SLA risk' }
}

function SLACard({ current, thresholds }) {
  const rows = [
    { k: 'latency_ms', label: 'Latency', unit: 'ms', tw: true, v: current?.latency_ms },
    { k: 'packet_loss_rate', label: 'Packet loss', unit: '%', tw: true, v: current?.packet_loss_rate },
    { k: 'throughput_mbps', label: 'Throughput', unit: 'Mbps', tw: false, v: current?.throughput_mbps },
    { k: 'jitter_ms', label: 'Jitter', unit: 'ms', tw: true, v: current?.jitter_ms },
  ]
  
  return (
    <div className="bg-white dark:bg-gray-900 border border-gray-100 dark:border-gray-800 rounded-2xl p-5 shadow-sm">
      <div className="flex items-center justify-between gap-2 mb-4">
        <div className="flex items-center gap-2">
          <div className="p-2 rounded-lg bg-blue-50 dark:bg-blue-900/30 text-blue-600 dark:text-blue-400">
            <FileCheck className="w-4 h-4" />
          </div>
          <div>
            <h3 className="text-sm font-semibold text-gray-900 dark:text-gray-100">Real-time SLA</h3>
            <p className="text-[10px] text-gray-400 dark:text-gray-500 uppercase tracking-wider">Live vs thresholds</p>
          </div>
        </div>
        <Target className="w-4 h-4 text-blue-400 dark:text-blue-500" />
      </div>
      <div className="space-y-3">
        {rows.map((r) => {
          const th = thresholds?.[r.k] ?? DEFAULT_SLA_THRESHOLDS[r.k]
          const st = slaStatus(r.v, th, r.tw)
          
          return (
            <div key={r.k} className="flex items-center justify-between gap-3 text-xs">
              <span className="text-gray-500 dark:text-gray-400 font-medium">{r.label}</span>
              <div className="flex items-center gap-2">
                <span className="font-mono tabular-nums text-gray-800 dark:text-gray-300">{fmt(r.v ?? 0, r.k.includes('rate') ? 3 : 2)} {r.unit}</span>
                <span className={cn('text-[10px] font-semibold px-2 py-0.5 rounded-full border',
                  st.ok ? 'border-emerald-200 dark:border-emerald-800 bg-emerald-50 dark:bg-emerald-900/40 text-emerald-700 dark:text-emerald-400' : 'border-red-200 dark:border-red-800 bg-red-50 dark:bg-red-900/40 text-red-700 dark:text-red-400'
                )}>{st.label}</span>
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}

// ============================================================================
// MAIN APPLICATION COMPONENT
// ============================================================================

export default function App() {
  const { theme, toggleTheme } = useTheme()
  
  // Tab navigation state
  const [activeTab, setActiveTab] = useState('monitoring')
  
  // Stream and data state
  const [isStreamOn, setIsStreamOn] = useState(false)
  const [isBusy, setIsBusy] = useState(false)
  const [metrics, setMetrics] = useState([])
  const [anomalies, setAnomalies] = useState([])
  const [dailyReports, setDailyReports] = useState([])
  
  // Filter and selection state
  const [selectedNetwork, setSelectedNetwork] = useState('All')
  const [anomalyQuery, setAnomalyQuery] = useState('')
  const [dailyQuery, setDailyQuery] = useState('')
  const [selectedAnomalyId, setSelectedAnomalyId] = useState(null)
  const [selectedAnomaly, setSelectedAnomaly] = useState(null)
  const [selectedDailyId, setSelectedDailyId] = useState(null)
  const [selectedDaily, setSelectedDaily] = useState(null)
  
  // UI state
  const [drawerMode, setDrawerMode] = useState(null)
  const [error, setError] = useState('')
  const [slaThresholds, setSlaThresholds] = useState(DEFAULT_SLA_THRESHOLDS)
  const [currentTime, setCurrentTime] = useState(new Date())
  const [activeMetric, setActiveMetric] = useState('Latency')
  const [searchQuery, setSearchQuery] = useState('')
  const [lockedNetwork, setLockedNetwork] = useState(null)
  const [predictedDrawerOpen, setPredictedDrawerOpen] = useState(false)

  // Update local clock every second
  useEffect(() => {
    const timer = setInterval(() => setCurrentTime(new Date()), 1000)
    return () => clearInterval(timer)
  }, [])

  // Apply dark mode class to document root
  useEffect(() => {
    if (theme === 'dark') {
      document.documentElement.classList.add('dark')
    } else {
      document.documentElement.classList.remove('dark')
    }
  }, [theme])

  // Determine active forecast network
  const forecastNetwork = useMemo(() => {
    return lockedNetwork || (selectedNetwork !== 'All'
      ? selectedNetwork
      : (metrics[metrics.length - 1]?.network_type || '5G'))
  }, [lockedNetwork, selectedNetwork, metrics])

  // Global search filter across all data
  const globalFilteredData = useMemo(() => {
    const q = searchQuery.trim().toLowerCase()
    if (!q) return { metrics, anomalies, dailyReports }
    
    const match = (obj) =>
      Object.values(obj || {}).some(v =>
        String(v).toLowerCase().includes(q)
      )
    
    return {
      metrics: metrics.filter(match),
      anomalies: anomalies.filter(match),
      dailyReports: dailyReports.filter(match)
    }
  }, [searchQuery, metrics, anomalies, dailyReports])

  // Initialize forecast hook
  const { forecastRunning, predictions, forecastTimestamps, forecastAnomalies, startForecast, stopForecast } =
    useForecast(forecastNetwork, isStreamOn)

  const eventSourceRef = useRef(null)

  // Select active anomaly for display
  const selectedAnomalyForRoot = useMemo(
    () => selectedAnomaly || anomalies.find((x) => x.id === selectedAnomalyId) || anomalies[0],
    [selectedAnomaly, anomalies, selectedAnomalyId],
  )

  // Build list of available networks
  const networkOptions = useMemo(() => {
    const networkSet = new Set()
    metrics.forEach((item) => item?.network_type && networkSet.add(item.network_type))
    anomalies.forEach((item) => item?.network_type && networkSet.add(item.network_type))
    dailyReports.forEach((item) => item?.network_type && networkSet.add(item.network_type))
    const knownNetworks = PREFERRED_NETWORK_ORDER.filter((n) => networkSet.has(n))
    const extraNetworks = [...networkSet].filter((n) => !PREFERRED_NETWORK_ORDER.includes(n)).sort()
    return ['All', ...knownNetworks, ...extraNetworks]
  }, [metrics, anomalies, dailyReports])

  // Filter metrics by selected network
  const selectedMetrics = useMemo(
    () =>
      selectedNetwork === 'All'
        ? globalFilteredData.metrics
        : globalFilteredData.metrics.filter((r) => r.network_type === selectedNetwork),
    [globalFilteredData.metrics, selectedNetwork],
  )

  // Transform forecast anomalies to unified format
  const selectedAnomalies = useMemo(() => {
  return forecastAnomalies.map((a) => ({
    id: a.id,                              // ← never use idx fallback
    network_type: a.network,
    event_timestamp: a.timestamp,
    severity_label: a.severity || 'unknown',
    ui_severity: a.severity || 'medium',
    metric: a.metric,
    severity_score: a.severity_score,
    reconstruction_error: a.reconstruction_error,
    threshold: a.threshold,
    forecastIndex: a.forecastIndex,
    report_preview: `${METRIC_LABELS[a.metric] || a.metric || 'Anomaly'} - score: ${a.severity_score?.toFixed(4)}`,
    unread: true,
  }))
}, [forecastAnomalies])

  // Filter anomalies by query
  const filteredAnomalies = useMemo(() => {
    const q = anomalyQuery.trim().toLowerCase()
    return selectedAnomalies.filter((item) => {
      if (!q) return true
      return [item.network_type, item.severity_label, item.event_timestamp, item.metric, item.id]
        .filter(Boolean).some((v) => String(v).toLowerCase().includes(q))
    })
  }, [selectedAnomalies, anomalyQuery])

  // Filter daily reports by selected network
  const selectedDailyReports = useMemo(
    () =>
      selectedNetwork === 'All'
        ? globalFilteredData.dailyReports
        : globalFilteredData.dailyReports.filter((r) => r.network_type === selectedNetwork),
    [globalFilteredData.dailyReports, selectedNetwork],
  )

  // Filter daily reports by query
  const filteredDailyReports = useMemo(() => {
    const q = dailyQuery.trim().toLowerCase()
    return selectedDailyReports.filter((item) => {
      if (!q) return true
      return [item.network_type, item.date, item.id].filter(Boolean).some((v) => String(v).toLowerCase().includes(q))
    })
  }, [selectedDailyReports, dailyQuery])

  // Get current metrics for active network
  const current = useMemo(() => {
    if (selectedNetwork !== 'All') {
      const rows = selectedMetrics
      return rows[rows.length - 1]
    }
    const rows = metrics.filter((m) => m.network_type === forecastNetwork)
    return rows[rows.length - 1] ?? metrics[metrics.length - 1]
  }, [selectedNetwork, selectedMetrics, metrics, forecastNetwork])

  // Calculate root cause of primary anomaly
  const rootCause = useMemo(() => getRootCause(selectedAnomalyForRoot, slaThresholds), [selectedAnomalyForRoot, slaThresholds])
  
  // Count unread items
  const unreadAnomalyCount = selectedAnomalies.filter((a) => a.unread).length
  const unreadDailyCount = selectedDailyReports.filter((d) => d.unread).length
  
  // Chart animation settings
  const liveChartAnimationEnabled = !isStreamOn
  const liveChartAnimationDuration = isStreamOn ? 0 : 350

  // Get metrics for active network for forecast chart
  const metricsForForecast = useMemo(
    () => selectedNetwork === 'All' ? metrics.filter((m) => m.network_type === forecastNetwork) : selectedMetrics,
    [metrics, selectedMetrics, selectedNetwork, forecastNetwork],
  )

  // Build merged chart data
  const mergedChartData = useMemo(
    () => buildMergedData(metricsForForecast, predictions, forecastAnomalies, forecastNetwork, forecastTimestamps, currentTime, 30),
    [metricsForForecast, predictions, forecastAnomalies, forecastNetwork, forecastTimestamps, currentTime],
  )

  // Find NOW marker position on chart
  const nowChartIndex = mergedChartData.find((d) => d.isForecast && d.isStitch)?.chartIndex

  // ========================================================================
  // API CALLS
  // ========================================================================

  async function refreshAll() {
    try {
      const [status, metricRows, anomalyRows, dailyRows] = await Promise.all([
        api.status(), 
        api.metrics(180), 
        api.anomalies(), 
        api.dailyReports(),
      ])
      
      setIsStreamOn(Boolean(status.running))
      setMetrics(metricRows || [])
      setAnomalies(anomalyRows || [])
      setDailyReports(dailyRows || [])
      
      if (status.sla_thresholds) setSlaThresholds(status.sla_thresholds)
      setError('')
    } catch (e) {
      setError(String(e.message || e))
    }
  }

  // Initial data load
  useEffect(() => {
    refreshAll()
  }, [])

  // Keep reports list in sync with backend-generated forecast reports
  useEffect(() => {
    const pollDailyReports = async () => {
      try {
        const rows = await api.dailyReports()
        setDailyReports(rows || [])

        // If a report is currently open, refresh its content too
        if (selectedDailyId) {
          try {
            const details = await api.dailyReport(selectedDailyId)
            setSelectedDaily(details)
          } catch {
            // keep current selected report if detail refresh fails
          }
        }
      } catch {
        // keep existing UI state on transient polling failures
      }
    }

    // Poll only while stream/forecast is active, or when user is on Reports tab
    if (!isStreamOn && !forecastRunning && activeTab !== 'daily') return

    pollDailyReports()
    const id = setInterval(pollDailyReports, 4000)
    return () => clearInterval(id)
  }, [isStreamOn, forecastRunning, activeTab, selectedDailyId])

  // Subscribe to server-sent events
  useEffect(() => {
    const source = new EventSource(api.streamEventsUrl())
    eventSourceRef.current = source
    
    source.onmessage = (message) => {
      try {
        const parsed = JSON.parse(message.data)
        
        // Handle telemetry events
        if (parsed.type === 'telemetry') {
          setMetrics((prev) => [...prev.slice(-239), parsed.payload])
          return
        }
        
        // Handle anomaly events
        if (parsed.type === 'anomaly') {
          setAnomalies((prev) => {
            const d = prev.filter((x) => x.id !== parsed.payload.id)
            return [{ ...parsed.payload, unread: true }, ...d]
          })
          return
        }
        
        // Handle daily report events
        if (parsed.type === 'daily_report') {
          setDailyReports((prev) => {
            const d = prev.filter((x) => x.id !== parsed.payload.id)
            return [{ ...parsed.payload, unread: true }, ...d]
          })
        }
      } catch {
        // Silent failure on event parsing
      }
    }
    
    source.onerror = () => {
      // Error handling for SSE
    }
    
    return () => source.close()
  }, [])

  // Start monitoring stream
  async function startStream() {
    setIsBusy(true)
    try {
      await api.startStream({ rows_per_second: 3, loop: true })
      await new Promise((r) => setTimeout(r, 500))
      await refreshAll()
      setIsStreamOn(true)
      setError('')
      
      try {
        await startForecast()
      } catch {
        // Forecast start is optional
      }
    } catch (e) {
      setError(String(e.message || e))
      setIsStreamOn(false)
    } finally {
      setIsBusy(false)
    }
  }

  // Stop monitoring stream
  async function stopStream() {
    setIsBusy(true)
    try {
      await api.stopStream()
      
      try {
        await stopForecast()
      } catch {
        // Forecast stop is optional
      }
      
      await new Promise((r) => setTimeout(r, 800))
      await refreshAll()
      setIsStreamOn(false)
      setError('')
    } catch (e) {
      setError(String(e.message || e))
      
      try {
        await refreshAll()
      } catch {
        // Silent failure on refresh
      }
    } finally {
      setIsBusy(false)
    }
  }

  
  async function openAnomaly(item) {
  setSelectedAnomalyId(item.id)
  setAnomalies((prev) => prev.map((x) => (x.id === item.id ? { ...x, unread: false } : x)))

  try {
    const detail = await api.anomaly(item.id)  // item.id is now always the real event_id
    setSelectedAnomaly(detail)
    setDrawerMode('anomaly')
  } catch (e) {
    console.error('Failed to load anomaly report:', item.id, e)
    setSelectedAnomaly({ 
      ...item, 
      content: 'Report is still being generated, try again in a moment.' 
    })
    setDrawerMode('anomaly')
  }
}
  // Open daily report detail view
  async function openDaily(item) {
    setSelectedDailyId(item.id)
    setDailyReports((prev) => prev.map((x) => (x.id === item.id ? { ...x, unread: false } : x)))
    
    try {
      const d = await api.dailyReport(item.id)
      setSelectedDaily(d)
      setDrawerMode('daily')
    } catch {
      setSelectedDaily({ ...item, content: 'No daily report content found.' })
      setDrawerMode('daily')
    }
  }

  // Limit anomalies display
  const topAnomalies = filteredAnomalies.slice(0, 80)
  const tooltipStyle = { backgroundColor: '#FFFFFF', border: '1px solid #E5E7EB', borderRadius: '12px', color: '#111827' }

  // Navigation items
  const navItems = [
    { id: 'forecasting', icon: TrendingUp, label: 'Forecasting' },
    { id: 'anomalies', icon: AlertTriangle, label: 'Anomalies' },
    { id: 'daily', icon: ListChecks, label: 'Reports' },
  ]

  const metricTabs = ['Latency', 'Throughput', 'Packet Loss', 'Jitter']

  // ========================================================================
  // RENDER
  // ========================================================================

  return (
    <div className="min-h-screen bg-[#F4F6FA] dark:bg-gray-950 text-gray-900 dark:text-gray-100 font-sans transition-colors duration-200">
      {/* Left Sidebar Navigation */}
      <aside className="fixed left-0 top-0 bottom-0 w-[220px] bg-white dark:bg-gray-900 border-r border-gray-100 dark:border-gray-800 hidden lg:flex flex-col z-50 shadow-sm">
        {/* Logo Section */}
        <div className="px-5 py-5 flex items-center gap-3 border-b border-gray-100 dark:border-gray-800">
          <QoSBuddyIcon size={40} />
          <div>
            <div className="flex items-baseline gap-0.5">
              <span className="text-[18px] font-bold text-gray-900 dark:text-white tracking-tight">QoS</span>
              <span className="text-[18px] font-bold text-blue-600 dark:text-blue-400 tracking-tight">Buddy</span>
            </div>
            <div className="text-[9px] text-gray-400 dark:text-gray-500 font-semibold uppercase tracking-[0.2em] leading-none mt-0.5">
              Network Intelligence
            </div>
          </div>
        </div>

        {/* Navigation Menu */}
        <nav className="flex-1 p-3 pt-4 space-y-1">
          {navItems.map((item) => {
            const isActive = activeTab === item.id || (item.id === 'forecasting' && activeTab === 'monitoring')
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id === 'forecasting' ? 'monitoring' : item.id)}
                className={cn(
                  'w-full flex items-center gap-3 px-4 py-2.5 rounded-xl text-sm font-medium transition-all',
                  isActive
                    ? 'bg-blue-600 dark:bg-blue-500 text-white shadow-md shadow-blue-200 dark:shadow-none'
                    : 'text-gray-500 dark:text-gray-400 hover:bg-gray-50 dark:hover:bg-gray-800 hover:text-gray-800 dark:hover:text-gray-200',
                )}
              >
                <item.icon className="w-4 h-4" />
                {item.label}
                {isActive && <span className="ml-auto w-1.5 h-1.5 bg-white rounded-full" />}
              </button>
            )
          })}
        </nav>

        {/* Stream Controls */}
        <div className="p-3 border-t border-gray-100 dark:border-gray-800">
          <div className="bg-gray-50 dark:bg-gray-800/50 rounded-xl p-3 border border-gray-100 dark:border-gray-700">
            <div className="flex items-center gap-2 mb-2.5">
              <div className={cn('w-2 h-2 rounded-full shrink-0', isStreamOn ? 'bg-green-500 animate-pulse' : 'bg-gray-300 dark:bg-gray-600')} />
              <span className="text-[11px] font-mono text-gray-500 dark:text-gray-400">{isStreamOn ? 'LIVE' : 'PAUSED'}</span>
            </div>
            <div className="flex gap-2">
              <button
                onClick={startStream}
                disabled={isBusy || isStreamOn}
                className="flex-1 py-1.5 rounded-lg text-xs font-semibold bg-emerald-500 text-white disabled:opacity-40 disabled:cursor-not-allowed hover:bg-emerald-600 transition-colors"
              >
                Start
              </button>
              <button
                onClick={stopStream}
                disabled={isBusy || !isStreamOn}
                className="flex-1 py-1.5 rounded-lg text-xs font-semibold bg-red-100 dark:bg-red-900/40 text-red-600 dark:text-red-400 disabled:opacity-40 disabled:cursor-not-allowed hover:bg-red-200 dark:hover:bg-red-800/60 transition-colors"
              >
                Stop
              </button>
            </div>
          </div>
        </div>

        {/* Settings Button */}
        <div className="p-3 border-t border-gray-100 dark:border-gray-800">
          <button className="w-full flex items-center gap-3 px-4 py-2.5 rounded-xl text-sm font-medium text-gray-400 dark:text-gray-500 hover:bg-gray-50 dark:hover:bg-gray-800 hover:text-gray-600 dark:hover:text-gray-300 transition-all">
            <Settings className="w-4 h-4" />
            Settings
          </button>
        </div>
      </aside>

      {/* Main Content Area */}
      <main className="lg:pl-[220px] min-h-screen">
        {/* Top Header */}
        <header className="h-[64px] bg-white dark:bg-gray-900 border-b border-gray-100 dark:border-gray-800 sticky top-0 z-40 flex items-center px-8 gap-6 shadow-sm">
          {/* Global Search */}
          <div className="flex-1 max-w-[480px]">
            <div className="relative">
              <Search className="w-4 h-4 text-gray-400 dark:text-gray-500 absolute left-3.5 top-1/2 -translate-y-1/2" />
              <input
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search metrics, nodes, or reports..."
                className="w-full bg-gray-50 dark:bg-gray-800 border border-gray-200 dark:border-gray-700 rounded-xl pl-10 pr-4 py-2.5 text-sm text-gray-700 dark:text-gray-300 placeholder:text-gray-400 dark:placeholder:text-gray-500 outline-none focus:border-blue-300 dark:focus:border-blue-600 focus:ring-2 focus:ring-blue-50 dark:focus:ring-blue-900/30 transition-all"
              />
            </div>
          </div>

          {/* Header Controls */}
          <div className="flex items-center gap-4 ml-auto">
            {/* Notifications Bell */}
            <div className="relative p-2 cursor-pointer group" onClick={() => setPredictedDrawerOpen(true)}>
              <Bell className="w-5 h-5 text-gray-400 dark:text-gray-500 group-hover:text-gray-600 dark:group-hover:text-gray-300 transition-colors" />
              {(forecastAnomalies.length > 0) && (
                <span className="absolute top-1.5 right-1.5 w-2 h-2 bg-red-500 rounded-full border-2 border-white dark:border-gray-900" />
              )}
            </div>

            {/* Theme Toggle */}
            <button
              onClick={toggleTheme}
              className="p-2 text-gray-400 dark:text-gray-500 hover:text-gray-600 dark:hover:text-gray-300 rounded-lg hover:bg-gray-50 dark:hover:bg-gray-800 transition-all"
            >
              {theme === 'dark' ? <Sun className="w-5 h-5" /> : <Moon className="w-5 h-5" />}
            </button>
          </div>
        </header>

        {/* Page Content */}
        <div className="p-8 space-y-6">
          {/* Error Banner */}
          {error && (
            <div className="border border-red-200 dark:border-red-800 bg-red-50 dark:bg-red-900/30 text-red-700 dark:text-red-400 p-3 rounded-xl text-sm">
              {error}
            </div>
          )}

          {/* FORECASTING TAB */}
          {activeTab === 'monitoring' && (
            <>
              {/* Network Filter Buttons */}
              <div className="flex flex-wrap gap-2 items-center">
                {networkOptions.map((network) => (
                  <button
                    key={network}
                    onClick={() => setSelectedNetwork(network)}
                    className={cn(
                      'px-3 py-1.5 rounded-full text-xs font-semibold border transition-all',
                      selectedNetwork === network
                        ? 'border-blue-500 dark:border-blue-400 bg-blue-50 dark:bg-blue-900/40 text-blue-700 dark:text-blue-300'
                        : 'border-gray-200 dark:border-gray-700 bg-white dark:bg-gray-900 text-gray-500 dark:text-gray-400 hover:text-gray-700 dark:hover:text-gray-200',
                    )}
                  >
                    {network}
                  </button>
                ))}

                {/* Forecast Status Indicator */}
                <div className="ml-auto flex items-center gap-2">
                  <div className={cn(
                    'flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-semibold border',
                    forecastRunning ? 'border-blue-200 dark:border-blue-800 bg-blue-50 dark:bg-blue-900/40 text-blue-600 dark:text-blue-400' : 'border-gray-200 dark:border-gray-700 text-gray-400 dark:text-gray-500',
                  )}>
                    <span className={cn('w-1.5 h-1.5 rounded-full', forecastRunning ? 'bg-blue-500 animate-pulse' : 'bg-gray-300 dark:bg-gray-600')} />
                    {forecastRunning ? 'FORECAST LIVE' : 'FORECAST OFF'}
                  </div>
                  <div className="text-xs text-gray-400 dark:text-gray-500 font-mono">
                    {formatTimeOnly(currentTime)}
                  </div>
                </div>
              </div>

              {/* Key Metrics Cards */}
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
                <MetricCard 
                  title="Latency" 
                  subtitle="Last sample - user plane RTT" 
                  value={Math.round(current?.latency_ms || 0)} 
                  unit="ms" 
                  icon={Activity} 
                  color="text-blue-600 dark:text-blue-400" 
                />
                <MetricCard 
                  title="Throughput" 
                  subtitle="Goodput at the observation point" 
                  value={Math.round(current?.throughput_mbps || 0)} 
                  unit="Mbps" 
                  icon={TrendingUp} 
                  color="text-blue-700 dark:text-blue-400" 
                />
                <MetricCard 
                  title="Packet loss" 
                  subtitle="Loss ratio on active bearer" 
                  value={fmt(current?.packet_loss_rate || 0, 2)} 
                  unit="%" 
                  icon={AlertTriangle} 
                  color="text-red-500 dark:text-red-400" 
                />
                <MetricCard 
                  title="Active sessions" 
                  subtitle="Concurrent attached subscribers" 
                  value={Math.round(current?.active_users || 0)} 
                  unit="sess." 
                  icon={Users} 
                  color="text-blue-500 dark:text-blue-400" 
                />
              </div>

              {/* Main Charts Section */}
              <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                {/* Forecast Chart (2/3 width) */}
                <div className="lg:col-span-2 bg-white dark:bg-gray-900 border border-gray-100 dark:border-gray-800 rounded-2xl p-6 shadow-sm">
                  <div className="flex flex-wrap items-start justify-between gap-4 mb-6">
                    <div>
                      <h3 className="text-lg font-bold text-gray-900 dark:text-gray-100">Forecasting Engine</h3>
                      <p className="text-sm text-gray-400 dark:text-gray-500 mt-0.5">AI-powered forecasting of network performance metrics.</p>
                    </div>
                    <div className="flex items-center gap-1 bg-gray-100 dark:bg-gray-800 rounded-xl p-1">
                      {metricTabs.map((tab) => (
                        <button 
                          key={tab} 
                          onClick={() => setActiveMetric(tab)} 
                          className={cn(
                            'px-4 py-1.5 rounded-lg text-xs font-semibold transition-all', 
                            activeMetric === tab 
                              ? 'bg-white dark:bg-gray-700 text-gray-800 dark:text-gray-100 shadow-sm' 
                              : 'text-gray-500 dark:text-gray-400 hover:text-gray-700 dark:hover:text-gray-200'
                          )}
                        >
                          {tab}
                        </button>
                      ))}
                    </div>
                  </div>
                  
                  <ForecastEngineChart 
                    mergedChartData={mergedChartData} 
                    nowChartIndex={nowChartIndex} 
                    activeMetric={activeMetric} 
                    liveChartAnimationEnabled={liveChartAnimationEnabled} 
                    liveChartAnimationDuration={liveChartAnimationDuration} 
                  />
                  
                  {/* Chart Legend */}
                  <div className="mt-4 flex flex-wrap gap-4 text-[11px] text-gray-400 dark:text-gray-500 font-mono">
                    <span className="flex items-center gap-1.5"><span className="w-5 h-0.5 rounded bg-amber-400" /> live data</span>
                    <span className="flex items-center gap-1.5"><span className="w-0 h-3 border-l-2 border-dashed border-red-400" /> NOW</span>
                    <span className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rotate-45 border-2 border-red-500 bg-red-50 dark:bg-red-900/30 inline-block" /> pred. anomaly</span>
                    <span className="ml-auto text-gray-300 dark:text-gray-600">RAN: <span className="text-blue-500 dark:text-blue-400 font-semibold">{forecastNetwork}</span></span>
                  </div>
                </div>

                {/* Right Sidebar - SLA and Predicted Anomalies */}
                <div className="space-y-4">
                  <SLACard current={current} thresholds={slaThresholds} />

                  {/* Predicted Anomalies Card */}
                  <div className="bg-white dark:bg-gray-900 border border-gray-100 dark:border-gray-800 rounded-2xl p-4 shadow-sm">
                    <div className="text-[10px] uppercase tracking-widest text-gray-400 dark:text-gray-500 font-semibold mb-2 flex justify-between">
                      <span>Predicted Anomalies (all networks)</span>
                      <span className="bg-red-100 dark:bg-red-900/50 text-red-600 dark:text-red-400 px-1.5 rounded-full text-[9px]">
                        {forecastAnomalies.length}
                      </span>
                    </div>
                    <div className="space-y-2 max-h-[200px] overflow-auto">
                      {forecastAnomalies.slice(0, 5).map((a, i) => (
                        <div key={i} className="text-xs border border-red-100 dark:border-red-800 bg-red-50 dark:bg-red-900/30 p-2 rounded-lg">
                          <div className="font-semibold text-red-600 dark:text-red-400">
                            {a.network || '?'} - {METRIC_LABELS[a.metric] || a.metric || 'anomaly'}
                          </div>
                          <div className="text-gray-500 dark:text-gray-400 flex justify-between">
                            <span>{formatTimeOnly(a.timestamp)}</span>
                            <span className="font-mono">
                              score: {Math.min(100, (a.severity_score * 100 || 0)).toFixed(0)}%
                            </span>                          
                          </div>
                        </div>
                      ))}
                      {forecastAnomalies.length === 0 && (
                        <div className="text-xs text-gray-400 dark:text-gray-500 italic p-2 text-center">
                          No predicted anomalies
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              </div>

              {/* Secondary Charts - Signal and Quality Metrics */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                {/* Signal Integrity Chart */}
                <div className="bg-white dark:bg-gray-900 border border-gray-100 dark:border-gray-800 rounded-2xl p-6 shadow-sm">
                  <div className="flex justify-between items-center mb-4">
                    <h3 className="text-sm font-bold text-gray-700 dark:text-gray-300 uppercase tracking-wide">Signal Integrity (last 60)</h3>
                    <Signal className="w-4 h-4 text-blue-400 dark:text-blue-500" />
                  </div>
                  <div className="h-[200px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={selectedMetrics.slice(-60)}>
                        <XAxis dataKey="timestamp" hide />
                        <YAxis hide domain={[-110, -40]} />
                        <Tooltip cursor={{ fill: '#F8FAFC' }} contentStyle={tooltipStyle} labelFormatter={(v) => formatTimeOnly(v)} />
                        <Bar dataKey="signal_strength_dbm" isAnimationActive={liveChartAnimationEnabled} animationDuration={liveChartAnimationDuration}>
                          {selectedMetrics.slice(-60).map((entry, idx) => (
                            <Cell key={`sig-${idx}`} fill={getSignalColor(entry.signal_strength_dbm)} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                {/* Quality Metrics Chart */}
                <div className="bg-white dark:bg-gray-900 border border-gray-100 dark:border-gray-800 rounded-2xl p-6 shadow-sm">
                  <div className="flex justify-between items-center mb-4">
                    <h3 className="text-sm font-bold text-gray-700 dark:text-gray-300 uppercase tracking-wide">Quality Metrics (last 120)</h3>
                    <AlertTriangle className="w-4 h-4 text-amber-400" />
                  </div>
                  <div className="h-[200px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={selectedMetrics.slice(-120)}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#F1F5F9" strokeOpacity={0.4} vertical={false} />
                        <XAxis dataKey="timestamp" hide />
                        <YAxis tick={{ fill: '#94A3B8', fontSize: 10 }} axisLine={false} tickLine={false} />
                        <Tooltip contentStyle={tooltipStyle} labelFormatter={(v) => formatTimeOnly(v)} />
                        <Legend wrapperStyle={{ fontSize: 11, color: '#94A3B8' }} />
                        <Line type="monotone" dataKey="jitter_ms" stroke="#3B82F6" dot={false} strokeWidth={2} isAnimationActive={liveChartAnimationEnabled} animationDuration={liveChartAnimationDuration} />
                        <Line type="monotone" dataKey="packet_loss_rate" stroke="#EF4444" dot={false} strokeWidth={2} isAnimationActive={liveChartAnimationEnabled} animationDuration={liveChartAnimationDuration} />
                        <Line type="monotone" dataKey="error_rate" stroke="#F59E0B" dot={false} strokeWidth={2} isAnimationActive={liveChartAnimationEnabled} animationDuration={liveChartAnimationDuration} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>
            </>
          )}

          {/* ANOMALIES TAB */}
          {activeTab === 'anomalies' && (
            <>
              <div className="flex items-center justify-between">
                <h1 className="text-2xl font-bold text-gray-900 dark:text-gray-100">Anomalies</h1>
                <div className="text-sm text-gray-400 dark:text-gray-500">{unreadAnomalyCount} unread</div>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                {/* Anomalies List */}
                <div className="bg-white dark:bg-gray-900 border border-gray-100 dark:border-gray-800 rounded-2xl overflow-hidden shadow-sm">
                  <div className="p-5 border-b border-gray-100 dark:border-gray-800 space-y-3">
                    <div className="flex items-center justify-between gap-3">
                      <h3 className="text-sm font-bold text-gray-700 dark:text-gray-300 uppercase tracking-wide">Predicted Anomalies</h3>
                      <span className="text-[10px] px-2 py-0.5 rounded-full bg-red-50 dark:bg-red-900/40 text-red-600 dark:text-red-400 border border-red-200 dark:border-red-800 font-semibold">
                        FORECAST - {filteredAnomalies.length}
                      </span>
                    </div>
                    <div className="relative">
                      <Search className="w-4 h-4 text-gray-300 dark:text-gray-600 absolute left-3 top-1/2 -translate-y-1/2" />
                      <input
                        value={anomalyQuery}
                        onChange={(e) => setAnomalyQuery(e.target.value)}
                        placeholder="Search network, timestamp, severity..."
                        className="w-full bg-gray-50 dark:bg-gray-800 border border-gray-200 dark:border-gray-700 rounded-xl pl-9 pr-3 py-2 text-sm outline-none focus:border-blue-300 dark:focus:border-blue-600 text-gray-700 dark:text-gray-300 placeholder:text-gray-400 dark:placeholder:text-gray-500 transition-colors"
                      />
                    </div>
                  </div>

                  <div className="max-h-[560px] overflow-auto p-3 space-y-2">
                    {topAnomalies.length === 0 && (
                      <div className="text-sm text-gray-400 dark:text-gray-500 italic px-2 py-8 text-center">
                        No anomalies yet. Start stream to monitor live events.
                      </div>
                    )}
                    {topAnomalies.map((item) => (
                      <button
                        key={item.id}
                        onClick={() => openAnomaly(item)}
                        className={cn(
                          'w-full text-left bg-gray-50 dark:bg-gray-800/50 border rounded-xl px-4 py-3 hover:border-red-200 dark:hover:border-red-700 transition-colors',
                          selectedAnomalyId === item.id
                            ? 'border-red-300 dark:border-red-600 bg-red-50 dark:bg-red-900/20'
                            : 'border-transparent'
                        )}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex items-center gap-2">
                            <span className="text-[10px] px-1.5 py-0.5 rounded-full bg-red-50 dark:bg-red-900/40 text-red-600 dark:text-red-400 border border-red-200 dark:border-red-800 font-semibold uppercase">
                              {item.network_type}
                            </span>
                            <span className="text-xs font-medium text-gray-700 dark:text-gray-300">
                              {METRIC_LABELS[item.metric] || item.metric || 'anomaly'}
                            </span>
                          </div>
                          <span className="text-[10px] text-gray-400 dark:text-gray-500 font-mono tabular-nums">
                            {formatTimeOnly(item.event_timestamp)}
                          </span>
                        </div>
                        <p className="mt-2 text-xs text-gray-500 dark:text-gray-400 font-mono">
                          score: <span className="text-red-500 dark:text-red-400 font-semibold">{item.severity_score?.toFixed(4)}</span>
                          {item.threshold !== undefined && (
                            <span className="ml-3 text-gray-400">threshold: {item.threshold}</span>
                          )}
                        </p>
                      </button>
                    ))}
                  </div>
                </div>

                {/* Anomaly Report */}
                <div className="bg-white dark:bg-gray-900 border border-gray-100 dark:border-gray-800 rounded-2xl overflow-hidden shadow-sm">
                  <div className="p-5 border-b border-gray-100 dark:border-gray-800 flex items-center gap-2">
                    <Text className="w-4 h-4 text-blue-500 dark:text-blue-400" />
                    <h3 className="text-sm font-bold text-gray-700 dark:text-gray-300 uppercase tracking-wide">Anomaly Report</h3>
                  </div>
                  <div className="p-5">
                    {!selectedAnomaly && (
                      <div className="text-sm text-gray-400 dark:text-gray-500 italic">
                        Select an anomaly to read its generated report.
                      </div>
                    )}
                    {selectedAnomaly && (
                      <>
                        <div className="flex items-center gap-2 mb-3 flex-wrap">
                          <span className="px-2 py-0.5 rounded-full border border-red-200 dark:border-red-700 bg-red-50 dark:bg-red-900/40 text-red-600 dark:text-red-400 text-[10px] font-semibold uppercase tracking-widest">
                            predicted
                          </span>
                          <span className="text-xs text-gray-400 dark:text-gray-500 font-mono">{selectedAnomaly.network_type}</span>
                          <span className="text-xs font-medium text-gray-600 dark:text-gray-400">
                            {METRIC_LABELS[selectedAnomaly.metric] || selectedAnomaly.metric}
                          </span>
                          <span className="text-xs text-gray-400 dark:text-gray-500 font-mono tabular-nums ml-auto">
                            {formatTimeOnly(selectedAnomaly.event_timestamp)}
                          </span>
                        </div>
                        <pre className="whitespace-pre-wrap text-sm leading-relaxed bg-gray-50 dark:bg-gray-800 border border-gray-100 dark:border-gray-700 rounded-xl p-4 max-h-[500px] overflow-auto text-gray-700 dark:text-gray-300">
                          {selectedAnomaly.content || 'Report content unavailable.'}
                        </pre>
                      </>
                    )}
                  </div>
                </div>
              </div>
            </>
          )}

          {/* DAILY REPORTS TAB */}
          {activeTab === 'daily' && (
            <>
              {dailyReports.length === 0 ? (
                // Empty state when no reports
                <div className="space-y-6">
                  <div className="flex items-center justify-between">
                    <h1 className="text-2xl font-bold text-gray-900 dark:text-gray-100">Daily Reports</h1>
                  </div>

                  {/* Report Generation Information */}
                  <div className="bg-blue-50 dark:bg-blue-900/30 border border-blue-200 dark:border-blue-800 rounded-xl p-4">
                    <div className="flex items-start gap-3">
                      <div className="p-2 rounded-lg bg-blue-100 dark:bg-blue-900/50 shrink-0">
                        <AlertTriangle className="w-4 h-4 text-blue-600 dark:text-blue-400" />
                      </div>
                      <div className="text-sm">
                        <p className="font-semibold text-blue-700 dark:text-blue-300">
                          When will reports be generated?
                        </p>
                        <p className="text-xs mt-2 text-blue-600 dark:text-blue-400 opacity-90">
                          Daily reports are generated automatically when the anomaly detection rate reaches 1% or higher on a network during the day. Reports include both detected anomalies and predictions from the forecasting model.
                        </p>
                        <p className="text-xs mt-2 text-blue-600 dark:text-blue-400 opacity-90">
                          Current status: Start monitoring to collect anomaly data. Reports will appear here once the threshold is met.
                        </p>
                      </div>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                    {/* Empty List */}
                    <div className="bg-white dark:bg-gray-900 border border-gray-100 dark:border-gray-800 rounded-2xl overflow-hidden shadow-sm">
                      <div className="p-5 border-b border-gray-100 dark:border-gray-800 space-y-3">
                        <div className="relative">
                          <Search className="w-4 h-4 text-gray-300 dark:text-gray-600 absolute left-3 top-1/2 -translate-y-1/2" />
                          <input
                            value={dailyQuery}
                            onChange={(e) => setDailyQuery(e.target.value)}
                            placeholder="Search date or network..."
                            disabled
                            className="w-full bg-gray-50 dark:bg-gray-800 border border-gray-200 dark:border-gray-700 rounded-xl pl-9 pr-3 py-2 text-sm outline-none text-gray-700 dark:text-gray-300 placeholder:text-gray-400 dark:placeholder:text-gray-500 transition-colors opacity-50 cursor-not-allowed"
                          />
                        </div>
                      </div>
                      <div className="max-h-[560px] overflow-auto p-8 flex items-center justify-center min-h-[400px]">
                        <div className="text-center space-y-4">
                          <div className="inline-flex items-center justify-center w-16 h-16 rounded-full bg-gray-100 dark:bg-gray-800">
                            <FileCheck className="w-8 h-8 text-gray-400 dark:text-gray-500" />
                          </div>
                          <div>
                            <h3 className="text-sm font-semibold text-gray-700 dark:text-gray-300">No reports yet</h3>
                            <p className="text-xs text-gray-400 dark:text-gray-500 mt-1">Daily reports will be generated</p>
                            <p className="text-xs text-gray-400 dark:text-gray-500">when anomaly rate reaches 1%</p>
                          </div>
                        </div>
                      </div>
                    </div>

                    {/* Empty Content */}
                    <div className="bg-white dark:bg-gray-900 border border-gray-100 dark:border-gray-800 rounded-2xl overflow-hidden shadow-sm">
                      <div className="p-5 border-b border-gray-100 dark:border-gray-800 flex items-center gap-2">
                        <Text className="w-4 h-4 text-gray-300 dark:text-gray-600" />
                        <h3 className="text-sm font-bold text-gray-400 dark:text-gray-500 uppercase tracking-wide">Daily Report Content</h3>
                      </div>
                      <div className="p-5 flex items-center justify-center min-h-[400px]">
                        <div className="text-center space-y-4">
                          <div className="inline-flex items-center justify-center w-16 h-16 rounded-full bg-blue-50 dark:bg-blue-900/30">
                            <FileCheck className="w-8 h-8 text-blue-300 dark:text-blue-600" />
                          </div>
                          <div>
                            <h3 className="text-sm font-semibold text-gray-600 dark:text-gray-400">No report selected</h3>
                            <p className="text-xs text-gray-400 dark:text-gray-500 mt-1">Once reports are generated,</p>
                            <p className="text-xs text-gray-400 dark:text-gray-500">select one to view details</p>
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              ) : (
                // Normal list when reports exist
                <>
                  <div className="flex items-center justify-between">
                    <h1 className="text-2xl font-bold text-gray-900 dark:text-gray-100">Daily Reports</h1>
                    <span className="text-sm text-gray-400 dark:text-gray-500">{filteredDailyReports.length} shown / {dailyReports.length} total</span>
                  </div>

                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                    {/* Reports List */}
                    <div className="bg-white dark:bg-gray-900 border border-gray-100 dark:border-gray-800 rounded-2xl overflow-hidden shadow-sm">
                      <div className="p-5 border-b border-gray-100 dark:border-gray-800 space-y-3">
                        <div className="relative">
                          <Search className="w-4 h-4 text-gray-300 dark:text-gray-600 absolute left-3 top-1/2 -translate-y-1/2" />
                          <input
                            value={dailyQuery}
                            onChange={(e) => setDailyQuery(e.target.value)}
                            placeholder="Search date or network..."
                            className="w-full bg-gray-50 dark:bg-gray-800 border border-gray-200 dark:border-gray-700 rounded-xl pl-9 pr-3 py-2 text-sm outline-none focus:border-blue-300 dark:focus:border-blue-600 text-gray-700 dark:text-gray-300 placeholder:text-gray-400 dark:placeholder:text-gray-500 transition-colors"
                          />
                        </div>
                      </div>

                      <div className="max-h-[560px] overflow-auto p-3 space-y-2">
                        {filteredDailyReports.length === 0 && (
                          <div className="text-sm text-gray-400 dark:text-gray-500 italic px-2 py-8 text-center">
                            No daily reports match your search.
                          </div>
                        )}

                        {filteredDailyReports.map((item) => {
                          const severityConfig = {
                            critical: 'bg-red-50 dark:bg-red-900/50 text-red-600 dark:text-red-400 border-red-200 dark:border-red-700',
                            high: 'bg-orange-50 dark:bg-orange-900/50 text-orange-600 dark:text-orange-400 border-orange-200 dark:border-orange-700',
                            moderate: 'bg-yellow-50 dark:bg-yellow-900/50 text-yellow-600 dark:text-yellow-400 border-yellow-200 dark:border-yellow-700',
                            low: 'bg-blue-50 dark:bg-blue-900/50 text-blue-600 dark:text-blue-400 border-blue-200 dark:border-blue-700',
                            normal: 'bg-green-50 dark:bg-green-900/50 text-green-600 dark:text-green-400 border-green-200 dark:border-green-700',
                          }
                          const severityClass = severityConfig[item.severity_label] || severityConfig.normal

                          return (
                            <button
                              key={item.id}
                              onClick={() => openDaily(item)}
                              className={cn(
                                'w-full text-left bg-gray-50 dark:bg-gray-800/50 border rounded-xl px-4 py-3 hover:border-blue-200 dark:hover:border-blue-700 transition-colors',
                                selectedDailyId === item.id
                                  ? 'border-blue-300 dark:border-blue-600 bg-blue-50 dark:bg-blue-900/30'
                                  : 'border-transparent'
                              )}
                            >
                              <div className="flex items-center justify-between gap-2">
                                <div className="flex items-center gap-2 flex-wrap">
                                  <span className="text-sm font-semibold text-gray-800 dark:text-gray-200">{item.network_type}</span>
                                  
                                  {item.severity_label && (
                                    <span className={cn('text-[10px] px-1.5 py-0.5 rounded-full font-semibold border', severityClass)}>
                                      {item.severity_label.toUpperCase()}
                                    </span>
                                  )}
                                  
                                  {item.unread && (
                                    <span className="text-[10px] px-1.5 py-0.5 rounded-full bg-blue-50 dark:bg-blue-900/50 text-blue-600 dark:text-blue-400 border border-blue-200 dark:border-blue-700 font-semibold">
                                      NEW
                                    </span>
                                  )}
                                  
                                  {item.has_forecast_risk && (
                                    <span className="text-[10px] px-1.5 py-0.5 rounded-full bg-red-50 dark:bg-red-900/50 text-red-600 dark:text-red-400 border border-red-200 dark:border-red-700 font-semibold flex items-center gap-1">
                                      <AlertTriangle className="w-2.5 h-2.5" />
                                      {item.forecast_anomaly_count} predicted
                                    </span>
                                  )}
                                </div>
                                <span className="text-[10px] text-gray-400 dark:text-gray-500 font-mono">{item.date}</span>
                              </div>
                            </button>
                          )
                        })}
                      </div>
                    </div>

                    {/* Report Content */}
                    <div className="bg-white dark:bg-gray-900 border border-gray-100 dark:border-gray-800 rounded-2xl overflow-hidden shadow-sm">
                      <div className="p-5 border-b border-gray-100 dark:border-gray-800 flex items-center gap-2">
                        <Text className="w-4 h-4 text-blue-500 dark:text-blue-400" />
                        <h3 className="text-sm font-bold text-gray-700 dark:text-gray-300 uppercase tracking-wide">Daily Report Content</h3>
                      </div>

                      <div className="p-5">
                        {!selectedDaily && (
                          <div className="text-sm text-gray-400 dark:text-gray-500 italic">
                            Select a daily report to read.
                          </div>
                        )}

                        {selectedDaily && (
                          <>
                            {selectedDaily.forecast_anomaly_count > 0 && (
                              <div className="mb-4 bg-red-50 dark:bg-red-900/30 border border-red-200 dark:border-red-800 rounded-xl p-4">
                                <div className="flex items-start gap-3">
                                  <AlertTriangle className="w-5 h-5 text-red-600 dark:text-red-400 shrink-0 mt-0.5" />
                                  <div className="text-sm">
                                    <p className="font-semibold text-red-700 dark:text-red-300">
                                      Predicted Anomalies Detected
                                    </p>
                                    <p className="text-xs text-red-600 dark:text-red-400 mt-1">
                                      The forecasting model predicted {selectedDaily.forecast_anomaly_count} anomaly events for this network on {selectedDaily.date}. See the Anomalies tab for details.
                                    </p>
                                  </div>
                                </div>
                              </div>
                            )}

                            <div className="mb-4 grid grid-cols-2 gap-3">
                              {selectedDaily.severity_label && (
                                <div className="bg-gray-50 dark:bg-gray-800 border border-gray-100 dark:border-gray-700 rounded-xl p-3">
                                  <div className="text-[10px] text-gray-400 dark:text-gray-500 uppercase tracking-widest font-semibold">Severity</div>
                                  <div className="mt-1 font-semibold text-gray-800 dark:text-gray-200">{selectedDaily.severity_label.toUpperCase()}</div>
                                </div>
                              )}
                              {selectedDaily.anomaly_rate !== undefined && (
                                <div className="bg-gray-50 dark:bg-gray-800 border border-gray-100 dark:border-gray-700 rounded-xl p-3">
                                  <div className="text-[10px] text-gray-400 dark:text-gray-500 uppercase tracking-widest font-semibold">Anomaly Rate</div>
                                  <div className="mt-1 font-semibold text-gray-800 dark:text-gray-200">{selectedDaily.anomaly_rate?.toFixed(2)}%</div>
                                </div>
                              )}
                            </div>

                            <pre className="whitespace-pre-wrap text-sm leading-relaxed bg-gray-50 dark:bg-gray-800 border border-gray-100 dark:border-gray-700 rounded-xl p-4 max-h-[500px] overflow-auto text-gray-700 dark:text-gray-300">
                              {selectedDaily.content || 'Report content unavailable.'}
                            </pre>
                          </>
                        )}
                      </div>
                    </div>
                  </div>
                </>
              )}
            </>
          )}
        </div>
      </main>

      {/* Predicted Anomalies Drawer */}
      {predictedDrawerOpen && (
        <div className="fixed inset-0 z-[120]">
          <div className="absolute inset-0 bg-black/40 backdrop-blur-sm" onClick={() => setPredictedDrawerOpen(false)} />
          <aside className="absolute right-0 top-0 h-full w-full max-w-2xl bg-white dark:bg-gray-900 border-l border-gray-100 dark:border-gray-800 shadow-2xl overflow-hidden flex flex-col">
            <div className="p-5 border-b border-gray-100 dark:border-gray-800 flex items-center justify-between">
              <div>
                <div className="text-[10px] uppercase tracking-[0.3em] text-gray-400 dark:text-gray-500 font-semibold">Notifications</div>
                <h3 className="text-lg font-bold text-gray-900 dark:text-gray-100 mt-1">Predicted Anomalies</h3>
              </div>
              <button 
                onClick={() => setPredictedDrawerOpen(false)} 
                className="p-2 rounded-xl bg-gray-100 dark:bg-gray-800 text-gray-400 dark:text-gray-500 hover:text-gray-600 dark:hover:text-gray-300 transition-colors"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="p-5 flex-1 overflow-auto space-y-3">
              {forecastAnomalies.length === 0 && (
                <div className="text-center text-gray-400 dark:text-gray-500 italic py-8">
                  No predicted anomalies for now.
                </div>
              )}

              {forecastAnomalies.map((a, idx) => (
                <button
                  key={idx}
                  onClick={() => openAnomaly({
                    id: a.id || `forecast-${idx}`,
                    network_type: a.network,
                    metric: a.metric,
                    severity_label: a.severity,
                    severity_score: a.severity_score,
                    reconstruction_error: a.reconstruction_error,
                    threshold: a.threshold,
                    event_timestamp: a.timestamp,
                    forecastIndex: a.forecastIndex,
                  })}
                  className="w-full text-left bg-red-50 dark:bg-red-900/30 border border-red-100 dark:border-red-800 rounded-xl p-4 hover:bg-red-100 dark:hover:bg-red-900/40 transition"
                >
                  <div className="flex items-center justify-between mb-2">
                    <span className="font-bold text-red-600 dark:text-red-400">
                      {a.network || 'Unknown network'}
                    </span>
                    <span className="text-xs text-gray-500 dark:text-gray-400">
                      {formatTimeOnly(a.timestamp)}
                    </span>
                  </div>

                  <div className="text-sm text-gray-700 dark:text-gray-300">
                    <span className="font-semibold">Metric: </span>
                    <span className="font-medium">
                      {METRIC_LABELS[a.metric] || a.metric || 'Unknown'}
                    </span>
                    <br />

                    <span className="font-semibold">Score: </span>
                    {a.severity_score?.toFixed(4)}
                    <br />

                    {a.value !== undefined && (
                      <>
                        <span className="font-semibold">Value: </span>
                        {a.value}
                        <br />
                      </>
                    )}

                    {a.threshold !== undefined && (
                      <>
                        <span className="font-semibold">Threshold: </span>
                        {a.threshold}
                        <br />
                      </>
                    )}
                  </div>
                </button>
              ))}
            </div>
          </aside>
        </div>
      )}

      {/* Detailed Report Drawer */}
      {(selectedAnomaly || selectedDaily) && drawerMode && (
        <div className="fixed inset-0 z-[120]">
          <div className="absolute inset-0 bg-black/40 backdrop-blur-sm" onClick={() => { 
            setDrawerMode(null)
            setSelectedAnomaly(null)
            setSelectedDaily(null)
          }} />
          <aside className="absolute right-0 top-0 h-full w-full max-w-2xl bg-white dark:bg-gray-900 border-l border-gray-100 dark:border-gray-800 shadow-2xl overflow-hidden flex flex-col">
            <div className="p-5 border-b border-gray-100 dark:border-gray-800 flex items-center justify-between">
              <div>
                <div className="text-[10px] uppercase tracking-[0.3em] text-gray-400 dark:text-gray-500 font-semibold">
                  {drawerMode === 'anomaly' ? 'Generated anomaly report' : 'Daily report'}
                </div>
                <h3 className="text-lg font-bold text-gray-900 dark:text-gray-100 mt-1">
                  {drawerMode === 'anomaly' ? selectedAnomaly?.network_type : selectedDaily?.network_type}
                </h3>
              </div>
              <button 
                onClick={() => { 
                  setDrawerMode(null)
                  setSelectedAnomaly(null)
                  setSelectedDaily(null)
                }} 
                className="p-2 rounded-xl bg-gray-100 dark:bg-gray-800 text-gray-400 dark:text-gray-500 hover:text-gray-600 dark:hover:text-gray-300 transition-colors"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="p-5 flex-1 overflow-auto space-y-4">
              {drawerMode === 'anomaly' && selectedAnomaly && (
                <>
                  <div className="flex items-center gap-2 flex-wrap">
                    <SeverityPill level={selectedAnomaly.ui_severity} />
                    <span className="text-xs text-gray-400 dark:text-gray-500 font-mono">{selectedAnomaly.event_timestamp}</span>
                    <span className="text-xs text-gray-400 dark:text-gray-500 font-mono">{selectedAnomaly.id}</span>
                  </div>
                  <div className="grid grid-cols-2 gap-3 text-sm">
                    <div className="bg-gray-50 dark:bg-gray-800 border border-gray-100 dark:border-gray-700 rounded-xl p-3">
                      <div className="text-[10px] text-gray-400 dark:text-gray-500 uppercase tracking-widest">Severity</div>
                      <div className="mt-1 font-semibold text-gray-800 dark:text-gray-200">{selectedAnomaly.severity_label}</div>
                    </div>
                    <div className="bg-gray-50 dark:bg-gray-800 border border-gray-100 dark:border-gray-700 rounded-xl p-3">
                      <div className="text-[10px] text-gray-400 dark:text-gray-500 uppercase tracking-widest">Reconstruction Error</div>
                      <div className="mt-1 font-semibold text-gray-800 dark:text-gray-200">{fmt(selectedAnomaly.reconstruction_error, 4)}</div>
                    </div>
                  </div>
                  <div className="bg-gray-50 dark:bg-gray-800 border border-gray-100 dark:border-gray-700 rounded-xl p-4">
                    <div className="text-[10px] uppercase tracking-widest text-gray-400 dark:text-gray-500 mb-2">Report content</div>
                    <pre className="whitespace-pre-wrap text-sm leading-relaxed text-gray-700 dark:text-gray-300">
                      {selectedAnomaly.content || 'Report content unavailable.'}
                    </pre>
                  </div>
                </>
              )}

              {drawerMode === 'daily' && selectedDaily && (
                <>
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="px-2 py-0.5 rounded-full border border-blue-200 dark:border-blue-700 bg-blue-50 dark:bg-blue-900/50 text-blue-600 dark:text-blue-400 text-[10px] font-semibold uppercase tracking-widest">
                      daily
                    </span>
                    <span className="text-xs text-gray-400 dark:text-gray-500 font-mono">{selectedDaily.date}</span>
                    <span className="text-xs text-gray-400 dark:text-gray-500 font-mono">{selectedDaily.network_type}</span>
                  </div>
                  <div className="bg-gray-50 dark:bg-gray-800 border border-gray-100 dark:border-gray-700 rounded-xl p-4">
                    <div className="text-[10px] uppercase tracking-widest text-gray-400 dark:text-gray-500 mb-2">Report content</div>
                    <pre className="whitespace-pre-wrap text-sm leading-relaxed text-gray-700 dark:text-gray-300">
                      {selectedDaily.content || 'Report content unavailable.'}
                    </pre>
                  </div>
                </>
              )}
            </div>
          </aside>
        </div>
      )}
    </div>
  )
}