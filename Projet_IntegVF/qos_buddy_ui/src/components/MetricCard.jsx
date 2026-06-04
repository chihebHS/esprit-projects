import { cn } from '../lib/utils'

export default function MetricCard({ title, value, unit, icon: Icon, color, subtitle }) {
  return (
    <div className="bg-[var(--bg-secondary)] border border-border p-5 rounded-xl shadow-sm transition-colors">
      <div className="flex justify-between items-start mb-3">
        <div className="p-2.5 rounded-lg bg-[var(--bg-tertiary)] border border-border/60 transition-colors">
          <Icon className={cn('w-6 h-6', color)} />
        </div>
      </div>
      <div className="text-muted text-[11px] font-semibold uppercase tracking-wider mb-1">{title}</div>
      {subtitle && <div className="text-[10px] text-[var(--text-secondary)]/90 mb-2 leading-snug">{subtitle}</div>}
      <div className="flex items-baseline gap-2 flex-wrap">
        <span className="text-4xl font-bold text-text tracking-tight tabular-nums">{value}</span>
        <span className="text-muted text-base font-medium font-mono">{unit}</span>
      </div>
    </div>
  )
}
