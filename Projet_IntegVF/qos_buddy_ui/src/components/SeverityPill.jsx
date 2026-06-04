import { cn } from '../lib/utils'

const STYLE = {
  yellow: 'bg-yellow-500/10 border-yellow-500/40 text-yellow-300',
  orange: 'bg-orange-500/10 border-orange-500/40 text-orange-300',
  red: 'bg-red-500/10 border-red-500/40 text-red-300',
}

export default function SeverityPill({ level }) {
  const normalized = (level || 'yellow').toLowerCase()
  return (
    <span
      className={cn(
        'px-2 py-0.5 rounded-full text-[10px] font-mono uppercase tracking-widest border',
        STYLE[normalized] || STYLE.yellow,
      )}
    >
      {normalized}
    </span>
  )
}
