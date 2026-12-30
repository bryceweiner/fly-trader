// What the system is doing, as Dashtreme colour static widgets (fly_trader/ui/state.py status_rows, pushed every second):
// paper or live, trading or not, which model, the fly, training, whether the feed is current. A memecoin page shows its
// chain's row, Spot pages show RH/HL Spot, Perps pages show Perps (Hyperliquid), a system page one widget per market.
import { useLocation } from 'react-router'
import { useApp } from '../context'
import { useTopic } from '../lib/hooks'
import { Callout, Metric, STATE_COLOR, Tip } from './ui'

export type StatusWidget = { key: string; label: string; value: string; sub: string | null; color: string; icon: string; help: string | null }
export type StatusRow = { key: string; label: string; widgets: StatusWidget[]; error: string | null }

export function useStatusRows(): { rows: StatusRow[] | undefined; error: string | undefined } {
  const { data, error } = useTopic<{ rows: StatusRow[] }>('status')
  return { rows: data?.rows, error }
}

/** Collapse a market row into a single summary tile for System pages (`want === 'all'`).
 *  Supports memecoin/perps rows (`engine` + `money` + `feed`) as well as RH Spot (`state` + `mode`) and HL Spot (`mode` + `feed`). */
export function summaryWidgetFor(r: StatusRow): StatusWidget | null {
  const primary =
    r.widgets.find((w) => w.key === 'engine')
    ?? r.widgets.find((w) => w.key === 'state')
    ?? r.widgets.find((w) => w.key === 'mode')
  if (!primary) return null
  const money = r.widgets.find((w) => w.key === 'money')
  const mode = r.widgets.find((w) => w.key === 'mode')
  const feed = r.widgets.find((w) => w.key === 'feed')
  const bad = Boolean(feed && feed.color === 'red' && (primary.color === 'green' || primary.color === 'blue' || primary.color === 'violet'))
  const subParts: string[] = []
  if (money) {
    subParts.push(`${money.value.toLowerCase()} money`)
  } else if (mode && primary.key !== 'mode') {
    const modeDesc = [mode.value.toLowerCase(), mode.sub].filter(Boolean).join(' · ')
    if (modeDesc) subParts.push(modeDesc)
  } else if (primary.key === 'mode' && primary.sub) {
    subParts.push(primary.sub)
  }
  if (feed) subParts.push(`feed ${feed.value.toLowerCase()}`)
  const helpParts = [primary.help, money?.help, primary.key !== 'mode' ? mode?.help : null, feed?.help].filter(Boolean)
  return {
    ...primary,
    key: r.key,
    label: r.label,
    icon: primary.key === 'engine' ? 'candlestick' : primary.icon,
    color: bad ? 'orange' : primary.color,
    sub: subParts.join(' · ') || primary.sub,
    help: helpParts.join(' ') || null,
  }
}

function Tile({ w }: { w: StatusWidget }) {
  const tile = <Metric label={w.label} value={w.value} delta={w.sub} tone="off" icon={w.icon} color={STATE_COLOR[w.color] ?? 'dark'} />
  return w.help ? <Tip text={w.help}>{tile}</Tip> : tile
}

/** Which row a route shows: /perps and /hyperliquid → hyperliquid, /spot* → spot_rh|spot_hl, /rh → rh, /ely → ely, memecoin pages → the chosen chain, home & system pages → all. */
export function rowFor(path: string, chain: string, spotChain: string = 'rh'): string | 'all' {
  if (path.startsWith('/perps') || path.startsWith('/hyperliquid')) return 'hyperliquid'
  if (path.startsWith('/spot')) return spotChain === 'hl' ? 'spot_hl' : 'spot_rh'
  if (path.startsWith('/rh')) return 'rh'
  if (path.startsWith('/ely')) return 'ely'
  if (path === '/' || path.startsWith('/trades') || path.startsWith('/model')) return chain
  if (path.startsWith('/data')) return 'sol'
  return 'all'
}

export function StatusWidgets() {
  const { chain, spotChain } = useApp()
  const loc = useLocation()
  const { rows, error } = useStatusRows()
  if (!rows) return error ? <Callout kind="error">Status unavailable: {error}</Callout> : <div className="status-widgets"><div className="skeleton" style={{ height: 84 }} /></div>
  const want = rowFor(loc.pathname, chain, spotChain)
  if (want === 'all') {
    return (
      <div className="status-widgets">
        {rows.map((r) => {
          if (r.error) return <div key={r.key} className="status-error"><Callout kind="error">{r.error}</Callout></div>
          const tile = summaryWidgetFor(r)
          if (!tile) return null
          return <Tile key={r.key} w={tile} />
        })}
      </div>
    )
  }
  const row = rows.find((r) => r.key === want) ?? rows[0]
  if (!row) return null
  if (row.error) return <Callout kind="error">{row.error}</Callout>
  return <div className="status-widgets">{row.widgets.map((w) => <Tile key={w.key} w={w} />)}</div>
}
