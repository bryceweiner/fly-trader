// Spot Trades (/spot/trades):
// - Robinhood Chain Spot: closed trades for `paper_rh_mr` or `live_rh_spot` with summary KPIs,
//   exit-kind and quote-class breakdowns, and searchable/CSV-exportable trade log.
// - Hyperliquid Spot: closed trades for `paper_hl_spot` with summary KPIs, exit-kind breakdown,
//   and searchable/CSV-exportable trade log (or clean empty state pointing to /spot/data and /spot/model).
// Topic: fly_trader/ui/api/spot.py (`spot.trades`).
import { useEffect, useState } from 'react'
import { Link } from 'react-router'
import { DataTable, Pill, type Col } from '../components/DataTable'
import { SpotHead } from '../components/SpotHead'
import { Callout, Card, Empty, Icon, Loaded, Widget, WidgetGrid } from '../components/ui'
import { useApp } from '../context'
import { dt, int, num, pct, plain, usd } from '../lib/format'
import { useStored, useTopic } from '../lib/hooks'

type RhClosedRow = {
  id: number
  book: string
  mint: string
  symbol: string
  strategy: string
  quote_class: string
  opened_at: string | null
  closed_at: string | null
  entry_px: number | null
  exit_px: number | null
  cost_eth: number
  realized_eth: number
  fees_eth: number
  net_bp: number | null
  fee_bp: number | null
  hold_h: number | null
  exit_kind: string
  raw_exit_kind: string | null
}

type RhExitMix = {
  kind: string
  n: number
  win_rate: number | null
  pnl_eth: number
  mean_net_bp: number | null
}

type RhQuoteClass = {
  quote_class: string
  n: number
  win_rate: number | null
  pnl_eth: number
  mean_net_bp: number | null
}

type RhTradesData = {
  enabled: true
  chain: 'rh'
  book: 'paper_rh_mr' | 'live_rh_spot'
  books: string[]
  rows: RhClosedRow[]
  summary: {
    n: number
    wins: number
    win_rate: number | null
    profit_factor: number | null
    pf_infinite?: boolean
    mean_net_bp: number | null
    avg_fee_drag_bp: number | null
    avg_hold_h: number | null
    pnl_eth: number
  }
  exit_mix: RhExitMix[]
  quote_class: RhQuoteClass[]
}

type HlClosedRow = {
  id: number
  book: string
  pair: string
  hl_coin: string
  strategy: string
  snapshot_id: number | null
  opened_at: string | null
  closed_at: string | null
  entry_px: number | null
  exit_px: number | null
  qty: number | null
  notional_usd: number
  fees_usd: number
  entry_slip_bps?: number | null
  exit_slip_bps?: number | null
  realized_usd: number | null
  net_ret: number | null
  net_bp: number | null
  fee_bp: number | null
  hold_h: number | null
  exit_kind: string
  raw_exit_kind: string | null
}

type HlExitMix = {
  kind: string
  n: number
  win_rate: number | null
  pnl_usd: number
  mean_net_bp: number | null
}

type HlTradesData = {
  enabled: boolean
  chain: 'hl'
  book: string
  books: string[]
  rows: HlClosedRow[]
  summary: {
    n: number
    wins: number
    win_rate: number | null
    profit_factor: number | null
    pf_infinite?: boolean
    mean_net_bp: number | null
    avg_fee_drag_bp: number | null
    avg_hold_h: number | null
    pnl_usd: number
  }
  exit_mix: HlExitMix[]
  note?: string | null
}

type DisabledRhTrades = {
  enabled: false
  chain: 'rh'
  rows: []
  message?: string
}

type SpotTradesData = RhTradesData | HlTradesData | DisabledRhTrades

const QC_COLOR: Record<string, string> = { eth: 'blue', stock: 'violet', stable: 'green', btc: 'orange' }
const EXIT_COLOR: Record<string, string> = { mr_target: 'green', take_profit: 'teal', stop_loss: 'red', timeout: 'orange' }
const LIMITS = [100, 200, 500] as const
const RH_SPOT_BOOK_OPTS = ['paper_rh_mr', 'live_rh_spot'] as const

export function spotTradesParams(spotChain: 'rh' | 'hl', selectedBook: string, limit: number): Record<string, unknown> {
  if (spotChain === 'hl') return { chain: 'hl', limit }
  return selectedBook ? { chain: 'rh', book: selectedBook, limit } : { chain: 'rh', limit }
}

export function resolveSpotBook(
  selectedBook: string,
  serverBook: string | undefined,
  availBooks: readonly string[] = RH_SPOT_BOOK_OPTS,
): string {
  const opts = availBooks.length ? availBooks : RH_SPOT_BOOK_OPTS
  if (selectedBook && opts.includes(selectedBook)) return selectedBook
  if (serverBook && opts.includes(serverBook)) return serverBook
  return opts[0] ?? 'paper_rh_mr'
}

const fmtBp = (x: number | null | undefined) => (x == null || !Number.isFinite(x) ? '—' : `${x >= 0 ? '+' : ''}${x.toFixed(1)} bp`)
const fmtH = (x: number | null | undefined) => (x == null || !Number.isFinite(x) ? '—' : `${x.toFixed(1)} h`)
const fmtPf = (x: number | null | undefined, inf?: boolean) => (inf ? '∞' : x == null || !Number.isFinite(x) ? '—' : x.toFixed(2))
const fmtSlip = (x: number | null | undefined) => (x == null || !Number.isFinite(x) ? '—' : `${x.toFixed(1)} bp`)
const signed = (v: number | null | undefined, text: string) => (
  <span className={v == null || v === 0 ? '' : v > 0 ? 'text-pos' : 'text-neg'}>{text}</span>
)

export default function SpotTrades() {
  const { spotChain } = useApp()
  const [selectedBook, setSelectedBook] = useState<string>('')
  const [rawLimit, setLimit] = useStored<number>('spot_trades_limit', 200)
  const limit = LIMITS.includes(rawLimit as (typeof LIMITS)[number]) ? rawLimit : 200

  const state = useTopic<SpotTradesData>(
    'spot.trades',
    spotTradesParams(spotChain, selectedBook, limit),
  )

  const rhData = state.data && state.data.chain === 'rh' && state.data.enabled ? state.data : undefined
  const [lastRh, setLastRh] = useState<RhTradesData | undefined>(undefined)
  useEffect(() => {
    if (rhData) setLastRh(rhData)
    else if (spotChain !== 'rh' || (state.data && !state.data.enabled)) setLastRh(undefined)
  }, [rhData, spotChain, state.data])

  const metaRh = rhData ?? lastRh
  const availBooks = metaRh?.books?.length ? metaRh.books : RH_SPOT_BOOK_OPTS
  const activeBook = resolveSpotBook(selectedBook, metaRh?.book, availBooks)

  useEffect(() => {
    if (rhData && selectedBook && rhData.books.length > 0 && !rhData.books.includes(selectedBook)) {
      setSelectedBook('')
    }
  }, [rhData, selectedBook])

  const tradeCols: Col<RhClosedRow>[] = [
    { key: 'closed_at', label: 'Closed', render: (r) => dt(r.closed_at), value: (r) => r.closed_at ?? '' },
    { key: 'symbol', label: 'Token', render: (r) => <span title={r.mint}>{r.symbol}</span> },
    { key: 'strategy', label: 'Strategy' },
    { key: 'quote_class', label: 'Quote', render: (r) => <Pill color={QC_COLOR[r.quote_class] ?? 'gray'}>{r.quote_class}</Pill> },
    { key: 'entry_px', label: 'Entry px', num: true, render: (r) => plain(r.entry_px, 6) },
    { key: 'exit_px', label: 'Exit px', num: true, render: (r) => plain(r.exit_px, 6) },
    { key: 'cost_eth', label: 'Cost ETH', num: true, render: (r) => num(r.cost_eth, 5) },
    { key: 'realized_eth', label: 'PnL ETH', num: true, render: (r) => signed(r.realized_eth, num(r.realized_eth, 5, true)) },
    { key: 'net_bp', label: 'Net bp', num: true, render: (r) => signed(r.net_bp, fmtBp(r.net_bp)) },
    { key: 'fee_bp', label: 'Fee bp', num: true, render: (r) => (r.fee_bp == null ? '—' : `${r.fee_bp.toFixed(1)} bp`) },
    { key: 'hold_h', label: 'Hold h', num: true, render: (r) => fmtH(r.hold_h) },
    { key: 'exit_kind', label: 'Exit', render: (r) => <Pill color={EXIT_COLOR[r.exit_kind] ?? 'gray'}>{r.exit_kind}</Pill> },
  ]

  const hlTradeCols: Col<HlClosedRow>[] = [
    { key: 'closed_at', label: 'Closed', render: (r) => dt(r.closed_at), value: (r) => r.closed_at ?? '' },
    { key: 'pair', label: 'Pair', render: (r) => <span title={r.hl_coin}>{r.pair}</span> },
    { key: 'strategy', label: 'Strategy' },
    { key: 'entry_px', label: 'Entry px', num: true, render: (r) => plain(r.entry_px, 6) },
    { key: 'exit_px', label: 'Exit px', num: true, render: (r) => plain(r.exit_px, 6) },
    { key: 'notional_usd', label: 'Notional USD', num: true, render: (r) => usd(r.notional_usd) },
    { key: 'realized_usd', label: 'PnL USD', num: true, render: (r) => signed(r.realized_usd, usd(r.realized_usd, 2, true)) },
    { key: 'net_bp', label: 'Net bp', num: true, render: (r) => signed(r.net_bp, fmtBp(r.net_bp)) },
    { key: 'fee_bp', label: 'Fee bp', num: true, render: (r) => (r.fee_bp == null ? '—' : `${r.fee_bp.toFixed(1)} bp`) },
    { key: 'entry_slip_bps', label: 'En slip', num: true, render: (r) => fmtSlip(r.entry_slip_bps) },
    { key: 'exit_slip_bps', label: 'Ex slip', num: true, render: (r) => fmtSlip(r.exit_slip_bps) },
    { key: 'hold_h', label: 'Hold h', num: true, render: (r) => fmtH(r.hold_h) },
    { key: 'exit_kind', label: 'Exit', render: (r) => <Pill color={EXIT_COLOR[r.exit_kind] ?? 'gray'}>{r.exit_kind}</Pill> },
  ]

  const hlExitCols: Col<HlExitMix>[] = [
    { key: 'kind', label: 'Exit kind', render: (r) => <Pill color={EXIT_COLOR[r.kind] ?? 'gray'}>{r.kind}</Pill> },
    { key: 'n', label: 'Trades', num: true, render: (r) => int(r.n) },
    { key: 'win_rate', label: 'Win rate', num: true, render: (r) => (r.win_rate == null ? '—' : pct(r.win_rate, 1, false)) },
    { key: 'mean_net_bp', label: 'Mean net', num: true, render: (r) => signed(r.mean_net_bp, fmtBp(r.mean_net_bp)) },
    { key: 'pnl_usd', label: 'PnL USD', num: true, render: (r) => signed(r.pnl_usd, usd(r.pnl_usd, 2, true)) },
  ]

  const exitCols: Col<RhExitMix>[] = [
    { key: 'kind', label: 'Exit kind', render: (r) => <Pill color={EXIT_COLOR[r.kind] ?? 'gray'}>{r.kind}</Pill> },
    { key: 'n', label: 'Trades', num: true, render: (r) => int(r.n) },
    { key: 'win_rate', label: 'Win rate', num: true, render: (r) => (r.win_rate == null ? '—' : pct(r.win_rate, 1, false)) },
    { key: 'mean_net_bp', label: 'Mean net', num: true, render: (r) => signed(r.mean_net_bp, fmtBp(r.mean_net_bp)) },
    { key: 'pnl_eth', label: 'PnL ETH', num: true, render: (r) => signed(r.pnl_eth, num(r.pnl_eth, 5, true)) },
  ]

  const qcCols: Col<RhQuoteClass>[] = [
    { key: 'quote_class', label: 'Quote class', render: (r) => <Pill color={QC_COLOR[r.quote_class] ?? 'gray'}>{r.quote_class}</Pill> },
    { key: 'n', label: 'Trades', num: true, render: (r) => int(r.n) },
    { key: 'win_rate', label: 'Win rate', num: true, render: (r) => (r.win_rate == null ? '—' : pct(r.win_rate, 1, false)) },
    { key: 'mean_net_bp', label: 'Mean net', num: true, render: (r) => signed(r.mean_net_bp, fmtBp(r.mean_net_bp)) },
    { key: 'pnl_eth', label: 'PnL ETH', num: true, render: (r) => signed(r.pnl_eth, num(r.pnl_eth, 5, true)) },
  ]

  return (
    <>
      <SpotHead title="Trades" icon="trades">
        {spotChain === 'rh' && (
          <div className="d-inline-flex align-items-center gap-2 flex-wrap">
            <label className="d-inline-flex align-items-center gap-2 m-0" htmlFor="spot-trades-book">
              <span className="form-label m-0">Book</span>
              <select
                id="spot-trades-book"
                name="spot-trades-book"
                className="form-select form-select-sm"
                style={{ width: 170 }}
                value={activeBook}
                onChange={(e) => setSelectedBook(e.target.value)}
              >
                {availBooks.map((b) => (
                  <option key={b} value={b}>{b}</option>
                ))}
              </select>
            </label>
            <label className="d-inline-flex align-items-center gap-2 m-0" htmlFor="spot-trades-limit">
              <span className="form-label m-0">Rows</span>
              <select
                id="spot-trades-limit"
                name="spot-trades-limit"
                className="form-select form-select-sm"
                style={{ width: 90 }}
                value={limit}
                onChange={(e) => setLimit(Number(e.target.value))}
              >
                {LIMITS.map((l) => (
                  <option key={l} value={l}>{l}</option>
                ))}
              </select>
            </label>
          </div>
        )}
        {spotChain === 'hl' && (
          <label className="d-inline-flex align-items-center gap-2 m-0" htmlFor="spot-trades-limit-hl">
            <span className="form-label m-0">Rows</span>
            <select
              id="spot-trades-limit-hl"
              name="spot-trades-limit-hl"
              className="form-select form-select-sm"
              style={{ width: 90 }}
              value={limit}
              onChange={(e) => setLimit(Number(e.target.value))}
            >
              {LIMITS.map((l) => (
                <option key={l} value={l}>{l}</option>
              ))}
            </select>
          </label>
        )}
      </SpotHead>

      <Loaded state={state} height={180}>
        {(d) => {
          if (d.chain === 'hl') {
            if (!d.enabled) {
              return <Callout kind="info">{d.note || 'Hyperliquid Spot is disabled (HL_SPOT_ENABLED=0).'}</Callout>
            }
            if (d.rows.length === 0 && (d.summary?.n ?? 0) === 0) {
              return (
                <Card title="Hyperliquid Spot trades" icon="trades" sub={d.book}>
                  <Callout kind="info" icon="database">
                    {d.note || 'No closed HL Spot trades yet. Collect history and run MR validation to start paper trading.'}
                  </Callout>
                  <Empty>
                    <div className="d-flex flex-column align-items-center gap-3 py-2">
                      <span>No closed trades in <code>{d.book}</code> yet while HL Spot data or paper trades accumulate.</span>
                      <div className="d-flex gap-2 flex-wrap justify-content-center">
                        <Link to="/spot/data" className="btn btn-sm btn-outline-light">
                          <Icon name="database" /> Inspect Spot Data
                        </Link>
                        <Link to="/spot/model" className="btn btn-sm btn-outline-light">
                          <Icon name="psychology" /> Open Spot Model
                        </Link>
                      </div>
                    </div>
                  </Empty>
                </Card>
              )
            }
            return (
              <>
                <WidgetGrid>
                  <Widget label="Trades" icon="count" value={int(d.summary.n)} delta={`${int(d.summary.wins)} winners`} tone="off" />
                  <Widget
                    label="Win rate"
                    icon="target"
                    value={d.summary.win_rate == null ? '—' : pct(d.summary.win_rate, 1, false)}
                    progress={d.summary.win_rate}
                    tone="off"
                  />
                  <Widget label="Profit factor" icon="chart" value={fmtPf(d.summary.profit_factor, d.summary.pf_infinite)} tone="off" />
                  <Widget label="Mean net" icon="up" value={fmtBp(d.summary.mean_net_bp)} tone="off" />
                  <Widget
                    label="Avg fees"
                    icon="receipt"
                    value={d.summary.avg_fee_drag_bp == null ? '—' : `${d.summary.avg_fee_drag_bp.toFixed(1)} bp`}
                    tone="off"
                  />
                  <Widget label="Avg hold" icon="time" value={fmtH(d.summary.avg_hold_h)} tone="off" />
                  <Widget label="Total PnL USD" icon="pnl" value={usd(d.summary.pnl_usd, 2, true)} delta={d.book} tone="off" />
                </WidgetGrid>

                <Card title="Exit-kind breakdown" icon="chart" sub={d.book}>
                  <DataTable
                    rows={d.exit_mix}
                    cols={hlExitCols}
                    filename={`spot_exit_mix_${d.book}`}
                    compact
                    search={false}
                    empty="No closed trades yet."
                  />
                </Card>

                <Card title="Closed trades" icon="trades" sub={`${d.book} · latest ${d.rows.length} trades`}>
                  <DataTable
                    rows={d.rows}
                    cols={hlTradeCols}
                    filename={`spot_trades_${d.book}`}
                    initialSort={{ key: 'closed_at', desc: true }}
                    empty={`No closed trades in ${d.book} yet.`}
                  />
                </Card>
              </>
            )
          }

          if (!d.enabled) {
            return <Callout kind="info">{d.message || 'Robinhood Chain Spot is disabled.'}</Callout>
          }

          return (
            <>
              <WidgetGrid>
                <Widget label="Trades" icon="count" value={int(d.summary.n)} delta={`${int(d.summary.wins)} winners`} tone="off" />
                <Widget
                  label="Win rate"
                  icon="target"
                  value={d.summary.win_rate == null ? '—' : pct(d.summary.win_rate, 1, false)}
                  progress={d.summary.win_rate}
                  tone="off"
                />
                <Widget label="Profit factor" icon="chart" value={fmtPf(d.summary.profit_factor, d.summary.pf_infinite)} tone="off" />
                <Widget
                  label="Mean net"
                  icon="up"
                  value={fmtBp(d.summary.mean_net_bp)}
                  delta={d.summary.avg_fee_drag_bp == null ? null : `Avg fees ${d.summary.avg_fee_drag_bp.toFixed(1)} bp`}
                  tone="off"
                />
                <Widget label="Avg hold" icon="time" value={fmtH(d.summary.avg_hold_h)} tone="off" />
                <Widget label="Total PnL" icon="pnl" value={`${num(d.summary.pnl_eth, 5, true)} ETH`} delta={d.book} tone="off" />
              </WidgetGrid>

              <div className="row gx-4">
                <div className="col-12 col-xl-6 d-flex">
                  <Card title="Exit-kind breakdown" icon="chart" sub={d.book} className="flex-fill">
                    <DataTable
                      rows={d.exit_mix}
                      cols={exitCols}
                      filename={`spot_exit_mix_${d.book}`}
                      compact
                      search={false}
                      empty="No closed trades yet."
                    />
                  </Card>
                </div>
                <div className="col-12 col-xl-6 d-flex">
                  <Card title="Quote-class breakdown" icon="layers" sub={d.book} className="flex-fill">
                    <DataTable
                      rows={d.quote_class}
                      cols={qcCols}
                      filename={`spot_qclass_${d.book}`}
                      compact
                      search={false}
                      empty="No closed trades yet."
                    />
                  </Card>
                </div>
              </div>

              <Card title="Closed trades" icon="trades" sub={`${d.book} · latest ${d.rows.length} trades`}>
                <DataTable
                  rows={d.rows}
                  cols={tradeCols}
                  filename={`spot_trades_${d.book}`}
                  initialSort={{ key: 'closed_at', desc: true }}
                  empty={`No closed trades in ${d.book} yet.`}
                />
              </Card>
            </>
          )
        }}
      </Loaded>
    </>
  )
}
