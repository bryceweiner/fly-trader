// Spot Trading Overview (/spot):
// - Robinhood Chain Spot: 1h mean-reversion paper/live books, training-wheels banner, equity curve,
//   open positions, exit-reason & quote-class breakdowns, and RH Spot wallet summary.
// - Hyperliquid Spot: stream status, Parquet inventory readiness, top liquid USDC pairs, HL Spot wallet summary,
//   plus paper_hl_spot 1h MR banner, KPIs, equity/drawdown curves, and open positions once a snapshot or paper state exists.
// Topic: fly_trader/ui/api/spot.py (`spot.overview`).
import { useState } from 'react'
import { Link } from 'react-router'
import { LineChart } from '../components/Charts'
import { DataTable, Pill, type Col } from '../components/DataTable'
import { SpotHead } from '../components/SpotHead'
import { Address, Callout, Caption, Card, Empty, Icon, Loaded, Progress, RowGroup, Segmented, Widget, WidgetGrid } from '../components/ui'
import { useApp } from '../context'
import { ago, amount, dt, int, num, pct, plain, safeHref, usd } from '../lib/format'
import { useNow, useStored, useTopic } from '../lib/hooks'

type RhBookSummary = {
  book: string
  unit: string
  capital: number
  wealth: number | null
  pnl_since_start: number | null
  realized_pnl: number
  drawdown: number | null
  peak: number | null
  exposure: number
  free_eth: number | null
  positions_value: number
  n_open: number
  closed: number
  wins: number
  win_rate: number | null
  profit_factor: number | null
  pf_infinite?: boolean
  ts: string | null
}

type RhOpenPos = {
  id: number
  book: string
  mint: string
  symbol: string
  strategy: string
  quote_class: string
  entry_px: number | null
  mark_px: number | null
  cost_eth: number
  ret_pct: number | null
  held_h: number | null
  max_hold_h: number | null
  stop_loss_frac: number | null
  opened_at: string | null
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

type RhMrStatus = {
  enabled: boolean
  source: string
  deployable: boolean
  training_wheels: boolean
  paper_open_positions: number
  live_open_positions: number
  open_positions: number
  strategy: string | null
  stop_loss_frac: number | null
  snapshot_id: number | null
  reason: string | null
}

type RhWallet = {
  chain: string
  unit: string
  address: string | null
  native: number | null
  error: string | null
  n_open: number
  positions: number
  price_usd: number | null
  native_usd: number | null
  positions_usd: number | null
  total_usd: number | null
}

type RhOverviewData = {
  enabled: true
  chain: 'rh'
  active_book: 'paper_rh_mr' | 'live_rh_spot'
  training_wheels: boolean
  mr_status: RhMrStatus
  books: { paper_rh_mr: RhBookSummary; live_rh_spot: RhBookSummary }
  wealth_series: [string, number][]
  drawdown_series: [string, number][]
  stats: {
    n: number
    wins: number
    win_rate: number | null
    profit_factor: number | null
    mean_net_bp: number | null
    avg_fee_drag_bp: number | null
    avg_hold_h: number | null
    pnl_eth: number
    n_open: number
    max_positions: number
    concurrency_label: string
  }
  exit_mix: RhExitMix[]
  quote_class: RhQuoteClass[]
  open_positions: RhOpenPos[]
  wallet: RhWallet
  observer: boolean
}

type HlPair = {
  pair: string
  hl_coin: string
  spot_idx: number | null
  mark_px: number | null
  mid_px: number | null
  day_ntl_vlm: number | null
  spread_bps: number | null
  l2_depth_usd: number | null
  eligible: boolean
  skip_reason: string | null
}

type HlWallet = {
  chain: string
  unit: string
  address: string | null
  native: number | null
  error: string | null
  total_usd: number | null
  spot_usdc_free: number | null
  spot_tokens_usd: number
  spot_token_count: number
  spot_holdings: { coin: string; total: number; hold: number; usd: number | null }[]
  open_orders: number
}

type HlStreamStatus = {
  running?: boolean
  connected?: boolean
  connected_raw?: boolean
  heartbeat_age_s?: number | null
  n_pairs?: number
  msgs?: number
  rows_recorded?: number
  rows_flushed?: number
  files_written?: number
  reconnects?: number
  last_msg_ts?: string | null
  last_sync_ts?: string | null
  last_error?: string | null
  updated_at?: string | null
}

type HlTrainingReady = {
  ready: boolean
  n_pairs: number
  ws_days: number
  ws_days_target: number
  bars_1m: number
  bars_15m?: number
  bars_1h: number
  bars_1d: number
  has_1h: boolean
  has_1d: boolean
  has_15m?: boolean
  total_mb: number
}

type HlMrStatus = {
  enabled: boolean
  source: string
  deployable: boolean
  training_wheels: boolean
  paper_open_positions: number
  live_open_positions: number
  open_positions: number
  strategy: string | null
  stop_loss_frac: number | null
  snapshot_id: number | null
  reason: string | null
  waiting_for_model?: boolean
  warm_pairs?: number | null
}

type HlPaperBook = {
  book: string
  unit: string
  capital: number
  wealth: number | null
  pnl_since_start: number | null
  realized_pnl: number
  drawdown: number | null
  peak: number | null
  cash_usd: number | null
  positions_usd: number
  n_open: number
  closed: number
  wins: number
  win_rate: number | null
  profit_factor: number | null
  pf_infinite?: boolean
  ts: string | null
}

type HlOpenPos = {
  id: number
  book: string
  pair: string
  hl_coin: string
  strategy: string
  entry_px: number | null
  mark_px: number | null
  qty: number | null
  notional_usd: number
  ret_pct: number | null
  held_h: number | null
  max_hold_h: number | null
  stop_loss_frac: number | null
  opened_at: string | null
}

type HlStats = {
  n: number
  wins: number
  win_rate: number | null
  profit_factor: number | null
  pf_infinite?: boolean
  mean_net_bp: number | null
  avg_fee_drag_bp: number | null
  avg_hold_h: number | null
  pnl_usd: number
  n_open: number
  max_positions: number
  concurrency_label: string
}

type HlExitMix = {
  kind: string
  n: number
  win_rate: number | null
  pnl_usd: number
  mean_net_bp: number | null
}

type HlOverviewData = {
  enabled: true
  chain: 'hl'
  mode: string
  stream_status: HlStreamStatus
  universe_summary: { total_usdc_pairs: number; eligible: number; top_pairs: HlPair[] }
  inventory: {
    history: Record<string, { n_pairs: number; n_bars: number; earliest: string | null; latest: string | null; mb: number }>
    ws: { n_days: number; earliest_day: string | null; latest_day: string | null; n_files: number; mb: number }
    total_mb: number
    pairs: string[]
  }
  wallet: HlWallet
  training_ready: HlTrainingReady
  mr_status?: HlMrStatus
  paper_book?: HlPaperBook
  wealth_series?: [string, number][]
  drawdown_series?: [string, number][]
  open_positions?: HlOpenPos[]
  exit_mix?: HlExitMix[]
  stats?: HlStats
  observer: boolean
}

type DisabledData = { enabled: false; chain: 'rh' | 'hl'; message?: string }
type SpotOverviewData = RhOverviewData | HlOverviewData | DisabledData

const QC_COLOR: Record<string, string> = { eth: 'blue', stock: 'violet', stable: 'green', btc: 'orange' }
const EXIT_COLOR: Record<string, string> = { mr_target: 'green', take_profit: 'teal', stop_loss: 'red', timeout: 'orange' }

const fmtBp = (x: number | null | undefined) => (x == null || !Number.isFinite(x) ? '—' : `${x >= 0 ? '+' : ''}${x.toFixed(1)} bp`)
const fmtH = (x: number | null | undefined) => (x == null || !Number.isFinite(x) ? '—' : `${x.toFixed(1)} h`)
const fmtPf = (x: number | null | undefined, inf?: boolean) => (inf ? '∞' : x == null || !Number.isFinite(x) ? '—' : x.toFixed(2))
const signedTone = (x: number | null | undefined) => (x == null || x === 0 ? '' : x > 0 ? 'text-pos' : 'text-neg')
const fmtSigned = (x: number | null | undefined, text: string) => <span className={signedTone(x)}>{text}</span>

const isEthAddr = (a: string | null | undefined): a is string => !!a && /^0x[0-9a-fA-F]{40}$/.test(a)

function RhView({ d }: { d: RhOverviewData }) {
  const [bookOverride, setBookOverride] = useState<'paper_rh_mr' | 'live_rh_spot' | null>(null)
  const [chartView, setChartView] = useStored<'wealth' | 'drawdown'>('spot_rh_chart_view', 'wealth')
  const hasBothBooks = !!d.books.paper_rh_mr && !!d.books.live_rh_spot
  const shownBookKey: 'paper_rh_mr' | 'live_rh_spot' =
    bookOverride && d.books[bookOverride] ? bookOverride : d.active_book
  const bk = d.books[shownBookKey]
  const activeBk = d.books[d.active_book]
  const isShowingActive = shownBookKey === d.active_book
  const mrLocked = d.training_wheels || !d.mr_status.deployable

  const posCols: Col<RhOpenPos>[] = [
    { key: 'symbol', label: 'Token', render: (r) => <span title={r.mint}>{r.symbol}</span> },
    { key: 'book', label: 'Book', render: (r) => <Pill color={r.book === 'live_rh_spot' ? 'magenta' : 'blue'}>{r.book === 'live_rh_spot' ? 'Live' : 'Paper'}</Pill> },
    { key: 'strategy', label: 'Strategy' },
    { key: 'quote_class', label: 'Quote', render: (r) => <Pill color={QC_COLOR[r.quote_class] ?? 'gray'}>{r.quote_class}</Pill> },
    { key: 'entry_px', label: 'Entry px', num: true, render: (r) => plain(r.entry_px, 6) },
    { key: 'mark_px', label: 'Mark px', num: true, render: (r) => plain(r.mark_px, 6) },
    { key: 'ret_pct', label: 'Unrl %', num: true, render: (r) => fmtSigned(r.ret_pct, r.ret_pct == null ? '—' : `${r.ret_pct >= 0 ? '+' : ''}${r.ret_pct.toFixed(2)}%`) },
    {
      key: 'held_h',
      label: 'Held / Max',
      num: true,
      render: (r) => `${r.held_h == null ? '—' : r.held_h.toFixed(1)} / ${r.max_hold_h == null ? '—' : r.max_hold_h.toFixed(0)} h`,
    },
    {
      key: 'stop_loss_frac',
      label: 'Stop-loss',
      num: true,
      render: (r) => {
        if (r.stop_loss_frac == null || r.stop_loss_frac <= 0) return 'None'
        const slPx = r.entry_px != null ? r.entry_px * (1 - r.stop_loss_frac) : null
        return `${(r.stop_loss_frac * 100).toFixed(0)}%${slPx != null ? ` (${plain(slPx, 5)})` : ''}`
      },
    },
    { key: 'cost_eth', label: 'Cost ETH', num: true, render: (r) => num(r.cost_eth, 5) },
  ]

  const exitCols: Col<RhExitMix>[] = [
    { key: 'kind', label: 'Exit reason', render: (r) => <Pill color={EXIT_COLOR[r.kind] ?? 'gray'}>{r.kind}</Pill> },
    { key: 'n', label: 'Trades', num: true, render: (r) => int(r.n) },
    { key: 'win_rate', label: 'Win rate', num: true, render: (r) => (r.win_rate == null ? '—' : pct(r.win_rate, 1, false)) },
    { key: 'mean_net_bp', label: 'Mean net', num: true, render: (r) => fmtSigned(r.mean_net_bp, fmtBp(r.mean_net_bp)) },
    { key: 'pnl_eth', label: 'PnL ETH', num: true, render: (r) => fmtSigned(r.pnl_eth, num(r.pnl_eth, 5, true)) },
  ]

  const qcCols: Col<RhQuoteClass>[] = [
    { key: 'quote_class', label: 'Quote class', render: (r) => <Pill color={QC_COLOR[r.quote_class] ?? 'gray'}>{r.quote_class}</Pill> },
    { key: 'n', label: 'Trades', num: true, render: (r) => int(r.n) },
    { key: 'win_rate', label: 'Win rate', num: true, render: (r) => (r.win_rate == null ? '—' : pct(r.win_rate, 1, false)) },
    { key: 'mean_net_bp', label: 'Mean net', num: true, render: (r) => fmtSigned(r.mean_net_bp, fmtBp(r.mean_net_bp)) },
    { key: 'pnl_eth', label: 'PnL ETH', num: true, render: (r) => fmtSigned(r.pnl_eth, num(r.pnl_eth, 5, true)) },
  ]

  const seriesData = chartView === 'wealth' ? d.wealth_series : d.drawdown_series

  return (
    <>
      {mrLocked && (
        <Callout kind="warning" icon="lock">
          <strong>Training wheels active — paper-only mode.</strong> Robinhood Chain 1h mean-reversion stays strictly in{' '}
          <code>paper_rh_mr</code> until a model passes walk-forward &amp; blind holdout validation. The live toggle on{' '}
          <Link to="/safety">Safety &amp; wallet (Circuit 6)</Link> stays locked until then.{' '}
          <Link to="/spot/model">Inspect validation gates →</Link>
        </Callout>
      )}

      <WidgetGrid>
        <Widget
          label={`Wealth (${d.active_book === 'live_rh_spot' ? 'live' : 'paper'})`}
          icon="wealth"
          value={amount(activeBk.wealth, 'ETH', 5)}
          color={d.active_book === 'live_rh_spot' ? 'magenta' : null}
          delta={activeBk.pnl_since_start != null ? `${activeBk.pnl_since_start >= 0 ? '+' : ''}${activeBk.pnl_since_start.toFixed(5)} ETH since start` : null}
          spark={d.wealth_series.length > 1 ? d.wealth_series.map((p) => p[1]) : null}
        />
        <Widget
          label="Realized PnL"
          icon="pnl"
          value={amount(activeBk.realized_pnl, 'ETH', 5, true)}
          delta={`${int(activeBk.closed)} closed trades`}
          tone="off"
        />
        <Widget
          label="Win rate / PF"
          icon="target"
          value={d.stats.win_rate == null ? '—' : pct(d.stats.win_rate, 1, false)}
          delta={`PF ${fmtPf(d.stats.profit_factor)}`}
          tone="off"
          progress={d.stats.win_rate}
        />
        <Widget
          label="Avg hold / Fee drag"
          icon="time"
          value={fmtH(d.stats.avg_hold_h)}
          delta={`Avg fees ${d.stats.avg_fee_drag_bp == null ? '—' : `${d.stats.avg_fee_drag_bp.toFixed(1)} bp`}`}
          tone="off"
        />
        <Widget
          label="Open concurrency"
          icon="open"
          value={d.stats.concurrency_label}
          delta={`${num(activeBk.exposure, 5)} ETH at cost`}
          tone="off"
          progress={d.stats.max_positions > 0 ? Math.min(1, d.stats.n_open / d.stats.max_positions) : null}
        />
        <Widget
          label="Mean net return"
          icon="up"
          value={fmtBp(d.stats.mean_net_bp)}
          delta={d.mr_status.strategy ? `Model: ${d.mr_status.strategy}` : 'No snapshot'}
          tone="off"
        />
      </WidgetGrid>

      <div className="row gx-4">
        <div className="col-12 col-xl-8 d-flex">
          <Card
            title="Equity curve"
            icon="candlestick"
            sub={`Active book: ${d.active_book}`}
            className="flex-fill"
            actions={
              <div className="d-flex gap-2 flex-wrap">
                {hasBothBooks && (
                  <Segmented
                    options={['paper_rh_mr', 'live_rh_spot'] as const}
                    value={shownBookKey}
                    onChange={setBookOverride}
                    labels={{ paper_rh_mr: 'Paper', live_rh_spot: 'Live' }}
                  />
                )}
                {isShowingActive && (
                  <Segmented
                    options={['wealth', 'drawdown'] as const}
                    value={chartView}
                    onChange={setChartView}
                    labels={{ wealth: 'Wealth', drawdown: 'Drawdown' }}
                  />
                )}
              </div>
            }
          >
            {isShowingActive ? (
              seriesData.length > 1 ? (
                <LineChart
                  series={[{ name: chartView === 'wealth' ? `${shownBookKey} (ETH)` : 'Drawdown', data: seriesData }]}
                  height={250}
                  yLabel={chartView === 'wealth' ? 'ETH' : 'Drawdown'}
                  yFormat={chartView === 'wealth' ? (v) => v.toFixed(4) : (v) => `${(v * 100).toFixed(1)}%`}
                  colors={chartView === 'drawdown' ? ['#ff4d6d'] : shownBookKey === 'live_rh_spot' ? ['#ff2fb9'] : ['#8b5cf6']}
                />
              ) : (
                <Empty>Not enough wealth marks recorded yet for <code>{shownBookKey}</code>.</Empty>
              )
            ) : (
              <div className="py-2">
                <Callout kind="info">
                  Showing summary for <code>{shownBookKey}</code> (equity time series streams for the active book{' '}
                  <code>{d.active_book}</code>).
                </Callout>
                <RowGroup
                  items={[
                    { label: 'Capital', value: amount(bk.capital, 'ETH', 4) },
                    { label: 'Wealth', value: amount(bk.wealth, 'ETH', 5) },
                    { label: 'Realized PnL', value: amount(bk.realized_pnl, 'ETH', 5, true) },
                    { label: 'Closed', value: int(bk.closed) },
                    { label: 'Win rate', value: bk.win_rate == null ? '—' : pct(bk.win_rate, 1, false) },
                    { label: 'Drawdown', value: pct(bk.drawdown, 2, false) },
                  ]}
                />
              </div>
            )}
          </Card>
        </div>

        <div className="col-12 col-xl-4 d-flex">
          <Card
            title="RH Spot wallet"
            icon="wallet"
            sub="Dedicated wallet (distinct from RH Memecoins)"
            className="flex-fill"
            actions={
              <Link to="/safety" className="btn btn-sm btn-outline-light">
                <Icon name="shield" /> Manage
              </Link>
            }
          >
            {d.wallet.error && <Callout kind="error">{d.wallet.error}</Callout>}
            {!d.wallet.address ? (
              <Empty>
                No Robinhood Chain Spot wallet configured yet.{' '}
                <Link to="/safety">Create, fund, or withdraw on Safety &amp; wallet →</Link>
              </Empty>
            ) : (
              <>
                <div className="mb-3">
                  <Caption>Address</Caption>
                  <Address value={d.wallet.address} />
                </div>
                <RowGroup
                  items={[
                    { label: 'ETH balance', value: amount(d.wallet.native, 'ETH', 5) },
                    { label: 'Balance USD', value: usd(d.wallet.native_usd) },
                    { label: 'Total USD', value: usd(d.wallet.total_usd) },
                    { label: 'Open live', value: int(d.wallet.n_open) },
                  ]}
                />
                <div className="mt-3">
                  <Caption>
                    Use <Link to="/safety">Safety &amp; wallet</Link> to create, fund, or withdraw ETH.
                  </Caption>
                </div>
              </>
            )}
          </Card>
        </div>
      </div>

      <Card title="Open spot positions" icon="open" sub={`${d.open_positions.length} open across RH Spot books`}>
        <DataTable
          rows={d.open_positions}
          cols={posCols}
          filename="rh_spot_open_positions"
          empty="No open RH Spot positions."
          initialSort={{ key: 'held_h', desc: true }}
        />
      </Card>

      <div className="row gx-4">
        <div className="col-12 col-xl-6 d-flex">
          <Card title="Exit-reason breakdown" icon="chart" sub={`Closed trades (${d.active_book})`} className="flex-fill">
            <DataTable
              rows={d.exit_mix}
              cols={exitCols}
              filename="rh_spot_exit_mix"
              compact
              search={false}
              empty="No closed trades yet."
            />
          </Card>
        </div>
        <div className="col-12 col-xl-6 d-flex">
          <Card title="Quote-class breakdown" icon="layers" sub={`eth · stock · stable · btc (${d.active_book})`} className="flex-fill">
            <DataTable
              rows={d.quote_class}
              cols={qcCols}
              filename="rh_spot_quote_class"
              compact
              search={false}
              empty="No closed trades yet."
            />
          </Card>
        </div>
      </div>
    </>
  )
}

function HlView({ d }: { d: HlOverviewData }) {
  const now = useNow(5000)
  const st = d.stream_status
  const stateLabel = st.connected ? 'Connected' : st.running ? 'Connecting' : 'Stopped'
  const stateColor = st.connected ? 'success' : st.running ? 'warning' : 'danger'
  const ready = d.training_ready
  const dayFrac = ready.ws_days_target > 0 ? ready.ws_days / ready.ws_days_target : 0
  const explorerHref = isEthAddr(d.wallet.address)
    ? safeHref(`https://app.hyperliquid.xyz/explorer/address/${d.wallet.address}`)
    : null

  const mr = d.mr_status
  const paper = d.paper_book
  const wealthSeries = d.wealth_series ?? []
  const drawdownSeries = d.drawdown_series ?? []
  const openPos = d.open_positions ?? []
  const exitMix = d.exit_mix ?? []
  const stats = d.stats
  const pfVal = stats?.profit_factor ?? paper?.profit_factor
  const pfInf = Boolean(stats?.pf_infinite || paper?.pf_infinite)
  const hasSnapshot = mr?.snapshot_id != null
  const hasPaperState =
    hasSnapshot ||
    paper?.wealth != null ||
    (paper?.closed ?? 0) > 0 ||
    (paper?.n_open ?? 0) > 0 ||
    openPos.length > 0 ||
    wealthSeries.length > 0
  const mrLocked = mr ? Boolean(mr.training_wheels || !mr.deployable) : true

  const hlPosCols: Col<HlOpenPos>[] = [
    { key: 'pair', label: 'Pair', render: (r) => <span title={r.hl_coin}>{r.pair}</span> },
    { key: 'strategy', label: 'Strategy' },
    { key: 'entry_px', label: 'Entry px', num: true, render: (r) => plain(r.entry_px, 6) },
    { key: 'mark_px', label: 'Mark px', num: true, render: (r) => plain(r.mark_px, 6) },
    { key: 'notional_usd', label: 'Notional USD', num: true, render: (r) => usd(r.notional_usd) },
    {
      key: 'ret_pct',
      label: 'Return %',
      num: true,
      render: (r) => fmtSigned(r.ret_pct, r.ret_pct == null ? '—' : `${r.ret_pct >= 0 ? '+' : ''}${r.ret_pct.toFixed(2)}%`),
    },
    {
      key: 'held_h',
      label: 'Held / Max',
      num: true,
      render: (r) => `${r.held_h == null ? '—' : r.held_h.toFixed(1)} / ${r.max_hold_h == null ? '—' : r.max_hold_h.toFixed(0)} h`,
    },
    {
      key: 'stop_loss_frac',
      label: 'Stop-loss',
      num: true,
      render: (r) => {
        if (r.stop_loss_frac == null || r.stop_loss_frac <= 0) return 'None'
        const slPx = r.entry_px != null ? r.entry_px * (1 - r.stop_loss_frac) : null
        return `${(r.stop_loss_frac * 100).toFixed(0)}%${slPx != null ? ` (${plain(slPx, 5)})` : ''}`
      },
    },
  ]

  const hlExitCols: Col<HlExitMix>[] = [
    { key: 'kind', label: 'Exit reason', render: (r) => <Pill color={EXIT_COLOR[r.kind] ?? 'gray'}>{r.kind}</Pill> },
    { key: 'n', label: 'Trades', num: true, render: (r) => int(r.n) },
    { key: 'win_rate', label: 'Win rate', num: true, render: (r) => (r.win_rate == null ? '—' : pct(r.win_rate, 1, false)) },
    { key: 'mean_net_bp', label: 'Mean net', num: true, render: (r) => fmtSigned(r.mean_net_bp, fmtBp(r.mean_net_bp)) },
    { key: 'pnl_usd', label: 'PnL USD', num: true, render: (r) => fmtSigned(r.pnl_usd, usd(r.pnl_usd, 2, true)) },
  ]

  const pairCols: Col<HlPair>[] = [
    { key: 'pair', label: 'Pair' },
    { key: 'hl_coin', label: 'Wire coin', render: (r) => <code>{r.hl_coin}</code> },
    { key: 'mark_px', label: 'Mark px', num: true, render: (r) => plain(r.mark_px, 6) },
    { key: 'day_ntl_vlm', label: '24h vol USD', num: true, render: (r) => usd(r.day_ntl_vlm, 0) },
    { key: 'spread_bps', label: 'Spread bps', num: true, render: (r) => (r.spread_bps == null ? '—' : r.spread_bps.toFixed(1)) },
    { key: 'l2_depth_usd', label: 'L2 depth USD', num: true, render: (r) => usd(r.l2_depth_usd, 0) },
    { key: 'eligible', label: 'Eligible', render: (r) => <Pill color={r.eligible ? 'green' : 'gray'}>{r.eligible ? 'Eligible' : 'Skipped'}</Pill> },
  ]

  return (
    <>
      {hasPaperState && (
        <>
          <Callout kind={mrLocked ? 'warning' : 'success'} icon={mrLocked ? 'lock' : 'success'}>
            {mrLocked ? (
              <>
                <strong>Training wheels active — paper-only mode (<code>paper_hl_spot</code>).</strong>{' '}
                Hyperliquid Spot 1h MR runs in paper mode until a model passes walk-forward, blind holdout, and stress gates.
                {mr?.snapshot_id != null ? ` Latest snapshot #${mr.snapshot_id} (${mr.strategy ?? '—'}).` : ''}{' '}
                <Link to="/spot/model">Inspect validation gates →</Link> · <Link to="/safety">Safety &amp; wallet (Circuit 7) →</Link>
              </>
            ) : (
              <>
                <strong>Deployable <code>hl_spot_mr_1h</code> snapshot #{mr?.snapshot_id}</strong> ({mr?.strategy ?? '—'}).{' '}
                Live execution is not yet wired on Circuit 7 (paper-only forward tracking).{' '}
                <Link to="/safety">Safety &amp; wallet (Circuit 7) →</Link> ·{' '}
                <Link to="/spot/model">Model &amp; validation →</Link>
              </>
            )}
          </Callout>

          <WidgetGrid>
            <Widget
              label="Equity (paper_hl_spot)"
              icon="wealth"
              value={usd(paper?.wealth)}
              delta={paper?.pnl_since_start != null ? `${usd(paper.pnl_since_start, 2, true)} since start` : paper ? `cap ${usd(paper.capital)}` : null}
              spark={wealthSeries.length > 1 ? wealthSeries.map((p) => p[1]) : null}
            />
            <Widget
              label="PnL (realized)"
              icon="pnl"
              value={usd(paper?.realized_pnl ?? stats?.pnl_usd ?? 0, 2, true)}
              delta={`${int(paper?.closed ?? stats?.n ?? 0)} closed trades`}
              tone="off"
            />
            <Widget
              label="Win rate"
              icon="target"
              value={stats?.win_rate == null ? '—' : pct(stats.win_rate, 1, false)}
              delta={stats ? `${int(stats.wins)} / ${int(stats.n)} winners` : null}
              tone="off"
              progress={stats?.win_rate ?? null}
            />
            <Widget
              label="Profit factor"
              icon="chart"
              value={fmtPf(pfVal, pfInf)}
              delta={mr?.strategy ? `Model: ${mr.strategy}` : 'Waiting for model'}
              tone="off"
            />
            <Widget
              label="Mean net bp"
              icon="up"
              value={fmtBp(stats?.mean_net_bp)}
              delta={stats?.avg_hold_h == null ? null : `Avg hold ${fmtH(stats.avg_hold_h)}`}
              tone="off"
            />
            <Widget
              label="Fee drag"
              icon="receipt"
              value={stats?.avg_fee_drag_bp == null ? '—' : `${stats.avg_fee_drag_bp.toFixed(1)} bp`}
              delta="avg round-trip"
              tone="off"
            />
            <Widget
              label="Concurrency"
              icon="open"
              value={stats?.concurrency_label ?? `${int(openPos.length)}`}
              delta={`${usd(paper?.positions_usd ?? 0)} deployed`}
              tone="off"
              progress={stats && stats.max_positions > 0 ? Math.min(1, stats.n_open / stats.max_positions) : null}
            />
          </WidgetGrid>

          <div className="row gx-4">
            <div className="col-12 col-xl-6 d-flex">
              <Card title="Equity curve (paper_hl_spot)" icon="candlestick" sub="USD mark-to-market" className="flex-fill">
                {wealthSeries.length > 1 ? (
                  <LineChart
                    series={[{ name: 'paper_hl_spot (USD)', data: wealthSeries }]}
                    height={230}
                    yLabel="USD"
                    yFormat={(v) => `$${v.toFixed(2)}`}
                    colors={['#8b5cf6']}
                  />
                ) : (
                  <Empty>Not enough equity marks recorded yet for <code>paper_hl_spot</code>.</Empty>
                )}
              </Card>
            </div>
            <div className="col-12 col-xl-6 d-flex">
              <Card title="Drawdown (paper_hl_spot)" icon="drawdown" sub="Fraction below peak equity" className="flex-fill">
                {drawdownSeries.length > 1 ? (
                  <LineChart
                    series={[{ name: 'Drawdown', data: drawdownSeries }]}
                    height={230}
                    yLabel="Drawdown"
                    yFormat={(v) => `${(v * 100).toFixed(2)}%`}
                    colors={['#ff4d6d']}
                  />
                ) : (
                  <Empty>Not enough drawdown marks recorded yet for <code>paper_hl_spot</code>.</Empty>
                )}
              </Card>
            </div>
          </div>

          <Card title="Open paper positions" icon="open" sub={`${openPos.length} open in paper_hl_spot`}>
            <DataTable
              rows={openPos}
              cols={hlPosCols}
              filename="hl_spot_open_positions"
              empty="No open paper_hl_spot positions."
              initialSort={{ key: 'held_h', desc: true }}
            />
          </Card>

          {exitMix.length > 0 && (
            <Card title="Exit-reason breakdown" icon="chart" sub="Closed trades (paper_hl_spot)">
              <DataTable
                rows={exitMix}
                cols={hlExitCols}
                filename="hl_spot_exit_mix"
                compact
                search={false}
                empty="No closed trades yet."
              />
            </Card>
          )}
        </>
      )}

      <WidgetGrid>
        <Widget
          label="hl_spot_stream"
          icon="sensors"
          value={stateLabel}
          color={stateColor}
          delta={
            st.heartbeat_age_s != null
              ? `heartbeat ${st.heartbeat_age_s.toFixed(0)}s ago`
              : st.last_msg_ts
                ? `last msg ${ago(st.last_msg_ts, now)}`
                : st.updated_at
                  ? `updated ${ago(st.updated_at, now)}`
                  : 'no heartbeat'
          }
          tone="off"
        />
        <Widget
          label="USDC pairs synced"
          icon="database"
          value={int(d.universe_summary.total_usdc_pairs)}
          delta={st.last_sync_ts ? `synced ${ago(st.last_sync_ts, now)}` : null}
          tone="off"
        />
        <Widget
          label="Eligible streaming"
          icon="pulse"
          value={int(d.universe_summary.eligible)}
          delta={`${int(st.msgs ?? 0)} WS msgs`}
          tone="off"
          progress={d.universe_summary.total_usdc_pairs > 0 ? d.universe_summary.eligible / d.universe_summary.total_usdc_pairs : null}
        />
        <Widget
          label="Parquet disk"
          icon="savings"
          value={`${num(d.inventory.total_mb, 2)} MB`}
          delta={`${int(d.inventory.ws.n_days)} WS days · ${int(d.inventory.pairs.length)} pairs`}
          tone="off"
        />
      </WidgetGrid>

      <Callout kind={d.mode === 'paper' ? 'info' : ready.ready ? 'success' : 'info'} icon={d.mode === 'paper' ? 'candlestick' : 'database'}>
        <div className="d-flex flex-column gap-1 w-100">
          <div>
            {d.mode === 'paper' ? (
              <>
                <strong>Paper forward-tracking active (<code>paper_hl_spot</code>):</strong>{' '}
                Live HL Spot order execution is not wired yet; paper positions run automatically on the latest validated snapshot.{' '}
              </>
            ) : (
              <>
                <strong>Data collection phase:</strong> HL Spot paper forward tracking follows native candle backfills &amp; model training.{' '}
                {ready.ready
                  ? 'Minimum training backfill targets are met.'
                  : `Backfilling native 1d/1h/15m candles and streaming WS Parquet history (${ready.ws_days} / ${ready.ws_days_target} days info).`}{' '}
              </>
            )}
            <Link to="/spot/data">Open Spot Data →</Link> · <Link to="/spot/model">Readiness checklist →</Link>
          </div>
          <Progress
            value={dayFrac}
            text={`1d: ${int(ready.bars_1d)} · 1h: ${int(ready.bars_1h)} · 15m: ${int(ready.bars_15m ?? 0)} · 1m: ${int(ready.bars_1m)} · WS history: ${ready.ws_days} / ${ready.ws_days_target} d (info)`}
          />
        </div>
      </Callout>

      {st.last_error && (
        <Callout kind="warning" icon="warning">
          Stream notice: {st.last_error}
        </Callout>
      )}

      <div className="row gx-4">
        <div className="col-12 col-xl-8 d-flex">
          <Card
            title="Top liquid USDC pairs"
            icon="chart"
            sub={`Preview of top ${d.universe_summary.top_pairs.length} by 24h volume`}
            className="flex-fill"
            actions={
              <Link to="/spot/data" className="btn btn-sm btn-outline-light">
                Full universe
              </Link>
            }
          >
            <DataTable
              rows={d.universe_summary.top_pairs}
              cols={pairCols}
              filename="hl_spot_top_pairs"
              compact
              search={false}
              pageSize={10}
              empty="No HL Spot universe snapshots yet. Run sync/stream or backfill on Spot Data."
            />
          </Card>
        </div>

        <div className="col-12 col-xl-4 d-flex">
          <Card
            title="HL Spot wallet"
            icon="wallet"
            sub="Dedicated Hyperliquid Spot account"
            className="flex-fill"
            actions={
              <Link to="/safety" className="btn btn-sm btn-outline-light">
                <Icon name="shield" /> Manage
              </Link>
            }
          >
            {d.wallet.error && <Callout kind="error">{d.wallet.error}</Callout>}
            {!d.wallet.address ? (
              <Empty>
                No Hyperliquid Spot wallet address configured yet.{' '}
                <Link to="/safety">Set up on Safety &amp; wallet →</Link>
              </Empty>
            ) : (
              <>
                <div className="mb-3">
                  <Caption>Address</Caption>
                  <Address value={d.wallet.address} />
                  {explorerHref && (
                    <a href={explorerHref} target="_blank" rel="noopener noreferrer" className="small d-inline-flex align-items-center gap-1 mt-1">
                      <Icon name="external" /> Hyperliquid explorer
                    </a>
                  )}
                </div>
                <RowGroup
                  items={[
                    { label: 'USDC free', value: usd(d.wallet.spot_usdc_free) },
                    { label: 'Tokens USD', value: usd(d.wallet.spot_tokens_usd) },
                    { label: 'Token count', value: int(d.wallet.spot_token_count) },
                    { label: 'Open orders', value: int(d.wallet.open_orders) },
                  ]}
                />
                {d.wallet.spot_holdings.length > 0 && (
                  <div className="mt-3">
                    <Caption>Top holdings</Caption>
                    <ul className="kv">
                      {d.wallet.spot_holdings.slice(0, 6).map((h) => (
                        <li key={h.coin}>
                          <span>{h.coin}</span>
                          <span className="v">
                            {num(h.total, 4)} {h.usd != null ? `(${usd(h.usd)})` : ''}
                          </span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
                <div className="mt-3">
                  <Caption>
                    Deposits &amp; withdrawals use the Hyperliquid bridge UI. <Link to="/safety">Safety &amp; wallet →</Link>
                  </Caption>
                </div>
              </>
            )}
          </Card>
        </div>
      </div>

      {d.inventory.ws.latest_day && (
        <Caption>
          Latest WS Parquet partition: {d.inventory.ws.latest_day} ({dt(st.updated_at, true)} UTC heartbeat).
        </Caption>
      )}
    </>
  )
}

export default function SpotOverview() {
  const { spotChain } = useApp()
  const state = useTopic<SpotOverviewData>('spot.overview', { chain: spotChain })
  return (
    <>
      <SpotHead title="Overview" icon="dashboard" />
      <Loaded state={state} height={180}>
        {(d) => {
          if (!d.enabled) return <Callout kind="info">{d.message || 'This spot venue is disabled.'}</Callout>
          return d.chain === 'rh' ? <RhView d={d} /> : <HlView d={d} />
        }}
      </Loaded>
    </>
  )
}
