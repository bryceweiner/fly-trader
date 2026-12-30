// Unified Perps — Hyperliquid v2.1 Execution Contract page (Swing 4h + Intraday 15m MTF OHLC + Live).
// Topics & actions: fly_trader/ui/api/hl_v2.py.
import { useEffect, useMemo, useState } from 'react'
import { useApp } from '../context'
import { useTopic, type TopicState } from '../lib/hooks'
import { dt, feeImpactUsd, int, num, pct, usd } from '../lib/format'
import { ActionButton } from '../components/feedback'
import { Callout, Card, Empty, Loaded, Segmented, Widget, WidgetGrid } from '../components/ui'
import { DataTable, Pill, type Col } from '../components/DataTable'
import { LineChart } from '../components/Charts'
import { PageHead } from '../components/ChainPicker'

const TABS = ['Contract deck', 'Validation & trials', 'Trades & markouts'] as const
type Tab = (typeof TABS)[number]
type Dormant = { dormant: true }

type BookSummary = {
  book: string
  label: string
  model_id: number | null
  model_family: string | null
  model_state: string | null
  updated_at: string | null
  adaptive_alloc: Record<string, unknown> | null
  equity_usd: number | null
  start_equity_usd: number
  pnl_total_usd: number | null
  unrealized_usd: number
  realized_usd: number
  realized_net_usd: number
  fee_usd: number
  funding_usd: number
  gross_leverage: number
  net_beta: number
  cvar_99_usd: number
  n_open: number
  kill_tier: number
}

type OverviewData = {
  version: string
  book: string
  books: Record<string, string>
  book_summaries: BookSummary[]
  live_enabled: boolean
  live_open?: number
  wallet_set: boolean
  agent_key_set: boolean
  capital_usd: number
  kelly_frac: number
  max_gross_lev: number
  max_asset_frac: number
  status: Record<string, unknown>
  status_updated_at: string | null
  equity: {
    equity_usd: number | null; start_equity_usd: number; pnl_total_usd: number | null
    cash_usd: number | null; unrealized_usd: number; realized_usd: number; realized_net_usd: number
    fee_usd: number; funding_usd: number; gross_leverage: number; net_beta: number; cvar_99_usd: number
    n_open: number; kill_tier: number; quota_util: number; spark: number[]
  }
  circuit: { paused: boolean; kill_switch: boolean; kill_reason: string | null; fail_count: number; tripped: boolean }
  reconcile: { ok: boolean | null; ts: string | null; equity_gap_usd: number | null; orphan_orders: number }
  universe: Array<{
    asset: string; asset_idx: number; sz_decimals: number; max_leverage: number; mark_px: number | null
    funding_ann: number | null; premium_bps: number | null; oi_usd: number | null; day_ntl_vlm: number | null
    spread_bps: number | null; l2_depth_usd: number | null; sar_bps: number | null; eligible: boolean; skip_reason: string | null
  }>
  drift_events: Array<{ id: number; ts: string; detector: string; tier: number; metric: number; threshold: number; message: string }>
  rules_checklists?: { updated_at?: string; timeframe?: string; bar_ts?: string; items?: Record<string, Record<string, unknown>> } | null
  fly_checklists?: {
    updated_at?: string; timeframe?: string; bar_ts?: string; sweet_min?: number; cost_floor_bps?: number
    theta_exec?: Record<string, number>; bitter_max?: Record<string, number>
    pam_total?: number; ppl1_total?: number; drift?: number; alpha?: number; learning_frozen?: boolean
    items?: Record<string, Record<string, unknown>>
  } | null
  fly_status?: Record<string, unknown>
  tax_drag_hurdle: number
}

type ModelRec = { id: number; ts: string; family: string; sha256?: string | null; deployable: boolean; reason: string; metrics: Record<string, unknown> }

type ValidationData = {
  models: ModelRec[]
  latest: ModelRec | null
  latest_swing: ModelRec | null
  latest_rules: ModelRec | null
  latest_hl_fly: ModelRec | null
  latest_intraday: ModelRec | null
  trials: Array<{
    id: number; ts: string; family: string; n_trades: number; n_days: number; mean_bps: number | null
    sharpe: number | null; dsr: number | null; psr: number | null; pbo: number | null; spa_p: number | null
    boot_ci_lo: number | null; double_fric_bps: number | null; neff_at_eval: number | null; promoted: boolean; reason: string
  }>
  n_trials_total: number
  n_promoted: number
}

type TradesData = {
  book: string
  live_enabled?: boolean
  live_open?: number
  open_positions: Array<Record<string, unknown>>
  closed_positions: Array<Record<string, unknown>>
  intents: Array<Record<string, unknown>>
  markouts: Array<Record<string, unknown>>
  equity_curve: [string, number][]
}

const isDormant = (x: unknown): x is Dormant => !!x && typeof x === 'object' && 'dormant' in x && !!(x as Dormant).dormant
const TIER_COLOR = ['green', 'orange', 'red', 'red'] as const
const TIER_LABEL = ['Tier 0 · Nominal', 'Tier 1 · 0.5× warning', 'Tier 2 · Paused', 'Tier 3 · Hard kill'] as const
const BOOK_OPTS = ['shadow_hl_v2', 'shadow_hl_intraday', 'shadow_hl_fly', 'live_hl_v2'] as const
export type HlBook = (typeof BOOK_OPTS)[number]
const BOOK_LABEL: Record<string, string> = {
  shadow_hl_v2: 'Swing 4h',
  shadow_hl_intraday: 'Rules Go/No-Go',
  shadow_hl_fly: 'HL Fly',
  live_hl_v2: 'Live',
}

export function hlShowLive(data: { live_enabled?: boolean; live_open?: number } | undefined): boolean {
  return Boolean(data?.live_enabled || (data?.live_open ?? 0) > 0)
}

export function hlBookOptions(showLive: boolean): readonly HlBook[] {
  return showLive ? BOOK_OPTS : BOOK_OPTS.filter((b) => b !== 'live_hl_v2')
}

export function hlTopicParams(selectedBook: string): Record<string, string> {
  return selectedBook ? { book: selectedBook } : {}
}

export function resolveHlBook(
  selectedBook: string,
  serverBook: string | undefined,
  bookOpts: readonly string[],
): string {
  if (selectedBook && bookOpts.includes(selectedBook)) return selectedBook
  if (serverBook && bookOpts.includes(serverBook)) return serverBook
  return bookOpts[0] ?? 'shadow_hl_v2'
}

export type FlattenModalSpec = {
  targetBook: string
  isLive: boolean
  title: string
  body: string
  confirmLabel: string
  danger: true
}

export function buildHlFlattenConfirm(
  resolvedBook: string,
  opts: { liveEnabled?: boolean; liveOpen?: number } = {},
): FlattenModalSpec {
  const targetBook = (resolvedBook || '').trim() || 'shadow_hl_v2'
  const isLive = targetBook === 'live_hl_v2'
  const label = BOOK_LABEL[targetBook]
  if (isLive) {
    const exitsOnlyNote = !opts.liveEnabled && (opts.liveOpen ?? 0) > 0
      ? ' HL_LIVE_ENABLED=0 (exits-only mode): live exchange liquidation remains active to close open exchange positions.'
      : ''
    return {
      targetBook,
      isLive: true,
      title: `Flatten ${targetBook} (LIVE EXCHANGE)?`,
      body: `LIVE EXCHANGE LIQUIDATION on ${targetBook}: pauses circuit 5, cancels resting live exchange orders, and submits reduceOnly IOC closes for every open live Hyperliquid position.${exitsOnlyNote}`,
      confirmLabel: `Flatten ${targetBook} (LIVE)`,
      danger: true,
    }
  }
  const paperTag = label ? `paper · ${label}` : 'paper'
  return {
    targetBook,
    isLive: false,
    title: `Flatten ${targetBook} (${paperTag})?`,
    body: `Paper flatten on ${targetBook}: pauses circuit 5, cancels simulated resting orders, and closes every open paper position on ${targetBook} (no live exchange orders will be sent).`,
    confirmLabel: `Flatten ${targetBook} (paper)`,
    danger: true,
  }
}

function DisabledNotice() {
  return (
    <Callout kind="info">
      Perps (Hyperliquid v2.1) is disabled on this install. Set <code>HL_ENABLED=1</code> in <code>.env</code> and restart the console
      to activate the unified WebSocket recorder, validation suite, and execution contract deck (live trading stays default-deny behind <code>HL_LIVE_ENABLED=0</code>).
    </Callout>
  )
}

export default function Hyperliquid() {
  const { meta } = useApp()
  const [tab, setTab] = useState<Tab>('Contract deck')
  const [selectedBook, setSelectedBook] = useState<string>('')
  const off = meta !== undefined && !meta.hyperliquid
  const ov = useTopic<OverviewData | Dormant>('hl.overview', hlTopicParams(selectedBook), !off)
  const dormant = isDormant(ov.data)
  const ovData: OverviewData | undefined = ov.data && !isDormant(ov.data) ? ov.data : undefined
  const [lastOv, setLastOv] = useState<OverviewData | undefined>(undefined)
  useEffect(() => {
    if (ovData) setLastOv(ovData)
    else if (dormant) setLastOv(undefined)
  }, [ovData, dormant])
  const metaOv = ovData ?? lastOv
  const showLive = hlShowLive(metaOv)
  const bookOpts = useMemo(() => hlBookOptions(showLive), [showLive])
  const activeBook = resolveHlBook(selectedBook, metaOv?.book, bookOpts)
  const selectedValid = !selectedBook || bookOpts.includes(selectedBook as HlBook)
  useEffect(() => {
    if (ovData && selectedBook && !selectedValid) {
      setSelectedBook('')
    }
  }, [ovData, selectedBook, selectedValid])
  const tradesBook = selectedBook && selectedValid ? selectedBook : ''
  return (
    <>
      <PageHead title="Perps — Hyperliquid v2" icon="bx-line-chart" chain={false} status={!off}>
        {!off && !dormant && (
          <div className="d-flex flex-wrap gap-2">
            {tab !== 'Validation & trials' && metaOv && (
              <Segmented options={bookOpts.map((b) => BOOK_LABEL[b])} value={BOOK_LABEL[activeBook]}
                onChange={(lbl) => setSelectedBook(bookOpts.find((b) => BOOK_LABEL[b] === lbl) ?? '')} />
            )}
            <Segmented options={TABS} value={tab} onChange={setTab} />
          </div>
        )}
      </PageHead>
      {off ? <DisabledNotice /> : tab === 'Contract deck' ? <DeckTab book={activeBook} state={ov} /> : tab === 'Validation & trials' ? <ValidationTab /> : <TradesTab book={tradesBook} />}
    </>
  )
}

function DeckTab({ book, state: s }: { book: string; state: TopicState<OverviewData | Dormant> }) {
  const { meta } = useApp()
  const restricted = Boolean(meta?.remote_restricted)
  const rHelp = restricted ? 'Disabled in HTTPS remote mode.' : undefined
  if (isDormant(s.data)) return <DisabledNotice />
  return (
    <Loaded state={s} height={240}>
      {(d) => {
        if (isDormant(d)) return <DisabledNotice />
        const st = d.status ?? {}
        const alloc = (st.adaptive_alloc && typeof st.adaptive_alloc === 'object' ? st.adaptive_alloc : null) as Record<string, number | string> | null
        const tier = Math.max(0, Math.min(3, d.equity.kill_tier))
        const startEq = d.equity.start_equity_usd ?? d.capital_usd
        const eq = d.equity.equity_usd ?? startEq
        const pnl = d.equity.pnl_total_usd ?? (eq - startEq)
        const uniCols: Col<OverviewData['universe'][number]>[] = [
          { key: 'asset', label: 'asset', render: (r) => <strong>{r.asset}</strong> },
          { key: 'eligible', label: 'status', render: (r) => <Pill color={r.eligible ? 'green' : 'gray'}>{r.eligible ? 'eligible' : 'skip'}</Pill> },
          { key: 'mark_px', label: 'mark', num: true, render: (r) => num(r.mark_px, 4) },
          { key: 'funding_ann', label: 'fund/yr', num: true, render: (r) => r.funding_ann == null ? '—' : pct(r.funding_ann, 1) },
          { key: 'premium_bps', label: 'prem (bps)', num: true, render: (r) => num(r.premium_bps, 1, true) },
          { key: 'oi_usd', label: 'OI', num: true, render: (r) => r.oi_usd == null ? '—' : `$${(r.oi_usd / 1e6).toFixed(1)}M` },
          { key: 'day_ntl_vlm', label: '24h vol', num: true, render: (r) => r.day_ntl_vlm == null ? '—' : `$${(r.day_ntl_vlm / 1e6).toFixed(1)}M` },
          { key: 'spread_bps', label: 'spr', num: true, render: (r) => num(r.spread_bps, 1) },
          { key: 'sar_bps', label: 'SaR', num: true, render: (r) => num(r.sar_bps, 1) },
          { key: 'skip_reason', label: 'note', wrap: true, render: (r) => r.skip_reason ?? '—' },
        ]
        const resolvedBook = d.book || book || 'shadow_hl_v2'
        const flatten = buildHlFlattenConfirm(resolvedBook, { liveEnabled: d.live_enabled, liveOpen: d.live_open })
        const modeDesc = d.live_enabled
          ? 'LIVE enabled'
          : (d.live_open ?? 0) > 0
            ? `LIVE exits-only (${int(d.live_open)} open, HL_LIVE_ENABLED=0)`
            : 'Shadow-live only (HL_LIVE_ENABLED=0)'
        return (
          <>
            <WidgetGrid>
              <Widget label={`Equity (${d.book})`} value={usd(eq, 2)} delta={`${usd(pnl, 2, true)} vs ${usd(startEq, 0)}`}
                icon="wealth" spark={d.equity.spark.length > 1 ? d.equity.spark : null}
                color={pnl > 0 ? 'success' : pnl < 0 ? 'danger' : 'dark'} />
              <Widget label="Kill-switch tier" value={TIER_LABEL[tier]} icon="shield"
                delta={d.circuit.paused ? 'entries paused' : String(st.model_state ?? 'idle')}
                color={TIER_COLOR[tier] === 'green' ? 'success' : TIER_COLOR[tier] === 'orange' ? 'warning' : 'danger'} />
              <Widget label="WebSocket feed" value={st.ws_ok ? 'Healthy' : 'Degraded'} icon="sensors"
                delta={`${int(st.n_assets as number)} assets · ${String(st.ws_status ?? 'initializing')}`}
                color={st.ws_ok ? 'success' : 'warning'} />
              <Widget label="Kelly & risk" value={`${d.kelly_frac.toFixed(2)}× Kelly`} icon="bx-check-shield"
                delta={`gross cap ${d.max_gross_lev.toFixed(2)}× · asset cap ${(d.max_asset_frac * 100).toFixed(0)}%`}
                color={d.reconcile.ok === false ? 'danger' : 'info'} />
            </WidgetGrid>

            <Card title="Perps contract controls & book metrics" icon="settings"
              sub={`Hyperliquid v2 · Mode: ${modeDesc} · agent key: ${d.agent_key_set ? 'set' : 'unset'} · scheduleCancel: ${st.schedule_cancel ? 'active' : 'local watchdog fallback'}`}
              actions={
                <div className="d-flex flex-wrap gap-2">
                  <ActionButton label="Sync universe" icon="refresh" name="hl.refresh" variant="light" disabled={restricted} help={rHelp}
                    confirm={{ title: 'Sync Perps (Hyperliquid) universe?', body: 'Queries live metaAndAssetCtxs, userFees, and top-N L2 books from /info and saves a universe snapshot (read-only).' }} />
                  <ActionButton label="Reconcile" icon="bx-check-shield" name="hl.reconcile" variant="light" disabled={restricted} help={rHelp}
                    confirm={{ title: 'Reconcile Perps (Hyperliquid) account?', body: 'Compares clearinghouseState and openOrders against hl_positions and hl_order_intents (pauses circuit 5 on drift).' }} />
                  {d.circuit.paused
                    ? <ActionButton label="Resume entries" icon="play" name="hl.resume" variant="primary" disabled={restricted} help={rHelp}
                        confirm={{ title: 'Resume Perps (Hyperliquid v2) entries?', body: 'Clears the pause flag on circuit 5 so eligible models may enter again.' }} />
                    : <ActionButton label="Pause entries" icon="pause" name="hl.pause" variant="light" disabled={restricted} help={rHelp}
                        confirm={{ title: 'Pause Perps (Hyperliquid v2) entries?', body: 'Blocks new risk-increasing entries on circuit 5 while keeping reduceOnly exits active.' }} />}
                  <ActionButton label="Reset kill" icon="refresh" name="hl.reset_kill" variant="light" disabled={restricted} help={rHelp}
                    confirm={{ title: 'Reset Perps (Hyperliquid) circuit 5?', body: 'Clears the kill switch and failure counter on circuit 5.' }} />
                  <ActionButton
                    label={flatten.isLive ? 'Tier-3 flatten (LIVE)' : 'Tier-3 flatten'}
                    icon="bx-stop-circle"
                    name="hl.flatten"
                    body={{ book: flatten.targetBook }}
                    variant="danger"
                    disabled={restricted}
                    help={rHelp}
                    confirm={{ title: flatten.title, body: flatten.body, confirmLabel: flatten.confirmLabel, danger: flatten.danger }}
                  />
                </div>
              }>
              {d.circuit.kill_reason && <Callout kind="warning">Circuit 5: {d.circuit.kill_reason}</Callout>}
              <div className="row row-cols-2 row-cols-md-5 g-3 small text-muted2">
                <div className="col">Realized (gross): <strong className="text-white">{usd(d.equity.realized_usd, 2, true)}</strong></div>
                <div className="col">Realized (net): <strong className="text-white">{usd(d.equity.realized_net_usd, 2, true)}</strong></div>
                <div className="col">Unrealized: <strong className="text-white">{usd(d.equity.unrealized_usd, 2, true)}</strong></div>
                <div className="col">Funding: <strong className="text-white">{usd(d.equity.funding_usd, 2, true)}</strong></div>
                <div className="col">Fees: <strong className="text-white">{feeImpactUsd(d.equity.fee_usd, 2)}</strong></div>
              </div>
              <div className="row g-3 mt-1 small text-muted2">
                <div className="col-6 col-md-3">Gross lev: <strong className="text-white">{num(d.equity.gross_leverage, 2)}×</strong></div>
                <div className="col-6 col-md-3">Net BTC β: <strong className="text-white">{num(d.equity.net_beta, 3, true)}</strong></div>
                <div className="col-6 col-md-3">Daily CVaR99: <strong className="text-white">{usd(d.equity.cvar_99_usd, 2)}</strong></div>
                <div className="col-6 col-md-3">Tax hurdle: <strong className="text-white">{pct(d.tax_drag_hurdle, 1, false)}</strong></div>
              </div>
              {alloc && (
                <div className="mt-3 pt-2 border-top border-secondary border-opacity-25 small text-muted2">
                  {'M2_rw' in alloc ? (
                    <>
                      Sleeves: <strong className="text-white">M2_rw {pct(Number(alloc.M2_rw), 1, false)}</strong> ·{' '}
                      <strong className="text-white">M4 {pct(Number(alloc.M4), 1, false)}</strong> ·{' '}
                      <strong className="text-white">M3 {pct(Number(alloc.M3), 1, false)}</strong> ·{' '}
                      <strong className="text-white">Cash {pct(Number(alloc.CASH), 1, false)}</strong> ·{' '}
                      OOD q {num(Number(alloc.ood_q), 2)} · corr q {num(Number(alloc.corr_q), 2)} · disp q {num(Number(alloc.disp_q), 2)}
                    </>
                  ) : 'n_go' in alloc ? (
                    <>
                      Deterministic Rules ({String(alloc.timeframe ?? '')}): <strong className="text-white">{int(alloc.n_go as number)}/{int(alloc.n_assets as number)} GO</strong> ·{' '}
                      playbooks: <strong className="text-white">{Array.isArray(alloc.playbooks) ? (alloc.playbooks as string[]).join(', ') : '—'}</strong> ·{' '}
                      AOC: <strong className="text-white">{alloc.use_aoc ? 'winners-only' : 'off'}</strong> ·{' '}
                      exec: <strong className="text-white">{alloc.use_maker ? 'maker-first Alo' : 'taker IOC'}</strong>
                    </>
                  ) : (
                    <>
                      Intraday 15m MTF OHLC: <strong className="text-white">{int(alloc.n_active as number)} active</strong> ·{' '}
                      gross {num(Number(alloc.gross_lev), 2)}× · β {num(Number(alloc.net_beta), 3, true)} ·{' '}
                      CVaR99 {num(Number(alloc.cvar_99_pct), 2)}% · p_min {num(Number(alloc.p_min), 2)}
                    </>
                  )}
                </div>
              )}
            </Card>

            {d.book_summaries.length > 0 && (
              <Card title="All Perps (Hyperliquid) books (side-by-side)" icon="layers">
                <DataTable rows={d.book_summaries} filename="hl-v2-books" cols={[
                  { key: 'label', label: 'book', render: (r) => <strong>{r.label}</strong> },
                  { key: 'model_family', label: 'model', render: (r) => r.model_id ? `#${r.model_id} ${r.model_family ?? ''}` : 'none' },
                  { key: 'equity_usd', label: 'equity', num: true, render: (r) => r.equity_usd == null ? '—' : usd(r.equity_usd, 2) },
                  { key: 'start_equity_usd', label: 'start', num: true, render: (r) => usd(r.start_equity_usd ?? d.capital_usd, 2) },
                  { key: 'pnl_total_usd', label: 'PnL vs start', num: true, render: (r) => r.pnl_total_usd == null ? '—' : usd(r.pnl_total_usd, 2, true) },
                  { key: 'realized_usd', label: 'realized (gross)', num: true, render: (r) => usd(r.realized_usd, 2, true) },
                  { key: 'realized_net_usd', label: 'realized (net)', num: true, render: (r) => usd(r.realized_net_usd, 2, true) },
                  { key: 'unrealized_usd', label: 'unrealized', num: true, render: (r) => usd(r.unrealized_usd, 2, true) },
                  { key: 'gross_leverage', label: 'gross', num: true, render: (r) => `${num(r.gross_leverage, 2)}×` },
                  { key: 'net_beta', label: 'β', num: true, render: (r) => num(r.net_beta, 3, true) },
                  { key: 'cvar_99_usd', label: 'CVaR99', num: true, render: (r) => usd(r.cvar_99_usd, 2) },
                  { key: 'n_open', label: 'open', num: true },
                ]} />
              </Card>
            )}

            {d.rules_checklists?.items && Object.keys(d.rules_checklists.items).length > 0 && (
              <Card title={`Deterministic Go/No-Go checklist (${d.rules_checklists.timeframe ?? ''})`} icon="shield"
                sub={d.rules_checklists.bar_ts ? `Completed bar: ${dt(d.rules_checklists.bar_ts, true)}` : undefined}>
                <DataTable
                  rows={Object.entries(d.rules_checklists.items).map(([asset, it]) => {
                    const ck = (it.checklist && typeof it.checklist === 'object' ? it.checklist : {}) as Record<string, unknown>
                    return {
                      asset,
                      decision: String(it.decision ?? 'NO_GO'),
                      playbook: String(it.playbook ?? '—'),
                      score: Number(it.score ?? 0),
                      reasons: Array.isArray(it.entry_reasons) && it.entry_reasons.length ? (it.entry_reasons as string[]).join(', ') : (Array.isArray(it.blocked_by) ? (it.blocked_by as string[]).join(', ') : '—'),
                      apb: `${Number(ck.ha_col ?? 0) > 0 ? 'G' : Number(ck.ha_col ?? 0) < 0 ? 'R' : '0'}#${String(ck.ha_run ?? 0)}`,
                      tdi: `${String(ck.tdi_g ?? '—')}/${String(ck.tdi_r ?? '—')}`,
                      adx: ck.adx as number | undefined,
                      sqz: ck.sqz_fired ? 'FIRE' : ck.sqz_on ? 'ON' : 'off',
                      st_pmax: `${Number(ck.st_dir ?? 0) > 0 ? '+' : '-'}/${Number(ck.pmax_dir ?? 0) > 0 ? '+' : '-'}`,
                      cmf: ck.cmf as number | undefined,
                      stop_px: it.stop_px as number | undefined,
                      tp1_px: it.tp1_px as number | undefined,
                    }
                  })}
                  filename="hl-rules-checklist"
                  cols={[
                    { key: 'asset', label: 'asset', render: (r) => <strong>{r.asset}</strong> },
                    { key: 'decision', label: 'go/no-go', render: (r) => <Pill color={r.decision === 'GO_LONG' ? 'green' : r.decision === 'GO_SHORT' ? 'magenta' : 'gray'}>{r.decision}</Pill> },
                    { key: 'playbook', label: 'playbook' },
                    { key: 'score', label: 'score', num: true, render: (r) => num(r.score, 2) },
                    { key: 'apb', label: 'APB' },
                    { key: 'tdi', label: 'TDI G/R' },
                    { key: 'adx', label: 'ADX', num: true, render: (r) => num(r.adx, 1) },
                    { key: 'sqz', label: 'SQZ' },
                    { key: 'st_pmax', label: 'ST/PM' },
                    { key: 'cmf', label: 'CMF', num: true, render: (r) => num(r.cmf, 2) },
                    { key: 'stop_px', label: 'SL', num: true, render: (r) => num(r.stop_px, 4) },
                    { key: 'tp1_px', label: 'TP1', num: true, render: (r) => num(r.tp1_px, 4) },
                    { key: 'reasons', label: 'triggers / veto', wrap: true },
                  ]}
                />
              </Card>
            )}

            {d.fly_checklists?.items && Object.keys(d.fly_checklists.items).length > 0 && (
              <Card title={`HL Fly · Sweet (GO) / Bitter (NO-GO) Dopamine Gate (${d.fly_checklists.timeframe ?? ''})`} icon="bx-brain"
                sub={`Bar: ${d.fly_checklists.bar_ts ? dt(d.fly_checklists.bar_ts, true) : '—'} · Sweet ≥ ${num(d.fly_checklists.sweet_min, 2)} · Cost floor ${num(d.fly_checklists.cost_floor_bps, 1)} bps · PAM δ+ ${num(d.fly_checklists.pam_total, 3)} / PPL1 δ− ${num(d.fly_checklists.ppl1_total, 3)} · drift ${num((d.fly_checklists.drift ?? 0) * 100, 2)}% · α=${String(d.fly_checklists.alpha ?? 0)}${d.fly_checklists.learning_frozen ? ' (FROZEN)' : ''}`}>
                <DataTable
                  rows={Object.entries(d.fly_checklists.items).map(([asset, it]) => ({
                    asset,
                    decision: String(it.decision ?? 'NO_GO'),
                    channel: String(it.channel ?? '—'),
                    sweet: Number(it.sweet_score ?? 0),
                    bitter: Number(it.bitter_score ?? 0),
                    net: Number(it.net_score ?? 0),
                    thr: Number(it.threshold ?? 0),
                    bmax: Number(it.bitter_max ?? 0),
                    exp_bps: Number(it.exp_bps ?? 0),
                    stop_px: it.stop_px as number | undefined,
                    tp1_px: it.tp1_px as number | undefined,
                    reasons: Array.isArray(it.entry_reasons) && it.entry_reasons.length ? (it.entry_reasons as string[]).join(', ') : (Array.isArray(it.blocked_by) ? (it.blocked_by as string[]).join(', ') : '—'),
                  }))}
                  filename="hl-fly-sweet-bitter"
                  cols={[
                    { key: 'asset', label: 'asset', render: (r) => <strong>{r.asset}</strong> },
                    { key: 'decision', label: 'gate', render: (r) => <Pill color={r.decision === 'GO_LONG' ? 'green' : r.decision === 'GO_SHORT' ? 'magenta' : 'gray'}>{r.decision}</Pill> },
                    { key: 'channel', label: 'channel' },
                    { key: 'sweet', label: 'Sweet (GO)', num: true, render: (r) => num(r.sweet, 3) },
                    { key: 'bitter', label: 'Bitter (NO)', num: true, render: (r) => num(r.bitter, 3) },
                    { key: 'net', label: 'Net (R/2)', num: true, render: (r) => num(r.net, 3, true) },
                    { key: 'thr', label: 'θ exec', num: true, render: (r) => num(r.thr, 3, true) },
                    { key: 'bmax', label: 'B max', num: true, render: (r) => num(r.bmax, 2) },
                    { key: 'exp_bps', label: 'E[bps]', num: true, render: (r) => num(r.exp_bps, 1, true) },
                    { key: 'stop_px', label: 'SL', num: true, render: (r) => num(r.stop_px, 4) },
                    { key: 'tp1_px', label: 'TP1', num: true, render: (r) => num(r.tp1_px, 4) },
                    { key: 'reasons', label: 'triggers / veto', wrap: true },
                  ]}
                />
              </Card>
            )}

            <Card title="Dynamic liquid perp universe" icon="bx-globe" sub="Filtered from live Hyperliquid metaAndAssetCtxs + L2 books (open positions stay WS-subscribed regardless of vol)">
              <DataTable rows={d.universe} cols={uniCols} filename="hl-v2-universe" empty="Click Sync universe (or start hl_engine) to populate." />
            </Card>

            <Card title="Drift & kill-switch events" icon="bx-pulse">
              {d.drift_events.length ? (
                <DataTable rows={d.drift_events} filename="hl-v2-drift" cols={[
                  { key: 'ts', label: 'time', render: (r) => dt(r.ts, true) },
                  { key: 'detector', label: 'detector' },
                  { key: 'tier', label: 'tier', render: (r) => <Pill color={TIER_COLOR[Math.min(3, r.tier)]}>T{r.tier}</Pill> },
                  { key: 'metric', label: 'metric', num: true, render: (r) => num(r.metric, 2) },
                  { key: 'threshold', label: 'threshold', num: true, render: (r) => num(r.threshold, 2) },
                  { key: 'message', label: 'message', wrap: true },
                ]} />
              ) : <Empty>No drift or kill-switch events logged.</Empty>}
            </Card>
          </>
        )
      }}
    </Loaded>
  )
}

function ModelSummaryCard({ title, rec }: { title: string; rec: ModelRec | null }) {
  const m = (rec?.metrics ?? {}) as Record<string, unknown>
  const bh = (m.blind_holdout && typeof m.blind_holdout === 'object' ? m.blind_holdout : {}) as Record<string, number>
  return (
    <Card title={title} icon="target" sub={rec ? `#${rec.id} · ${rec.family} · ${dt(rec.ts)}` : 'not trained yet'}>
      {!rec ? <Empty>Run validation to populate.</Empty> : (
        <div className="row g-2 small text-muted2">
          <div className="col-6">Gate: <Pill color={rec.deployable ? 'green' : 'orange'}>{rec.deployable ? 'deployable' : 'blocked (shadow only)'}</Pill></div>
          <div className="col-6">Kelly / Gross: <strong className="text-white">{num(m.kelly_frac as number, 2)}× / {num(m.max_gross_lev as number, 2)}×</strong></div>
          <div className="col-6">Dev SR / DD: <strong className="text-white">{num(m.sharpe as number, 2)} / {num(m.max_dd_pct as number, 1)}%</strong></div>
          <div className="col-6">Dev PnL / 2×: <strong className="text-white">{usd(m.net_pnl_usd as number, 0, true)} / {usd(m.double_fric_pnl_usd as number, 0, true)}</strong></div>
          <div className="col-6">PBO / DSR / SPA: <strong className="text-white">{num(m.pbo as number, 2)} / {num(m.dsr as number, 2)} / {num(m.spa_p as number, 3)}</strong></div>
          <div className="col-6">Blind PnL / SR: <strong className="text-white">{usd(bh.net_pnl_usd, 0, true)} / {num(bh.sharpe, 2)}</strong></div>
          <div className="col-12">{rec.reason}</div>
        </div>
      )}
    </Card>
  )
}

function ValidationTab() {
  const { meta } = useApp()
  const restricted = Boolean(meta?.remote_restricted)
  const rHelp = restricted ? 'Disabled in HTTPS remote mode.' : undefined
  const s = useTopic<ValidationData | Dormant>('hl.validation')
  if (isDormant(s.data)) return <DisabledNotice />
  return (
    <Loaded state={s} height={240}>
      {(d) => {
        if (isDormant(d)) return <DisabledNotice />
        const lm = (d.latest?.metrics ?? {}) as Record<string, number | string | boolean>
        return (
          <>
            <WidgetGrid>
              <Widget label="Latest model" value={d.latest ? (d.latest.deployable ? `Deployable #${d.latest.id}` : `Blocked #${d.latest.id}`) : 'None'}
                delta={d.latest?.reason ?? 'run backfill + validation'} icon="target"
                color={d.latest?.deployable ? 'success' : 'warning'} />
              <Widget label="Trials / N_eff" value={`${int(d.n_trials_total)} / ${num(lm.neff as number, 1)}`}
                delta={`${int(d.n_promoted)} promoted`} icon="count" />
              <Widget label="PBO / DSR" value={`${num(lm.pbo as number, 2)} / ${num(lm.dsr as number, 2)}`}
                delta="gates: PBO < 0.50, DSR ≥ 0.90" icon="percent" />
              <Widget label="SPA p / 2× PnL" value={`${num(lm.spa_p as number, 3)} / ${usd(lm.double_fric_pnl_usd as number, 2, true)}`}
                delta="gates: SPA ≤ 0.05, 2× > $0" icon="shield" />
            </WidgetGrid>
            <div className="row g-3">
              <div className="col-12 col-lg-4"><ModelSummaryCard title="Swing 4h (STATIC_33 / adaptive)" rec={d.latest_swing} /></div>
              <div className="col-12 col-lg-4"><ModelSummaryCard title="Rules Go/No-Go (TV + TMS)" rec={d.latest_intraday} /></div>
              <div className="col-12 col-lg-4"><ModelSummaryCard title="HL Fly (Sweet/Bitter PAM/PPL1)" rec={d.latest_hl_fly} /></div>
            </div>
            <Card title="Offline validation actions" icon="database"
              sub="Backfill 4h max-depth + 1m incremental OHLCV, then run purged CPCV / PBO / DSR / SPA / RW / stationary bootstrap / 2× friction for all tracks"
              actions={
                <div className="d-flex flex-wrap gap-2">
                  <ActionButton label="Backfill both" icon="download" name="hl.backfill" body={{ mode: 'both', days: 180 }} variant="light" disabled={restricted} help={rHelp}
                    confirm={{ title: 'Backfill HL 4h + 1m history?', body: 'Incrementally refreshes both data/hl_history_max/v1 (4h) and data/hl_history/v1 (1m) archives.' }} />
                  <ActionButton label="Train HL Fly" icon="bx-brain" name="hl.train" body={{ mode: 'fly', holdout_days: 180 }} variant="light" disabled={restricted} help={rHelp}
                    confirm={{ title: 'Run segregated HL Fly replay?', body: 'Bootstraps the non-visual FlyWire brain with GRN_SWEET (GO) / GRN_BITTER (NO-GO) pathways, runs DAN_PAM/DAN_PPL1 plastic replay, calibrates execution thresholds, and checks the 180d blind holdout.' }} />
                  <ActionButton label="Train both" icon="play" name="hl.train" body={{ mode: 'both', holdout_days: 180, intraday_holdout_days: 30 }} variant="primary" disabled={restricted} help={rHelp}
                    confirm={{ title: 'Run Swing 4h + Deterministic Rules validation?', body: 'Runs purged rolling walk-forward, CPCV, PBO, DSR, SPA, RW, and 2× friction replay for Swing 4h (adaptive vs STATIC_33) and TradingView + Britpip7 TMS Go/No-Go playbooks (15m / 4h / 1D).' }} />
                </div>
              }>
              <DataTable rows={d.trials} filename="hl-v2-trials" empty="No validation trials recorded yet." cols={[
                { key: 'id', label: 'id', num: true },
                { key: 'ts', label: 'time', render: (r) => dt(r.ts) },
                { key: 'family', label: 'family' },
                { key: 'promoted', label: 'gate', render: (r) => <Pill color={r.promoted ? 'green' : 'gray'}>{r.promoted ? 'pass' : 'fail'}</Pill> },
                { key: 'n_trades', label: 'trades', num: true },
                { key: 'n_days', label: 'days', num: true },
                { key: 'sharpe', label: 'SR', num: true, render: (r) => num(r.sharpe, 2) },
                { key: 'dsr', label: 'DSR', num: true, render: (r) => num(r.dsr, 2) },
                { key: 'pbo', label: 'PBO', num: true, render: (r) => num(r.pbo, 2) },
                { key: 'spa_p', label: 'SPA p', num: true, render: (r) => num(r.spa_p, 3) },
                { key: 'boot_ci_lo', label: 'CI lo', num: true, render: (r) => num(r.boot_ci_lo, 5) },
                { key: 'double_fric_bps', label: '2× bps', num: true, render: (r) => num(r.double_fric_bps, 2) },
                { key: 'reason', label: 'reason', wrap: true },
              ]} />
            </Card>
          </>
        )
      }}
    </Loaded>
  )
}

function TradesTab({ book }: { book: string }) {
  const s = useTopic<TradesData | Dormant>('hl.trades', hlTopicParams(book))
  if (isDormant(s.data)) return <DisabledNotice />
  return (
    <Loaded state={s} height={240}>
      {(d) => {
        if (isDormant(d)) return <DisabledNotice />
        return (
          <>
            <Card title={`Equity curve · ${d.book}`} icon="chart">
              {d.equity_curve.length > 1
                ? <LineChart series={[{ name: 'Equity ($)', data: d.equity_curve }]} height={240} yFormat={(v) => `$${v.toFixed(0)}`} />
                : <Empty>No equity snapshots recorded yet.</Empty>}
            </Card>
            <Card title="Open positions" icon="open">
              <DataTable rows={d.open_positions} filename="hl-v2-open" empty="No open positions." cols={[
                { key: 'asset', label: 'asset' },
                { key: 'side', label: 'side', render: (r) => <Pill color={Number(r.side) > 0 ? 'green' : 'magenta'}>{Number(r.side) > 0 ? 'long' : 'short'}</Pill> },
                { key: 'qty', label: 'qty', num: true, render: (r) => num(r.qty as number, 5) },
                { key: 'entry_px', label: 'entry', num: true, render: (r) => num(r.entry_px as number, 4) },
                { key: 'mark_px', label: 'mark', num: true, render: (r) => num(r.mark_px as number, 4) },
                { key: 'stop_px', label: 'stop', num: true, render: (r) => num(r.stop_px as number, 4) },
                { key: 'realized_usd', label: 'realized (net)', num: true, render: (r) => usd(r.realized_usd as number, 2, true) },
                { key: 'fee_usd', label: 'fees', num: true, render: (r) => usd(r.fee_usd as number, 3) },
                { key: 'funding_usd', label: 'funding', num: true, render: (r) => usd(r.funding_usd as number, 3, true) },
                { key: 'due_at', label: 'max hold', render: (r) => dt(r.due_at as string) },
              ]} />
            </Card>
            <Card title="Closed positions" icon="bx-history">
              <DataTable rows={d.closed_positions} filename="hl-v2-closed" empty="No closed positions yet." cols={[
                { key: 'asset', label: 'asset' },
                { key: 'side', label: 'side', render: (r) => <Pill color={Number(r.side) > 0 ? 'green' : 'magenta'}>{Number(r.side) > 0 ? 'long' : 'short'}</Pill> },
                { key: 'entry_px', label: 'entry', num: true, render: (r) => num(r.entry_px as number, 4) },
                { key: 'exit_px', label: 'exit', num: true, render: (r) => num(r.exit_px as number, 4) },
                { key: 'realized_usd', label: 'net PnL', num: true, render: (r) => usd(r.realized_usd as number, 2, true) },
                { key: 'fee_usd', label: 'fees', num: true, render: (r) => usd(r.fee_usd as number, 3) },
                { key: 'funding_usd', label: 'funding', num: true, render: (r) => usd(r.funding_usd as number, 3, true) },
                { key: 'exit_reason', label: 'reason' },
                { key: 'closed_at', label: 'closed', render: (r) => dt(r.closed_at as string, true) },
              ]} />
            </Card>
            <Card title="WAL order intents (cloid)" icon="receipt">
              <DataTable rows={d.intents} filename="hl-v2-intents" empty="No order intents logged." cols={[
                { key: 'created_at', label: 'time', render: (r) => dt(r.created_at as string, true) },
                { key: 'cloid', label: 'cloid', render: (r) => <span className="mono">{String(r.cloid ?? '').slice(0, 14)}…</span> },
                { key: 'asset', label: 'asset' },
                { key: 'tif', label: 'tif' },
                { key: 'state', label: 'state', render: (r) => <Pill color={r.state === 'filled' ? 'green' : r.state === 'rejected' ? 'red' : 'blue'}>{String(r.state)}</Pill> },
                { key: 'qty', label: 'qty', num: true, render: (r) => num(r.qty as number, 5) },
                { key: 'limit_px', label: 'limit', num: true, render: (r) => num(r.limit_px as number, 4) },
                { key: 'expected_edge_bps', label: 'edge bps', num: true, render: (r) => num(r.expected_edge_bps as number, 2) },
                { key: 'error', label: 'error', wrap: true },
              ]} />
            </Card>
            <Card title="Post-trade markouts & Implementation Shortfall" icon="bx-line-chart">
              <DataTable rows={d.markouts} filename="hl-v2-markouts" empty="No markouts logged yet." cols={[
                { key: 'fill_ts', label: 'time', render: (r) => dt(r.fill_ts as string, true) },
                { key: 'asset', label: 'asset' },
                { key: 'is_bps', label: 'IS (bps)', num: true, render: (r) => num(r.is_bps as number, 2) },
                { key: 'modeled_cost_bps', label: 'C_est', num: true, render: (r) => num(r.modeled_cost_bps as number, 2) },
                { key: 'm_1s', label: '+1s', num: true, render: (r) => num(r.m_1s as number, 2, true) },
                { key: 'm_10s', label: '+10s', num: true, render: (r) => num(r.m_10s as number, 2, true) },
                { key: 'm_1m', label: '+1m', num: true, render: (r) => num(r.m_1m as number, 2, true) },
                { key: 'm_5m', label: '+5m', num: true, render: (r) => num(r.m_5m as number, 2, true) },
                { key: 'm_1h', label: '+1h', num: true, render: (r) => num(r.m_1h as number, 2, true) },
              ]} />
            </Card>
          </>
        )
      }}
    </Loaded>
  )
}
