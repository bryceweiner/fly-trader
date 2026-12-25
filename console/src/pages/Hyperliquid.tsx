// Unified Hyperliquid Perpetuals v2.0 Execution Contract page (replaces legacy 3-track Hyperliquid pages).
// Topics & actions: fly_trader/ui/api/hl_v2.py.
import { useState } from 'react'
import { useApp } from '../context'
import { useTopic } from '../lib/hooks'
import { dt, int, num, pct, usd } from '../lib/format'
import { ActionButton } from '../components/feedback'
import { Callout, Card, Empty, Loaded, Segmented, Widget, WidgetGrid } from '../components/ui'
import { DataTable, Pill, type Col } from '../components/DataTable'
import { LineChart } from '../components/Charts'
import { PageHead } from '../components/ChainPicker'

const TABS = ['Contract deck', 'Validation & trials', 'Trades & markouts'] as const
type Tab = (typeof TABS)[number]
type Dormant = { dormant: true }

type OverviewData = {
  version: string
  book: string
  books: Record<string, string>
  live_enabled: boolean
  wallet_set: boolean
  agent_key_set: boolean
  capital_usd: number
  status: Record<string, unknown>
  status_updated_at: string | null
  equity: {
    equity_usd: number | null; cash_usd: number | null; unrealized_usd: number; realized_usd: number
    fee_usd: number; funding_usd: number; gross_leverage: number; n_open: number; kill_tier: number
    quota_util: number; spark: number[]
  }
  circuit: { paused: boolean; kill_switch: boolean; kill_reason: string | null; fail_count: number; tripped: boolean }
  reconcile: { ok: boolean | null; ts: string | null; equity_gap_usd: number | null; orphan_orders: number }
  universe: Array<{
    asset: string; asset_idx: number; sz_decimals: number; max_leverage: number; mark_px: number | null
    funding_ann: number | null; premium_bps: number | null; oi_usd: number | null; day_ntl_vlm: number | null
    spread_bps: number | null; l2_depth_usd: number | null; sar_bps: number | null; eligible: boolean; skip_reason: string | null
  }>
  drift_events: Array<{ id: number; ts: string; detector: string; tier: number; metric: number; threshold: number; message: string }>
  tax_drag_hurdle: number
}

type ValidationData = {
  models: Array<{ id: number; ts: string; family: string; sha256: string | null; deployable: boolean; reason: string; metrics: Record<string, unknown> }>
  latest: { id: number; ts: string; deployable: boolean; reason: string; metrics: Record<string, unknown> } | null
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
  open_positions: Array<Record<string, unknown>>
  closed_positions: Array<Record<string, unknown>>
  intents: Array<Record<string, unknown>>
  markouts: Array<Record<string, unknown>>
  equity_curve: [string, number][]
}

const isDormant = (x: unknown): x is Dormant => !!x && typeof x === 'object' && 'dormant' in x && !!(x as Dormant).dormant
const TIER_COLOR = ['green', 'orange', 'red', 'red'] as const
const TIER_LABEL = ['Tier 0 · Nominal', 'Tier 1 · 0.5× warning', 'Tier 2 · Paused', 'Tier 3 · Hard kill'] as const

function DisabledNotice() {
  return (
    <Callout kind="info">
      Hyperliquid v2.0 is disabled on this install. Set <code>HL_ENABLED=1</code> in <code>.env</code> and restart the console
      to activate the unified WebSocket recorder, validation suite, and execution contract deck (live trading stays default-deny behind <code>HL_LIVE_ENABLED=0</code>).
    </Callout>
  )
}

export default function Hyperliquid() {
  const { meta } = useApp()
  const [tab, setTab] = useState<Tab>('Contract deck')
  const off = meta !== undefined && !meta.hyperliquid
  return (
    <>
      <PageHead title="Hyperliquid v2" icon="bx-line-chart" chain={false} status={!off}>
        {!off && <Segmented options={TABS} value={tab} onChange={setTab} />}
      </PageHead>
      {off ? <DisabledNotice /> : tab === 'Contract deck' ? <DeckTab /> : tab === 'Validation & trials' ? <ValidationTab /> : <TradesTab />}
    </>
  )
}

function DeckTab() {
  const s = useTopic<OverviewData | Dormant>('hl.overview')
  if (isDormant(s.data)) return <DisabledNotice />
  return (
    <Loaded state={s} height={240}>
      {(d) => {
        if (isDormant(d)) return <DisabledNotice />
        const st = d.status ?? {}
        const tier = Math.max(0, Math.min(3, d.equity.kill_tier))
        const eq = d.equity.equity_usd ?? d.capital_usd
        const pnl = eq - d.capital_usd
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
        return (
          <>
            <WidgetGrid>
              <Widget label={`Equity (${d.book})`} value={usd(eq, 2)} delta={`${pnl >= 0 ? '+' : ''}${usd(pnl, 2)} vs ${usd(d.capital_usd, 0)}`}
                icon="wealth" spark={d.equity.spark.length > 1 ? d.equity.spark : null}
                color={pnl > 0 ? 'success' : pnl < 0 ? 'danger' : 'dark'} />
              <Widget label="Kill-switch tier" value={TIER_LABEL[tier]} icon="shield"
                delta={d.circuit.paused ? 'entries paused' : String(st.model_state ?? 'idle')}
                color={TIER_COLOR[tier] === 'green' ? 'success' : TIER_COLOR[tier] === 'orange' ? 'warning' : 'danger'} />
              <Widget label="WebSocket feed" value={st.ws_ok ? 'Healthy' : 'Degraded'} icon="sensors"
                delta={`${int(st.n_assets as number)} assets · ${String(st.ws_status ?? 'initializing')}`}
                color={st.ws_ok ? 'success' : 'warning'} />
              <Widget label="Quota & reconcile" value={`${(d.equity.quota_util * 100).toFixed(0)}%`} icon="bx-check-shield"
                delta={d.reconcile.ok === null ? 'unreconciled' : d.reconcile.ok ? `OK · gap ${usd(d.reconcile.equity_gap_usd, 2)}` : `DRIFT · ${d.reconcile.orphan_orders} orphans`}
                color={d.reconcile.ok === false ? 'danger' : d.equity.quota_util > 0.75 ? 'warning' : 'info'} />
            </WidgetGrid>

            <Card title="Contract controls" icon="settings"
              sub={`Mode: ${d.live_enabled ? 'LIVE enabled' : 'Shadow-live only (HL_LIVE_ENABLED=0)'} · agent key: ${d.agent_key_set ? 'set' : 'unset'} · scheduleCancel: ${st.schedule_cancel ? 'active' : 'local watchdog fallback'}`}
              actions={
                <div className="d-flex flex-wrap gap-2">
                  <ActionButton label="Sync universe" icon="refresh" name="hl.refresh" variant="light"
                    confirm={{ title: 'Sync Hyperliquid universe?', body: 'Queries live metaAndAssetCtxs, userFees, and top-N L2 books from /info and saves a universe snapshot (read-only).' }} />
                  <ActionButton label="Reconcile" icon="bx-check-shield" name="hl.reconcile" variant="light"
                    confirm={{ title: 'Reconcile Hyperliquid account?', body: 'Compares clearinghouseState and openOrders against hl_positions and hl_order_intents (pauses circuit 5 on drift).' }} />
                  {d.circuit.paused
                    ? <ActionButton label="Resume entries" icon="play" name="hl.resume" variant="primary"
                        confirm={{ title: 'Resume Hyperliquid v2 entries?', body: 'Clears the pause flag on circuit 5 so eligible deployable models may enter again.' }} />
                    : <ActionButton label="Pause entries" icon="pause" name="hl.pause" variant="light"
                        confirm={{ title: 'Pause Hyperliquid v2 entries?', body: 'Blocks new risk-increasing entries on circuit 5 while keeping reduceOnly exits active.' }} />}
                  <ActionButton label="Reset kill" icon="refresh" name="hl.reset_kill" variant="light"
                    confirm={{ title: 'Reset Hyperliquid circuit 5?', body: 'Clears the kill switch and failure counter on circuit 5.' }} />
                  <ActionButton label="Tier-3 flatten" icon="bx-stop-circle" name="hl.flatten" variant="danger"
                    confirm={{ title: 'Flatten all Hyperliquid v2 positions?', body: 'Pauses circuit 5, cancels resting orders, and submits reduceOnly Ioc closes for every open position.', danger: true }} />
                </div>
              }>
              {d.circuit.kill_reason && <Callout kind="warning">Circuit 5: {d.circuit.kill_reason}</Callout>}
              <div className="row g-3 small text-muted2">
                <div className="col-6 col-md-3">Funding: <strong className="text-white">{usd(d.equity.funding_usd, 2, true)}</strong></div>
                <div className="col-6 col-md-3">Fees: <strong className="text-white">-{usd(d.equity.fee_usd, 2)}</strong></div>
                <div className="col-6 col-md-3">Gross leverage: <strong className="text-white">{num(d.equity.gross_leverage, 2)}×</strong></div>
                <div className="col-6 col-md-3">Tax hurdle: <strong className="text-white">{pct(d.tax_drag_hurdle, 1, false)}</strong></div>
              </div>
            </Card>

            <Card title="Dynamic liquid perp universe" icon="bx-globe" sub="Filtered from live Hyperliquid metaAndAssetCtxs + L2 books (never hardcoded BTC/ETH/SOL)">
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

function ValidationTab() {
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
            <Card title="Offline validation actions" icon="database"
              sub="Backfill real Hyperliquid fundingHistory + 1m perp klines, then run purged CPCV / PBO / DSR / SPA / stationary bootstrap / 2× friction"
              actions={
                <div className="d-flex gap-2">
                  <ActionButton label="Backfill 180d" icon="download" name="hl.backfill" body={{ days: 180 }} variant="light"
                    confirm={{ title: 'Backfill 180d HL history?', body: 'Downloads Hyperliquid fundingHistory and matching 1m perp klines for the top liquid universe into data/hl_history/v1/.' }} />
                  <ActionButton label="Run CPCV validation" icon="play" name="hl.train" body={{ days: 180 }} variant="primary"
                    confirm={{ title: 'Run purged CPCV validation?', body: 'Evaluates the Hyperliquid v2 grid across CPCV, PBO, DSR, SPA, stationary bootstrap, and 2× friction replay; logs every trial to hl_trials.' }} />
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

function TradesTab() {
  const s = useTopic<TradesData | Dormant>('hl.trades')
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
            <Card title="Open positions" icon="wallet">
              <DataTable rows={d.open_positions} filename="hl-v2-open" empty="No open positions." cols={[
                { key: 'asset', label: 'asset' },
                { key: 'side', label: 'side', render: (r) => <Pill color={Number(r.side) > 0 ? 'green' : 'magenta'}>{Number(r.side) > 0 ? 'long' : 'short'}</Pill> },
                { key: 'qty', label: 'qty', num: true, render: (r) => num(r.qty as number, 5) },
                { key: 'entry_px', label: 'entry', num: true, render: (r) => num(r.entry_px as number, 4) },
                { key: 'stop_px', label: 'stop', num: true, render: (r) => num(r.stop_px as number, 4) },
                { key: 'tp_px', label: 'TP', num: true, render: (r) => num(r.tp_px as number, 4) },
                { key: 'funding_usd', label: 'funding', num: true, render: (r) => usd(r.funding_usd as number, 3, true) },
                { key: 'due_at', label: 'max hold', render: (r) => dt(r.due_at as string) },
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
