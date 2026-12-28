// Spot Model & Validation (/spot/model):
// - Robinhood Chain Spot: per-strategy gate verdict cards (`rsi2_no_trend`, `bollinger_20_2`, `connors_sma50`),
//   full candidates + SL=5% diagnostic table, snapshot history, and loopback-only train trigger.
// - Hyperliquid Spot: multi-timeframe comparison matrix (15m, 1h, 4h, 1d), per-strategy gate cards
//   (`rsi2_mr`, `bollinger_mr`, `mom_informed_mr`, `xs_rel_mr`, `ts_momentum`, `xs_momentum_top`, plus legacy keys),
//   candidates + SL=5% diagnostics table, snapshot history, loopback-only MTF train trigger, and readiness checklist.
// Topic & actions: fly_trader/ui/api/spot.py (`spot.model`, `spot.train_rh_mr`, `spot.train_hl_spot_mr`).
import { Link } from 'react-router'
import { DataTable, Pill, type Col } from '../components/DataTable'
import { ActionButton } from '../components/feedback'
import { SpotHead } from '../components/SpotHead'
import { Callout, Caption, Card, Empty, Icon, Loaded, Progress, RowGroup } from '../components/ui'
import { useApp } from '../context'
import { dt, int, num } from '../lib/format'
import { useTopic } from '../lib/hooks'

type PerStrategyNote = {
  sl: number | null
  deployable: boolean
  dev_bp: number | null
  dev_pf: number | null
  dev_p: number | null
  hld_bp: number | null
  hld_pf: number | null
  hld_p: number | null
  reason: string | null
}

type SplitMetrics = {
  n: number
  days: number
  clip_bp: number
  raw_bp: number
  pf: number
  t: number | null
  p: number | null
}

type CandidateRow = {
  strategy: string
  stop_loss_frac: number
  selectable: boolean
  dev: SplitMetrics
  holdout: SplitMetrics
  holdout_capped: SplitMetrics
  holdout_5x_size: SplitMetrics
}

type CandidateTableRow = CandidateRow & {
  row_kind: 'candidate' | 'diagnostic'
}

type SnapshotRow = {
  id: number
  ts: string | null
  deployable: boolean
  timeframe?: string | null
  strategy: string | null
  stop_loss_frac: number | null
  reason: string | null
}

type RhModelData = {
  enabled: true
  chain: 'rh'
  training_running: boolean
  last_error?: string | null
  snapshot: {
    id: number
    ts: string | null
    deployable: boolean
    strategy: string | null
    stop_loss_frac: number | null
    reason: string | null
  } | null
  per_strategy: Record<string, PerStrategyNote> | null
  candidates: CandidateRow[]
  diagnostics: CandidateRow[]
  artifact_error: string | null
  history: SnapshotRow[]
  observer: boolean
}

type HlChecklistItem = { item: string; ok: boolean; detail: string }

type HlTradeMetrics = {
  n: number
  days: number
  clip_bp: number
  raw_bp: number
  med_bp?: number
  win?: number
  pf: number
  sl_pct?: number
  avg_cost_bp?: number
  avg_hold_h?: number
  t: number | null
  p: number | null
}

type HlPortMetrics = {
  start_capital?: number
  end_equity?: number
  net_pnl_usd?: number
  net_return_pct: number
  cagr_pct?: number
  ann_vol_pct?: number
  sharpe?: number
  sortino?: number
  max_dd_pct: number
  calmar?: number
  turnover_yr?: number
  n_trades?: number
  nw_t: number | null
  nw_p: number | null
  psr?: number | null
  min_trl_days: number | null
}

type HlCrossCheck15m = {
  n_checked: number
  mean_diff_bp: number | null
  median_diff_bp: number | null
  sl_agreement_pct: number | null
  sl_1h_count: number
  sl_15m_count: number
}

type HlPerStrategyEntry = {
  strategy?: string
  sl?: number | null
  stop_loss_frac?: number | null
  max_hold_h?: number | null
  deployable: boolean
  reason: string | null
  dev_bp?: number | null
  dev_pf?: number | null
  dev_p?: number | null
  hld_bp?: number | null
  hld_pf?: number | null
  hld_p?: number | null
  nw_t?: number | null
  dsr?: number | null
  n_eff?: number | null
  min_trl_days?: number | null
  hld_2x_pct?: number | null
  hld_lat1_pct?: number | null
  dev_dd_pct?: number | null
  hld_dd_pct?: number | null
  dev_trade?: HlTradeMetrics
  hld_trade?: HlTradeMetrics
  dev_port?: HlPortMetrics
  hld_port?: HlPortMetrics
  stress_2x?: {
    dev_trade?: HlTradeMetrics
    hld_trade?: HlTradeMetrics
    dev_port?: HlPortMetrics
    hld_port?: HlPortMetrics
  }
  stress_lat1?: {
    dev_trade?: HlTradeMetrics
    hld_trade?: HlTradeMetrics
    dev_port?: HlPortMetrics
    hld_port?: HlPortMetrics
  }
  crosscheck_15m?: HlCrossCheck15m
}

type HlCandidateRow = {
  key?: string
  strategy: string
  stop_loss_frac: number
  selectable: boolean
  dev_trade: HlTradeMetrics
  hld_trade?: HlTradeMetrics
  dev_port: HlPortMetrics
  hld_port?: HlPortMetrics
  dsr?: number | null
  n_eff?: number | null
}

type HlCandidateTableRow = HlCandidateRow & {
  row_kind: 'candidate' | 'diagnostic'
}

type HlTimeframeEntry = {
  available: boolean
  reason?: string | null
  timeframe?: string
  diagnostic_only?: boolean
  corpus?: {
    first_day?: string | null
    dev_end_day?: string | null
    split_day?: string | null
    last_day?: string | null
    holdout_days?: number | null
    n_pairs?: number | null
  }
  n_eff?: number | null
  dev_winner_strategy?: string | null
  per_strategy?: Record<string, HlPerStrategyEntry>
}

type HlModelData = {
  enabled: boolean
  chain: 'hl'
  mode: string
  inventory: {
    history: Record<string, { n_pairs: number; n_bars: number; earliest: string | null; latest: string | null; mb: number }>
    ws: { n_days: number; earliest_day: string | null; latest_day: string | null; n_files: number; mb: number }
    total_mb: number
    pairs: string[]
  }
  training_ready: {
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
  checklist: HlChecklistItem[]
  note?: string | null
  training_running?: boolean
  last_error?: string | null
  snapshot?: {
    id: number
    ts: string | null
    deployable: boolean
    timeframe?: string | null
    top_n?: number | null
    strategy: string | null
    stop_loss_frac: number | null
    reason: string | null
  } | null
  by_timeframe?: Record<string, HlTimeframeEntry> | null
  per_strategy?: Record<string, HlPerStrategyEntry> | null
  candidates?: HlCandidateRow[]
  diagnostics?: HlCandidateRow[]
  artifact_error?: string | null
  history?: SnapshotRow[]
  observer?: boolean
}

type DisabledRhModel = { enabled: false; chain: 'rh'; message?: string }
type SpotModelData = RhModelData | HlModelData | DisabledRhModel

const STRATEGIES = ['rsi2_no_trend', 'bollinger_20_2', 'connors_sma50'] as const
const HL_STRATEGIES = [
  'rsi2_mr',
  'bollinger_mr',
  'mom_informed_mr',
  'xs_rel_mr',
  'ts_momentum',
  'xs_momentum_top',
] as const
const TF_ORDER = ['15m', '1h', '4h', '1d'] as const

const fmtBp = (x: number | null | undefined) => (x == null || !Number.isFinite(x) ? '—' : `${x >= 0 ? '+' : ''}${x.toFixed(1)} bp`)
const fmtPctSigned = (x: number | null | undefined) => (x == null || !Number.isFinite(x) ? '—' : `${x >= 0 ? '+' : ''}${x.toFixed(2)}%`)
const fmtDsr = (x: number | null | undefined) => (x == null || !Number.isFinite(x) ? '—' : x.toFixed(3))
const fmtDays = (x: number | null | undefined) => (x == null || !Number.isFinite(x) ? '—' : `${x.toFixed(0)} d`)
const fmtPf = (x: number | null | undefined) => (x == null || !Number.isFinite(x) ? '—' : x.toFixed(2))
const fmtT = (x: number | null | undefined) => (x == null || !Number.isFinite(x) ? '—' : x.toFixed(2))
const fmtP = (x: number | null | undefined) => {
  if (x == null || !Number.isFinite(x)) return '—'
  return x < 0.0001 ? x.toExponential(2) : x.toFixed(4)
}
const fmtSl = (x: number | null | undefined) => (x == null || !Number.isFinite(x) ? '—' : x === 0 ? 'None (0%)' : `${(x * 100).toFixed(0)}%`)
const signed = (v: number | null | undefined, text: string) => (
  <span className={v == null || v === 0 ? '' : v > 0 ? 'text-pos' : 'text-neg'}>{text}</span>
)

function RhModelView({ d, restricted }: { d: RhModelData; restricted: boolean }) {
  const combined: CandidateTableRow[] = [
    ...d.candidates.map((c) => ({ ...c, row_kind: 'candidate' as const })),
    ...d.diagnostics.map((c) => ({ ...c, row_kind: 'diagnostic' as const })),
  ]

  const candCols: Col<CandidateTableRow>[] = [
    { key: 'strategy', label: 'Strategy' },
    { key: 'stop_loss_frac', label: 'SL %', num: true, render: (r) => fmtSl(r.stop_loss_frac) },
    {
      key: 'row_kind',
      label: 'Type',
      render: (r) => (
        <Pill color={r.row_kind === 'diagnostic' ? 'orange' : 'blue'}>
          {r.row_kind === 'diagnostic' ? 'Diagnostic (SL=5%)' : 'Candidate'}
        </Pill>
      ),
    },
    { key: 'dev_n', label: 'DEV n', num: true, value: (r) => r.dev?.n ?? null, render: (r) => int(r.dev?.n ?? null) },
    { key: 'dev_bp', label: 'DEV bp', num: true, value: (r) => r.dev?.clip_bp ?? null, render: (r) => signed(r.dev?.clip_bp, fmtBp(r.dev?.clip_bp)) },
    { key: 'dev_pf', label: 'DEV PF', num: true, value: (r) => r.dev?.pf ?? null, render: (r) => fmtPf(r.dev?.pf) },
    { key: 'dev_t', label: 'DEV t', num: true, value: (r) => r.dev?.t ?? null, render: (r) => fmtT(r.dev?.t) },
    { key: 'dev_p', label: 'DEV p', num: true, value: (r) => r.dev?.p ?? null, render: (r) => fmtP(r.dev?.p) },
    { key: 'hld_n', label: 'Hld n', num: true, value: (r) => r.holdout?.n ?? null, render: (r) => int(r.holdout?.n ?? null) },
    { key: 'hld_bp', label: 'Hld bp', num: true, value: (r) => r.holdout?.clip_bp ?? null, render: (r) => signed(r.holdout?.clip_bp, fmtBp(r.holdout?.clip_bp)) },
    { key: 'hld_pf', label: 'Hld PF', num: true, value: (r) => r.holdout?.pf ?? null, render: (r) => fmtPf(r.holdout?.pf) },
    { key: 'hld_t', label: 'Hld t', num: true, value: (r) => r.holdout?.t ?? null, render: (r) => fmtT(r.holdout?.t) },
    { key: 'hld_p', label: 'Hld p', num: true, value: (r) => r.holdout?.p ?? null, render: (r) => fmtP(r.holdout?.p) },
    {
      key: 'cap_bp',
      label: 'Capped bp',
      num: true,
      value: (r) => r.holdout_capped?.clip_bp ?? null,
      render: (r) => signed(r.holdout_capped?.clip_bp, fmtBp(r.holdout_capped?.clip_bp)),
    },
    {
      key: 's5x_bp',
      label: '5× size bp',
      num: true,
      value: (r) => r.holdout_5x_size?.clip_bp ?? null,
      render: (r) => signed(r.holdout_5x_size?.clip_bp, fmtBp(r.holdout_5x_size?.clip_bp)),
    },
  ]

  const histCols: Col<SnapshotRow>[] = [
    { key: 'id', label: 'Snapshot', num: true, render: (r) => `#${r.id}` },
    { key: 'ts', label: 'Trained (UTC)', render: (r) => dt(r.ts), value: (r) => r.ts ?? '' },
    { key: 'deployable', label: 'Status', render: (r) => <Pill color={r.deployable ? 'green' : 'orange'}>{r.deployable ? 'Deployable' : 'Paper only'}</Pill> },
    { key: 'strategy', label: 'Selected' },
    { key: 'stop_loss_frac', label: 'SL %', num: true, render: (r) => fmtSl(r.stop_loss_frac) },
    { key: 'reason', label: 'Reason', wrap: true },
  ]

  const ps = d.per_strategy ?? {}

  return (
    <>
      {d.training_running && (
        <Callout kind="info" icon="model_training">
          <strong>RH 1h MR training is running in the background.</strong> This page refreshes automatically when a new snapshot lands.
        </Callout>
      )}

      {d.last_error && (
        <Callout kind="error" icon="error">
          <strong>Last training error:</strong> {d.last_error}
        </Callout>
      )}

      {d.artifact_error && (
        <Callout kind="error">
          Artifact verification error: {d.artifact_error}
        </Callout>
      )}

      {d.snapshot ? (
        <Callout kind={d.snapshot.deployable ? 'success' : 'warning'} icon={d.snapshot.deployable ? 'success' : 'lock'}>
          <strong>
            Latest snapshot #{d.snapshot.id} ({dt(d.snapshot.ts)} UTC):{' '}
            {d.snapshot.deployable ? 'Deployable' : 'Training wheels on (paper only)'}
          </strong>{' '}
          — selected <code>{d.snapshot.strategy || '—'}</code> (SL {fmtSl(d.snapshot.stop_loss_frac)}).
          {d.snapshot.reason ? ` ${d.snapshot.reason}` : ''}
        </Callout>
      ) : (
        <Callout kind="warning" icon="lock">
          No current <code>rh_mr_1h</code> snapshot matches the active data version yet. Run RH 1h MR training to evaluate all strategies.
        </Callout>
      )}

      <div className="row gx-4">
        {STRATEGIES.map((sname) => {
          const entry = ps[sname]
          return (
            <div key={sname} className="col-12 col-xl-4 d-flex">
              <Card
                title={<code>{sname}</code>}
                icon="psychology"
                className="flex-fill"
                actions={
                  <Pill color={entry?.deployable ? 'green' : entry ? 'red' : 'gray'}>
                    {entry?.deployable ? 'Deployable' : entry ? 'Blocked' : 'Pending'}
                  </Pill>
                }
              >
                {entry ? (
                  <>
                    <div className="mb-2">
                      <Caption>Selected SL: <strong>{fmtSl(entry.sl)}</strong></Caption>
                    </div>
                    <RowGroup
                      items={[
                        { label: 'DEV bp', value: signed(entry.dev_bp, fmtBp(entry.dev_bp)) },
                        { label: 'DEV PF', value: fmtPf(entry.dev_pf) },
                        { label: 'DEV p', value: fmtP(entry.dev_p) },
                      ]}
                    />
                    <div className="mt-2">
                      <RowGroup
                        items={[
                          { label: 'Holdout bp', value: signed(entry.hld_bp, fmtBp(entry.hld_bp)) },
                          { label: 'Holdout PF', value: fmtPf(entry.hld_pf) },
                          { label: 'Holdout p', value: fmtP(entry.hld_p) },
                        ]}
                      />
                    </div>
                    <div className="mt-3">
                      <Caption>{entry.reason || '—'}</Caption>
                    </div>
                  </>
                ) : (
                  <Empty>No evaluation in the current snapshot.</Empty>
                )}
              </Card>
            </div>
          )
        })}
      </div>

      <Card
        title="Candidates &amp; diagnostics"
        icon="chart"
        sub="Selection runs strictly on DEV; SL=5% rows are non-selectable diagnostics"
      >
        <DataTable
          rows={combined}
          cols={candCols}
          filename="rh_mr_candidates"
          pageSize={25}
          empty="No candidate evaluations loaded from snapshot artifact."
        />
      </Card>

      <Card title="Snapshot history" icon="history" sub={`${d.history.length} recent rh_mr_1h snapshots`}>
        <DataTable
          rows={d.history}
          cols={histCols}
          filename="rh_mr_snapshots"
          initialSort={{ key: 'id', desc: true }}
          empty="No rh_mr_1h snapshots recorded yet."
        />
      </Card>

      {(d.observer || restricted) && (
        <Caption>
          Training trigger is loopback-only on the console host that owns the workers.
        </Caption>
      )}
    </>
  )
}

function HlModelView({ d, restricted }: { d: HlModelData; restricted: boolean }) {
  const ready = d.training_ready
  const reqTotal = 4
  const reqMet = [
    ready.n_pairs >= 10,
    ready.has_1d,
    ready.has_1h,
    Boolean(ready.has_15m ?? (ready.bars_15m ?? 0) > 0),
  ].filter(Boolean).length
  const reqFrac = reqMet / reqTotal
  const ps = d.per_strategy ?? {}
  const psKeys = Object.keys(ps)
  const hasNewStrategyKey = HL_STRATEGIES.some((k) => psKeys.includes(k))
  const stratOrder = hasNewStrategyKey || psKeys.length === 0
    ? [...HL_STRATEGIES, ...psKeys.filter((k) => !(HL_STRATEGIES as readonly string[]).includes(k))]
    : psKeys
  const history = d.history ?? []
  const combined: HlCandidateTableRow[] = [
    ...(d.candidates ?? []).map((c) => ({ ...c, row_kind: 'candidate' as const })),
    ...(d.diagnostics ?? []).map((c) => ({ ...c, row_kind: 'diagnostic' as const })),
  ]

  const byTf = d.by_timeframe ?? null
  type TfRow = {
    timeframe: string
    available: boolean
    diagnostic_only: boolean
    pairs: number | null
    holdout_days: number | null
    winner: string | null
    sl: number | null
    dev_pf: number | null
    nw_t: number | null
    dsr: number | null
    hld_pf: number | null
    hld_ret_pct: number | null
    deployable: boolean
    reason: string | null
  }
  const tfKeys = byTf
    ? [...TF_ORDER.filter((k) => k in byTf), ...Object.keys(byTf).filter((k) => !(TF_ORDER as readonly string[]).includes(k))]
    : []
  const tfRows: TfRow[] = byTf
    ? tfKeys.map((tf) => {
      const e = byTf[tf]
      const wName = e?.dev_winner_strategy ?? null
      const wEntry = wName && e?.per_strategy ? e.per_strategy[wName] : null
      return {
        timeframe: tf,
        available: Boolean(e?.available),
        diagnostic_only: Boolean(e?.diagnostic_only),
        pairs: e?.corpus?.n_pairs ?? null,
        holdout_days: e?.corpus?.holdout_days ?? null,
        winner: wName,
        sl: wEntry?.stop_loss_frac ?? wEntry?.sl ?? null,
        dev_pf: wEntry?.dev_trade?.pf ?? wEntry?.dev_pf ?? null,
        nw_t: wEntry?.dev_port?.nw_t ?? wEntry?.nw_t ?? null,
        dsr: wEntry?.dsr ?? null,
        hld_pf: wEntry?.hld_trade?.pf ?? wEntry?.hld_pf ?? null,
        hld_ret_pct: wEntry?.hld_port?.net_return_pct ?? null,
        deployable: Boolean(wEntry?.deployable),
        reason: e?.available ? (wEntry?.reason ?? null) : (e?.reason ?? 'Unavailable'),
      }
    })
    : []

  const tfCols: Col<TfRow>[] = [
    {
      key: 'timeframe',
      label: 'TF',
      render: (r) => (
        <span className="d-inline-flex align-items-center gap-1">
          <strong>{r.timeframe}</strong>
          {r.diagnostic_only && <Pill color="orange">diag</Pill>}
        </span>
      ),
    },
    {
      key: 'available',
      label: 'Status',
      render: (r) => (
        <Pill color={!r.available ? 'gray' : r.deployable ? 'green' : 'orange'}>
          {!r.available ? 'Unavailable' : r.deployable ? 'Deployable' : 'Paper only'}
        </Pill>
      ),
    },
    { key: 'pairs', label: 'Pairs', num: true, render: (r) => (r.pairs == null ? '—' : int(r.pairs)) },
    { key: 'holdout_days', label: 'Holdout', num: true, render: (r) => fmtDays(r.holdout_days) },
    { key: 'winner', label: 'DEV winner', render: (r) => (r.winner ? <code>{r.winner}</code> : '—') },
    { key: 'sl', label: 'SL %', num: true, render: (r) => fmtSl(r.sl) },
    { key: 'dev_pf', label: 'DEV PF', num: true, render: (r) => fmtPf(r.dev_pf) },
    { key: 'nw_t', label: 'NW_t', num: true, render: (r) => fmtT(r.nw_t) },
    { key: 'dsr', label: 'DSR', num: true, render: (r) => fmtDsr(r.dsr) },
    { key: 'hld_pf', label: 'Blind PF', num: true, render: (r) => fmtPf(r.hld_pf) },
    { key: 'hld_ret_pct', label: 'Blind ret%', num: true, render: (r) => signed(r.hld_ret_pct, fmtPctSigned(r.hld_ret_pct)) },
    { key: 'reason', label: 'Note', wrap: true },
  ]

  const candCols: Col<HlCandidateTableRow>[] = [
    { key: 'strategy', label: 'Strategy' },
    { key: 'stop_loss_frac', label: 'SL %', num: true, render: (r) => fmtSl(r.stop_loss_frac) },
    {
      key: 'row_kind',
      label: 'Type',
      render: (r) => (
        <Pill color={r.row_kind === 'diagnostic' ? 'orange' : 'blue'}>
          {r.row_kind === 'diagnostic' ? 'Diagnostic (SL=5%)' : 'Candidate'}
        </Pill>
      ),
    },
    { key: 'dev_n', label: 'DEV n', num: true, value: (r) => r.dev_trade?.n ?? null, render: (r) => int(r.dev_trade?.n ?? null) },
    { key: 'dev_bp', label: 'DEV clip_bp', num: true, value: (r) => r.dev_trade?.clip_bp ?? null, render: (r) => signed(r.dev_trade?.clip_bp, fmtBp(r.dev_trade?.clip_bp)) },
    { key: 'dev_pf', label: 'DEV PF', num: true, value: (r) => r.dev_trade?.pf ?? null, render: (r) => fmtPf(r.dev_trade?.pf) },
    { key: 'dev_nw_t', label: 'NW_t', num: true, value: (r) => r.dev_port?.nw_t ?? null, render: (r) => fmtT(r.dev_port?.nw_t) },
    { key: 'dev_p', label: 'DEV p', num: true, value: (r) => r.dev_trade?.p ?? null, render: (r) => fmtP(r.dev_trade?.p) },
    { key: 'dsr', label: 'DSR', num: true, value: (r) => r.dsr ?? null, render: (r) => fmtDsr(r.dsr) },
    { key: 'min_trl', label: 'MinTRL', num: true, value: (r) => r.dev_port?.min_trl_days ?? null, render: (r) => fmtDays(r.dev_port?.min_trl_days) },
  ]

  const histCols: Col<SnapshotRow>[] = [
    { key: 'id', label: 'Snapshot', num: true, render: (r) => `#${r.id}` },
    { key: 'ts', label: 'Trained (UTC)', render: (r) => dt(r.ts), value: (r) => r.ts ?? '' },
    { key: 'deployable', label: 'Status', render: (r) => <Pill color={r.deployable ? 'green' : 'orange'}>{r.deployable ? 'Deployable' : 'Paper only'}</Pill> },
    { key: 'timeframe', label: 'TF', render: (r) => r.timeframe || '—' },
    { key: 'strategy', label: 'Selected' },
    { key: 'stop_loss_frac', label: 'SL %', num: true, render: (r) => fmtSl(r.stop_loss_frac) },
    { key: 'reason', label: 'Reason', wrap: true },
  ]

  const checkCols: Col<HlChecklistItem>[] = [
    { key: 'item', label: 'Requirement' },
    { key: 'ok', label: 'Status', render: (r) => <Pill color={r.ok ? 'green' : 'orange'}>{r.ok ? 'Ready' : 'Collecting'}</Pill> },
    { key: 'detail', label: 'Current state' },
  ]
  const invRows = [
    ...(['1d', '1h', '15m', '1m'] as const).map((iv) => {
      const e = d.inventory.history[iv]
      return {
        dataset: `${iv} native candles`,
        pairs: e?.n_pairs ?? 0,
        bars: e?.n_bars ?? 0,
        mb: e?.mb ?? 0,
        status: (e?.n_bars ?? 0) > 0 ? 'Present' : 'Not backfilled',
      }
    }),
    {
      dataset: 'Live WS Parquet',
      pairs: d.inventory.pairs.length,
      bars: null as number | null,
      mb: d.inventory.ws.mb,
      status: `${d.inventory.ws.n_days} / ${ready.ws_days_target} days (info)`,
    },
  ]

  return (
    <>
      {!d.enabled && (
        <Callout kind="info">{d.note || 'Hyperliquid Spot is disabled (HL_SPOT_ENABLED=0).'}</Callout>
      )}

      {d.training_running && (
        <Callout kind="info" icon="model_training">
          <strong>HL Spot MTF training is running in the background.</strong> This page refreshes automatically when a new snapshot lands.
        </Callout>
      )}

      {d.last_error && (
        <Callout kind="error" icon="error">
          <strong>Last training error:</strong> {d.last_error}
        </Callout>
      )}

      {d.artifact_error && (
        <Callout kind="error">
          Artifact verification error: {d.artifact_error}
        </Callout>
      )}

      {d.snapshot ? (
        <Callout kind={d.snapshot.deployable ? 'success' : 'warning'} icon={d.snapshot.deployable ? 'success' : 'lock'}>
          <strong>
            Latest snapshot #{d.snapshot.id} ({dt(d.snapshot.ts)} UTC):{' '}
            {d.snapshot.deployable ? 'Deployable' : 'Training wheels on (paper only)'}
          </strong>{' '}
          — selected {d.snapshot.timeframe ? <code>{d.snapshot.timeframe}</code> : null}{' '}
          <code>{d.snapshot.strategy || '—'}</code> (SL {fmtSl(d.snapshot.stop_loss_frac)}
          {d.snapshot.top_n != null ? `, Top-${int(d.snapshot.top_n)}` : ''}).
          {d.snapshot.reason ? ` ${d.snapshot.reason}` : ''}
        </Callout>
      ) : d.enabled ? (
        <Callout kind={ready.ready ? 'info' : 'warning'} icon="lock">
          <strong>No current <code>hl_spot_mr_1h</code> snapshot matches the active data version yet.</strong>{' '}
          {d.note || 'Run HL Spot MTF training once native 1d, 1h, and 15m candle backfill data is ready.'}{' '}
          <Link to="/spot/data">Manage backfills &amp; live stream →</Link>
        </Callout>
      ) : null}

      {d.enabled && (
        <>
          {tfRows.length > 0 && (
            <Card
              title="Multi-timeframe comparison matrix"
              icon="layers"
              sub="15m (diagnostic only) · 1h · 4h · 1d — timeframe-native holdouts & causal Top-K majors"
            >
              <DataTable
                rows={tfRows}
                cols={tfCols}
                filename="hl_spot_mtf_matrix"
                compact
                search={false}
                empty="No timeframe summaries in this snapshot."
              />
            </Card>
          )}

          <div className="row gx-4">
            {stratOrder.map((sname) => {
              const entry = ps[sname]
              const sl = entry?.stop_loss_frac ?? entry?.sl ?? null
              const devBp = entry?.dev_trade?.clip_bp ?? entry?.dev_bp ?? null
              const devPf = entry?.dev_trade?.pf ?? entry?.dev_pf ?? null
              const devP = entry?.dev_trade?.p ?? entry?.dev_p ?? null
              const hldBp = entry?.hld_trade?.clip_bp ?? entry?.hld_bp ?? null
              const hldPf = entry?.hld_trade?.pf ?? entry?.hld_pf ?? null
              const hldP = entry?.hld_trade?.p ?? entry?.hld_p ?? null
              const nwT = entry?.dev_port?.nw_t ?? entry?.nw_t ?? null
              const dsr = entry?.dsr ?? null
              const minTrl = entry?.min_trl_days ?? entry?.dev_port?.min_trl_days ?? null
              const f2x = entry?.stress_2x?.hld_port?.net_return_pct ?? entry?.hld_2x_pct ?? null
              const lat1 = entry?.stress_lat1?.hld_port?.net_return_pct ?? entry?.hld_lat1_pct ?? null
              const xchk = entry?.crosscheck_15m
              return (
                <div key={sname} className="col-12 col-xl-6 d-flex">
                  <Card
                    title={<code>{sname}</code>}
                    icon="psychology"
                    className="flex-fill"
                    actions={
                      <Pill color={entry?.deployable ? 'green' : entry ? 'red' : 'gray'}>
                        {entry?.deployable ? 'Deployable' : entry ? 'Blocked' : 'Pending'}
                      </Pill>
                    }
                  >
                    {entry ? (
                      <>
                        <div className="mb-2">
                          <Caption>Selected SL: <strong>{fmtSl(sl)}</strong></Caption>
                        </div>
                        <RowGroup
                          items={[
                            { label: 'DEV clip_bp', value: signed(devBp, fmtBp(devBp)) },
                            { label: 'DEV PF', value: fmtPf(devPf) },
                            { label: 'DEV p', value: fmtP(devP) },
                          ]}
                        />
                        <div className="mt-2">
                          <RowGroup
                            items={[
                              { label: 'Blind clip_bp', value: signed(hldBp, fmtBp(hldBp)) },
                              { label: 'Blind PF', value: fmtPf(hldPf) },
                              { label: 'Blind p', value: fmtP(hldP) },
                            ]}
                          />
                        </div>
                        <div className="mt-2">
                          <RowGroup
                            items={[
                              { label: 'NW_t', value: fmtT(nwT) },
                              { label: 'DSR', value: fmtDsr(dsr) },
                              { label: 'MinTRL', value: fmtDays(minTrl) },
                            ]}
                          />
                        </div>
                        <div className="mt-2">
                          <RowGroup
                            items={[
                              { label: '2× friction', value: signed(f2x, fmtPctSigned(f2x)) },
                              { label: '+1b latency', value: signed(lat1, fmtPctSigned(lat1)) },
                              {
                                label: '15m check',
                                value: xchk && xchk.n_checked > 0
                                  ? `${xchk.sl_agreement_pct == null ? '—' : `${xchk.sl_agreement_pct.toFixed(1)}%`} (${int(xchk.n_checked)})`
                                  : '—',
                              },
                            ]}
                          />
                        </div>
                        <div className="mt-3">
                          <Caption>{entry.reason || '—'}</Caption>
                        </div>
                      </>
                    ) : (
                      <Empty>No evaluation in the current snapshot.</Empty>
                    )}
                  </Card>
                </div>
              )
            })}
          </div>

          <Card
            title="Candidates &amp; diagnostics"
            icon="chart"
            sub="DEV-only selection across stop-loss grid (SL=5% rows are non-selectable diagnostics); blind holdout results appear strictly in the per-strategy cards above"
          >
            <DataTable
              rows={combined}
              cols={candCols}
              filename="hl_spot_mr_candidates"
              pageSize={25}
              empty="No candidate evaluations loaded from snapshot artifact."
            />
          </Card>

          <Card title="Snapshot history" icon="history" sub={`${history.length} recent hl_spot_mr_1h snapshots`}>
            <DataTable
              rows={history}
              cols={histCols}
              filename="hl_spot_mr_snapshots"
              initialSort={{ key: 'id', desc: true }}
              empty="No hl_spot_mr_1h snapshots recorded yet."
            />
          </Card>
        </>
      )}

      <div className="row gx-4">
        <div className="col-12 col-xl-6 d-flex">
          <Card title="Data readiness checklist" icon="count" className="flex-fill">
            <Progress value={reqFrac} text={`Training inputs ready: ${reqMet} / ${reqTotal} (≥10 pairs, 1d, 1h, 15m · ${num(ready.total_mb, 2)} MB total)`} />
            <DataTable
              rows={d.checklist}
              cols={checkCols}
              filename="hl_spot_readiness"
              compact
              search={false}
              empty="No readiness checks available."
            />
          </Card>
        </div>

        <div className="col-12 col-xl-6 d-flex">
          <Card title="Parquet inventory summary" icon="database" className="flex-fill">
            <DataTable
              rows={invRows}
              cols={[
                { key: 'dataset', label: 'Dataset' },
                { key: 'pairs', label: 'Pairs', num: true, render: (r) => int(r.pairs) },
                { key: 'bars', label: 'Bars', num: true, render: (r) => (r.bars == null ? '—' : int(r.bars)) },
                { key: 'mb', label: 'Size MB', num: true, render: (r) => num(r.mb, 3) },
                { key: 'status', label: 'Status', render: (r) => <Pill color={r.status === 'Not backfilled' ? 'gray' : 'blue'}>{r.status}</Pill> },
              ]}
              filename="hl_spot_model_inventory"
              compact
              search={false}
            />
            <div className="mt-3">
              <Caption>
                CLI command: <code>fly-trader hl-spot-train-mr --timeframes 15m,1h,4h,1d</code> (native Hyperliquid Spot fills, L2 spreads, and 15m cross-check).
              </Caption>
            </div>
          </Card>
        </div>
      </div>

      <div className="d-flex align-items-center gap-3 flex-wrap">
        <Link to="/spot/data" className="btn btn-sm btn-outline-light">
          <Icon name="database" /> Open Spot Data
        </Link>
        {(d.observer || restricted) && (
          <Caption>Training trigger is loopback-only on the console host that owns the workers.</Caption>
        )}
      </div>
    </>
  )
}

export default function SpotModel() {
  const { spotChain, meta } = useApp()
  const state = useTopic<SpotModelData>('spot.model', { chain: spotChain })
  const restricted = !!meta?.remote_restricted
  const rhData = state.data && state.data.enabled && state.data.chain === 'rh' ? state.data : null
  const hlData = state.data && state.data.enabled && state.data.chain === 'hl' ? state.data : null
  const observer = !!rhData?.observer
  const trainDisabled = restricted || observer || !!rhData?.training_running
  const trainHelp = restricted
    ? 'Disabled over remote connection (loopback-only action).'
    : observer
      ? 'This console is in observe-only mode.'
      : rhData?.training_running
        ? 'RH 1h MR training is already running.'
        : 'Runs fly-trader rh-train-mr --holdout-days 45 in the background.'

  const hlObserver = !!hlData?.observer
  const hlHas1h = Boolean(hlData?.training_ready?.has_1h)
  const hlTrainDisabled = restricted || hlObserver || !!hlData?.training_running || !hlHas1h
  const hlTrainHelp = restricted
    ? 'Disabled over remote connection (loopback-only action).'
    : hlObserver
      ? 'This console is in observe-only mode.'
      : hlData?.training_running
        ? 'HL Spot MTF training is already running.'
        : !hlHas1h
          ? 'Requires native 1h candle backfill before training (run backfill on Spot Data).'
          : 'Runs fly-trader hl-spot-train-mr --timeframes 15m,1h,4h,1d in the background.'

  return (
    <>
      <SpotHead title="Model & validation" icon="psychology">
        {spotChain === 'rh' && rhData && (
          <ActionButton
            label={rhData.training_running ? 'Training running…' : 'Run RH 1h MR training'}
            icon="model_training"
            name="spot.train_rh_mr"
            body={{ holdout_days: 45 }}
            disabled={trainDisabled}
            help={trainHelp}
            variant="primary"
            confirm={{
              title: 'Run RH 1h MR training?',
              body: (
                <>
                  This spawns <code>fly-trader rh-train-mr --holdout-days 45</code> in the background on this host. It evaluates
                  all strategies across DEV and blind holdout, writes a SHA-256 verified artifact, and records a{' '}
                  <code>rh_mr_1h</code> snapshot. Live trading remains locked unless the gate passes.
                </>
              ),
              confirmLabel: 'Start training',
            }}
          />
        )}
        {spotChain === 'hl' && hlData && (
          <ActionButton
            label={hlData.training_running ? 'Training running…' : 'Train HL Spot MTF'}
            icon="model_training"
            name="spot.train_hl_spot_mr"
            body={{ timeframes: '15m,1h,4h,1d' }}
            disabled={hlTrainDisabled}
            help={hlTrainHelp}
            variant="primary"
            confirm={{
              title: 'Train HL Spot multi-timeframe?',
              body: (
                <>
                  This spawns <code>fly-trader hl-spot-train-mr --timeframes 15m,1h,4h,1d</code> in the background on this host.
                  It evaluates all 6 strategies (<code>rsi2_mr</code>, <code>bollinger_mr</code>, <code>mom_informed_mr</code>,{' '}
                  <code>xs_rel_mr</code>, <code>ts_momentum</code>, <code>xs_momentum_top</code>) strictly on DEV with
                  timeframe-native blind holdouts, runs <code>2×</code> friction and <code>+1b</code> latency stress checks plus
                  the <code>15m</code> microstructure cross-check, writes a SHA-256 verified artifact, and records an{' '}
                  <code>hl_spot_mr_1h</code> snapshot. Paper forward tracking updates automatically; live execution is not wired yet.
                </>
              ),
              confirmLabel: 'Start training',
            }}
          />
        )}
      </SpotHead>

      <Loaded state={state} height={180}>
        {(d) => {
          if (d.chain === 'hl') return <HlModelView d={d} restricted={restricted} />
          if (!d.enabled) return <Callout kind="info">{d.message || 'Robinhood Chain Spot is disabled.'}</Callout>
          return <RhModelView d={d} restricted={restricted} />
        }}
      </Loaded>
    </>
  )
}
