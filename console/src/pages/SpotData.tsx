// Spot Data (/spot/data):
// - Robinhood Chain Spot: RH indexer status, hourly/minute bar counts, date span, and quote_class distribution.
// - Hyperliquid Spot: live `hl_spot_stream` status, loopback-only backfill trigger, Parquet inventory
//   (`1h`, `15m`, `1m`, live WS shards), backfill run history, and full liquid USDC spot universe.
// Topic & action: fly_trader/ui/api/spot.py (`spot.data`, `spot.hl_backfill`).
import { DataTable, Pill, type Col } from '../components/DataTable'
import { ActionButton } from '../components/feedback'
import { SpotHead } from '../components/SpotHead'
import { Callout, Card, Loaded, Widget, WidgetGrid } from '../components/ui'
import { useApp } from '../context'
import { ago, dt, int, num, plain, usd } from '../lib/format'
import { useNow, useTopic } from '../lib/hooks'

type RhQuoteDist = {
  quote_class: string
  n_mints: number
  n_minutes: number
}

type RhDataPayload = {
  enabled: true
  chain: 'rh'
  minutes: {
    n_minutes: number
    n_hours: number
    n_mints: number
    earliest: string | null
    latest: string | null
  }
  quote_class: RhQuoteDist[]
  indexer: { flushed_through?: string | null; rows?: number; updated_at?: string | null } | null
}

type HlStreamStatus = {
  running?: boolean
  connected?: boolean
  connected_raw?: boolean
  heartbeat_age_s?: number | null
  ws_url?: string | null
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

type HlBackfillRun = {
  id: number
  started_at: string | null
  finished_at: string | null
  status: string
  intervals: string | string[] | null
  n_pairs: number | null
  n_bars: number | null
  error: string | null
}

type HlUniverseRow = {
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

type HlInventoryRow = {
  dataset: string
  pairs: number
  bars: number | null
  earliest: string | null
  latest: string | null
  mb: number
}

type HlDataPayload = {
  enabled: true
  chain: 'hl'
  stream_status: HlStreamStatus
  backfill_runs: HlBackfillRun[]
  universe: HlUniverseRow[]
  inventory: {
    history: Record<string, { n_pairs: number; n_bars: number; earliest: string | null; latest: string | null; mb: number }>
    ws: { n_days: number; earliest_day: string | null; latest_day: string | null; n_files: number; mb: number }
    total_mb: number
    pairs: string[]
  }
  backfill_running: boolean
  last_error?: string | null
  observer: boolean
}

type DisabledData = { enabled: false; chain: 'rh' | 'hl'; message?: string }
type SpotDataPayload = RhDataPayload | HlDataPayload | DisabledData

const QC_COLOR: Record<string, string> = { eth: 'blue', stock: 'violet', stable: 'green', btc: 'orange' }
const RUN_COLOR: Record<string, string> = { completed: 'green', ok: 'green', success: 'green', running: 'blue', partial: 'orange', failed: 'red', error: 'red', stopped: 'gray' }

function RhDataView({ d }: { d: RhDataPayload }) {
  const now = useNow(5000)
  const qcCols: Col<RhQuoteDist>[] = [
    { key: 'quote_class', label: 'Quote class', render: (r) => <Pill color={QC_COLOR[r.quote_class] ?? 'gray'}>{r.quote_class}</Pill> },
    { key: 'n_mints', label: 'Mints', num: true, render: (r) => int(r.n_mints) },
    { key: 'n_minutes', label: 'Minute bars', num: true, render: (r) => int(r.n_minutes) },
  ]

  return (
    <>
      <WidgetGrid>
        <Widget
          label="RH indexer"
          icon="sensors"
          value={d.indexer?.flushed_through ? ago(d.indexer.flushed_through, now) : 'No flush'}
          delta={d.indexer?.rows != null ? `${int(d.indexer.rows)} rows last flush` : null}
          tone="off"
        />
        <Widget label="Hourly bars" icon="chart" value={int(d.minutes.n_hours)} delta="distinct (mint, hour)" tone="off" />
        <Widget label="Minute bars" icon="database" value={int(d.minutes.n_minutes)} delta={`${int(d.minutes.n_mints)} mints`} tone="off" />
        <Widget
          label="Date span"
          icon="calendar"
          value={d.minutes.earliest ? dt(d.minutes.earliest) : '—'}
          delta={d.minutes.latest ? `through ${dt(d.minutes.latest)} UTC` : null}
          tone="off"
        />
      </WidgetGrid>

      <Card title="quote_class distribution" icon="layers" sub="rh_minutes grouped by quote_class (eth · stock · stable · btc)">
        <DataTable
          rows={d.quote_class}
          cols={qcCols}
          filename="rh_spot_quote_class_data"
          search={false}
          empty="No rows in rh_minutes yet."
        />
      </Card>
    </>
  )
}

function HlDataView({ d }: { d: HlDataPayload }) {
  const now = useNow(5000)
  const st = d.stream_status
  const stateLabel = st.connected ? 'Connected' : st.running ? 'Connecting' : 'Stopped'
  const stateColor = st.connected ? 'success' : st.running ? 'warning' : 'danger'

  const baseOrder = ['1h', '15m', '1m']
  const extraIvs = Object.keys(d.inventory.history).filter((k) => !baseOrder.includes(k)).sort()
  const ivOrder = [...baseOrder, ...extraIvs]

  const invRows: HlInventoryRow[] = [
    ...ivOrder.map((iv) => {
      const e = d.inventory.history[iv]
      return {
        dataset: `${iv} candles`,
        pairs: e?.n_pairs ?? 0,
        bars: e?.n_bars ?? 0,
        earliest: e?.earliest ?? null,
        latest: e?.latest ?? null,
        mb: e?.mb ?? 0,
      }
    }),
    {
      dataset: 'Live WS shards',
      pairs: d.inventory.pairs.length,
      bars: d.inventory.ws.n_files,
      earliest: d.inventory.ws.earliest_day,
      latest: d.inventory.ws.latest_day,
      mb: d.inventory.ws.mb,
    },
  ]

  const invCols: Col<HlInventoryRow>[] = [
    { key: 'dataset', label: 'Dataset' },
    { key: 'pairs', label: 'Pairs', num: true, render: (r) => int(r.pairs) },
    {
      key: 'bars',
      label: 'Bars / Files',
      num: true,
      render: (r) => (r.dataset === 'Live WS shards' ? `${int(r.bars)} files` : int(r.bars)),
    },
    {
      key: 'earliest',
      label: 'Earliest',
      render: (r) => (r.dataset === 'Live WS shards' ? r.earliest || '—' : dt(r.earliest)),
    },
    {
      key: 'latest',
      label: 'Latest',
      render: (r) => (r.dataset === 'Live WS shards' ? r.latest || '—' : dt(r.latest)),
    },
    { key: 'mb', label: 'MB', num: true, render: (r) => num(r.mb, 3) },
  ]

  const runCols: Col<HlBackfillRun>[] = [
    { key: 'id', label: 'Run', num: true, render: (r) => `#${r.id}` },
    { key: 'started_at', label: 'Started', render: (r) => dt(r.started_at), value: (r) => r.started_at ?? '' },
    { key: 'finished_at', label: 'Finished', render: (r) => dt(r.finished_at), value: (r) => r.finished_at ?? '' },
    { key: 'status', label: 'Status', render: (r) => <Pill color={RUN_COLOR[(r.status || '').toLowerCase()] ?? 'gray'}>{r.status || 'unknown'}</Pill> },
    {
      key: 'intervals',
      label: 'Intervals',
      render: (r) => (Array.isArray(r.intervals) ? r.intervals.join(', ') : r.intervals || '—'),
      value: (r) => (Array.isArray(r.intervals) ? r.intervals.join(',') : r.intervals ?? ''),
    },
    { key: 'n_pairs', label: 'Pairs', num: true, render: (r) => int(r.n_pairs) },
    { key: 'n_bars', label: 'Bars', num: true, render: (r) => int(r.n_bars) },
    { key: 'error', label: 'Error', wrap: true },
  ]

  const uniCols: Col<HlUniverseRow>[] = [
    { key: 'pair', label: 'Pair' },
    { key: 'hl_coin', label: 'Wire coin', render: (r) => <code>{r.hl_coin}</code> },
    { key: 'mark_px', label: 'Mark px', num: true, render: (r) => plain(r.mark_px, 6) },
    { key: 'day_ntl_vlm', label: '24h vol USD', num: true, render: (r) => usd(r.day_ntl_vlm, 0) },
    { key: 'spread_bps', label: 'Spread bps', num: true, render: (r) => (r.spread_bps == null ? '—' : r.spread_bps.toFixed(1)) },
    { key: 'l2_depth_usd', label: 'L2 depth USD', num: true, render: (r) => usd(r.l2_depth_usd, 0) },
    { key: 'eligible', label: 'Eligible', render: (r) => <Pill color={r.eligible ? 'green' : 'gray'}>{r.eligible ? 'Eligible' : 'Skipped'}</Pill> },
    { key: 'skip_reason', label: 'Skip reason', wrap: true },
  ]

  return (
    <>
      {d.backfill_running && (
        <Callout kind="info" icon="autorenew">
          <strong>HL Spot backfill is running in the background.</strong> Inventory and run history update automatically.
        </Callout>
      )}

      {d.last_error && (
        <Callout kind="error" icon="error">
          <strong>Last backfill error:</strong> {d.last_error}
        </Callout>
      )}

      {st.last_error && (
        <Callout kind="warning" icon="warning">
          Stream error: {st.last_error}
        </Callout>
      )}

      <WidgetGrid min={175}>
        <Widget
          label="State"
          icon="sensors"
          value={stateLabel}
          color={stateColor}
          delta={st.running ? 'running' : 'stopped'}
          tone="off"
        />
        <Widget
          label="Connected"
          icon="link"
          value={st.connected ? 'Yes' : 'No'}
          delta={
            st.heartbeat_age_s != null
              ? `heartbeat ${st.heartbeat_age_s.toFixed(0)}s ago`
              : st.last_sync_ts
                ? `synced ${ago(st.last_sync_ts, now)}`
                : null
          }
          tone="off"
        />
        <Widget label="Pairs" icon="database" value={int(st.n_pairs ?? 0)} delta={`${int(d.universe.length)} in snapshot`} tone="off" />
        <Widget
          label="Messages"
          icon="pulse"
          value={int(st.msgs ?? 0)}
          delta={st.last_msg_ts ? `last ${ago(st.last_msg_ts, now)}` : 'no msgs'}
          tone="off"
        />
        <Widget
          label="Last heartbeat"
          icon="savings"
          value={st.updated_at ? ago(st.updated_at, now) : '—'}
          delta={`${int(st.rows_flushed ?? 0)} rows · ${int(st.files_written ?? 0)} files`}
          tone="off"
        />
        <Widget
          label="Reconnects / Errors"
          icon={st.last_error ? 'warning' : 'success'}
          value={int(st.reconnects ?? 0)}
          delta={st.last_error ? 'error active' : 'clean'}
          tone="off"
        />
      </WidgetGrid>

      <div className="row gx-4">
        <div className="col-12 col-xl-6 d-flex">
          <Card
            title="Parquet inventory"
            icon="savings"
            sub={`Total ${num(d.inventory.total_mb, 3)} MB across ${d.inventory.pairs.length} pairs`}
            className="flex-fill"
          >
            <DataTable
              rows={invRows}
              cols={invCols}
              filename="hl_spot_parquet_inventory"
              compact
              search={false}
              empty="No Parquet inventory yet."
            />
          </Card>
        </div>

        <div className="col-12 col-xl-6 d-flex">
          <Card title="Backfill runs history" icon="history" sub={`${d.backfill_runs.length} recent runs`} className="flex-fill">
            <DataTable
              rows={d.backfill_runs}
              cols={runCols}
              filename="hl_spot_backfill_runs"
              compact
              initialSort={{ key: 'id', desc: true }}
              empty="No backfill runs recorded yet."
            />
          </Card>
        </div>
      </div>

      <Card title="Liquid USDC spot universe" icon="database" sub={`${d.universe.length} pairs from latest snapshot`}>
        <DataTable
          rows={d.universe}
          cols={uniCols}
          filename="hl_spot_universe"
          pageSize={25}
          empty="No HL Spot universe snapshots recorded yet."
        />
      </Card>
    </>
  )
}

export default function SpotData() {
  const { spotChain, meta } = useApp()
  const state = useTopic<SpotDataPayload>('spot.data', { chain: spotChain })
  const restricted = !!meta?.remote_restricted
  const hlData = state.data && state.data.enabled && state.data.chain === 'hl' ? state.data : null
  const observer = !!hlData?.observer
  const bfDisabled = restricted || observer || !!hlData?.backfill_running
  const bfHelp = restricted
    ? 'Disabled over remote connection (loopback-only action).'
    : observer
      ? 'This console is in observe-only mode.'
      : hlData?.backfill_running
        ? 'HL Spot backfill is already running.'
        : 'Runs fly-trader hl-spot-backfill in the background.'

  return (
    <>
      <SpotHead title="Data" icon="database">
        {spotChain === 'hl' && hlData && (
          <ActionButton
            label={hlData.backfill_running ? 'Backfill running…' : 'Run HL Spot backfill'}
            icon="download"
            name="spot.hl_backfill"
            body={{ intervals: '1d,1h,15m,1m' }}
            disabled={bfDisabled}
            help={bfHelp}
            variant="primary"
            confirm={{
              title: 'Run HL Spot backfill?',
              body: (
                <>
                  This spawns <code>fly-trader hl-spot-backfill --intervals 1d,1h,15m,1m</code> in the background on this host using
                  native Hyperliquid <code>candleSnapshot</code> endpoints and writes deduplicated Parquet files under{' '}
                  <code>data/hl_spot_history/v1/</code>.
                </>
              ),
              confirmLabel: 'Start backfill',
            }}
          />
        )}
      </SpotHead>

      <Loaded state={state} height={180}>
        {(d) => {
          if (!d.enabled) return <Callout kind="info">{d.message || 'This spot venue is disabled.'}</Callout>
          return d.chain === 'rh' ? <RhDataView d={d} /> : <HlDataView d={d} />
        }}
      </Loaded>
    </>
  )
}
