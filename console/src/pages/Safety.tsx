// Safety & wallet: both chains' bot wallets (balance in USD, withdrawals to your own wallets), the trading rails and their
// controls, the configured mode and limits, maintenance (fly_trader/ui/api/safety.py). Dashtreme layout: a KPI row of colour
// widgets for the rails, wallet cards with widget tiles, each circuit's rails as colour state tiles with their controls beside
// its live drawdown gauge, clean settings tables, a danger zone.
import { useEffect, useRef, useState, type ReactNode } from 'react'
import { useApp } from '../context'
import { action, ApiError } from '../lib/api'
import { useNow, useTopic, type TopicState } from '../lib/hooks'
import { ago, amount, dt, int, num, pct, safeHref, shortAddr, usd } from '../lib/format'
import { Address, Callout, Caption, Card, Empty, Expander, Help, Icon, KVList, Loaded, Md, Metric, Metrics, ProgressList, SectionTitle, Sparkline, Tip, Toggle,
         Widget, WidgetGrid, type WidgetColor } from '../components/ui'
import { DataTable, Pill, type Col } from '../components/DataTable'
import { RadialGauge } from '../components/Charts'
import { ActionButton, Modal, useFeedback } from '../components/feedback'
import { PageHead } from '../components/ChainPicker'

type Chain = 'sol' | 'rh' | 'rh_spot' | 'ely' | 'hyperliquid' | 'hl_spot'
type SpotHolding = { coin: string; total: number; hold: number; usd: number | null }
type Summary = {
  chain: Chain; unit: string; address: string | null; native: number | null; error: string | null; n_open: number; positions: number
  marked_at: string | null; price_usd: number | null; price_at: string | null; native_usd: number | null; positions_usd: number | null; total_usd: number | null
  perp_equity_usd?: number | null; perp_withdrawable_usd?: number | null; spot_usdc_free?: number | null; open_orders?: number
  spot_tokens_usd?: number | null; spot_token_count?: number; spot_holdings?: SpotHolding[]
}
type Hist = { when: string; amount: number | null; to: string | null; status: string | null; tx: string | null; tx_url: string | null }
type WalletEvent = { ts: string; kind: string; pubkey: string | null }
type WalletChain = {
  chain: Chain; name: string; unit: string; price_source: string; no_wallet: string; setting: string; summary: Summary
  explorer: string | null; address: string | null; can_create?: boolean; can_withdraw?: boolean; shares_elysium?: boolean
  shares_wallet?: boolean | string | null
  blockers: string[]; history: Hist[]; events: WalletEvent[]
}
type Plan = {
  chain: Chain; unit: string; setting: string; destinations: string[]; blockers: string[]; step: number; to: string | null; error: string | null
  all?: boolean; amount?: number | null; max?: number; everything_label?: string; placeholder?: string; value?: number; value_usd?: number | null
  why?: string | null; show_why?: boolean; summary?: string | null; button?: string; send?: string
}
type ResultStatus = 'confirmed' | 'pending' | 'expired' | 'failed' | 'refused' | 'error'
type Result = { status: ResultStatus; error?: string | null; tx?: string | null; tx_url?: string | null; amount?: number | null; to?: string | null; to_short?: string; unit?: string }
type RhMrStatus = {
  enabled: boolean; source: 'ui' | 'default'; deployable: boolean; training_wheels?: boolean
  paper_open_positions?: number; live_open_positions?: number; open_positions: number
  strategy: string | null; stop_loss_frac: number | null; snapshot_id: number | null; reason: string | null
  per_strategy?: Record<string, unknown> | null
}
type HlSpotMrStatus = {
  enabled: boolean; source: 'ui' | 'default'; deployable: boolean; training_wheels?: boolean
  live_executor_wired?: boolean
  paper_open_positions?: number; live_open_positions?: number; open_positions: number
  strategy: string | null; stop_loss_frac: number | null; snapshot_id: number | null; reason: string | null
  per_strategy?: Record<string, unknown> | null
  waiting_for_model?: boolean; warm_pairs?: number | null
}
type Circuit = {
  id: number; chain?: string; network?: string; section: string; title: string; scope: string; kill_switch: boolean; kill_reason: string | null; drawdown_kill?: boolean
  tripped: boolean; fail_count: number; entries_paused: boolean; open_live?: number | null; can_liquidate?: boolean; halted: { book: string; reason: string | null }[]
  drawdown_limit: number; drawdown_default: number; drawdown_custom: number | null; drawdown_ignored: boolean
  rh_mr?: RhMrStatus; hl_spot_mr?: HlSpotMrStatus
}
type SettingRow = { setting: string; value: string; meaning: string }
type Settings = { tables: Record<string, { title: string; rows: SettingRow[] }>; caption: string }
type Maint = { runner_alive: boolean; archive_dir: string; resetting: boolean; observer: boolean }
type ApiErr = { ts: string; service: string; endpoint: string; status: number | null; error: string | null }

type LiveBook = {
  id: number; book: string; unit: string; limit: number; ignored?: boolean; wealth: number | null; peak: number | null; drawdown: number | null; ts: string | null
  n_open: number | null; note?: string | null; series: [string, number][]
}

const SETTINGS_KEY: Record<number, string> = { 1: 'sol', 3: 'rh', 4: 'ely', 5: 'hyperliquid', 6: 'rh_spot', 7: 'hl_spot' }

function fmtPct(frac: number): string {
  const s = (frac * 100).toFixed(1)
  return `${s.endsWith('.0') ? s.slice(0, -2) : s}%`
}

function newId(): string {
  try {
    return crypto.randomUUID()
  } catch {
    return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}-${Math.random().toString(36).slice(2)}`
  }
}

export default function Safety() {
  const { meta } = useApp()
  const restricted = Boolean(meta?.remote_restricted)
  const wal = useTopic<{ chains: WalletChain[] }>('safety.wallets')
  const rails = useTopic<{ circuits: Circuit[]; observer: boolean }>('safety.rails')
  const settings = useTopic<Settings>('safety.settings')
  const live = useTopic<{ books: LiveBook[] }>('safety.live_books')
  const [open, setOpen] = useState<{ chain: WalletChain; id: string } | null>(null)
  const [stopTarget, setStopTarget] = useState<Circuit | null>(null)
  return (
    <>
      <PageHead title="Safety & wallets" icon="bx-shield-quarter" chain={false} />
      <SafetyKpis wallets={wal.data} circuits={rails.data?.circuits} />
      <Loaded state={rails} height={110}>
        {(d) => <NetworkControls circuits={d.circuits} observer={d.observer} restricted={restricted} onStop={(c) => setStopTarget(c)} />}
      </Loaded>
      {stopTarget && !restricted && <EmergencyStopDialog c={stopTarget} onClose={() => setStopTarget(null)} />}
      <SectionTitle>Wallets</SectionTitle>
      <Loaded state={wal} height={240}>
        {(d) => (
          <div className="row g-4">
            {d.chains.map((c) => (
              <div key={c.chain} className={d.chains.length > 1 ? 'col-12 col-xl-6' : 'col-12'}>
                <WalletCard c={c} onWithdraw={() => setOpen({ chain: c, id: newId() })} />
              </div>
            ))}
          </div>
        )}
      </Loaded>
      {open && <WithdrawDialog key={open.id} opening={open.id} wallet={open.chain} onClose={() => setOpen(null)} />}
      <Loaded state={rails} height={220}>
        {(d) => d.circuits.map((c) => (
          <section key={c.id} className="mt-4">
            <SectionTitle>{c.section}</SectionTitle>
            <div className="row g-4">
              <div className="col-12 col-xl-8"><RailsCard c={c} observer={d.observer} restricted={restricted} onStop={() => setStopTarget(c)} /></div>
              <div className="col-12 col-xl-4"><DrawdownCard b={live.data?.books.find((b) => b.id === c.id)} c={c} observer={d.observer} restricted={restricted} loading={!live.data} /></div>
              <div className="col-12"><SettingsCard state={settings} k={SETTINGS_KEY[c.id]} /></div>
            </div>
          </section>
        ))}
      </Loaded>
      <section className="mt-4">
        <SectionTitle>Maintenance</SectionTitle>
        <Maintenance restricted={restricted} />
      </section>
    </>
  )
}

/** The page's KPI row: the bot wallets in USD, then every circuit's rails summed up as colour widgets. */
function SafetyKpis({ wallets, circuits }: { wallets?: { chains: WalletChain[] }; circuits?: Circuit[] }) {
  if (!circuits) return <div className="skeleton mb-4" style={{ height: 112 }} />
  const kill = circuits.filter((c) => c.kill_switch), trip = circuits.filter((c) => c.tripped), paused = circuits.filter((c) => c.entries_paused)
  const ignored = circuits.filter((c) => c.drawdown_ignored)
  const fails = circuits.reduce((a, c) => a + c.fail_count, 0), halted = circuits.flatMap((c) => c.halted)
  const totals = (wallets?.chains ?? []).map((c) => c.summary.total_usd).filter((v): v is number => v !== null && v !== undefined)
  const names = (xs: Circuit[]) => xs.map((c) => c.scope).join(', ')
  return (
    <WidgetGrid min={200}>
      <Widget label="Bot wallets" value={!wallets ? '…' : totals.length ? usd(totals.reduce((a, b) => a + b, 0)) : '—'} icon="wealth"
        delta={wallets ? wallets.chains.map((c) => `${c.name} ${usd(c.summary.total_usd)}`).join(' · ') : null} tone="off"
        help="Balance plus open live positions, in USD, across the bot wallets." />
      <Widget label="Kill switches" value={kill.length ? `${kill.length} tripped` : ignored.length ? `${ignored.length} ignored` : 'All armed'} icon="shield"
        color={kill.length ? 'danger' : ignored.length ? 'warning' : 'success'}
        delta={kill.length ? names(kill) : ignored.length ? `drawdown ignored: ${names(ignored)}` : `${circuits.length} circuit${circuits.length === 1 ? '' : 's'} watched`} tone="off"
        help="A kill switch trips when its live book falls too far below its peak wealth, and blocks new entries until cleared." />
      <Widget label="Circuit breakers" value={trip.length ? `${trip.length} tripped` : 'All ok'} icon="bx-pulse" color={trip.length ? 'danger' : fails ? 'warning' : 'success'}
        delta={trip.length ? names(trip) : `${fails} recorded failure${fails === 1 ? '' : 's'}`} tone="off"
        help="A circuit trips after repeated failed or unverifiable live orders, and blocks new live entries." />
      <Widget label="New entries" value={paused.length ? 'Paused' : 'Allowed'} icon={paused.length ? 'pause' : 'play'} color={paused.length ? 'warning' : 'success'}
        delta={paused.length ? names(paused) : 'on every circuit'} tone="off" help="The operator's switch: no new positions while paused; open positions still exit." />
      <Widget label="Halted paper books" value={halted.length ? int(halted.length) : 'None'} icon="block" color={halted.length ? 'danger' : 'success'}
        delta={halted.length ? halted.map((b) => b.book).join(', ') : 'every book trades'} tone="off"
        help="A paper book that fell too far below its own peak stops entering; the other books trade on." />
    </WidgetGrid>
  )
}

// ---------------------------------------------------------------- wallets
const histCols = (unit: string): Col<Hist>[] => [
  { key: 'when', label: 'when', render: (r) => dt(r.when, true) },
  { key: 'amount', label: unit, num: true, render: (r) => num(r.amount, 6) },
  { key: 'to', label: 'to', render: (r) => (r.to ? <code>{r.to}</code> : '—') },
  { key: 'status', label: 'status', render: (r) => <Pill color={r.status === 'confirmed' || r.status === 'mined_ok' ? 'green' : r.status === 'signed' || r.status === 'sent' || r.status === 'pending' ? 'blue' : 'red'}>{r.status ?? '—'}</Pill> },
  { key: 'tx', label: 'transaction', render: (r) => { const u = safeHref(r.tx_url); return u ? <a href={u} target="_blank" rel="noreferrer" title={r.tx ?? ''}><Icon name="external" /></a> : '—' } },
]
const EVENT_COLS: Col<WalletEvent>[] = [
  { key: 'ts', label: 'ts', render: (r) => dt(r.ts, true) },
  { key: 'kind', label: 'kind', render: (r) => <Pill color="gray">{r.kind}</Pill> },
  { key: 'pubkey', label: 'pubkey', render: (r) => (r.pubkey ? <code>{r.pubkey}</code> : '—') },
]

const SPOT_HOLDING_COLS: Col<SpotHolding>[] = [
  { key: 'coin', label: 'asset', render: (r) => <strong>{r.coin}</strong> },
  { key: 'total', label: 'total', num: true, render: (r) => num(r.total, 6) },
  { key: 'hold', label: 'on hold', num: true, render: (r) => num(r.hold, 6) },
  { key: 'usd', label: 'USD value', num: true, render: (r) => (r.usd == null ? '—' : usd(r.usd)) },
]

function WalletCard({ c, onWithdraw }: { c: WalletChain; onWithdraw: () => void }) {
  const now = useNow(10000)
  const w = c.summary
  const blocked = c.blockers.length > 0
  const isHl = c.chain === 'hyperliquid'
  const isHlSpot = c.chain === 'hl_spot'
  const canWithdraw = c.can_withdraw !== false && !isHl && !isHlSpot && Boolean(c.address)
  const explorerHref = safeHref(c.explorer)
  const actions = (
    <>
      {explorerHref && <a className="btn btn-sm btn-light" href={explorerHref} target="_blank" rel="noreferrer"><Icon name="external" />Explorer</a>}
      {canWithdraw && (
        <Tip text={blocked ? c.blockers.join('; ') : undefined}>
          <button type="button" className="btn btn-sm btn-primary" disabled={blocked} onClick={onWithdraw}><Icon name="bx-export" />Withdraw</button>
        </Tip>
      )}
    </>
  )
  const cardTitle = isHl
    ? 'Hyperliquid — Perps wallet'
    : isHlSpot
      ? 'Hyperliquid — Spot wallet'
      : c.chain === 'rh_spot'
        ? 'Robinhood Chain — Spot wallet'
        : `${c.name} bot wallet`
  return (
    <Card title={cardTitle} icon="wallet" actions={actions} className="h-100">
      {!w.address
        ? <Md className="caption mb-0" text={c.no_wallet} />
        : (
          <>
            {(c.shares_wallet || c.shares_elysium) && (
              <Callout kind="warning" icon="warning">
                {typeof c.shares_wallet === 'string'
                  ? c.shares_wallet
                  : `${c.name} currently shares an address with another wallet. Use a dedicated wallet address for clean accounting and key isolation.`}
              </Callout>
            )}
            <Address value={w.address} />
            <div className="mt-3">
              {isHlSpot ? (
                <Metrics min={155}>
                  <Metric compact label="USDC free" value={usd(w.spot_usdc_free)} delta="available for spot orders" tone="off" icon="wallet" />
                  <Metric compact label="Spot tokens" value={usd(w.spot_tokens_usd)} delta={`${int(w.spot_token_count ?? 0)} asset${(w.spot_token_count ?? 0) === 1 ? '' : 's'}`} tone="off" icon="open" />
                  <Metric compact label="Open orders" value={int(w.open_orders ?? 0)} delta={`total ${usd(w.total_usd)}`} tone="off" icon="receipt" />
                </Metrics>
              ) : isHl ? (
                <Metrics min={155}>
                  <Metric compact label="Perp equity" value={usd(w.perp_equity_usd)} delta={w.perp_withdrawable_usd !== null && w.perp_withdrawable_usd !== undefined ? `${usd(w.perp_withdrawable_usd)} withdrawable` : null} tone="off" icon="wealth" />
                  <Metric compact label="Spot free USDC" value={usd(w.spot_usdc_free)} delta="shared L1 spot balance" tone="off" icon="wallet" />
                  <Metric compact label="Open perp / orders" value={`${int(w.n_open)} / ${int(w.open_orders ?? 0)}`} delta={w.positions_usd ? `${usd(w.positions_usd)} notional` : 'flat'} tone="off" icon="open" />
                </Metrics>
              ) : (
                <Metrics min={155}>
                  <Metric compact label="Balance" value={usd(w.native_usd)} delta={amount(w.native, w.unit)} tone="off" icon="wallet"
                    help="What the wallet holds in its own coin; this is what can be withdrawn." />
                  <Metric compact label="In live positions" value={usd(w.positions_usd)} delta={`${amount(w.positions, w.unit)} · ${w.n_open} open`} tone="off" icon="open"
                    help={"The live book's open positions at its last mark, net of exit cost" + (w.marked_at ? ` (marked ${ago(w.marked_at, now)}).` : '; at cost before the first mark.')} />
                  <Metric compact label="Total" value={usd(w.total_usd)} delta={amount(w.native === null ? null : w.native + w.positions, w.unit)} tone="off" icon="wealth" />
                </Metrics>
              )}
            </div>
            <Caption>
              {isHlSpot
                ? `Hyperliquid Spot clearinghouse (dedicated wallet, separate from Perps & Elysium) · total ${usd(w.total_usd)}`
                : isHl
                  ? `Perps (Hyperliquid L1 clearinghouse, distinct from Spot & Elysium) · total ${usd(w.total_usd)}`
                  : w.price_usd ? `1 ${w.unit} = ${usd(w.price_usd)} · ${c.price_source}, ${ago(w.price_at, now)}` : `No ${w.unit}/USD price yet.`}
            </Caption>
            {w.error && <Callout kind="warning">Balance unavailable: {w.error}</Callout>}
            {isHlSpot && w.spot_holdings && w.spot_holdings.length > 0 && (
              <Expander title={`Top holdings (${w.spot_holdings.length})`} icon="layers">
                <DataTable rows={w.spot_holdings} cols={SPOT_HOLDING_COLS} height={280} filename="hl-spot-holdings" search={false} />
              </Expander>
            )}
          </>
        )}
      {c.address && (
        <>
          {blocked
            ? <Callout kind="warning" icon="lock">{isHlSpot ? 'HL Spot: ' : isHl ? 'Perps (Hyperliquid): ' : 'Withdraw: '}{c.blockers.join('; ')}.</Callout>
            : <Caption>Withdrawals go only to your own wallets ({c.setting} in .env).</Caption>}
          {c.history.length > 0 && (
            <Expander title={`Withdrawals (${c.history.length})`} icon="history">
              <DataTable rows={c.history} cols={histCols(c.unit)} height={320} filename={`${c.chain}-withdrawals`} search={false} />
            </Expander>
          )}
          {c.chain === 'sol' && c.events.length > 0 && (
            <Expander title="Wallet events" icon="wallet">
              <DataTable rows={c.events} cols={EVENT_COLS} height={320} filename="wallet-events" search={false} />
            </Expander>
          )}
        </>
      )}
    </Card>
  )
}

function useDebounced<T>(value: T, ms: number): T {
  const [v, setV] = useState(value)
  useEffect(() => {
    const h = setTimeout(() => setV(value), ms)
    return () => clearTimeout(h)
  }, [value, ms])
  return v
}

/** Exact withdrawal amount parser: plain positive decimal, max 6 decimals, never rounds up. */
const WD_AMT_RE = /^(?:\d+(?:\.\d{0,6})?|\.\d{1,6})$/
function parseAmount(text: string): number | null {
  const s = text.trim()
  if (!s || !WD_AMT_RE.test(s)) return null
  const v = Number(s)
  return Number.isFinite(v) && v > 0 ? v : null
}

type Frozen = { to: string; all: boolean; amount: number | null; send: string; usd: number | null | undefined }

/**
 * The withdraw dialog: one withdrawal per opening. The form reads `safety.withdraw_plan` (read-only: fresh limits, what would
 * go out, or why not); "Withdraw X" asks once more naming the amount and the full address; the send's outcome then replaces
 * the form for good. The server re-checks everything and refuses a second send from the same opening.
 */
function WithdrawDialog({ wallet, opening, onClose }: { wallet: WalletChain; opening: string; onClose: () => void }) {
  const fb = useFeedback()
  const [to, setTo] = useState<string | null>(null)
  const [all, setAll] = useState(false)
  const [text, setText] = useState('')
  const [stage, setStage] = useState<'form' | 'confirm' | 'sending'>('form')
  const [frozen, setFrozen] = useState<Frozen | null>(null)
  const [result, setResult] = useState<Result | null>(null)
  const [last, setLast] = useState<Plan | undefined>(undefined)
  const sent = useRef(false)
  const mounted = useRef(true)
  useEffect(() => {
    mounted.current = true
    return () => { mounted.current = false }
  }, [])
  const typed = parseAmount(text)
  const amt = useDebounced(typed, 300)
  const plan = useTopic<Plan>('safety.withdraw_plan', { chain: wallet.chain, to, all, amount: all ? null : amt }, result === null && stage !== 'sending')
  useEffect(() => {
    if (plan.data) setLast(plan.data)
  }, [plan.data])
  const p = plan.data ?? last
  const fresh = !!p && p.to !== null && p.to === (to ?? p.to) && p.all === all && (all || (typed !== null && typed > 0 && (p.amount ?? null) === typed))
  const ready = fresh && !p?.error && !p?.why && !(p?.blockers.length) && stage === 'form'

  const finish = (r: Result) => {
    if (mounted.current) {
      setResult(r)
      return
    }
    const kind = r.status === 'confirmed' ? 'success' : r.status === 'pending' || r.status === 'expired' ? 'warning' : 'error'
    fb.toast(`${wallet.name} withdrawal: ${resultText(r)}`, kind, 20000)
  }
  const send = async () => {
    if (sent.current || !frozen) return
    sent.current = true
    setStage('sending')
    try {
      const r = await action<{ result: Result }>('safety.withdraw', {
        chain: wallet.chain, to: frozen.to, amount: frozen.all ? null : frozen.amount, all: frozen.all, opening,
      })
      finish(r.result)
    } catch (e) {
      const status = e instanceof ApiError ? e.status : 0
      // 400/403/404/409: refused before anything was signed; anything else (500, a dropped connection): the outcome is unknown
      finish([400, 403, 404, 409].includes(status) ? { status: 'refused', error: (e as Error).message } : { status: 'error', error: (e as Error).message })
    }
  }
  const close = () => {
    if (stage === 'sending') fb.toast('The withdrawal is still running: its outcome will show as a notice here and in the wallet\'s withdrawals.', 'info', 10000)
    onClose()
  }
  const review = () => {
    if (!ready || !p || !p.to) return
    setFrozen({ to: p.to, all, amount: all ? null : typed, send: p.send ?? '', usd: p.value_usd })
    setStage('confirm')
  }

  let body: ReactNode
  let foot: ReactNode
  if (result) {
    body = <ResultView r={result} wallet={wallet} />
    foot = <button type="button" className="btn btn-light" onClick={onClose}>Close</button>
  } else if (!p) {
    body = plan.error ? <Callout kind="error">{plan.error}</Callout> : <div className="skeleton" style={{ height: 160 }} />
    foot = <button type="button" className="btn btn-light" onClick={close}>Cancel</button>
  } else if (!p.destinations.length) {
    body = <Callout kind="warning">None of your own wallets is listed: add yours to {p.setting} in .env and restart the console.</Callout>
    foot = <button type="button" className="btn btn-light" onClick={close}>Close</button>
  } else {
    const locked = stage !== 'form'
    body = (
      <>
        {p.blockers.length > 0 && <Callout kind="error">Withdraw: {p.blockers.join('; ')}.</Callout>}
        {plan.error && <Callout kind="error">{plan.error}</Callout>}
        <div className="mb-3">
          <label className="form-label d-flex align-items-center gap-1" htmlFor={`${wallet.chain}-wd-to`}>To <Help text={`Only your own wallets: ${p.setting} in .env.`} /></label>
          <select id={`${wallet.chain}-wd-to`} name={`${wallet.chain}-wd-to`} className="form-select" value={to ?? p.to ?? ''} disabled={locked} onChange={(e) => setTo(e.target.value)}>
            {p.destinations.map((d) => <option key={d} value={d}>{d}</option>)}
          </select>
        </div>
        {p.error
          ? <Callout kind="error">{p.error}</Callout>
          : (
            <>
              <div className="mb-3">
                <Toggle label={p.everything_label ?? 'Everything withdrawable'} checked={all} disabled={locked} onChange={setAll} />
              </div>
              {!all && (
                <div className="mb-3">
                  <label className="form-label" htmlFor={`${wallet.chain}-wd-amt`}>Amount ({p.unit})</label>
                  <input id={`${wallet.chain}-wd-amt`} name={`${wallet.chain}-wd-amt`} className="form-control num" type="number" inputMode="decimal" min={0} step={p.step}
                    placeholder={p.placeholder} value={text} disabled={locked} onChange={(e) => setText(e.target.value)}
                    onBlur={() => { const v = parseAmount(text); if (v !== null) setText(v.toFixed(6)) }} />
                  {text.trim() !== '' && typed === null && (
                    <div className="form-text text-danger">Enter a positive amount with at most 6 decimal places (never rounded up).</div>
                  )}
                </div>
              )}
              {fresh && p.show_why && p.why && <Callout kind="warning">{p.why}</Callout>}
              {fresh && !p.why && p.summary && <Md text={p.summary} />}
            </>
          )}
        <Caption>This waits for the network's confirmation, up to about a minute.</Caption>
        {stage === 'confirm' && frozen && (
          <Callout kind="warning" icon="payments">
            Send <strong>{frozen.send}</strong>{frozen.usd ? ` (${usd(frozen.usd)})` : ''} to <code style={{ wordBreak: 'break-all' }}>{frozen.to}</code>?
            {' '}This signs and broadcasts a real transaction from the bot wallet; it cannot be undone.
          </Callout>
        )}
        {stage === 'sending' && (
          <div className="d-flex align-items-center gap-2 caption"><span className="spinner-border spinner-border-sm" />Signing, sending, waiting for confirmation…</div>
        )}
      </>
    )
    foot = stage === 'form'
      ? (
        <>
          <button type="button" className="btn btn-light" onClick={close}>Cancel</button>
          <button type="button" className="btn btn-primary" disabled={!ready} onClick={review}>
            <Icon name="bx-send" />{ready && p.button ? p.button : 'Withdraw'}
          </button>
        </>
      )
      : stage === 'confirm'
        ? (
          <>
            <button type="button" className="btn btn-light" onClick={() => { setStage('form'); setFrozen(null) }}>Back</button>
            <button type="button" className="btn btn-danger" autoFocus onClick={send}><Icon name="bx-send" />Send {frozen?.send}</button>
          </>
        )
        : <button type="button" className="btn btn-primary" disabled><span className="spinner-border spinner-border-sm" /> Sending…</button>
  }
  return <Modal title={`Withdraw · ${wallet.name}`} icon="bx-export" onClose={result ? onClose : close} foot={foot}>{body}</Modal>
}

function resultText(r: Result): string {
  const what = `${amount(r.amount, r.unit, 6)} to ${r.to_short ?? shortAddr(r.to)}`
  switch (r.status) {
    case 'confirmed': return `sent ${what}`
    case 'pending': return `sent ${what}, no receipt yet: it is booked when it lands`
    case 'expired': return 'the transaction expired before it landed: nothing moved'
    case 'failed': return 'the transaction failed on chain: only the fee moved'
    case 'refused': return `nothing was sent: ${r.error}`
    default: return `${r.error}. Whether it went out is unknown: look at the wallet on the explorer before trying again`
  }
}

function ResultView({ r, wallet }: { r: Result; wallet: WalletChain }) {
  const txHref = safeHref(r.tx_url)
  const expHref = safeHref(wallet.explorer)
  const link = txHref ? <> · <a href={txHref} target="_blank" rel="noreferrer">transaction</a></> : null
  const what = <>{amount(r.amount, r.unit ?? wallet.unit, 6)} to <code>{r.to_short ?? shortAddr(r.to)}</code></>
  switch (r.status) {
    case 'confirmed': return <Callout kind="success">Sent {what}{link}</Callout>
    case 'pending': return <Callout kind="info">Sent {what}, no receipt yet: it is booked when it lands. Look at the transaction before sending again{link}</Callout>
    case 'expired': return <Callout kind="warning">The transaction expired before it landed: nothing moved. You can try again.</Callout>
    case 'failed': return <Callout kind="error">The transaction failed on chain: only the fee moved{link}</Callout>
    case 'refused': return <Callout kind="error">Nothing was sent: {r.error}</Callout>
    default:
      return (
        <Callout kind="error">
          {r.error}. Whether it went out is unknown: look at the wallet on the {expHref ? <a href={expHref} target="_blank" rel="noreferrer">explorer</a> : 'explorer'} before trying again.
        </Callout>
      )
  }
}


// ---------------------------------------------------------------- rails
/** A colour static widget for one rail: its state, what it means, and its control. */
function StateTile({ label, value, delta, icon, color, text, control }: {
  label: string; value: string; delta?: string | null; icon: string; color: WidgetColor; text: ReactNode; control: ReactNode
}) {
  return (
    <div className={`widget cw cw-${color} h-100 d-flex flex-column`}>
      <div className="w-body">
        <div className="w-text">
          <p className="w-label">{label}</p>
          <h4 className="w-value">{value}</h4>
          {delta && <p className="w-delta">{delta}</p>}
        </div>
        <div className="w-icon"><Icon name={icon} /></div>
      </div>
      <div style={{ padding: '0 1.1rem 0.8rem', fontSize: 12.5, lineHeight: 1.45, opacity: 0.92, flex: 1 }}>{text}</div>
      <div style={{ padding: '0 1.1rem 1rem' }}>{control}</div>
    </div>
  )
}

const OBSERVER_HELP = 'This console only observes (fly-trader ui --observe): change the rails from the console that hosts the workers.'
const REMOTE_RESTRICTED_HELP = 'Disabled in HTTPS remote mode; only starting/stopping processes and withdrawing to the dedicated immutable wallet are allowed.'

function NetworkControls({ circuits, observer, restricted, onStop }: { circuits: Circuit[]; observer: boolean; restricted: boolean; onStop: (c: Circuit) => void }) {
  const readOnly = observer || restricted
  const lockHelp = restricted ? REMOTE_RESTRICTED_HELP : OBSERVER_HELP
  return (
    <Card title="Network trading controls" icon="bx-power-off" sub="emergency stop or re-enable trading per network immediately">
      <div className="row g-3">
        {circuits.map((c) => {
          const name = c.network || c.section
          const stopped = c.entries_paused
          const autoBlocked = c.kill_switch || c.tripped
          const openLive = c.open_live
          const statusColor = stopped || autoBlocked ? 'red' : 'green'
          const statusText = stopped ? 'Stopped' : c.kill_switch ? 'Kill switch' : c.tripped ? 'Circuit tripped' : 'Active'
          return (
            <div key={c.id} className="col-12 col-md-6 col-xl-3">
              <div className="p-3 h-100 d-flex flex-column justify-content-between gap-2"
                style={{ borderRadius: 0, background: 'var(--bg-elevated)', border: `2px solid ${stopped || autoBlocked ? 'var(--red)' : 'var(--border)'}` }}>
                <div>
                  <div className="d-flex align-items-center justify-content-between gap-2 mb-1">
                    <span className="fw-semibold" style={{ fontSize: 14 }}>{name}</span>
                    <Pill color={statusColor}>{statusText}</Pill>
                  </div>
                  <div className="small" style={{ color: 'var(--fly-muted)' }}>
                    {openLive == null ? 'open live unknown' : openLive > 0 ? `${openLive} open live` : '0 open live'}
                    {stopped ? ' · paused by operator' : autoBlocked ? ' · halted by rail' : ' · entries allowed'}
                  </div>
                </div>
                <div className="mt-1">
                  {stopped ? (
                    <ActionButton label="Start trading" icon="play" name="safety.network_trading" body={{ circuit: c.id, active: true }}
                      variant="primary" disabled={readOnly} help={readOnly ? lockHelp : `Re-enable new entries on ${name}.`}
                      confirm={{
                        title: `Start trading on ${name}?`, confirmLabel: 'Start trading',
                        body: (
                          <>
                            <p className="mb-1">New {c.scope} entries will be allowed again on the next minute.</p>
                            {autoBlocked && <p className="mb-0 text-warning">Note: this network's {c.kill_switch ? 'kill switch' : 'circuit breaker'} is still tripped and must be cleared below before live orders go out.</p>}
                          </>
                        ),
                      }} />
                  ) : (
                    <Tip text={readOnly ? lockHelp : `Emergency stop new entries on ${name} immediately.`}>
                      <button type="button" className="btn btn-sm btn-danger w-100" disabled={readOnly} onClick={() => onStop(c)}>
                        <Icon name="stop" />Emergency stop
                      </button>
                    </Tip>
                  )}
                </div>
              </div>
            </div>
          )
        })}
      </div>
    </Card>
  )
}

function EmergencyStopDialog({ c, onClose }: { c: Circuit; onClose: () => void }) {
  const fb = useFeedback()
  const [liquidate, setLiquidate] = useState(false)
  const [busy, setBusy] = useState(false)
  const name = c.network || c.section
  const openUnknown = c.open_live == null
  const openLive = c.open_live ?? 0
  const canLiq = Boolean(c.can_liquidate) && (openUnknown || openLive > 0)
  const settle = c.id === 2 ? 'open positions will still run to settlement' : 'open positions will still exit on schedule'

  const submit = async () => {
    setBusy(true)
    try {
      const r = await action('safety.network_trading', { circuit: c.id, active: false, liquidate: canLiq && liquidate })
      fb.toast(r.message || `${name} stopped`, 'success')
      onClose()
    } catch (e) {
      fb.toast((e as Error).message, 'error', 10000)
    } finally {
      setBusy(false)
    }
  }

  return (
    <Modal title={`Emergency stop ${name}?`} icon="stop" onClose={busy ? () => {} : onClose} foot={(
      <>
        <button type="button" className="btn btn-light" disabled={busy} onClick={onClose}>Cancel</button>
        <button type="button" className="btn btn-danger" disabled={busy} onClick={submit}>
          {busy ? <span className="spinner-border spinner-border-sm me-1" /> : <Icon name="stop" />}
          {canLiq && liquidate ? (openUnknown ? 'Stop & sell all open' : `Stop & sell ${openLive} open`) : `Stop ${name}`}
        </button>
      </>
    )}>
      <p>
        Immediately pauses all new live and paper entries on <b>{name}</b>. Unless you choose immediate liquidation below, {settle}.
      </p>
      {canLiq && (
        <div className="p-3" style={{ borderRadius: 0, background: '#1f1119', border: '2px solid var(--red)' }}>
          <label className="d-flex align-items-start gap-2 mb-0" style={{ cursor: 'pointer' }}>
            <input id={`panic-liq-${c.id}`} name={`panic-liq-${c.id}`} type="checkbox" className="form-check-input mt-1" checked={liquidate} disabled={busy} onChange={(e) => setLiquidate(e.target.checked)} />
            <span>
              <b>{openUnknown ? 'Also sell any open live positions right now (count unavailable)' : `Also sell all ${openLive} open live position${openLive === 1 ? '' : 's'} right now`}</b>
              <span className="d-block small" style={{ opacity: 0.85 }}>Sends immediate market exits through the live mirror (may take up to 90 s per position).</span>
            </span>
          </label>
        </div>
      )}
    </Modal>
  )
}

function RailsCard({ c, observer, restricted, onStop }: { c: Circuit; observer: boolean; restricted: boolean; onStop: () => void }) {
  const readOnly = observer || restricted
  const lockHelp = restricted ? REMOTE_RESTRICTED_HELP : OBSERVER_HELP
  const settle = c.id === 2 ? 'open positions still run to settlement' : 'open positions still exit on schedule'
  const name = c.network || c.section
  const headerAction = c.entries_paused ? (
    <ActionButton label="Start" icon="play" name="safety.network_trading" body={{ circuit: c.id, active: true }} variant="primary" disabled={readOnly}
      help={readOnly ? lockHelp : `Re-enable trading on ${name}.`}
      confirm={{ title: `Start trading on ${name}?`, confirmLabel: 'Start trading', body: <p className="mb-0">New {c.scope} entries will be allowed again on the next minute.</p> }} />
  ) : (
    <Tip text={readOnly ? lockHelp : `Emergency stop trading on ${name}.`}>
      <button type="button" className="btn btn-sm btn-danger" disabled={readOnly} onClick={onStop}><Icon name="stop" />Stop</button>
    </Tip>
  )
  return (
    <Card title={c.title} icon="shield" actions={headerAction} className="h-100">
      <div className="row g-3">
        <div className="col-12 col-md-4">
          <StateTile label="Kill switch" value={c.kill_switch ? 'Tripped' : c.drawdown_ignored ? 'Ignored' : 'Armed'}
            icon={c.kill_switch ? 'bx-shield-x' : c.drawdown_ignored ? 'warning' : 'shield'}
            color={c.kill_switch ? 'danger' : c.drawdown_ignored ? 'warning' : 'success'}
            text={c.drawdown_ignored && !c.kill_switch
              ? 'Drawdown halt is ignored for this network; uncheck "Ignore drawdown halt" to re-enable automatic drawdown protection.'
              : <>Trips when the live book falls {fmtPct(c.drawdown_limit)} below its peak wealth; blocks new entries until cleared.{c.kill_reason ? ` Reason: ${c.kill_reason}.` : ''}</>}
            control={
              <ActionButton label="Clear kill switch" icon="reset" name="safety.kill_clear" body={{ circuit: c.id }} disabled={!c.kill_switch || readOnly} variant="light"
                help={readOnly ? lockHelp : 'Clears the switch and re-bases the peak at current wealth.'}
                confirm={{
                  title: 'Clear the kill switch?', confirmLabel: 'Clear kill switch', danger: true,
                  body: (
                    <>
                      <p>Clearing the kill switch lets the engine open new {c.scope} positions again. The live book's peak re-bases at its current wealth, so a new drawdown is measured from now; this circuit's failure count is reset too.</p>
                      {c.kill_reason && <p className="mb-0">It tripped because: {c.kill_reason}.</p>}
                    </>
                  ),
                }} />
            } />
        </div>
        <div className="col-12 col-md-4">
          <StateTile label="Circuit breaker" value={c.tripped ? 'Tripped' : 'OK'} delta={`${c.fail_count} failures`} icon="bx-pulse"
            color={c.tripped ? 'danger' : c.fail_count ? 'warning' : 'success'}
            text="Trips after repeated failed or unverifiable live orders; blocks new live entries."
            control={
              <ActionButton label="Reset circuit" icon="refresh" name="safety.circuit_reset" body={{ circuit: c.id }} disabled={(!c.tripped && !c.fail_count) || readOnly} variant="light" help={readOnly ? lockHelp : undefined}
                confirm={{
                  title: 'Reset the circuit breaker?', confirmLabel: 'Reset circuit', danger: true,
                  body: <p className="mb-0">Resetting clears its {c.fail_count} recorded failure{c.fail_count === 1 ? '' : 's'}{c.tripped ? ` and lets new live ${c.scope} entries through again` : ''}. It trips again after repeated failed or unverifiable live orders.</p>,
                }} />
            } />
        </div>
        <div className="col-12 col-md-4">
          <StateTile label="New entries" value={c.entries_paused ? 'Paused' : 'Allowed'} icon={c.entries_paused ? 'pause' : 'play'} color={c.entries_paused ? 'warning' : 'success'}
            text="Operator switch: no new positions while paused; open positions still exit on schedule."
            control={
              <ActionButton label={c.entries_paused ? 'Resume entries' : 'Pause entries'} icon={c.entries_paused ? 'play' : 'pause'} name="safety.entries" variant="light"
                body={{ circuit: c.id, paused: !c.entries_paused }} disabled={readOnly} help={readOnly ? lockHelp : undefined}
                confirm={c.entries_paused
                  ? { title: 'Resume new entries?', confirmLabel: 'Resume entries', body: <p className="mb-0">The engine may open new {c.scope} positions again (the kill switch, the circuit and the book halts still apply).</p> }
                  : { title: 'Pause new entries?', confirmLabel: 'Pause entries', body: <p className="mb-0">No new {c.scope} positions open while paused; {settle}.</p> }} />
            } />
        </div>
      </div>
      {c.id === 6 && c.rh_mr && (() => {
        const mr = c.rh_mr
        const trainingWheels = Boolean(mr.training_wheels || !mr.deployable)
        const paperOpen = mr.paper_open_positions ?? mr.open_positions ?? 0
        const liveOpen = mr.live_open_positions ?? 0
        const stratLabel = mr.strategy ? `${mr.strategy}${mr.stop_loss_frac ? ` · ${fmtPct(mr.stop_loss_frac)} SL` : ' · no SL'}` : null
        return (
          <div className="row g-3 mt-1">
            <div className="col-12">
              <StateTile
                label="1h mean reversion"
                value={trainingWheels ? 'Paper only' : mr.enabled ? 'Live enabled' : 'Off'}
                delta={
                  trainingWheels
                    ? [
                        'training wheels on',
                        stratLabel,
                        `${int(paperOpen)} paper open`,
                      ].filter(Boolean).join(' · ')
                    : [
                        stratLabel,
                        mr.snapshot_id ? `snapshot #${mr.snapshot_id}` : 'deployable',
                        liveOpen > 0 ? `${int(liveOpen)} live open` : null,
                        paperOpen > 0 ? `${int(paperOpen)} paper open` : null,
                      ].filter(Boolean).join(' · ')
                }
                icon="bx-line-chart"
                color={trainingWheels ? 'warning' : mr.enabled ? 'success' : liveOpen > 0 ? 'warning' : 'dark'}
                text={
                  trainingWheels ? (
                    <>
                      Training wheels are on: no deployable <code>rh_mr_1h</code> model yet, so Robinhood Chain Spot runs{' '}
                      <code>paper_rh_mr</code> only until a model passes validation. Live trading (<code>live_rh_spot</code>) is locked.
                      {mr.reason ? ` Latest gate: ${mr.reason}.` : ''}
                    </>
                  ) : (
                    <>
                      Standalone Robinhood Chain 1h mean-reversion trading (<code>live_rh_spot</code> / <code>paper_rh_mr</code>) with exact multihop quote-class costs.
                      Off by default until enabled. Turning it off blocks new live entries immediately; open positions still exit on schedule.
                    </>
                  )
                }
                control={
                  trainingWheels ? (
                    <ActionButton
                      label="Enable 1h MR Live"
                      icon="lock"
                      name="safety.rh_mr"
                      variant="light"
                      body={{ enabled: true }}
                      disabled={true}
                      help="Training wheels on: no deployable rh_mr_1h model yet. Live trading is locked until a model passes validation (paper trading runs automatically)."
                      confirm={{
                        title: 'Enable 1h MR Live?',
                        confirmLabel: 'Enable 1h MR Live',
                        body: <p className="mb-0">Locked while training wheels are active.</p>,
                      }}
                    />
                  ) : (
                    <ActionButton
                      label={mr.enabled ? 'Disable 1h MR Live' : 'Enable 1h MR Live'}
                      icon={mr.enabled ? 'pause' : 'play'}
                      name="safety.rh_mr"
                      variant={mr.enabled ? 'light' : 'primary'}
                      body={{ enabled: !mr.enabled }}
                      disabled={readOnly}
                      help={readOnly ? lockHelp : mr.enabled ? 'Stops new live RH 1h MR entries immediately.' : 'Enables live RH Spot 1h MR trading with the validated snapshot.'}
                      confirm={mr.enabled
                        ? {
                          title: 'Disable RH 1h MR Live?',
                          confirmLabel: 'Disable 1h MR Live',
                          body: <p className="mb-0">No new <code>live_rh_spot</code> entries will open; any open positions continue exiting on schedule.</p>,
                        }
                        : {
                          title: 'Enable RH 1h MR Live?',
                          confirmLabel: 'Enable 1h MR Live',
                          danger: true,
                          body: (
                            <p className="mb-0">
                              Enables live ETH trading on <code>live_rh_spot</code> using validated snapshot #{mr.snapshot_id} ({mr.strategy ?? '1h MR'}).
                            </p>
                          ),
                        }}
                    />
                  )
                }
              />
            </div>
          </div>
        )
      })()}
      {c.id === 7 && c.hl_spot_mr && (() => {
        const mr = c.hl_spot_mr
        const trainingWheels = Boolean(mr.training_wheels || !mr.deployable)
        const liveWired = Boolean(mr.live_executor_wired)
        const paperOpen = mr.paper_open_positions ?? mr.open_positions ?? 0
        const stratLabel = mr.strategy ? `${mr.strategy}${mr.stop_loss_frac ? ` · ${fmtPct(mr.stop_loss_frac)} SL` : ' · no SL'}` : null
        return (
          <div className="row g-3 mt-1">
            <div className="col-12">
              <StateTile
                label="HL Spot MR (paper-only)"
                value={trainingWheels ? 'Paper only' : 'Paper (no live)'}
                delta={[
                  trainingWheels ? 'training wheels on' : 'deployable snapshot',
                  stratLabel,
                  mr.snapshot_id ? `snapshot #${mr.snapshot_id}` : null,
                  `${int(paperOpen)} paper open`,
                  mr.warm_pairs != null ? `${int(mr.warm_pairs)} warm pairs` : null,
                ].filter(Boolean).join(' · ')}
                icon="bx-line-chart"
                color={trainingWheels ? 'warning' : 'dark'}
                text={
                  <div className="d-flex flex-column gap-2">
                    <div>
                      <Pill color={trainingWheels ? 'orange' : 'blue'}>
                        {trainingWheels ? 'Training wheels (paper only)' : 'Paper-only forward tracking'}
                      </Pill>
                    </div>
                    <div>
                      Hyperliquid Spot is currently <strong>paper-only (live HL Spot executor not yet wired)</strong>.{' '}
                      Forward tracking runs automatically on <code>paper_hl_spot</code>.
                      {trainingWheels && mr.reason
                        ? ` Latest gate: ${mr.reason}.`
                        : trainingWheels && mr.waiting_for_model
                          ? ' Waiting for first trained snapshot.'
                          : ''}
                    </div>
                  </div>
                }
                control={
                  !liveWired && mr.enabled ? (
                    <ActionButton
                      label="Disable HL Spot Live Flag"
                      icon="pause"
                      name="safety.hl_spot_mr"
                      variant="light"
                      body={{ enabled: false }}
                      disabled={readOnly}
                      help={readOnly ? lockHelp : 'Turns off the stale live toggle flag; live execution is not wired yet.'}
                      confirm={{
                        title: 'Disable HL Spot live flag?',
                        confirmLabel: 'Disable flag',
                        body: <p className="mb-0">Turns off the HL Spot live toggle flag. Paper tracking continues on <code>paper_hl_spot</code>.</p>,
                      }}
                    />
                  ) : (
                    <ActionButton
                      label="Enable Live (Unavailable)"
                      icon="lock"
                      name="safety.hl_spot_mr"
                      variant="light"
                      body={{ enabled: true }}
                      disabled={true}
                      help="Paper-only (live HL Spot executor not yet wired). Paper forward tracking runs automatically on paper_hl_spot."
                      confirm={{
                        title: 'Enable HL Spot Live?',
                        confirmLabel: 'Enable Live',
                        body: <p className="mb-0">Live HL Spot order execution is not wired yet.</p>,
                      }}
                    />
                  )
                }
              />
            </div>
          </div>
        )
      })()}
      <div className="mt-3">
        {c.drawdown_ignored && c.halted.length === 0
          ? <Caption><Icon name="warning" className="me-1" />Drawdown halts are ignored on this network.</Caption>
          : c.halted.length === 0
            ? <Caption><Icon name="success" className="me-1" />No paper book of this circuit is halted.</Caption>
            : (
              <ul className="kv">
                {c.halted.map((b) => (
                  <li key={b.book} className="d-flex align-items-center gap-3 flex-wrap">
                    <Pill color="red">{b.book} halted</Pill>
                    <span className="caption m-0 flex-grow-1" style={{ flexBasis: 240 }}>
                      The paper book fell too far below its own peak ({b.reason ?? '—'}); its entries are blocked, the other book trades on.
                    </span>
                    <ActionButton label="Clear" icon="reset" name="safety.clear_halt" body={{ circuit: c.id, book: b.book }} variant="light" disabled={readOnly} help={readOnly ? lockHelp : undefined}
                      confirm={{
                        title: `Clear the halt on ${b.book}?`, confirmLabel: 'Clear halt',
                        body: <p className="mb-0">Clearing the halt lets {b.book} open new positions again; its peak re-bases from its next wealth marks. It halted because it fell too far below its own peak{b.reason ? ` (${b.reason})` : ''}.</p>,
                      }} />
                  </li>
                ))}
              </ul>
            )}
      </div>
    </Card>
  )
}

/** Per-network drawdown gauge plus operator controls: un-halt due to drawdown, set the halt threshold, or ignore drawdown halts. */
function DrawdownCard({ b, c, observer, restricted, loading }: { b?: LiveBook; c: Circuit; observer: boolean; restricted: boolean; loading: boolean }) {
  const readOnly = observer || restricted
  const lockHelp = restricted ? REMOTE_RESTRICTED_HELP : OBSERVER_HELP
  const now = useNow(10000)
  const fb = useFeedback()
  const serverPct = Math.round(c.drawdown_limit * 1000) / 10
  const [draft, setDraft] = useState(String(serverPct))
  const [busy, setBusy] = useState(false)
  useEffect(() => {
    setDraft(String(serverPct))
  }, [serverPct])

  const parsed = draft.trim() === '' ? NaN : Number(draft)
  const validLimit = Number.isFinite(parsed) && parsed >= 1 && parsed <= 99
  const newFrac = validLimit ? Math.round(parsed * 100) / 10000 : NaN
  const changed = validLimit && Math.abs(newFrac - c.drawdown_limit) >= 0.00005

  const haltedParts = [...(c.drawdown_kill ? ['live kill switch'] : []), ...c.halted.map((h) => h.book)]
  const hasDrawdownHalt = haltedParts.length > 0

  const saveLimit = async () => {
    if (!changed || readOnly || busy) return
    const ok = await fb.confirm({
      title: `Set ${c.scope} drawdown halt to ${fmtPct(newFrac)}?`,
      confirmLabel: 'Save threshold',
      body: (
        <p className="mb-0">
          Live and paper books on {c.scope} will halt new entries if wealth falls {fmtPct(newFrac)} below peak wealth
          (currently {fmtPct(c.drawdown_limit)}; .env default {fmtPct(c.drawdown_default)}). Takes effect immediately without restarting.
        </p>
      ),
    })
    if (!ok) return
    setBusy(true)
    try {
      const r = await action('safety.drawdown_policy', { circuit: c.id, limit: newFrac })
      fb.toast(r.message || 'Drawdown threshold updated', 'success')
    } catch (e) {
      fb.toast((e as Error).message, 'error', 10000)
    } finally {
      setBusy(false)
    }
  }

  const resetDefault = async () => {
    if (c.drawdown_custom === null || readOnly || busy) return
    const ok = await fb.confirm({
      title: `Reset ${c.scope} drawdown halt to default?`,
      confirmLabel: 'Reset to default',
      body: <p className="mb-0">Restores the {c.scope} drawdown halt limit to the .env default ({fmtPct(c.drawdown_default)}).</p>,
    })
    if (!ok) return
    setBusy(true)
    try {
      const r = await action('safety.drawdown_policy', { circuit: c.id, limit: null })
      fb.toast(r.message || 'Drawdown threshold reset to default', 'success')
    } catch (e) {
      fb.toast((e as Error).message, 'error', 10000)
    } finally {
      setBusy(false)
    }
  }

  const toggleIgnore = async (next: boolean) => {
    if (readOnly || busy) return
    const ok = await fb.confirm(next
      ? {
          title: `Ignore drawdown halt on ${c.scope}?`,
          confirmLabel: 'Ignore drawdown halt',
          danger: true,
          body: (
            <p className="mb-0">
              Disables drawdown halts completely for {c.scope} (both the live drawdown kill switch and paper book drawdown halts)
              and clears any active drawdown halts. Execution circuit breakers and manual entry pauses still apply.
            </p>
          ),
        }
      : {
          title: `Re-enable drawdown halt on ${c.scope}?`,
          confirmLabel: 'Re-enable halt',
          body: (
            <p className="mb-0">
              Re-enables drawdown halts on {c.scope} at {fmtPct(c.drawdown_limit)} and re-bases peaks at current wealth so trading does not halt immediately on older peaks.
            </p>
          ),
        })
    if (!ok) return
    setBusy(true)
    try {
      const r = await action('safety.drawdown_policy', { circuit: c.id, ignore: next })
      fb.toast(r.message || 'Drawdown halt policy updated', 'success')
    } catch (e) {
      fb.toast((e as Error).message, 'error', 10000)
    } finally {
      setBusy(false)
    }
  }

  const money = (v: number | null | undefined) => (b?.unit === 'USD' ? usd(v) : amount(v, b?.unit ?? '', 4))
  const effLimit = c.drawdown_limit || b?.limit || 1
  const frac = b && b.drawdown !== null ? Math.max(0, b.drawdown) / effLimit : 0
  return (
    <Card title="Drawdown halt" icon="drawdown" className="h-100">
      {loading || !b
        ? <div className="skeleton" style={{ height: 220 }} />
        : (
          <>
            <RadialGauge value={b.drawdown === null ? 0 : frac}
              label={c.drawdown_ignored ? 'drawdown halt ignored' : `of the ${fmtPct(effLimit)} halt limit`}
              display={b.drawdown === null ? '—' : pct(Math.max(0, b.drawdown), 1, false)}
              color={c.drawdown_ignored ? '#5e5478' : frac >= 0.8 ? '#ff4d6d' : frac >= 0.5 ? '#ffb020' : '#ff2fb9'} height={200} />
            {b.drawdown === null
              ? <Empty>No live wealth marks yet: the live book ({b.book}) is marked every minute once the fly trades it.</Empty>
              : (
                <>
                  <KVList items={[
                    { label: 'Live wealth', value: money(b.wealth) },
                    { label: <>Peak <Help text="The highest wealth mark the kill switch measures from (since the last clear, un-halt, or withdrawal)." /></>, value: money(b.peak) },
                    { label: 'Open positions', value: int(b.n_open) },
                    { label: 'Marked', value: ago(b.ts, now) },
                  ]} />
                  {b.series.length > 1 && <div className="mt-2"><Sparkline data={b.series.map((p) => p[1])} height={44} /></div>}
                </>
              )}
          </>
        )}
      <hr className="my-3" />
      <div className="d-flex flex-column gap-3">
        <div className="d-flex align-items-center justify-content-between gap-2 flex-wrap">
          <div style={{ minWidth: 140 }}>
            <div style={{ fontSize: 13, fontWeight: 600, color: 'var(--text-primary)' }}>Drawdown status</div>
            <div className="caption m-0">
              {hasDrawdownHalt
                ? <span style={{ color: 'var(--red)' }}>Halted: {haltedParts.join(', ')}</span>
                : c.drawdown_ignored
                  ? 'Ignored (drawdown halts off)'
                  : 'Running (no drawdown halt)'}
            </div>
          </div>
          <ActionButton label="Un-halt fly" icon="reset" name="safety.unhalt_drawdown" body={{ circuit: c.id }}
            variant={hasDrawdownHalt ? 'danger' : 'light'} disabled={!hasDrawdownHalt || readOnly}
            help={readOnly ? lockHelp : hasDrawdownHalt ? `Clears drawdown halt on ${haltedParts.join(', ')} and re-bases peaks.` : 'Nothing on this network is halted due to drawdown.'}
            confirm={{
              title: `Un-halt ${c.scope} fly?`,
              confirmLabel: 'Un-halt fly',
              danger: true,
              body: (
                <p className="mb-0">
                  Clears the drawdown halt on <strong>{haltedParts.join(', ')}</strong> and re-bases peak wealth at current wealth so trading can resume immediately.
                </p>
              ),
            }} />
        </div>
        <div>
          <label className="form-label d-flex align-items-center gap-1 mb-1" style={{ fontSize: 13 }} htmlFor={`dd-limit-${c.id}`}>
            Halt at drawdown (%)
            <Help text={`Drawdown below peak wealth at which live and paper books on ${c.scope} halt new entries. Applies immediately without restarting. .env default: ${fmtPct(c.drawdown_default)}.`} />
          </label>
          <div className="input-group input-group-sm">
            <input id={`dd-limit-${c.id}`} name={`dd-limit-${c.id}`} className="form-control num" type="number" inputMode="decimal" min={1} max={99} step={1}
              value={draft} disabled={readOnly || busy} onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => { if (e.key === 'Enter' && changed) void saveLimit() }} />
            <span className="input-group-text">%</span>
            <Tip text={readOnly ? lockHelp : !validLimit ? 'Enter a value between 1% and 99%.' : undefined}>
              <button type="button" className="btn btn-primary" disabled={!changed || readOnly || busy} onClick={() => void saveLimit()}>Save</button>
            </Tip>
          </div>
          <div className="d-flex align-items-center justify-content-between mt-1">
            <span className="caption m-0">Default: {fmtPct(c.drawdown_default)}</span>
            {c.drawdown_custom !== null && (
              <button type="button" className="btn btn-link btn-sm p-0" style={{ fontSize: 12, color: 'var(--text-secondary)' }}
                disabled={readOnly || busy} onClick={() => void resetDefault()}>Reset default</button>
            )}
          </div>
        </div>
        <div>
          <label className="form-check d-flex align-items-center gap-2 mb-0" style={{ cursor: readOnly || busy ? 'default' : 'pointer' }}>
            <input id={`dd-ignore-${c.id}`} name={`dd-ignore-${c.id}`} className="form-check-input mt-0" type="checkbox" checked={c.drawdown_ignored} disabled={readOnly || busy}
              onChange={(e) => void toggleIgnore(e.target.checked)} />
            <span className="form-check-label" style={{ fontSize: 13.5, color: 'var(--text-primary)' }}>Ignore drawdown halt</span>
            <Help text={`Completely disables drawdown halts on ${c.scope} (live kill switch on drawdown and paper book drawdown halts). Execution circuit breakers and manual pause still apply.`} />
          </label>
          {c.drawdown_ignored && (
            <div className="mt-2"><Callout kind="warning" icon="warning">Drawdown halt is disabled for {c.scope}.</Callout></div>
          )}
        </div>
      </div>
    </Card>
  )
}

// ---------------------------------------------------------------- mode and limits, the Kalshi subaccount
function SettingsCard({ state, k }: { state: TopicState<Settings>; k: string }) {
  const t = state.data?.tables[k]
  if (!state.data) return <Loaded state={state}>{() => null}</Loaded>
  if (!t) return null
  return (
    <Card title={t.title} icon="bx-slider-alt" className="h-100">
      <div className="ftable-wrap">
        <table className="ftable">
          <thead><tr><th style={{ width: 190 }}>setting</th><th style={{ width: '28%' }}>value</th><th>meaning</th></tr></thead>
          <tbody>
            {t.rows.map((r) => (
              <tr key={r.setting}>
                <td style={{ fontWeight: 500 }}>{r.setting}</td>
                <td className="wrap" style={{ fontFamily: 'var(--fly-mono)', fontSize: 13 }}>{r.value}</td>
                <td className="wrap text-muted2">{r.meaning}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Caption>{state.data.caption}</Caption>
    </Card>
  )
}

// ---------------------------------------------------------------- maintenance
const ERR_COLS: Col<ApiErr>[] = [
  { key: 'ts', label: 'ts', width: 150, render: (r) => dt(r.ts, true) },
  { key: 'service', label: 'service', render: (r) => <Pill color="gray">{r.service}</Pill> },
  { key: 'endpoint', label: 'endpoint', wrap: true },
  { key: 'status', label: 'status', num: true, render: (r) => (r.status ? <Pill color={r.status >= 500 ? 'red' : 'orange'}>{r.status}</Pill> : '—') },
  { key: 'error', label: 'error', wrap: true },
]

function DangerRow({ title, text, control }: { title: string; text: ReactNode; control: ReactNode }) {
  return (
    <div className="d-flex align-items-center gap-3 flex-wrap py-3" style={{ borderBottom: '1px solid var(--border)' }}>
      <div className="flex-grow-1" style={{ flexBasis: 260 }}>
        <div style={{ color: 'var(--text-primary)', fontWeight: 600 }}>{title}</div>
        <div className="caption m-0">{text}</div>
      </div>
      {control}
    </div>
  )
}

function Maintenance({ restricted }: { restricted: boolean }) {
  const m = useTopic<Maint>('safety.maintenance')
  const errs = useTopic<{ rows: ApiErr[] }>('safety.api_errors')
  const [done, setDone] = useState<string | null>(null)
  const bySvc = (() => {
    const n: Record<string, number> = {}
    for (const r of errs.data?.rows ?? []) n[r.service] = (n[r.service] ?? 0) + 1
    return Object.entries(n).sort((a, b) => b[1] - a[1])
  })()
  return (
    <div className="row g-4">
      <div className="col-12 col-xl-5">
        <div className="h-100" style={{ borderRadius: 0, border: '2px solid var(--red)', boxShadow: '6px 6px 0 0 rgba(255, 77, 109, 0.25)' }}>
        <Card title="Danger zone" icon="bx-error-alt" className="h-100 mb-0 border-0">
          <Loaded state={m}>
            {(d) => (
              <>
                <DangerRow title="Reset paper history"
                  text="Archive, then clear old books, their decisions and wealth marks — never the race books (selector, fly), the live book, the fly's learning or the models. Happens automatically when the trading engine starts."
                  control={
                    <ActionButton label="Reset paper history" icon="reset" name="safety.reset_training" variant="danger" disabled={d.runner_alive || d.resetting || d.observer || restricted}
                      help={restricted ? REMOTE_RESTRICTED_HELP : d.observer ? 'This console only observes: reset from the console that hosts the workers.' : d.runner_alive ? 'Stop the trading engine first.' : d.resetting ? 'A reset is running.' : undefined}
                      onDone={(r) => setDone(r.message ?? null)}
                      confirm={{
                        title: 'Reset paper history?', confirmLabel: 'Reset', danger: true,
                        body: (
                          <>
                            <p>Archive and clear the old books now? The race and live books are kept.</p>
                            <p>It archives to <code>{d.archive_dir}/reset_&lt;time&gt;/</code>, then deletes the positions, orders, fills and wealth marks of every book but the race and live books; the decisions and beats of runs that are not race sessions, and those runs; brain snapshots that are not models; and the selector status (written again on the next minute).</p>
                            <p className="mb-0">Never touched: the race books (selector, fly) and the live books of every market with their runs, the fly's learning, the models, the circuits (kill switch, peak), wallet events, market data, API logs and events.</p>
                          </>
                        ),
                      }} />
                  } />
                <Caption>
                  {d.runner_alive
                    ? 'A reset runs only while the trading engine is stopped: stop it on Processes first.'
                    : 'The reset archives before it deletes; the archive stays under data/pg_archive.'}
                </Caption>
                {done && <Callout kind="success">{done}</Callout>}
              </>
            )}
          </Loaded>
        </Card>
        </div>
      </div>
      <div className="col-12 col-xl-7">
        <Card title={`Recent API errors${errs.data ? ` (${errs.data.rows.length})` : ''}`} icon="error" className="h-100">
          <Loaded state={errs}>
            {(d) => (d.rows.length
              ? (
                <>
                  <ProgressList items={bySvc.slice(0, 4).map(([svc, n]) => ({ label: svc, value: `${n} of ${d.rows.length}`, frac: n / d.rows.length }))} max={1} />
                  <div className="mt-3"><DataTable rows={d.rows} cols={ERR_COLS} height={420} filename="api-errors" /></div>
                </>
              )
              : <Empty>No failed API calls recorded.</Empty>)}
          </Loaded>
        </Card>
      </div>
    </div>
  )
}
