// The brain card: the 3D view (scene.ts) with Follow live, Learned pathways, a minute slider, playback through the last
// 24 hours, and a pinned neuron's history.
// Variant "memecoin" is the Overview's (the active memecoin chain's 41,756 neurons, topic brain.memecoin scoped by chain);
// "hl" is the segregated Hyperliquid fly's 41,756 neurons (topic brain.hl).
import { useEffect, useId, useMemo, useRef, useState, type Dispatch, type SetStateAction } from 'react'
import { Callout, Caption, Card, Help, Icon, Segmented, Toggle } from '../components/ui'
import { useApp } from '../context'
import { hm } from '../lib/format'
import { useStored, useTopic } from '../lib/hooks'
import {
  cachedFrame, fetchFrame, inFlight, loadGeometry, minuteLabel, neuronHistory, normalise, payloadFrame, shortLabel, stampLabel, stampTime,
  type BrainPayload, type FlyData, type FlyName, type Frame, type Geometry, type Mode, type NeuronPoint,
} from './data'
import { BrainScene, popColor, rgbCss, strategyTints, type Layer, type SceneLine } from './scene'
import './brain.css'

export type BrainVariant = 'memecoin' | 'hl'

const MODES = ['bootstrap', '24h'] as const
const MODE_LABELS: Record<Mode, string> = { bootstrap: 'since bootstrap', '24h': 'last 24 h' }
const SPEEDS = ['1', '4', '16'] as const
type Speed = (typeof SPEEDS)[number]
const SPEED_LABELS: Record<Speed, string> = { '1': '1×', '4': '4×', '16': '16×' }
const MAX_INFLIGHT = 6
const HEAD: Record<BrainVariant, { title: string; sub: string; live: string; height: number }> = {
  memecoin: {
    title: "The fly's brain", height: 560,
    sub: "the 41,756 neurons it runs on, lit by each minute's scoring (warm = positive, cool = negative); green and red lines are the KC→MBON synapses it has changed most",
    live: 'Show the newest minute as it arrives; moving the slider turns this off.',
  },
  hl: {
    title: "The HL fly's brain", height: 560,
    sub: "the 41,756 non-visual neurons the Hyperliquid fly runs on (GRN_SWEET = GO / GRN_BITTER = NO-GO); green and red lines are its PAM/PPL1 learned KC→MBON synapses",
    live: 'Show the newest scored bar as it arrives; moving the slider turns this off.',
  },
}
const HINT = 'drag to orbit · wheel to zoom · shift-drag to pan · double-click to recentre · click a neuron to pin it'
const FOREIGN = "this minute's activity was recorded on another connectome"

const errText = (e: unknown) => (e instanceof Error ? e.message : String(e))

export function brainTopic(variant: BrainVariant): 'brain.memecoin' | 'brain.hl' {
  return variant === 'hl' ? 'brain.hl' : 'brain.memecoin'
}

export function brainTopicParams(variant: BrainVariant, mode: Mode, chain: string): Record<string, string> {
  return variant === 'memecoin' ? { mode, chain } : { mode }
}

export function brainTitle(variant: BrainVariant, marketName?: string): string {
  const base = HEAD[variant].title
  return variant === 'memecoin' && marketName ? `${base} · ${marketName}` : base
}

/** The greatest stamp ≤ ``at`` in a sorted list, or null. */
function stampAt(minutes: string[], at: string): string | null {
  let lo = 0, hi = minutes.length - 1, out: string | null = null
  while (lo <= hi) {
    const mid = (lo + hi) >> 1
    if (minutes[mid] <= at) { out = minutes[mid]; lo = mid + 1 } else hi = mid - 1
  }
  return out
}

/** The index of the first stamp > ``at`` in a sorted list (its length when none is). */
function after(minutes: string[], at: string): number {
  let lo = 0, hi = minutes.length
  while (lo < hi) { const mid = (lo + hi) >> 1; if (minutes[mid] <= at) lo = mid + 1; else hi = mid }
  return lo
}

export function BrainPanel({ variant }: { variant: BrainVariant }) {
  const { chain, market } = useApp()
  const activeChain = variant === 'memecoin' ? chain : undefined
  const modeKey = variant === 'hl' ? 'hlbrain_pmode' : 'brain_pmode'
  const topicName = brainTopic(variant)
  const [storedMode, setMode] = useStored<Mode>(modeKey, 'bootstrap')
  const mode: Mode = MODES.includes(storedMode) ? storedMode : 'bootstrap'
  const t = useTopic<BrainPayload>(topicName, brainTopicParams(variant, mode, chain))
  const scopeKey = `${variant}:${activeChain ?? ''}`
  const matched = t.data && (variant !== 'memecoin' || !t.data.chain || t.data.chain === activeChain) ? t.data : undefined
  const [last, setLast] = useState<{ scope: string; data: BrainPayload } | undefined>(undefined)       // keep previous mode up while new mode loads, never across chain switches
  useEffect(() => { if (matched) setLast({ scope: scopeKey, data: matched }) }, [matched, scopeKey])
  const data = matched ?? (last?.scope === scopeKey ? last.data : undefined)
  const h = HEAD[variant]
  const title = brainTitle(variant, market?.name)
  if (data && !data.unavailable && data.geometry) return <BrainView data={data} variant={variant} chain={activeChain} title={title} mode={mode} setMode={setMode} error={t.error} />
  return (
    <Card title={title} icon="neurology" sub={h.sub}>
      {!data ? (t.error ? <Callout kind="error">{t.error}</Callout> : <div className="skeleton" style={{ height: h.height }} />)
        : <Caption>{data.unavailable || 'No brain to draw: the payload has no geometry.'}</Caption>}
    </Card>
  )
}

function BrainView({ data, variant, chain, title, mode, setMode, error }: { data: BrainPayload; variant: BrainVariant; chain?: string; title: string; mode: Mode; setMode: (m: Mode) => void; error?: string }) {
  const singleFly: FlyName = variant === 'hl' ? 'hl' : 'memecoin'
  const fly = useMemo(() => normalise(data)[0], [data])
  const [storedSpeed, setSpeed] = useStored<Speed>('brain_speed', '1')
  const speed: Speed = SPEEDS.includes(storedSpeed) ? storedSpeed : '1'
  const [legendOpen, setLegendOpen] = useStored<boolean>('brain_legend', true)
  const [live, setLive] = useState(true)
  const [chosen, setChosen] = useState<string | null | undefined>(undefined)
  const [playing, setPlaying] = useState(false)
  const [buffering, setBuffering] = useState(false)
  const [shown, setShown] = useState<Frame | null>(null)
  const [pin, setPin] = useState<number | null>(null)
  const [hiddenPops, setHiddenPops] = useState<Set<string>>(() => new Set())
  const [hiddenGroups, setHiddenGroups] = useState<Set<string>>(() => new Set())
  const host = useRef<HTMLDivElement>(null)
  const cursor = useRef('')                                 // the minute playback shows (a stamp: the timeline shifts as minutes arrive)
  const [scene, setScene] = useState<BrainScene | null>(null)
  const [loadMsg, setLoadMsg] = useState<string | null>('loading the brain…')
  const geomRef = data.geometry!
  const emphasis = data.emphasis ?? []

  // Reset pinned neuron, timeline playback, and displayed frame whenever the active chain or variant changes
  useEffect(() => {
    cursor.current = ''
    setPlaying(false)
    setBuffering(false)
    setLive(true)
    setChosen(undefined)
    setShown(null)
    setPin(null)
  }, [variant, chain])

  // ---- the scene: built once per connectome (geometry is cached for the tab), disposed on unmount
  useEffect(() => {
    const el = host.current
    if (!el) return
    let cancelled = false, sc: BrainScene | null = null
    setLoadMsg('loading the brain…'); setScene(null)
    void (async () => {
      let geom: Geometry
      try {
        geom = await loadGeometry(geomRef)
      } catch (e) {
        if (!cancelled) setLoadMsg(`the neuron geometry could not be fetched (${errText(e)}) — is static serving on?`)
        return
      }
      if (cancelled) return
      try {
        sc = new BrainScene(el, geom, emphasis)
      } catch (e) {
        setLoadMsg(`WebGL is not available in this browser (${errText(e)})`)
        return
      }
      sc.onPick = (i) => setPin(i)
      setScene(sc); setLoadMsg(null)
    })()
    return () => { cancelled = true; sc?.dispose() }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [geomRef.sha, geomRef.url])
  const meta = scene?.geom.meta

  // ---- which minute the fly shows: its newest (live), or the picked one; frames come from the topic or the activity endpoint
  const target = useMemo(() => {
    const newest = fly.stamp ?? fly.minutes[fly.minutes.length - 1] ?? null
    return live || chosen === undefined ? newest : chosen === null ? null : fly.minutes.includes(chosen) ? chosen : newest
  }, [fly, chosen, live])
  useEffect(() => {
    let cancelled = false
    const fromPayload = payloadFrame(fly, chain)
    if (!target) { setShown(null); return }
    const hit = target === fly.stamp && fromPayload ? fromPayload : cachedFrame(fly.name, target, chain)
    if (hit) { setShown((p) => (p === hit ? p : hit)); return }
    void fetchFrame(fly.name, target, chain).then((fr) => { if (!cancelled && fr) setShown(fr) })
    return () => { cancelled = true }
  }, [fly, target, chain])

  const scopedShown = shown && shown.fly === fly.name && (fly.name !== 'memecoin' || shown.chain === chain) ? shown : null
  const { act, note } = (() => {
    if (!scopedShown) return { act: null as Int8Array | null, note: null as string | null }
    if (scopedShown.activity.length !== fly.n || (scopedShown.connectome && meta && scopedShown.connectome !== meta.connectome_file)) {
      return { act: null as Int8Array | null, note: FOREIGN }
    }
    return { act: scopedShown.activity, note: null as string | null }
  })()
  const layersKey = `${fly.name}:${chain ?? ''}:${scopedShown?.stamp ?? ''}:${act ? 1 : 0}`
  useEffect(() => {
    if (!scene) return
    const layers: Layer[] = [{ name: fly.name, activity: act }]
    scene.recolor(layers)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scene, layersKey])

  // ---- learned pathways: one line group per strategy, rebuilt when the key changes
  const pkey = fly.pathways?.key ?? null
  const lines = useMemo<SceneLine[]>(
    () => (fly.pathways?.items ?? []).map((it) => ({ kc: it.kc, mbon: it.mbon, delta: it.delta, ratio: it.ratio, group: it.strategy })),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [pkey],
  )
  const groups = useMemo(() => {
    const base = fly.strategies.length ? [...fly.strategies, 'shared'] : []
    for (const l of lines) if (!base.includes(l.group)) base.push(l.group)
    return base
  }, [fly.strategies, lines])
  const groupsKey = groups.join('|')
  const tints = useMemo(() => strategyTints(document.documentElement, groups), [groupsKey])   // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { scene?.setLines(lines, tints) }, [scene, lines, tints])
  useEffect(() => { scene?.setHidden(hiddenPops, hiddenGroups) }, [scene, hiddenPops, hiddenGroups])

  // ---- playback: step through every minute of the last 24 hours (1× = 2 minutes a second), prefetching ahead
  const timeline = useMemo(() => {
    const newest = fly.minutes[fly.minutes.length - 1]
    if (!newest) return [] as string[]
    const from = stampTime(newest) - 86400e3, all = new Set<string>()
    for (const s of fly.minutes) if (stampTime(s) >= from) all.add(s)
    return [...all].sort()
  }, [fly.minutes])
  const live$ = useRef({ timeline, fly, chain })
  live$.current = { timeline, fly, chain }
  useEffect(() => {
    if (!playing) return
    const period = 500 / Number(speed), ahead = Math.max(8, Math.ceil(Number(speed) * 2 * 3))
    let raf = 0, lastT = performance.now(), acc = period, wasBuffering = false
    const prefetch = (from: number) => {
      const { timeline: tl, fly: fl, chain: ch } = live$.current
      for (let k = from; k < Math.min(tl.length, from + ahead) && inFlight() < MAX_INFLIGHT; k++) {
        const s = fl.minutes.length ? stampAt(fl.minutes, tl[k]) : null
        if (s && !cachedFrame(fl.name, s, ch)) void fetchFrame(fl.name, s, ch)
      }
    }
    const tick = () => {
      const now = performance.now(); acc = Math.min(acc + now - lastT, period * 8); lastT = now      // a background tab does not jump ahead
      const { timeline: tl, fly: fl, chain: ch } = live$.current
      let moved: string | null | undefined, stalled = false
      while (acc >= period) {                                     // several minutes a frame at 16× when the frames are there
        const next = after(tl, cursor.current)
        if (next >= tl.length) { setPlaying(false); setBuffering(false); setLive(true); return }
        const want = fl.minutes.length ? stampAt(fl.minutes, tl[next]) : null
        if (want && !cachedFrame(fl.name, want, ch)) {
          void fetchFrame(fl.name, want, ch)
          stalled = true; acc = period
          break
        }
        cursor.current = tl[next]; acc -= period; moved = want
      }
      if (moved !== undefined) setChosen(moved)
      if (stalled && !wasBuffering) { wasBuffering = true; setBuffering(true) }
      else if (moved !== undefined && wasBuffering) { wasBuffering = false; setBuffering(false) }
      prefetch(after(tl, cursor.current))
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => { cancelAnimationFrame(raf); setBuffering(false) }
  }, [playing, speed])

  const play = () => {
    if (playing) { setPlaying(false); return }
    if (timeline.length < 2) return
    let k = 0
    if (!live && target && target < timeline[timeline.length - 1]) {
      for (let i = 0; i < timeline.length; i++) if (timeline[i] <= target) k = i
    }
    cursor.current = timeline[k]
    setChosen(fly.minutes.length ? stampAt(fly.minutes, timeline[k]) : null); setLive(false); setPlaying(true)
  }
  const setLiveTo = (v: boolean) => {
    setPlaying(false)
    if (v) setLive(true)
    else { setChosen(target ?? null); setLive(false) }
  }
  const pick = (i: number) => {
    setPlaying(false); setLive(false)
    setChosen(fly.minutes[i] ?? null)
  }

  // ---- the pinned neuron
  useEffect(() => { scene?.setPinned(pin) }, [scene, pin])
  const pinned = pin !== null && meta ? { fly: singleFly, sub: pin } : null

  // ---- what the card says
  const message = loadMsg ?? (live ? data.message ?? null : note ?? (act ? null : data.message ?? null))
  const fr = act ? scopedShown : null
  const when = fr ? (fr.minute ? minuteLabel(fr.minute) : `${stampLabel(fr.stamp)} UTC`) : null
  const head = fr && when ? (fr.candidates ? `${when}: mean activity over ${fr.candidates} candidate rows of ${fr.rows} eligible` : `${when}: no candidates, mean over all ${fr.rows} eligible rows`) : null
  const rest = data.caption_rest ?? (data.caption ?? '').replace(/^\d{2} \w{3} \d{2}:\d{2} UTC: [^·]*(· )?/, '')      // an older server: drop its minute
  const caption = [head, rest].filter(Boolean).join(' · ')
  const h = HEAD[variant]
  const actions = (
    <>
      <Toggle label="Follow live" checked={live} onChange={setLiveTo} help={h.live} />
      <span className="brain-sep" />
      <button type="button" className="btn btn-sm btn-light" onClick={play} disabled={timeline.length < 2}
        title="Animate the brain through every minute of the last 24 hours (1× = 2 minutes a second). Playing turns Follow live off; it comes back on when playback reaches the newest minute.">
        <Icon name={playing ? 'pause' : 'play'} />{playing ? 'Pause' : 'Play 24 h'}
      </button>
      <Segmented options={SPEEDS} value={speed} onChange={setSpeed} labels={SPEED_LABELS} />
      <Help text="Brain playback: every minute of the last 24 hours, 1× = 2 minutes a second (4× and 16× faster), the minutes ahead fetched while it plays. Playing turns Follow live off; it comes back on at the newest minute." />
    </>
  )

  return (
    <Card title={title} icon="neurology" sub={h.sub} actions={actions}>
      {error && <Callout kind="error">{error} (showing the last good data)</Callout>}
      <div className="brain-controls">
        <div className="field">
          <span className="lbl">Learned pathways</span>
          <Segmented options={MODES} value={mode} onChange={setMode} labels={MODE_LABELS} />
        </div>
        {buffering && <span className="caption m-0"><Icon name="bx-loader-alt" className="bx-spin" /> loading minutes…</span>}
      </div>
      {fly.minutes.length > 0 && (
        <MinuteSlider label="Minute (UTC)" minutes={fly.minutes} value={target} onPick={pick} />
      )}
      <div className="brain-stage">
        <div ref={host} className="brain3d-host" style={{ position: 'absolute', inset: 0 }} />
        {meta && (
          <Legend meta={meta} groups={groups} tints={tints} hiddenPops={hiddenPops} setHiddenPops={setHiddenPops} hiddenGroups={hiddenGroups}
            setHiddenGroups={setHiddenGroups} open={legendOpen} setOpen={setLegendOpen} />
        )}
        {message && <div className="brain3d-msg">{message}</div>}
        {pin !== null && scene && (
          <PinPanel scene={scene} index={pin} pinned={pinned} chain={chain} fly={fly} frame={scopedShown} act={act} onClose={() => setPin(null)} />
        )}
        {scene && <div className="brain3d-hint">{HINT}</div>}
      </div>
      <Caption>{caption}</Caption>
    </Card>
  )
}

function MinuteSlider({ label, minutes, value, onPick }: { label: string; minutes: string[]; value: string | null; onPick: (i: number) => void }) {
  const uid = useId()
  const i = value ? minutes.indexOf(value) : -1
  return (
    <div className="brain-slider">
      <div className="head"><span>{label}</span><span className="val">{value ? stampLabel(value) : '—'}</span></div>
      <input id={uid} name="brain-minute" type="range" min={0} max={Math.max(0, minutes.length - 1)} step={1} value={i < 0 ? 0 : i} aria-label={label}
        onChange={(e) => onPick(Number(e.target.value))} />
      <div className="ends"><span>{stampLabel(minutes[0])}</span><span>{stampLabel(minutes[minutes.length - 1])}</span></div>
    </div>
  )
}

function Legend({ meta, groups, tints, hiddenPops, setHiddenPops, hiddenGroups, setHiddenGroups, open, setOpen }: {
  meta: Geometry['meta']; groups: string[]; tints: Record<string, [number, number, number]>
  hiddenPops: Set<string>; setHiddenPops: Dispatch<SetStateAction<Set<string>>>; hiddenGroups: Set<string>; setHiddenGroups: Dispatch<SetStateAction<Set<string>>>
  open: boolean; setOpen: (v: boolean) => void
}) {
  const uid = useId()
  const flip = (set: Dispatch<SetStateAction<Set<string>>>, name: string, on: boolean) =>
    set((s) => { const n = new Set(s); if (on) n.delete(name); else n.add(name); return n })
  return (
    <div className={`brain3d-legend ${open ? '' : 'folded'}`}>
      <div className="hd">
        Populations
        <button type="button" className="fold" title={open ? 'Fold the legend' : 'Show the legend'} aria-label={open ? 'Fold the legend' : 'Show the legend'} onClick={() => setOpen(!open)}>
          <Icon name={open ? 'bx-chevron-up' : 'bx-chevron-down'} />
        </button>
      </div>
      {open && (
        <>
          {meta.pop_order.map((name) => {
            const [lo, hi] = meta.pop_ranges[name], on = !hiddenPops.has(name)
            return (
              <label key={name} className={on ? '' : 'off'}>
                <input id={`${uid}-pop-${name}`} name={`pop-${name}`} type="checkbox" checked={on} onChange={(e) => flip(setHiddenPops, name, e.target.checked)} />
                <span className="sw" style={{ background: rgbCss(popColor(name)) }} />{`${name} · ${hi - lo}`}
              </label>
            )
          })}
          {groups.length > 0 && <div className="hd">Learned pathways (green +, red −)</div>}
          {groups.map((g) => {
            const on = !hiddenGroups.has(g)
            return (
              <label key={g} className={on ? '' : 'off'}>
                <input id={`${uid}-grp-${g}`} name={`group-${g}`} type="checkbox" checked={on} onChange={(e) => flip(setHiddenGroups, g, e.target.checked)} />
                <span className="sw line" style={{ background: rgbCss(tints[g] || tints.shared) }} />{g}
              </label>
            )
          })}
        </>
      )}
    </div>
  )
}

function PinPanel({ scene, index, pinned, chain, fly, frame, act, onClose }: {
  scene: BrainScene; index: number; pinned: { fly: FlyName; sub: number } | null; chain?: string; fly: FlyData; frame: Frame | null; act: Int8Array | null; onClose: () => void
}) {
  const raw = act && pinned ? act[pinned.sub] : undefined
  const value = raw === undefined ? null : raw / 127
  const newest = fly.minutes.slice(-1)[0] ?? ''
  const [hist, setHist] = useState<{ key: string; series: NeuronPoint[] | null; error: string | null }>({ key: '', series: null, error: null })
  const nkey = pinned ? `${pinned.fly}:${chain ?? ''}/${pinned.sub}` : ''
  useEffect(() => {
    if (!pinned) return
    const ctl = new AbortController()
    neuronHistory(pinned.fly, pinned.sub, newest, ctl.signal, chain).then(
      (series) => { if (!ctl.signal.aborted) setHist({ key: nkey, series, error: null }) },
      (e) => { if (!ctl.signal.aborted) setHist((h) => ({ key: nkey, series: h.key === nkey ? h.series : null, error: errText(e) })) })
    return () => ctl.abort()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [nkey, newest, chain])
  const series = hist.key === nkey ? hist.series : null
  const at = frame?.minute ? Date.parse(frame.minute) : null
  return (
    <div className="brain3d-pin">
      <div className="top">
        <div>
          <div className="name">{scene.cellType(index)}</div>
          <div className="sub">{scene.population(index)}{pinned ? ` · neuron ${pinned.sub.toLocaleString('en-US')}` : ''}</div>
        </div>
        <button type="button" className="x" title="Unpin" aria-label="Unpin" onClick={onClose}>×</button>
      </div>
      <div className={`now ${value === null ? '' : value > 0 ? 'pos' : value < 0 ? 'neg' : ''}`}>
        {value === null ? '—' : `${value >= 0 ? '+' : ''}${value.toFixed(2)}`}
        <span className="sub"> {value === null ? (pinned ? 'not lit this minute' : 'no fly runs this neuron') : `activity at ${hm(frame?.minute ?? '')} UTC`}</span>
      </div>
      {!pinned ? null : series ? <NeuronChart series={series} at={at} /> : hist.key === nkey && hist.error ? <div className="sub">history unavailable: {hist.error}</div> : <div className="sub">loading its day…</div>}
    </div>
  )
}

function NeuronChart({ series, at }: { series: NeuronPoint[]; at: number | null }) {
  const W = 290, H = 64
  const pts = useMemo(() => series.map((p) => [Date.parse(p.t), p.v] as const), [series])
  if (pts.length < 2) return <div className="sub">Not enough minutes on disk yet for a history.</div>
  const t0 = pts[0][0], t1 = pts[pts.length - 1][0], span = t1 - t0 || 1
  const m = Math.max(1, ...pts.map((p) => Math.abs(p[1])))
  const x = (t: number) => ((t - t0) / span) * W, y = (v: number) => H / 2 - (v / m) * (H / 2 - 3)
  const line = pts.map(([t, v]) => `${x(t).toFixed(1)},${y(v).toFixed(1)}`).join(' ')
  return (
    <>
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" height={H} role="img" aria-label="the neuron's activity over the day">
        <line x1={0} x2={W} y1={H / 2} y2={H / 2} stroke="rgb(255 255 255 / 18%)" strokeDasharray="3 3" vectorEffect="non-scaling-stroke" />
        <polyline points={line} fill="none" stroke="var(--fly-lime)" strokeWidth={1.4} vectorEffect="non-scaling-stroke" />
        {at !== null && at >= t0 && at <= t1 && <line x1={x(at)} x2={x(at)} y1={0} y2={H} stroke="var(--fly-magenta)" strokeWidth={1.2} vectorEffect="non-scaling-stroke" />}
      </svg>
      <div className="axis"><span>{shortLabel(pts[0][0])}</span><span>±{(m / 127).toFixed(2)}</span><span>{shortLabel(pts[pts.length - 1][0])}</span></div>
    </>
  )
}

export default BrainPanel
