import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import { brainTitle, brainTopic, brainTopicParams } from '../brain/BrainPanel'
import { cachedFrame, normalise, payloadFrame, type FlyData } from '../brain/data'
import { summaryWidgetFor, type StatusRow } from '../components/StatusStrip'
import { decodeTarget, encodeTarget } from '../context'
import { targetOf } from '../fly/Ticker'
import {
  buildHlFlattenConfirm,
  hlBookOptions,
  hlShowLive,
  hlTopicParams,
  resolveHlBook,
} from '../pages/Hyperliquid'
import { resolveSpotBook, spotTradesParams } from '../pages/SpotTrades'

const SRC_DIR = resolve(import.meta.dirname, '..')

describe('HIGH-30 & LOW-12: Hyperliquid book selection and Tier-3 flatten confirmation', () => {
  it('omits book param when selectedBook is empty so backend live/exits-only default wins', () => {
    expect(hlTopicParams('')).toEqual({})
    expect(hlTopicParams('live_hl_v2')).toEqual({ book: 'live_hl_v2' })
    expect(hlTopicParams('shadow_hl_fly')).toEqual({ book: 'shadow_hl_fly' })
  })

  it('exposes live_hl_v2 when live_enabled OR live_open > 0 (exits-only mode)', () => {
    expect(hlShowLive(undefined)).toBe(false)
    expect(hlShowLive({ live_enabled: false, live_open: 0 })).toBe(false)
    expect(hlShowLive({ live_enabled: true, live_open: 0 })).toBe(true)
    expect(hlShowLive({ live_enabled: false, live_open: 2 })).toBe(true)

    expect(hlBookOptions(true)).toContain('live_hl_v2')
    expect(hlBookOptions(false)).not.toContain('live_hl_v2')
  })

  it('lets backend live default win on initial load, sticks on manual pick, and reconciles disappeared books', () => {
    const liveOpts = hlBookOptions(true)
    const paperOpts = hlBookOptions(false)

    // Initial mount (selectedBook === ''): backend default wins
    expect(resolveHlBook('', 'live_hl_v2', liveOpts)).toBe('live_hl_v2')
    expect(resolveHlBook('', 'shadow_hl_v2', paperOpts)).toBe('shadow_hl_v2')

    // Explicit user pick sticks even while live is enabled
    expect(resolveHlBook('shadow_hl_fly', 'live_hl_v2', liveOpts)).toBe('shadow_hl_fly')
    expect(resolveHlBook('shadow_hl_v2', 'live_hl_v2', liveOpts)).toBe('shadow_hl_v2')

    // If live_hl_v2 disappears (exits closed & HL_LIVE_ENABLED=0), falls back cleanly
    expect(resolveHlBook('live_hl_v2', 'shadow_hl_v2', paperOpts)).toBe('shadow_hl_v2')
    expect(resolveHlBook('live_hl_v2', undefined, paperOpts)).toBe('shadow_hl_v2')
  })

  it('distinguishes LIVE EXCHANGE liquidation from paper flatten and never targets an empty book', () => {
    const liveModal = buildHlFlattenConfirm('live_hl_v2', { liveEnabled: true, liveOpen: 1 })
    expect(liveModal.targetBook).toBe('live_hl_v2')
    expect(liveModal.isLive).toBe(true)
    expect(liveModal.danger).toBe(true)
    expect(liveModal.title).toContain('live_hl_v2 (LIVE EXCHANGE)')
    expect(liveModal.body).toContain('LIVE EXCHANGE LIQUIDATION')
    expect(liveModal.confirmLabel).toContain('live_hl_v2')
    expect(liveModal.confirmLabel).toContain('LIVE')

    const exitsOnlyModal = buildHlFlattenConfirm('live_hl_v2', { liveEnabled: false, liveOpen: 3 })
    expect(exitsOnlyModal.targetBook).toBe('live_hl_v2')
    expect(exitsOnlyModal.isLive).toBe(true)
    expect(exitsOnlyModal.title).toContain('live_hl_v2 (LIVE EXCHANGE)')
    expect(exitsOnlyModal.body).toContain('exits-only')

    const paperModal = buildHlFlattenConfirm('shadow_hl_v2', { liveEnabled: true, liveOpen: 1 })
    expect(paperModal.targetBook).toBe('shadow_hl_v2')
    expect(paperModal.isLive).toBe(false)
    expect(paperModal.title).toContain('shadow_hl_v2 (paper')
    expect(paperModal.body).toContain('no live exchange orders')
    expect(paperModal.confirmLabel).toContain('paper')

    const flyModal = buildHlFlattenConfirm('shadow_hl_fly')
    expect(flyModal.targetBook).toBe('shadow_hl_fly')
    expect(flyModal.isLive).toBe(false)
    expect(flyModal.title).toContain('shadow_hl_fly (paper')

    const fallbackModal = buildHlFlattenConfirm('')
    expect(fallbackModal.targetBook).toBe('shadow_hl_v2')
    expect(fallbackModal.isLive).toBe(false)
  })
})

describe('HIGH-30 & LOW-12: SpotTrades book auto-selection', () => {
  it('omits book param when selectedBook is empty so backend live/default book wins', () => {
    expect(spotTradesParams('rh', '', 200)).toEqual({ chain: 'rh', limit: 200 })
    expect(spotTradesParams('rh', 'paper_rh_mr', 200)).toEqual({ chain: 'rh', book: 'paper_rh_mr', limit: 200 })
    expect(spotTradesParams('rh', 'live_rh_spot', 500)).toEqual({ chain: 'rh', book: 'live_rh_spot', limit: 500 })
    expect(spotTradesParams('hl', '', 100)).toEqual({ chain: 'hl', limit: 100 })
  })

  it('resolves server default book when unselected, keeps valid manual pick, and falls back when book disappears', () => {
    const both = ['paper_rh_mr', 'live_rh_spot']
    expect(resolveSpotBook('', 'live_rh_spot', both)).toBe('live_rh_spot')
    expect(resolveSpotBook('', 'paper_rh_mr', both)).toBe('paper_rh_mr')
    expect(resolveSpotBook('paper_rh_mr', 'live_rh_spot', both)).toBe('paper_rh_mr')
    expect(resolveSpotBook('live_rh_spot', 'paper_rh_mr', both)).toBe('live_rh_spot')
    expect(resolveSpotBook('live_rh_spot', 'paper_rh_mr', ['paper_rh_mr'])).toBe('paper_rh_mr')
  })
})

describe('MED-37e: Chain-aware 3D Brain and per-chain frame cache isolation', () => {
  it('passes { mode, chain } for brain.memecoin and { mode } for brain.hl', () => {
    expect(brainTopic('memecoin')).toBe('brain.memecoin')
    expect(brainTopic('hl')).toBe('brain.hl')
    expect(brainTopicParams('memecoin', 'bootstrap', 'sol')).toEqual({ mode: 'bootstrap', chain: 'sol' })
    expect(brainTopicParams('memecoin', '24h', 'rh')).toEqual({ mode: '24h', chain: 'rh' })
    expect(brainTopicParams('memecoin', 'bootstrap', 'ely')).toEqual({ mode: 'bootstrap', chain: 'ely' })
    expect(brainTopicParams('hl', 'bootstrap', 'rh')).toEqual({ mode: 'bootstrap' })
    expect(brainTopicParams('hl', '24h', 'ely')).toEqual({ mode: '24h' })
    expect(brainTitle('memecoin', 'Solana')).toBe("The fly's brain · Solana")
    expect(brainTitle('memecoin', 'Robinhood Chain')).toBe("The fly's brain · Robinhood Chain")
    expect(brainTitle('memecoin', 'Elysium')).toBe("The fly's brain · Elysium")
    expect(brainTitle('memecoin')).toBe("The fly's brain")
    expect(brainTitle('hl', 'Robinhood Chain')).toBe("The HL fly's brain")
  })

  it('isolates cached memecoin frames per chain even for identical minute stamps', () => {
    const mkFly = (byteVal: number): FlyData => ({
      name: 'memecoin',
      minute: '2026-12-30T06:00:00Z',
      stamp: '20261230T0600',
      activity_b64: Buffer.from(new Int8Array([byteVal, byteVal + 1])).toString('base64'),
      n: 2,
      rows: 10,
      candidates: 2,
      pathways: { mode: 'bootstrap', key: 'k', reference: null, items: [], note: null, changed: 0 },
      strategies: [],
      note: null,
      minutes: ['20261230T0600'],
      running: true,
    })

    const solFrame = payloadFrame(mkFly(10), 'sol')
    const rhFrame = payloadFrame(mkFly(50), 'rh')
    const elyFrame = payloadFrame(mkFly(-20), 'ely')

    expect(solFrame?.chain).toBe('sol')
    expect(rhFrame?.chain).toBe('rh')
    expect(elyFrame?.chain).toBe('ely')
    expect(Array.from(cachedFrame('memecoin', '20261230T0600', 'sol')!.activity)).toEqual([10, 11])
    expect(Array.from(cachedFrame('memecoin', '20261230T0600', 'rh')!.activity)).toEqual([50, 51])
    expect(Array.from(cachedFrame('memecoin', '20261230T0600', 'ely')!.activity)).toEqual([-20, -19])
  })
})

describe('MED-37e: StatusWidgets renders RH Spot and HL Spot rows alongside memecoins', () => {
  it('renders memecoin engine rows identically and warns when feed is red on a green engine', () => {
    const solRow: StatusRow = {
      key: 'sol',
      label: 'Solana',
      error: null,
      widgets: [
        { key: 'money', label: 'Money', value: 'Live', sub: 'real SOL', color: 'red', icon: 'payments', help: 'Live wallet.' },
        { key: 'engine', label: 'Trading engine', value: 'Trading', sub: 'every minute', color: 'green', icon: 'candlestick', help: 'Trading every minute.' },
        { key: 'feed', label: 'Market feed', value: 'Live', sub: 'newest minute 10 s ago', color: 'green', icon: 'sensors', help: 'Feed ok.' },
      ],
    }
    const tile = summaryWidgetFor(solRow)
    expect(tile).not.toBeNull()
    expect(tile?.label).toBe('Solana')
    expect(tile?.value).toBe('Trading')
    expect(tile?.color).toBe('green')
    expect(tile?.sub).toBe('live money · feed live')

    const staleSol: StatusRow = {
      ...solRow,
      widgets: solRow.widgets.map((w) => (w.key === 'feed' ? { ...w, value: 'Stale', color: 'red' } : w)),
    }
    expect(summaryWidgetFor(staleSol)?.color).toBe('orange')
    expect(summaryWidgetFor(staleSol)?.sub).toBe('live money · feed stale')

    const stoppedSol: StatusRow = {
      ...solRow,
      widgets: solRow.widgets.map((w) =>
        w.key === 'engine' ? { ...w, value: 'Not trading', color: 'gray' } : w.key === 'feed' ? { ...w, value: 'Stale', color: 'red' } : w,
      ),
    }
    expect(summaryWidgetFor(stoppedSol)?.color).toBe('gray')
  })

  it('renders RH Spot row using state + mode widgets instead of dropping it', () => {
    const rhSpotReady: StatusRow = {
      key: 'spot_rh',
      label: 'RH Spot',
      error: null,
      widgets: [
        { key: 'mode', label: 'Mode', value: 'Live', sub: 'live_rh_spot · 2 open', color: 'red', icon: 'payments', help: 'Live RH Spot.' },
        { key: 'state', label: 'Rails', value: 'Ready', sub: 'Circuit 6', color: 'green', icon: 'check', help: null },
        { key: 'model', label: 'Model', value: '#42', sub: 'mr_1h', color: 'violet', icon: 'model_training', help: null },
      ],
    }
    const readyTile = summaryWidgetFor(rhSpotReady)
    expect(readyTile).not.toBeNull()
    expect(readyTile?.key).toBe('spot_rh')
    expect(readyTile?.label).toBe('RH Spot')
    expect(readyTile?.value).toBe('Ready')
    expect(readyTile?.color).toBe('green')
    expect(readyTile?.sub).toBe('live · live_rh_spot · 2 open')
    expect(readyTile?.help).toBe('Live RH Spot.')

    const rhSpotKilled: StatusRow = {
      ...rhSpotReady,
      widgets: rhSpotReady.widgets.map((w) =>
        w.key === 'state' ? { ...w, value: 'Kill switch', color: 'red', icon: 'block', help: 'RH Spot kill switch is active.' } : w,
      ),
    }
    const killedTile = summaryWidgetFor(rhSpotKilled)
    expect(killedTile?.value).toBe('Kill switch')
    expect(killedTile?.color).toBe('red')
    expect(killedTile?.help).toContain('RH Spot kill switch is active.')
  })

  it('renders HL Spot row using mode + feed widgets and warns on stale WS feed', () => {
    const hlSpotHealthy: StatusRow = {
      key: 'spot_hl',
      label: 'HL Spot',
      error: null,
      widgets: [
        { key: 'mode', label: 'Mode', value: 'Paper', sub: 'paper_hl_spot · 1 open', color: 'violet', icon: 'receipt', help: 'Paper HL Spot.' },
        { key: 'feed', label: 'HL Spot WS', value: 'Live', sub: 'newest minute 3 s ago', color: 'green', icon: 'sensors', help: 'WS live.' },
      ],
    }
    const tile = summaryWidgetFor(hlSpotHealthy)
    expect(tile).not.toBeNull()
    expect(tile?.key).toBe('spot_hl')
    expect(tile?.label).toBe('HL Spot')
    expect(tile?.value).toBe('Paper')
    expect(tile?.color).toBe('violet')
    expect(tile?.sub).toBe('paper_hl_spot · 1 open · feed live')

    const hlSpotStale: StatusRow = {
      ...hlSpotHealthy,
      widgets: hlSpotHealthy.widgets.map((w) => (w.key === 'feed' ? { ...w, value: 'Stale', color: 'red' } : w)),
    }
    expect(summaryWidgetFor(hlSpotStale)?.color).toBe('orange')
    expect(summaryWidgetFor(hlSpotStale)?.sub).toBe('paper_hl_spot · 1 open · feed stale')

    expect(summaryWidgetFor({ key: 'empty', label: 'Empty', error: null, widgets: [] })).toBeNull()
  })
})

describe('CLEAN-06: Retired Kalshi UI pruning', () => {
  it('encodes/decodes memecoin token inspect targets and rejects retired kalshi links', () => {
    expect(encodeTarget({ kind: 'token', chain: 'sol', mint: 'So1111' })).toBe('sol:So1111')
    expect(decodeTarget('sol:So1111')).toEqual({ kind: 'token', chain: 'sol', mint: 'So1111' })
    expect(decodeTarget('rh:0xabc')).toEqual({ kind: 'token', chain: 'rh', mint: '0xabc' })
    expect(decodeTarget('ely:0xdef')).toEqual({ kind: 'token', chain: 'ely', mint: '0xdef' })
    expect(decodeTarget('kalshi:KXBTC-26DEC')).toBeNull()
    expect(decodeTarget('')).toBeNull()
    expect(decodeTarget(':foo')).toBeNull()
    expect(decodeTarget('sol:')).toBeNull()
  })

  it('resolves ticker items only to token targets and normalise only supports memecoin | hl', () => {
    expect(targetOf({ chain: 'sol', mint: 'MintA' })).toEqual({ kind: 'token', chain: 'sol', mint: 'MintA' })
    expect(targetOf({ chain: 'sol', mint: null })).toBeNull()
    expect(normalise({ version: 1, fly: 'hl' })[0].name).toBe('hl')
    expect(normalise({ version: 1, fly: 'memecoin' })[0].name).toBe('memecoin')
  })

  it('has no retired brain.flies, inspector.market, or kalshi fly variant references in console/src', () => {
    const files = [
      'brain/BrainPanel.tsx',
      'brain/data.ts',
      'brain/scene.ts',
      'fly/Inspector.tsx',
      'fly/Ticker.tsx',
      'components/Notifications.tsx',
      'components/SearchBox.tsx',
      'pages/Safety.tsx',
    ]
    for (const rel of files) {
      const src = readFileSync(resolve(SRC_DIR, rel), 'utf8')
      expect(src, `${rel} should not reference brain.flies`).not.toContain('brain.flies')
      expect(src, `${rel} should not reference inspector.market`).not.toContain('inspector.market')
      expect(src.toLowerCase(), `${rel} should not reference kalshi`).not.toContain('kalshi')
    }
    const ctxSrc = readFileSync(resolve(SRC_DIR, 'context.tsx'), 'utf8')
    expect(ctxSrc).not.toContain('kalshi_books')
    expect(ctxSrc).not.toContain("kind: 'market'")
  })
})
