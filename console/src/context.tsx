// App-wide state: what this install has turned on (the `meta` topic), the memecoin chain the pages show (shared, like
// Streamlit's chain picker), and the fly inspector drawer (opened from any token or search result).
import { createContext, useCallback, useContext, useMemo, type ReactNode } from 'react'
import { useSearchParams } from 'react-router'
import { useStored, useTopic } from './lib/hooks'

export type SpotChain = 'rh' | 'hl'
export type Market = { chain: 'sol' | 'rh' | 'ely'; name: string; unit: string; selector_book: string; fly_book: string; live_book: string; books: string[]; capital: number; dexscreener_base?: string | null }
export type UpdateStatus = {
  state: 'up_to_date' | 'updating' | 'update_available' | 'restart_required' | 'update_failed' | 'disabled' | string
  message: string
  action?: 'rebuild' | 'recreate' | 'restart' | null
  restart_required?: boolean
  installed_seq?: number
  tree_seq?: number | null
  upstream_seq?: number | null
  tree_lags?: boolean
  infra_changed?: boolean
  changed_files?: string[]
  auto_update?: boolean
  last_error?: string | null
}
export type Meta = {
  pid: number
  hosts_workers: boolean
  remote_restricted?: boolean
  kalshi?: boolean
  rh: boolean
  ely?: boolean
  hyperliquid?: boolean
  hl_books?: Record<string, string>
  spot_enabled?: boolean
  spot_chains?: SpotChain[]
  markets: Market[]
  version: string
  versions?: Versions
  update?: UpdateStatus
}

/** What this console runs: its code (read when it started) and each chain's selector and fly (the `meta` topic). */
export type ModelVersion = { id: number; sha: string | null; file: string | null; version?: string | null }
export type Versions = {
  code: { label: string; commit: string | null; release: number | null; changed: boolean; source: string; detail: string }
  models: { chain: 'sol' | 'rh' | 'ely'; selector: ModelVersion | null; fly: ModelVersion | null }[]
}

/** What the inspector opens: a memecoin token on a chain. */
export type InspectTarget = { kind: 'token'; chain: string; mint: string }

type App = {
  meta: Meta | undefined
  chain: Market['chain']
  setChain: (c: Market['chain']) => void
  market: Market | undefined
  spotChain: SpotChain
  setSpotChain: (c: SpotChain) => void
  inspect: InspectTarget | null
  openInspector: (t: InspectTarget) => void
  closeInspector: () => void
}

const Ctx = createContext<App | null>(null)

export function useApp(): App {
  const v = useContext(Ctx)
  if (!v) throw new Error('useApp outside AppProvider')
  return v
}

const INSPECT_CHAINS = new Set<string>(['sol', 'rh', 'ely'])

export function encodeTarget(t: InspectTarget): string {
  return `${t.chain}:${t.mint}`
}

export function decodeTarget(s: string | null): InspectTarget | null {
  if (!s) return null
  const i = s.indexOf(':')
  if (i <= 0) return null
  const head = s.slice(0, i), rest = s.slice(i + 1)
  if (!rest || !INSPECT_CHAINS.has(head)) return null
  return { kind: 'token', chain: head, mint: rest }
}

export function AppProvider({ children }: { children: ReactNode }) {
  const { data: meta } = useTopic<Meta>('meta')
  const [stored, setStored] = useStored<Market['chain']>('chain', 'sol')
  const [params, setParams] = useSearchParams()
  const chain: Market['chain'] = meta?.markets.some((m) => m.chain === stored) ? stored : 'sol'
  const market = meta?.markets.find((m) => m.chain === chain) ?? meta?.markets[0]
  const [storedSpot, setStoredSpot] = useStored<SpotChain>('spot_chain', 'rh')
  const spotChains = meta?.spot_chains
  const spotChain: SpotChain = spotChains && spotChains.length > 0
    ? (spotChains.includes(storedSpot) ? storedSpot : spotChains[0])
    : storedSpot
  const setSpotChain = useCallback((c: SpotChain) => {
    setStoredSpot(c)
  }, [setStoredSpot])
  const inspectRaw = params.get('inspect')
  const inspect = useMemo(() => decodeTarget(inspectRaw), [inspectRaw])
  const openInspector = useCallback((t: InspectTarget) => {
    setParams((p) => { const n = new URLSearchParams(p); n.set('inspect', encodeTarget(t)); return n })
  }, [setParams])
  const closeInspector = useCallback(() => {
    setParams((p) => { const n = new URLSearchParams(p); n.delete('inspect'); return n })
  }, [setParams])
  const value = useMemo(() => ({ meta, chain, setChain: setStored, market, spotChain, setSpotChain, inspect, openInspector, closeInspector }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [meta, chain, market, spotChain, setSpotChain, inspect, openInspector, closeInspector])
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>
}
