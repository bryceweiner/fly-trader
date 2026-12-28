// Shared header for Spot Trading pages (/spot, /spot/trades, /spot/model, /spot/data):
// breadcrumb, optional page tools, Robinhood Chain / Hyperliquid toggle, and status widgets.
import type { ReactNode } from 'react'
import { useLocation } from 'react-router'
import { useApp } from '../context'
import { NAV } from './Layout'
import { StatusWidgets } from './StatusStrip'
import { Breadcrumb, Segmented } from './ui'

export type SpotChain = 'rh' | 'hl'

const SPOT_LABELS: Record<SpotChain, string> = {
  rh: 'Robinhood Chain',
  hl: 'Hyperliquid',
}

export function SpotChainPicker() {
  const { meta, spotChain, setSpotChain } = useApp()
  const raw = meta?.spot_chains
  const options: SpotChain[] = raw && raw.length > 0 ? raw : ['rh', 'hl']
  if (options.length < 2) return null
  return (
    <Segmented
      options={options}
      value={options.includes(spotChain) ? spotChain : options[0]}
      onChange={setSpotChain}
      labels={SPOT_LABELS}
    />
  )
}

export function SpotHead({
  title,
  icon,
  children,
  status = true,
}: {
  title: string
  icon?: string
  children?: ReactNode
  status?: boolean
}) {
  const loc = useLocation()
  const group =
    NAV.find((g) => g.items.some((i) => (i.to === '/' ? loc.pathname === '/' : loc.pathname.startsWith(i.to))))?.label ??
    'Spot trading'
  return (
    <>
      <Breadcrumb group={group} page={title} icon={icon}>
        {children}
        <SpotChainPicker />
      </Breadcrumb>
      {status && <StatusWidgets />}
    </>
  )
}
