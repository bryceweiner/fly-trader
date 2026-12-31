// Dashtreme's horizontal layout: the topbar (logo, search, connection, notifications), the primary menu (dropdown
// groups, an off-canvas panel on phones), the status strip under it on every page, and the footer.
import { useEffect, useState, type ReactNode } from 'react'
import { NavLink, useLocation } from 'react-router'
import { useApp, type ModelVersion, type UpdateStatus } from '../context'
import { InspectorDrawer } from '../fly/Inspector'
import { LiveToasts } from '../fly/Ticker'
import { useConn, useLiveError } from '../lib/hooks'
import { Notifications } from './Notifications'
import { SearchBox } from './SearchBox'
import { Callout, Icon } from './ui'

export type NavItem = { to: string; label: string; icon: string }
export type NavGroup = { label: string; icon: string; items: NavItem[]; when?: (m: NonNullable<ReturnType<typeof useApp>['meta']>) => boolean }

export const NAV: NavGroup[] = [
  { label: 'Memecoins', icon: 'bx-coin', items: [
    { to: '/', label: 'Overview', icon: 'dashboard' },
    { to: '/trades', label: 'Trades', icon: 'trades' },
    { to: '/model', label: 'Model & training', icon: 'psychology' },
    { to: '/data', label: 'Data pipelines', icon: 'database' },
    { to: '/rh', label: 'Robinhood Chain', icon: 'link' },
    { to: '/ely', label: 'Elysium', icon: 'link' },
  ] },
  { label: 'Spot', icon: 'bx-transfer-alt', when: (m) => m.spot_enabled !== false, items: [
    { to: '/spot', label: 'Overview', icon: 'dashboard' },
    { to: '/spot/trades', label: 'Trades', icon: 'trades' },
    { to: '/spot/model', label: 'Model & training', icon: 'psychology' },
    { to: '/spot/data', label: 'Data pipelines', icon: 'database' },
  ] },
  { label: 'Perps', icon: 'bx-line-chart', when: (m) => !!m.hyperliquid, items: [
    { to: '/perps', label: 'Perps v2', icon: 'bx-line-chart' },
  ] },
  { label: 'System', icon: 'bx-cog', items: [
    { to: '/processes', label: 'Processes', icon: 'settings' },
    { to: '/safety', label: 'Safety & wallets', icon: 'shield' },
    { to: '/logs', label: 'Logs', icon: 'logs' },
  ] },
]

function Logo() {
  return (
    <NavLink to="/" className="d-flex align-items-center text-decoration-none">
      <img src="/favicon.svg" className="logo-icon" alt="" />
      <h4 className="logo-text">fly<span className="dot">·</span>trader</h4>
    </NavLink>
  )
}

function Menu({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { meta } = useApp()
  const loc = useLocation()
  const [drop, setDrop] = useState<string | null>(null)
  useEffect(() => { setDrop(null); onClose() }, [loc.pathname]) // eslint-disable-line react-hooks/exhaustive-deps
  const groups = NAV.filter((g) => !g.when || (meta && g.when(meta)))
  return (
    <div className="primary-menu">
      <nav className="navbar navbar-expand-lg align-items-center">
        <div className={`offcanvas offcanvas-start ${open ? 'show' : ''}`} tabIndex={-1}>
          <div className="offcanvas-header border-bottom">
            <Logo />
            <button type="button" className="btn-close btn-close-white" aria-label="Close" onClick={onClose} />
          </div>
          <div className="offcanvas-body">
            <ul className="navbar-nav align-items-center flex-grow-1">
              {groups.map((g) => {
                const active = g.items.some((i) => (i.to === '/' ? loc.pathname === '/' : loc.pathname.startsWith(i.to)))
                  || (g.label === 'Perps' && loc.pathname.startsWith('/hyperliquid'))
                return (
                  <li key={g.label} className="nav-item dropdown" onMouseLeave={() => setDrop(null)}>
                    <a className={`nav-link dropdown-toggle dropdown-toggle-nocaret ${active ? 'active' : ''}`} role="button" tabIndex={0}
                      onClick={() => setDrop(drop === g.label ? null : g.label)} onKeyDown={(e) => e.key === 'Enter' && setDrop(drop === g.label ? null : g.label)}>
                      <div className="parent-icon"><i className={`bx ${g.icon}`} /></div>
                      <div className="menu-title d-flex align-items-center">{g.label}</div>
                      <div className="ms-auto dropy-icon"><i className="bx bx-chevron-down" /></div>
                    </a>
                    <ul className="dropdown-menu" style={drop === g.label ? { display: 'block' } : undefined}>
                      {g.items.map((i) => (
                        <li key={i.to}>
                          <NavLink to={i.to} end={i.to === '/' || i.to === '/spot'} className={({ isActive }) => `dropdown-item ${isActive ? 'active' : ''}`}>
                            <Icon name={i.icon} />{i.label}
                          </NavLink>
                        </li>
                      ))}
                    </ul>
                  </li>
                )
              })}
            </ul>
          </div>
        </div>
      </nav>
      {open && <div className="offcanvas-backdrop fade show" onClick={onClose} />}
    </div>
  )
}

/** Dashtreme's user box, for the operator: which console this is and the system pages. */
function OperatorBox() {
  const { meta } = useApp()
  const [open, setOpen] = useState(false)
  return (
    <div className="user-box dropdown px-3 d-none d-md-flex" onMouseLeave={() => setOpen(false)}>
      <a className="d-flex align-items-center nav-link dropdown-toggle gap-3 dropdown-toggle-nocaret" role="button" onClick={() => setOpen(!open)}>
        <img src="/favicon.svg" className="user-img" alt="" style={{ background: 'var(--bg-elevated)', padding: 4 }} />
        <div className="user-info">
          <p className="user-name mb-0">Operator</p>
          <p className="designattion mb-0">{meta ? (meta.hosts_workers ? `console · pid ${meta.pid}` : 'observer · read only') : '…'}</p>
        </div>
      </a>
      <ul className="dropdown-menu dropdown-menu-end" style={open ? { display: 'block', right: 0, top: '100%' } : undefined}>
        <li><NavLink className="dropdown-item d-flex align-items-center gap-2" to="/processes"><i className="bx bx-cog fs-5" />Processes</NavLink></li>
        <li><NavLink className="dropdown-item d-flex align-items-center gap-2" to="/safety"><i className="bx bx-shield-quarter fs-5" />Safety & wallets</NavLink></li>
        <li><NavLink className="dropdown-item d-flex align-items-center gap-2" to="/logs"><i className="bx bx-terminal fs-5" />Logs</NavLink></li>
        <li><div className="dropdown-divider mb-0" /></li>
        <li><span className="dropdown-item-text d-block small text-muted2 px-3 py-2">{meta ? `fly-trader ${meta.version}` : ''}</span></li>
      </ul>
    </div>
  )
}

const CHAIN = { sol: 'SOL', rh: 'RH', ely: 'ELY' } as const

function modelTip(kind: string, m: ModelVersion | null): string {
  return m
    ? `${kind} #${m.id}${m.version ? ` · ${m.version}` : ''}${m.file ? ` · ${m.file}` : ''}${m.sha ? ` · sha256 ${m.sha}…` : ''}`
    : `${kind}: not reported yet`
}

function updateBadge(u: UpdateStatus | undefined): { label: string; color: string; title: string } | null {
  if (!u) return null
  if (u.state === 'restart_required') {
    return { label: u.action === 'rebuild' ? 'rebuild' : 'recreate', color: 'var(--bs-warning)', title: u.message }
  }
  if (u.state === 'updating') {
    return { label: 'updating…', color: 'var(--cyan, #3d9bff)', title: u.message }
  }
  if (u.state === 'update_available') {
    return { label: u.upstream_seq ? `r${u.upstream_seq} ready` : 'update', color: 'var(--cyan, #3d9bff)', title: u.message }
  }
  if (u.state === 'update_failed') {
    return { label: 'update failed', color: 'var(--red)', title: u.message }
  }
  return null
}

/** Code, selector and fly along the top: the models by their file's sha256 and per-chain definition version. */
function VersionStrip() {
  const { meta } = useApp()
  const v = meta?.versions
  if (!v) return null
  const u = meta?.update
  const badge = updateBadge(u)
  const codeTitle = u?.message ? `${v.code.detail} · ${u.message}` : v.code.detail
  const key = (m: ModelVersion | null) => m?.sha ?? (m ? `#${m.id}` : '—')
  const multi = v.models.length > 1
  const groups = v.models.map((m) => ({ label: multi ? CHAIN[m.chain] : '', m }))
  return (
    <div className="d-none d-lg-flex align-items-center gap-3 version-strip" style={{ fontSize: 12, color: 'var(--fly-muted)', whiteSpace: 'nowrap' }}>
      <span title={codeTitle} className="d-inline-flex align-items-center gap-1">
        <span>code <b className="font-monospace" style={{ color: v.code.changed ? 'var(--bs-warning)' : 'inherit' }}>{v.code.label}</b></span>
        {badge && (
          <span title={badge.title} className="font-monospace" style={{ fontSize: 10.5, padding: '0.06rem 0.35rem', border: `1px solid ${badge.color}`, color: badge.color, textTransform: 'uppercase', letterSpacing: '0.04em' }}>
            {badge.label}
          </span>
        )}
      </span>
      {groups.map(({ label, m }) => (
        <span key={label || 'all'} className="d-flex align-items-center gap-2">
          {label && <span className="fw-semibold" style={{ color: 'var(--text-primary)' }}>{label}</span>}
          <span title={modelTip('selector', m.selector)}>
            {multi ? 'sel' : 'selector'} <b className="font-monospace">{key(m.selector)}</b>
            {m.selector?.version && <span className="font-monospace ms-1" style={{ opacity: 0.7, fontSize: 11 }}>{m.selector.version}</span>}
          </span>
          <span title={modelTip('fly', m.fly)}>
            fly <b className="font-monospace">{key(m.fly)}</b>
            {m.fly?.version && <span className="font-monospace ms-1" style={{ opacity: 0.7, fontSize: 11 }}>{m.fly.version}</span>}
          </span>
        </span>
      ))}
    </div>
  )
}

function TopBar({ onMenu }: { onMenu: () => void }) {
  const conn = useConn()
  return (
    <header>
      <div className="topbar d-flex align-items-center">
        <nav className="navbar navbar-expand gap-3">
          <div className="topbar-logo-header d-none d-lg-flex"><Logo /></div>
          <div className="mobile-toggle-menu d-block d-lg-none" role="button" aria-label="Menu" onClick={onMenu}><i className="bx bx-menu" style={{ fontSize: 26 }} /></div>
          <div className="search-bar flex-grow-1"><SearchBox /></div>
          <VersionStrip />
          <div className="top-menu ms-auto">
            <ul className="navbar-nav align-items-center gap-1">
              <li className="nav-item d-flex align-items-center" title={conn === 'open' ? 'Live: the console pushes changes as they happen' : 'Reconnecting to the console…'}>
                <span className={`conn-dot ${conn === 'open' ? 'ok' : 'bad'}`} />
                <span className="d-none d-md-inline" style={{ fontSize: 12.5, color: 'var(--fly-muted)' }}>{conn === 'open' ? 'live' : 'reconnecting'}</span>
              </li>
              <li className="nav-item"><Notifications /></li>
            </ul>
          </div>
          <OperatorBox />
        </nav>
      </div>
    </header>
  )
}

export function Layout({ children }: { children: ReactNode }) {
  const { meta, inspect, closeInspector } = useApp()
  const conn = useConn()
  const liveErr = useLiveError()
  const [menu, setMenu] = useState(false)
  return (
    <div className="wrapper">
      <div className="header-wrapper">
        <TopBar onMenu={() => setMenu(true)} />
        <Menu open={menu} onClose={() => setMenu(false)} />
      </div>
      <div className="page-wrapper">
        <div className="page-content">
          {conn !== 'open' && (
            <Callout kind="warning" icon="bx-wifi-off">
              <strong>Live stream {conn === 'connecting' ? 'connecting' : 'reconnecting'}:</strong>{' '}
              displayed balances, positions, and statuses may be stale until the WebSocket reconnects.
            </Callout>
          )}
          {liveErr && (
            <Callout kind="error" icon="error">
              <strong>Live update error:</strong> {liveErr}
            </Callout>
          )}
          {meta?.remote_restricted && (
            <Callout kind="info" icon="lock">
              <strong>HTTPS remote mode:</strong> only starting/stopping processes and withdrawing to the dedicated immutable wallet are allowed here.
              All other mutating controls are disabled.
            </Callout>
          )}
          {meta?.update?.state === 'restart_required' && (
            <Callout kind="warning" icon="bx-revision">
              <strong>{meta.update.action === 'rebuild' ? 'Container rebuild recommended:' : 'Container recreate recommended:'}</strong>{' '}
              {meta.update.message}{' '}
              Run <code>{meta.update.action === 'rebuild' ? 'docker compose up -d --build' : 'docker compose up -d --force-recreate fly'}</code> to apply.
            </Callout>
          )}
          {meta?.update?.state === 'updating' && (
            <Callout kind="info" icon="bx-sync">
              <strong>Update in progress:</strong> {meta.update.message}
            </Callout>
          )}
          {meta?.update?.state === 'update_available' && (
            <Callout kind="info" icon="bx-cloud-download">
              <strong>Update available:</strong> {meta.update.message}
            </Callout>
          )}
          {meta?.update?.state === 'update_failed' && (
            <Callout kind="error" icon="error">
              <strong>Automatic update failed:</strong> {meta.update.message}
            </Callout>
          )}
          {children}
        </div>
      </div>
      <footer className="page-footer">
        fly-trader operator console{meta ? ` · ${meta.hosts_workers ? `pid ${meta.pid} hosts the workers` : 'observer: hosts no workers, controls are refused'}` : ''}
      </footer>
      <LiveToasts />
      {inspect && <InspectorDrawer target={inspect} onClose={closeInspector} />}
    </div>
  )
}
