import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { readStored, resolveStored, useStored, writeStored, type StoredEntry } from './hooks'

function makeStorage(initial: Record<string, string> = {}): Storage {
  const store = new Map<string, string>(Object.entries(initial))
  return {
    get length() {
      return store.size
    },
    clear() {
      store.clear()
    },
    getItem(k: string) {
      return store.has(k) ? store.get(k)! : null
    },
    key(i: number) {
      return Array.from(store.keys())[i] ?? null
    },
    removeItem(k: string) {
      store.delete(k)
    },
    setItem(k: string, v: string) {
      store.set(k, String(v))
    },
  }
}

describe('useStored and localStorage key transitions (HIGH-43)', () => {
  const origStorage = (globalThis as { localStorage?: Storage }).localStorage

  beforeEach(() => {
    Object.defineProperty(globalThis, 'localStorage', {
      value: makeStorage(),
      configurable: true,
      writable: true,
    })
  })

  afterEach(() => {
    if (origStorage === undefined) {
      delete (globalThis as { localStorage?: Storage }).localStorage
    } else {
      Object.defineProperty(globalThis, 'localStorage', {
        value: origStorage,
        configurable: true,
        writable: true,
      })
    }
  })

  it('reads fallback when missing, parses JSON when present, and tolerates corrupt JSON or blocked storage', () => {
    expect(readStored('trades_book', 'paper_selector')).toBe('paper_selector')
    writeStored('trades_book', 'paper_fly')
    expect(globalThis.localStorage.getItem('fly:trades_book')).toBe('"paper_fly"')
    expect(readStored('trades_book', 'paper_selector')).toBe('paper_fly')

    // Corrupt JSON falls back cleanly
    globalThis.localStorage.setItem('fly:corrupt', '{not valid json')
    expect(readStored('corrupt', 'fallback')).toBe('fallback')

    // Blocked storage (private window throwing SecurityError) does not throw
    Object.defineProperty(globalThis, 'localStorage', {
      value: {
        getItem() {
          throw new Error('SecurityError')
        },
        setItem() {
          throw new Error('SecurityError')
        },
      },
      configurable: true,
      writable: true,
    })
    expect(() => writeStored('k', 'v')).not.toThrow()
    expect(readStored('k', 'safe')).toBe('safe')
  })

  it('synchronously re-reads localStorage when key transitions (e.g. trades_book -> trades_book:live)', () => {
    // Paper mode remembered 'paper_selector', while live mode has not saved an override yet
    writeStored('trades_book', 'paper_selector')

    let entry: StoredEntry<string> = { key: 'trades_book', value: readStored('trades_book', '') }
    expect(entry.value).toBe('paper_selector')

    // Same key keeps exact reference (no redundant re-read / render churn)
    expect(resolveStored(entry, 'trades_book', '')).toBe(entry)

    // Key changes to trades_book:live -> must NOT leak stale 'paper_selector'
    entry = resolveStored(entry, 'trades_book:live', '')
    expect(entry).toEqual({ key: 'trades_book:live', value: '' })

    // Persist an explicit selection under trades_book:live
    writeStored('trades_book:live', 'live')
    entry = { key: 'trades_book:live', value: 'live' }

    // Switch back to trades_book -> restores 'paper_selector'
    entry = resolveStored(entry, 'trades_book', '')
    expect(entry).toEqual({ key: 'trades_book', value: 'paper_selector' })

    // Switch back to trades_book:live -> restores 'live'
    entry = resolveStored(entry, 'trades_book:live', '')
    expect(entry).toEqual({ key: 'trades_book:live', value: 'live' })
  })

  it('handles multi-table DataTable page-size keys independently', () => {
    writeStored('dt:trades-closed:size', 50)
    writeStored('dt:trades-fills:size', 25)
    let entry: StoredEntry<number> = { key: 'dt:trades-closed:size', value: readStored('dt:trades-closed:size', 10) }
    expect(entry.value).toBe(50)

    entry = resolveStored(entry, 'dt:trades-fills:size', 10)
    expect(entry).toEqual({ key: 'dt:trades-fills:size', value: 25 })

    entry = resolveStored(entry, 'dt:trades-decisions:size', 10)
    expect(entry).toEqual({ key: 'dt:trades-decisions:size', value: 10 })
  })

  it('useStored renders the matching key value inside React', () => {
    writeStored('trades_book', 'paper_selector')
    writeStored('trades_book:live', 'live')

    function Probe({ k, fallback }: { k: string; fallback: string }) {
      const [val] = useStored<string>(k, fallback)
      return createElement('span', null, val || '(empty)')
    }

    expect(renderToStaticMarkup(createElement(Probe, { k: 'trades_book', fallback: '' }))).toBe('<span>paper_selector</span>')
    expect(renderToStaticMarkup(createElement(Probe, { k: 'trades_book:live', fallback: '' }))).toBe('<span>live</span>')
    expect(renderToStaticMarkup(createElement(Probe, { k: 'trades_book:unset', fallback: 'default_book' }))).toBe('<span>default_book</span>')
  })
})
