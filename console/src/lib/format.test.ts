import { describe, expect, it } from 'vitest'
import { normalise } from '../brain/data'
import { rowFor } from '../components/StatusStrip'
import { toCsv } from './csv'
import { ago, amount, dt, feeImpactUsd, fmtAxis, formatTrigger, hm, pct, pctPts, safeHref, shortAddr, sig, usd } from './format'
import { topicKey } from './live'

describe('formats match the Python side (fly_trader/ui/state.py)', () => {
  it('amounts', () => {
    expect(amount(1234.56789, 'SOL')).toBe('1,234.5679 SOL')
    expect(amount(0.5, 'ETH', 4, true)).toBe('+0.5000 ETH')
    expect(amount(-0.5, 'ETH', 4, true)).toBe('-0.5000 ETH')
    expect(amount(null)).toBe('—')
  })
  it('percents', () => {
    expect(pct(0.0123)).toBe('+1.23%')
    expect(pct(-0.0123, 1)).toBe('-1.2%')
    expect(pct(0.5, 0, false)).toBe('50%')
    expect(pctPts(12.345)).toBe('+12.35%')
    expect(pct(undefined)).toBe('—')
  })
  it('dollars', () => {
    expect(usd(1300)).toBe('$1,300.00')
    expect(usd(-2.5, 2, true)).toBe('-$2.50')
    expect(usd(2.5, 2, true)).toBe('+$2.50')
  })
  it('fee impact formats positive fees and negative maker rebates cleanly (LOW-04g)', () => {
    expect(feeImpactUsd(0.12)).toBe('-$0.12')
    expect(feeImpactUsd(-0.12)).toBe('+$0.12')
    expect(feeImpactUsd(0)).toBe('$0.00')
    expect(feeImpactUsd(null)).toBe('—')
    expect(feeImpactUsd(undefined)).toBe('—')
    expect(feeImpactUsd(-12.345, 2)).not.toContain('--')
  })
  it('significant digits like %g', () => {
    expect(sig(0.123456)).toBe('0.1235')
    expect(sig(5)).toBe('5')
  })
  it('axis ticks snap floating-point epsilon noise around zero to "0"', () => {
    expect(fmtAxis(0)).toBe('0')
    expect(fmtAxis(-0)).toBe('0')
    expect(fmtAxis(-5.6e-17)).toBe('0')
    expect(fmtAxis(3.5e-18)).toBe('0')
    expect(fmtAxis(0.0005)).toBe('0.00050')
    expect(fmtAxis(0.025)).toBe('0.025')
    expect(fmtAxis(-1.234)).toBe('-1.23')
    expect(fmtAxis(15.67)).toBe('15.7')
    expect(fmtAxis(1500)).toBe('1,500')
    expect(fmtAxis(Number.NaN)).toBe('')
  })
  it('formatTrigger renders JSON triggers and params with rounded floats', () => {
    expect(formatTrigger('{"neg_ret_1m": 0.020223726151757644, "min_liq": 1500, "zero": -1e-17}')).toBe('neg_ret_1m: 0.02022, min_liq: 1500, zero: 0')
    expect(formatTrigger('{"nested": {"a": 1234.56789}, "tags": [1, 0.3333333]}')).toBe('nested: {a: 1234.57}, tags: [1, 0.3333]')
    expect(formatTrigger('{}')).toBe('—')
    expect(formatTrigger('')).toBe('—')
    expect(formatTrigger(null)).toBe('—')
    expect(formatTrigger('neg_ret_1m >= 0.020223726151757644')).toBe('neg_ret_1m >= 0.02022')
  })
  it('times in UTC', () => {
    const now = Date.parse('2026-10-16T12:00:00Z')
    expect(ago('2026-10-16T11:59:30Z', now)).toBe('30 s ago')
    expect(ago('2026-10-16T11:00:00Z', now)).toBe('60 min ago')
    expect(ago('2026-10-15T12:00:00Z', now)).toBe('24.0 h ago')
    expect(ago('2026-10-10T12:00:00Z', now)).toBe('6 d ago')
    expect(dt('2026-10-16T09:05:07Z')).toBe('Oct 16 09:05')
    expect(dt('2026-10-16T09:05:07Z', true)).toBe('Oct 16 09:05:07')
    expect(hm('2026-10-16T09:05:07Z')).toBe('09:05')
  })
  it('addresses', () => {
    expect(shortAddr('So11111111111111111111111111111111111111112')).toBe('So1111…1112')
  })
})

describe('helpers', () => {
  it('topic keys ignore param order', () => {
    expect(topicKey('t', { b: 1, a: 'x' })).toBe(topicKey('t', { a: 'x', b: 1 }))
    expect(topicKey('t', { a: 1 })).not.toBe(topicKey('t', { a: 2 }))
  })
  it('csv quotes what needs quoting and neutralizes formula prefixes', () => {
    expect(toCsv(['a', 'b'], [[1, 'x,y'], [null, 'say "hi"']])).toBe('a,b\r\n1,"x,y"\r\n,"say ""hi"""')
    expect(toCsv(['x'], [['=SUM(A1)'], ['+cmd'], ['-cmd'], ['@foo'], [-1.25]])).toBe("x\r\n'=SUM(A1)\r\n'+cmd\r\n'-cmd\r\n'@foo\r\n-1.25")
  })
  it('safeHref permits only explicit http(s) URLs without control chars', () => {
    expect(safeHref('https://solscan.io/tx/abc')).toBe('https://solscan.io/tx/abc')
    expect(safeHref('http://127.0.0.1:8501/x')).toBe('http://127.0.0.1:8501/x')
    expect(safeHref('javascript:alert(1)')).toBeNull()
    expect(safeHref('data:text/html,hi')).toBeNull()
    expect(safeHref('//evil.example/x')).toBeNull()
    expect(safeHref('https://ok.example/\nfoo')).toBeNull()
  })
  it('StatusStrip rowFor follows the active chain on /model (MED-27c)', () => {
    expect(rowFor('/model', 'sol')).toBe('sol')
    expect(rowFor('/model', 'rh')).toBe('rh')
    expect(rowFor('/model', 'ely')).toBe('ely')
    expect(rowFor('/trades', 'rh')).toBe('rh')
    expect(rowFor('/', 'ely')).toBe('ely')
    expect(rowFor('/data', 'rh')).toBe('sol')
    expect(rowFor('/perps', 'sol')).toBe('hyperliquid')
    expect(rowFor('/spot', 'sol', 'rh')).toBe('spot_rh')
    expect(rowFor('/spot', 'sol', 'hl')).toBe('spot_hl')
  })
  it('brain normalise preserves hl fly name on version 1 payloads (MED-27b)', () => {
    const hl = normalise({ version: 1, fly: 'hl', geometry: { url: '/g', meta_url: '/m', sha: 'a', n: 42 } })
    expect(hl).toHaveLength(1)
    expect(hl[0].name).toBe('hl')
    expect(hl[0].n).toBe(42)
    const fallback = normalise({ version: 1 })
    expect(fallback[0].name).toBe('memecoin')
  })
})
