import { type ClassValue, clsx } from 'clsx'
import { twMerge } from 'tailwind-merge'

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

export const SR = 16000

export function samplesToTime(s: number): string {
  const t = s / SR
  const m = Math.floor(t / 60)
  const sec = t - m * 60
  return m > 0 ? `${m}:${sec.toFixed(2).padStart(5, '0')}` : `${sec.toFixed(2)}s`
}

export function fmtProb(p: number | null | undefined): string {
  return p === null || p === undefined ? '—' : p.toFixed(3)
}
