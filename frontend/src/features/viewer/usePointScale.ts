import { useState } from 'react'

export const POINT_SCALE_MIN = 0.25
export const POINT_SCALE_MAX = 4

const POINT_SCALE_KEY = 'scenetiq.pointScale'

function readPointScale(): number {
  try {
    const value = Number(window.localStorage.getItem(POINT_SCALE_KEY))
    return value >= POINT_SCALE_MIN && value <= POINT_SCALE_MAX ? value : 1
  } catch {
    return 1
  }
}

function writePointScale(value: number): void {
  try {
    window.localStorage.setItem(POINT_SCALE_KEY, String(value))
  } catch {
    return
  }
}

export function usePointScale(): [number, (value: number) => void] {
  const [pointScale, setPointScale] = useState(readPointScale)

  function change(value: number) {
    setPointScale(value)
    writePointScale(value)
  }

  return [pointScale, change]
}
