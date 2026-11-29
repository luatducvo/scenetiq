import * as THREE from 'three'
import type { MatchInfo } from './api'

const COOLEST_HUE = 0.66

export function heatmapColor(position: number): [number, number, number] {
  const t = Math.min(1, Math.max(0, position))
  const color = new THREE.Color().setHSL((1 - t) * COOLEST_HUE, 1, 0.5, THREE.SRGBColorSpace)
  return [color.r, color.g, color.b]
}

export function heatmapGradient(): string {
  const stops = [0, 0.25, 0.5, 0.75, 1].map((s) =>
    new THREE.Color()
      .setHSL(s * COOLEST_HUE, 1, 0.5, THREE.SRGBColorSpace)
      .getStyle(THREE.SRGBColorSpace),
  )
  return `linear-gradient(to right, ${stops.join(', ')})`
}

export function heatmapPositions(matches: MatchInfo[]): number[] {
  return matches.map((m) => Math.min(1, Math.max(0, m.score)))
}

const HUE_STEP = 0.618034
const INSTANCE_LIGHTNESS = [0.5, 0.65, 0.38]
const INSTANCE_SATURATION = 0.85
const NO_INSTANCE_LIGHTNESS = 0.3

export function instanceColor(instanceId: number): [number, number, number] {
  const color = new THREE.Color()
  if (instanceId < 0) {
    color.setHSL(0, 0, NO_INSTANCE_LIGHTNESS, THREE.SRGBColorSpace)
  } else {
    const hue = (instanceId * HUE_STEP) % 1
    const lightness = INSTANCE_LIGHTNESS[instanceId % INSTANCE_LIGHTNESS.length]
    color.setHSL(hue, INSTANCE_SATURATION, lightness, THREE.SRGBColorSpace)
  }
  return [color.r, color.g, color.b]
}

const UNNAMED_COLOR: [number, number, number] = [0, 0, 0]

export function namesColors(instanceIds: Int32Array, named: Set<number>): Float32Array {
  const out = new Float32Array(instanceIds.length * 3)
  const cache = new Map<number, [number, number, number]>()
  for (let p = 0; p < instanceIds.length; p++) {
    const id = instanceIds[p]
    let color = cache.get(id)
    if (!color) {
      color = id >= 0 && !named.has(id) ? UNNAMED_COLOR : instanceColor(id)
      cache.set(id, color)
    }
    out[3 * p] = color[0]
    out[3 * p + 1] = color[1]
    out[3 * p + 2] = color[2]
  }
  return out
}

export function highlightColors(
  base: Float32Array,
  instanceIds: Int32Array,
  matches: MatchInfo[],
): Float32Array {
  if (matches.length === 0) return base.slice()
  const positions = heatmapPositions(matches)
  const colorOf = new Map(matches.map((m, i) => [m.instance_id, heatmapColor(positions[i])]))
  const out = base.slice()
  for (let p = 0; p < instanceIds.length; p++) {
    const color = colorOf.get(instanceIds[p])
    if (color === undefined) continue
    const [r, g, b] = color
    out[3 * p] = r
    out[3 * p + 1] = g
    out[3 * p + 2] = b
  }
  return out
}
