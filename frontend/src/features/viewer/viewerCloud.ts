import * as THREE from 'three'

export interface ViewerCloud {
  geometry: THREE.BufferGeometry
  baseColors: Float32Array
  instanceIds: Int32Array
}

const HEADER_BYTES = 20

const LINEAR_COLOR = Float32Array.from(
  { length: 256 },
  (_, value) => new THREE.Color().setRGB(value / 255, 0, 0, THREE.SRGBColorSpace).r,
)

export function decodeViewerCloud(buffer: ArrayBuffer): ViewerCloud {
  const header = new DataView(buffer)
  const count = header.getUint32(0, true)
  const step = header.getFloat32(16, true)
  const instanceIds = new Int32Array(buffer, HEADER_BYTES, count)
  const planes = new Uint8Array(buffer, HEADER_BYTES + 4 * count, 9 * count)
  const positions = new Float32Array(3 * count)
  const baseColors = new Float32Array(3 * count)
  for (let axis = 0; axis < 3; axis++) {
    const origin = header.getFloat32(4 + 4 * axis, true)
    const high = axis * count
    const low = high + 3 * count
    const tint = low + 3 * count
    let cell = 0
    let color = 0
    for (let p = 0; p < count; p++) {
      cell = (cell + planes[high + p] * 256 + planes[low + p]) & 0xffff
      color = (color + planes[tint + p]) & 0xff
      positions[3 * p + axis] = origin + cell * step
      baseColors[3 * p + axis] = LINEAR_COLOR[color]
    }
  }
  const geometry = new THREE.BufferGeometry()
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3))
  geometry.setAttribute('color', new THREE.BufferAttribute(baseColors, 3))
  return { geometry, baseColors, instanceIds }
}
