import * as THREE from 'three'

type Vec3 = [number, number, number]

interface Box {
  min: Vec3
  max: Vec3
  color: string
  instance: number
}

export interface SampleView {
  camera: THREE.PerspectiveCamera
  photo: THREE.DataTexture
  depth: THREE.DataTexture
  masks: THREE.DataTexture
}

export interface SamplePoints {
  positions: number[]
  colors: number[]
  instances: number[]
}

export interface SampleInstance {
  name: string
  color: string
  anchor: Vec3
}

export interface SampleRoom {
  views: SampleView[]
  points: SamplePoints
  highlights: THREE.DataTexture[]
}

export const SAMPLE_INSTANCES: SampleInstance[] = [
  { name: 'Sofa', color: '#2e86ab', anchor: [-1.6, 1.25, -0.2] },
  { name: 'Table', color: '#76b041', anchor: [-0.3, 0.15, 1] },
  { name: 'Chair', color: '#e4572e', anchor: [1.3, 1.45, 0.05] },
  { name: 'Lamp', color: '#a05cc8', anchor: [1.39, 2.1, -1.5] },
]

const BACKGROUND = -1
const WIDTH = 96
const HEIGHT = 72
const POINT_STRIDE = 2
const MAX_DEPTH = 6.5
const EMPTY = new THREE.Color('#eef1f1')

const CAMERA_POSITIONS: Vec3[] = [
  [2.7, 1.8, 2.7],
  [0.2, 1.7, 3.6],
  [3.5, 1.6, 0.6],
  [-1.2, 1.9, 3.2],
]

function legs(min: Vec3, max: Vec3, color: string, instance: number): Box[] {
  const size = 0.07
  return [min[0], max[0] - size].flatMap((x) =>
    [min[2], max[2] - size].map((z): Box => ({
      min: [x, min[1], z],
      max: [x + size, max[1], z + size],
      color,
      instance,
    })),
  )
}

const BOXES: Box[] = [
  { min: [-2, -0.05, -2], max: [2, 0, 2], color: '#d8c7ae', instance: BACKGROUND },
  { min: [-2, 0, -2.05], max: [2, 2.2, -2], color: '#e2ded4', instance: BACKGROUND },
  { min: [-2.05, 0, -2], max: [-2, 2.2, 2], color: '#d3cfc4', instance: BACKGROUND },
  { min: [-1.95, 0, -1.2], max: [-1.1, 0.42, 0.8], color: '#4f7cac', instance: 0 },
  { min: [-1.95, 0.42, -1.2], max: [-1.65, 0.9, 0.8], color: '#4f7cac', instance: 0 },
  { min: [-0.6, 0.44, -0.4], max: [0.6, 0.52, 0.4], color: '#a8703f', instance: 1 },
  ...legs([-0.6, 0, -0.4], [0.6, 0.44, 0.4], '#a8703f', 1),
  { min: [0.95, 0.44, -0.2], max: [1.45, 0.52, 0.3], color: '#c8553d', instance: 2 },
  { min: [0.95, 0.52, -0.2], max: [1.45, 1.05, -0.13], color: '#c8553d', instance: 2 },
  ...legs([0.95, 0, -0.2], [1.45, 0.44, 0.3], '#c8553d', 2),
  { min: [1.35, 0, -1.54], max: [1.43, 1.3, -1.46], color: '#8a6a2a', instance: 3 },
  { min: [1.14, 1.3, -1.75], max: [1.64, 1.72, -1.25], color: '#e0a93b', instance: 3 },
]

const FACE_SHADE: Vec3 = [0.82, 1, 0.92]

interface Hit {
  distance: number
  axis: number
  box: Box
}

function hitBox(origin: Vec3, direction: Vec3, box: Box): Hit | null {
  let near = -Infinity
  let far = Infinity
  let axis = 0
  for (let i = 0; i < 3; i++) {
    const a = (box.min[i] - origin[i]) / direction[i]
    const b = (box.max[i] - origin[i]) / direction[i]
    if (Math.min(a, b) > near) {
      near = Math.min(a, b)
      axis = i
    }
    far = Math.min(far, Math.max(a, b))
  }
  return near > 0 && near <= far ? { distance: near, axis, box } : null
}

function nearestHit(origin: Vec3, direction: Vec3): Hit | null {
  let nearest: Hit | null = null
  for (const box of BOXES) {
    const hit = hitBox(origin, direction, box)
    if (hit && (!nearest || hit.distance < nearest.distance)) nearest = hit
  }
  return nearest
}

class Picture {
  private readonly data = new Uint8Array(WIDTH * HEIGHT * 4)

  set(pixel: number, color: THREE.Color): void {
    const hex = color.getHex()
    this.data.set([hex >> 16, (hex >> 8) & 255, hex & 255, 255], pixel * 4)
  }

  closeUp(camera: THREE.Camera, box: THREE.Box3): THREE.DataTexture {
    const { min, max } = box
    const bounds = new THREE.Box2()
    for (const x of [min.x, max.x])
      for (const y of [min.y, max.y])
        for (const z of [min.z, max.z]) {
          const corner = new THREE.Vector3(x, y, z).project(camera)
          bounds.expandByPoint(new THREE.Vector2((corner.x + 1) / 2, (corner.y + 1) / 2))
        }
    const size = bounds.getSize(new THREE.Vector2())
    const extent = Math.min(1, Math.max(size.x, size.y) * 1.15)
    const center = bounds.getCenter(new THREE.Vector2())
    const texture = this.texture()
    texture.repeat.setScalar(extent)
    texture.offset.set(
      THREE.MathUtils.clamp(center.x - extent / 2, 0, 1 - extent),
      THREE.MathUtils.clamp(center.y - extent / 2, 0, 1 - extent),
    )
    return texture
  }

  texture(): THREE.DataTexture {
    const texture = new THREE.DataTexture(this.data, WIDTH, HEIGHT)
    texture.colorSpace = THREE.SRGBColorSpace
    texture.magFilter = THREE.LinearFilter
    texture.minFilter = THREE.LinearFilter
    texture.needsUpdate = true
    return texture
  }
}

function sampleCamera(position: Vec3): THREE.PerspectiveCamera {
  const camera = new THREE.PerspectiveCamera(58, WIDTH / HEIGHT, 0.1, 20)
  camera.position.set(...position)
  camera.lookAt(-0.1, 0.65, -0.3)
  camera.updateMatrixWorld()
  return camera
}

function instanceBounds(instance: number): THREE.Box3 {
  const bounds = new THREE.Box3()
  for (const box of BOXES) {
    if (box.instance !== instance) continue
    bounds.expandByPoint(new THREE.Vector3(...box.min))
    bounds.expandByPoint(new THREE.Vector3(...box.max))
  }
  return bounds
}

export function createSampleRoom(): SampleRoom {
  const points: SamplePoints = { positions: [], colors: [], instances: [] }
  const highlights = SAMPLE_INSTANCES.map(() => new Picture())
  const maskColors = SAMPLE_INSTANCES.map((instance) => new THREE.Color(instance.color))
  const faded = new THREE.Color('#f5f7f7')

  const views = CAMERA_POSITIONS.map((position, viewIndex): SampleView => {
    const camera = sampleCamera(position)
    const photo = new Picture()
    const depth = new Picture()
    const masks = new Picture()

    for (let pixel = 0; pixel < WIDTH * HEIGHT; pixel++) {
      const column = pixel % WIDTH
      const row = Math.floor(pixel / WIDTH)
      const ray = new THREE.Vector3(
        ((column + 0.5) / WIDTH) * 2 - 1,
        ((row + 0.5) / HEIGHT) * 2 - 1,
        0.5,
      )
        .unproject(camera)
        .sub(camera.position)
        .normalize()
      const hit = nearestHit(position, ray.toArray())
      const color = hit
        ? new THREE.Color(hit.box.color).multiplyScalar(FACE_SHADE[hit.axis])
        : EMPTY
      const instance = hit?.box.instance ?? BACKGROUND

      photo.set(pixel, color)
      const closeness = hit ? Math.max(0, 1 - hit.distance / MAX_DEPTH) : 0
      depth.set(pixel, new THREE.Color().setHSL(0.68 - closeness * 0.68, 0.75, 0.5))
      masks.set(
        pixel,
        instance === BACKGROUND
          ? color.clone().lerp(faded, 0.6)
          : maskColors[(instance + viewIndex) % maskColors.length],
      )
      if (viewIndex === 0) {
        highlights.forEach((picture, i) =>
          picture.set(pixel, i === instance ? color : color.clone().lerp(faded, 0.65)),
        )
      }
      if (hit && (row + column) % POINT_STRIDE === 0) {
        const point = ray.multiplyScalar(hit.distance).add(camera.position)
        points.positions.push(point.x, point.y, point.z)
        points.colors.push(color.r, color.g, color.b)
        points.instances.push(instance)
      }
    }

    return { camera, photo: photo.texture(), depth: depth.texture(), masks: masks.texture() }
  })

  return {
    views,
    points,
    highlights: highlights.map((picture, i) => picture.closeUp(views[0].camera, instanceBounds(i))),
  }
}
