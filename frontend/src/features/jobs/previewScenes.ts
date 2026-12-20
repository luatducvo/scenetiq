import * as THREE from 'three'
import { createSampleRoom, SAMPLE_INSTANCES, type SampleRoom, type SampleView } from './sampleRoom'

export type PreviewStage =
  'reconstructing' | 'fusing' | 'aligning' | 'masking' | 'merging' | 'embedding' | 'captioning'

export type PreviewSide = 'input' | 'output'

export interface PreviewScene {
  scene: THREE.Scene
  camera: THREE.PerspectiveCamera
  animate: (seconds: number) => void
}

export const PREVIEW_WIDTH = 336
export const PREVIEW_HEIGHT = 224

const PHOTO_ASPECT = 4 / 3
const VECTOR_LENGTH = 9

function photoCard(texture: THREE.Texture, width: number): THREE.Group {
  const height = width / PHOTO_ASPECT
  const border = new THREE.Mesh(
    new THREE.PlaneGeometry(width + 0.08, height + 0.08),
    new THREE.MeshBasicMaterial({ color: '#8c9598' }),
  )
  border.position.z = -0.01
  const picture = new THREE.Mesh(
    new THREE.PlaneGeometry(width, height),
    new THREE.MeshBasicMaterial({ map: texture }),
  )
  return new THREE.Group().add(border, picture)
}

function photoFan(textures: THREE.Texture[]): THREE.Group {
  const fan = new THREE.Group()
  textures.forEach((texture, i) => {
    const card = photoCard(texture, 1.9)
    const offset = i - (textures.length - 1) / 2
    card.position.set(offset * 0.62, -offset * 0.28, i * 0.35)
    fan.add(card)
  })
  return fan
}

function photoGrid(textures: THREE.Texture[]): THREE.Group {
  const grid = new THREE.Group()
  textures.forEach((texture, i) => {
    const card = photoCard(texture, 1.85)
    card.position.set(i % 2 === 0 ? -1.02 : 1.02, i < 2 ? 0.78 : -0.78, 0)
    grid.add(card)
  })
  return grid
}

function frustum({ camera, depth }: SampleView): THREE.Group {
  const distance = 0.95
  const halfHeight = distance * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2))
  const halfWidth = halfHeight * camera.aspect
  const corners = [
    [-halfWidth, -halfHeight],
    [halfWidth, -halfHeight],
    [halfWidth, halfHeight],
    [-halfWidth, halfHeight],
  ].map(([x, y]) => new THREE.Vector3(x, y, -distance))
  const edges = corners.flatMap((corner, i) => [
    new THREE.Vector3(),
    corner,
    corner,
    corners[(i + 1) % corners.length],
  ])
  const lines = new THREE.LineSegments(
    new THREE.BufferGeometry().setFromPoints(edges),
    new THREE.LineBasicMaterial({ color: '#0b7366' }),
  )
  const picture = new THREE.Mesh(
    new THREE.PlaneGeometry(halfWidth * 2, halfHeight * 2),
    new THREE.MeshBasicMaterial({ map: depth, side: THREE.DoubleSide }),
  )
  picture.position.z = -distance
  const group = new THREE.Group().add(lines, picture)
  group.position.copy(camera.position)
  group.quaternion.copy(camera.quaternion)
  return group
}

function cloud({ points }: SampleRoom, coloring: 'photo' | 'instance'): THREE.Points {
  const colors = points.colors.slice()
  if (coloring === 'instance') {
    const palette = SAMPLE_INSTANCES.map((instance) => new THREE.Color(instance.color))
    const background = new THREE.Color('#cfd6d7')
    points.instances.forEach((instance, i) => {
      ;(palette[instance] ?? background).toArray(colors, i * 3)
    })
  }
  const geometry = new THREE.BufferGeometry()
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(points.positions, 3))
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3))
  return new THREE.Points(geometry, new THREE.PointsMaterial({ size: 0.16, vertexColors: true }))
}

function floorGrid(): THREE.GridHelper {
  const grid = new THREE.GridHelper(5.2, 8, '#8c9598', '#c9d0d2')
  grid.position.y = -0.08
  return grid
}

function upArrow(): THREE.ArrowHelper {
  return new THREE.ArrowHelper(
    new THREE.Vector3(0, 1, 0),
    new THREE.Vector3(2.3, 0, 2.3),
    2.2,
    '#0e9f8e',
    0.5,
    0.3,
  )
}

function featureVectors(): THREE.Group {
  const group = new THREE.Group()
  SAMPLE_INSTANCES.forEach((instance, row) => {
    for (let column = 0; column < VECTOR_LENGTH; column++) {
      const value = 0.15 + 0.85 * Math.abs(Math.sin((row + 1) * 12.9 + (column + 1) * 4.1))
      const bar = new THREE.Mesh(
        new THREE.BoxGeometry(0.34, value * 1.3, 0.34),
        new THREE.MeshLambertMaterial({ color: instance.color }),
      )
      bar.position.set(
        (column - (VECTOR_LENGTH - 1) / 2) * 0.46,
        (value * 1.3) / 2,
        (row - (SAMPLE_INSTANCES.length - 1) / 2) * 0.95,
      )
      group.add(bar)
    }
  })
  return group
}

function nameTag(text: string, color: string): THREE.Sprite {
  const canvas = document.createElement('canvas')
  canvas.width = 192
  canvas.height = 80
  const context = canvas.getContext('2d')
  if (context) {
    context.fillStyle = color
    context.beginPath()
    context.roundRect(0, 0, canvas.width, canvas.height, 24)
    context.fill()
    context.fillStyle = '#ffffff'
    context.font = '600 50px Inter, system-ui, sans-serif'
    context.textAlign = 'center'
    context.textBaseline = 'middle'
    context.fillText(text, canvas.width / 2, canvas.height / 2 + 3)
  }
  const map = new THREE.CanvasTexture(canvas)
  map.colorSpace = THREE.SRGBColorSpace
  const tag = new THREE.Sprite(new THREE.SpriteMaterial({ map, depthTest: false }))
  tag.scale.set(1.2, 0.5, 1)
  return tag
}

function nameTags(): THREE.Group {
  const tags = new THREE.Group()
  for (const { name, color, anchor } of SAMPLE_INSTANCES) {
    const tag = nameTag(name, color)
    tag.position.set(...anchor)
    tags.add(tag)
  }
  return tags
}

function previewOf(
  content: THREE.Object3D[],
  eye: [number, number, number],
  target: [number, number, number],
  sway: number,
): PreviewScene {
  const turntable = new THREE.Group().add(...content)
  const light = new THREE.DirectionalLight('#ffffff', 2)
  light.position.set(2, 5, 4)
  const scene = new THREE.Scene().add(turntable, light, new THREE.AmbientLight('#ffffff', 1.6))
  const camera = new THREE.PerspectiveCamera(35, PREVIEW_WIDTH / PREVIEW_HEIGHT, 0.1, 50)
  camera.position.set(...eye)
  camera.lookAt(...target)
  return {
    scene,
    camera,
    animate: (seconds) => {
      turntable.rotation.y = Math.sin(seconds * 0.7) * sway
    },
  }
}

const flat = (...content: THREE.Object3D[]) => previewOf(content, [0, 0, 5.2], [0, 0, 0], 0.22)
const room = (...content: THREE.Object3D[]) => previewOf(content, [4.6, 4, 5.6], [0, 0.75, 0], 0.3)
const wide = (...content: THREE.Object3D[]) =>
  previewOf(content, [6.2, 5.6, 7.4], [0.7, 0.8, 0.9], 0.2)

export function createPreviewScenes(): Record<PreviewStage, Record<PreviewSide, PreviewScene>> {
  const sample = createSampleRoom()
  const { views, highlights } = sample
  const cameras = () => wide(...views.map(frustum), floorGrid())
  const tilted = cloud(sample, 'photo')
  tilted.rotation.set(0.22, 0, 0.32)

  return {
    reconstructing: { input: flat(photoFan(views.map((view) => view.photo))), output: cameras() },
    fusing: { input: cameras(), output: room(cloud(sample, 'photo')) },
    aligning: {
      input: wide(tilted, floorGrid()),
      output: wide(cloud(sample, 'photo'), floorGrid(), upArrow()),
    },
    masking: {
      input: flat(photoCard(views[0].photo, 3.7)),
      output: flat(photoCard(views[0].masks, 3.7)),
    },
    merging: {
      input: flat(photoFan(views.map((view) => view.masks))),
      output: room(cloud(sample, 'instance')),
    },
    embedding: {
      input: flat(photoGrid(highlights)),
      output: previewOf([featureVectors()], [2.6, 4.4, 6], [0, 0.3, 0], 0.25),
    },
    captioning: {
      input: flat(photoGrid(highlights)),
      output: room(cloud(sample, 'instance'), nameTags()),
    },
  }
}

export function disposePreviewScene({ scene }: PreviewScene): void {
  scene.traverse((object) => {
    if (!(
      object instanceof THREE.Mesh ||
      object instanceof THREE.Points ||
      object instanceof THREE.LineSegments ||
      object instanceof THREE.Line ||
      object instanceof THREE.Sprite
    ))
      return
    object.geometry.dispose()
    const { material } = object
    for (const item of Array.isArray(material) ? material : [material]) {
      if ('map' in item && item.map instanceof THREE.Texture) item.map.dispose()
      item.dispose()
    }
  })
}
