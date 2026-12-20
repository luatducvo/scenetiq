import { OrbitControls } from '@react-three/drei'
import { Canvas, useThree, type ThreeEvent } from '@react-three/fiber'
import { useEffect, useMemo, useRef, type MutableRefObject, type ReactNode } from 'react'
import * as THREE from 'three'

export interface PointHit {
  index: number
  x: number
  y: number
}

interface Props {
  geometry: THREE.BufferGeometry
  pointScale?: number
  onPointHover?: (hit: PointHit | null) => void
  cameraRef?: MutableRefObject<THREE.Camera | null>
  resetCount?: number
  children?: ReactNode
}

const TAP_SLOP_PX = 6

function PointPickRadius({ radius }: { radius: number }) {
  const raycaster = useThree((s) => s.raycaster)
  useEffect(() => {
    raycaster.params.Points = { ...raycaster.params.Points, threshold: radius }
  }, [raycaster, radius])
  return null
}

function CameraHandle({ handle }: { handle: MutableRefObject<THREE.Camera | null> }) {
  const camera = useThree((s) => s.camera)
  useEffect(() => {
    handle.current = camera
    return () => {
      handle.current = null
    }
  }, [camera, handle])
  return null
}

interface Controls {
  target: THREE.Vector3
  enableDamping: boolean
  update: () => void
}

interface HomeViewProps {
  position: THREE.Vector3
  target: THREE.Vector3
  resetCount: number
}

function HomeView({ position, target, resetCount }: HomeViewProps) {
  const get = useThree((s) => s.get)
  useEffect(() => {
    if (resetCount === 0) return
    const { camera, controls } = get()
    if (!controls) return
    const orbit = controls as unknown as Controls
    const { enableDamping } = orbit
    orbit.enableDamping = false
    orbit.update()
    camera.position.copy(position)
    orbit.target.copy(target)
    orbit.update()
    orbit.enableDamping = enableDamping
  }, [get, position, target, resetCount])
  return null
}

export function PointCloudCanvas({
  geometry,
  pointScale = 1,
  onPointHover,
  cameraRef,
  resetCount = 0,
  children,
}: Props) {
  const { center, home, radius } = useMemo(() => {
    geometry.computeBoundingSphere()
    const sphere = geometry.boundingSphere ?? new THREE.Sphere(new THREE.Vector3(), 1)
    const center = sphere.center.clone()
    const radius = Math.max(sphere.radius, 0.1)
    const home = new THREE.Vector3(center.x, center.y - radius * 1.6, center.z - radius * 1.2)
    return { center, home, radius }
  }, [geometry])

  const pointSize = Math.max(radius / 400, 0.004) * pointScale
  const lastPointerType = useRef<string>('mouse')

  const hitOf = (e: ThreeEvent<MouseEvent | PointerEvent>): PointHit | null =>
    e.index === undefined
      ? null
      : { index: e.index, x: e.nativeEvent.clientX, y: e.nativeEvent.clientY }

  const pickHandlers = onPointHover && {
    onPointerDown: (e: ThreeEvent<PointerEvent>) => {
      lastPointerType.current = e.nativeEvent.pointerType
    },
    onPointerMove: (e: ThreeEvent<PointerEvent>) => {
      e.stopPropagation()
      if (e.nativeEvent.pointerType !== 'touch') onPointHover(hitOf(e))
    },
    onPointerOut: (e: ThreeEvent<PointerEvent>) => {
      if (e.nativeEvent.pointerType !== 'touch') onPointHover(null)
    },
    onClick: (e: ThreeEvent<MouseEvent>) => {
      e.stopPropagation()
      if (lastPointerType.current === 'touch' && e.delta <= TAP_SLOP_PX) onPointHover(hitOf(e))
    },
  }

  return (
    <Canvas
      camera={{
        position: home.toArray(),
        up: [0, -1, 0],
        near: radius / 1000,
        far: radius * 20,
      }}
      onPointerMissed={onPointHover && (() => onPointHover(null))}
    >
      <color attach="background" args={['#ffffff']} />
      <PointPickRadius radius={pointSize / 2} />
      {cameraRef && <CameraHandle handle={cameraRef} />}
      <points geometry={geometry} {...pickHandlers}>
        <pointsMaterial size={pointSize} vertexColors sizeAttenuation />
      </points>
      <HomeView position={home} target={center} resetCount={resetCount} />
      {children}
      <OrbitControls target={center} makeDefault />
    </Canvas>
  )
}
