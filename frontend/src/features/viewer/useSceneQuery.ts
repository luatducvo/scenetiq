import { useEffect, useRef, useState, type RefObject } from 'react'
import * as THREE from 'three'
import {
  queryScene,
  type BackendConfig,
  type QueryResult,
  type QueryViewer,
} from '../../api/client'

function viewerOf(camera: THREE.Camera | null): QueryViewer | undefined {
  if (!camera) return undefined
  const { x, y, z } = camera.getWorldPosition(new THREE.Vector3())
  const forward = camera.getWorldDirection(new THREE.Vector3())
  return { position: [x, y, z], forward: [forward.x, forward.y, forward.z] }
}

export function useSceneQuery(
  config: BackendConfig,
  sceneId: string,
  cameraRef: RefObject<THREE.Camera | null>,
) {
  const [text, setText] = useState('')
  const [result, setResult] = useState<QueryResult | null>(null)
  const [querying, setQuerying] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const latestQuery = useRef(0)

  useEffect(() => setResult(null), [config, sceneId])

  async function run(query: string) {
    const id = ++latestQuery.current
    setQuerying(true)
    setError(null)
    try {
      const answer = await queryScene(config, sceneId, query, viewerOf(cameraRef.current))
      if (id !== latestQuery.current) return
      setResult(answer)
    } catch (err) {
      if (id === latestQuery.current) setError(String(err))
    } finally {
      if (id === latestQuery.current) setQuerying(false)
    }
  }

  function clear() {
    latestQuery.current += 1
    setQuerying(false)
    setResult(null)
    setError(null)
    setText('')
  }

  return { text, setText, result, querying, error, run, clear }
}

export type SceneQuery = ReturnType<typeof useSceneQuery>
