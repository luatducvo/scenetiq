import { useEffect, useState } from 'react'
import * as THREE from 'three'
import { PLYLoader } from 'three/examples/jsm/loaders/PLYLoader.js'
import {
  getInstanceIds,
  getInstances,
  getPointCloud,
  listScenes,
  type BackendConfig,
  type InstanceInfo,
  type SceneSummary,
} from '../../api/client'

export interface LoadedScene {
  geometry: THREE.BufferGeometry
  baseColors: Float32Array
  instanceIds: Int32Array
  instances: Map<number, InstanceInfo>
}

export function useSceneData(config: BackendConfig, sceneId: string) {
  const [sceneSummary, setSceneSummary] = useState<SceneSummary | null>(null)
  const [scene, setScene] = useState<LoadedScene | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    listScenes(config)
      .then((all) => {
        const found = all.find((s) => s.scene_id === sceneId)
        if (found) setSceneSummary(found)
      })
      .catch(() => {})
  }, [config, sceneId])

  useEffect(() => {
    let cancelled = false
    setScene(null)
    setError(null)
    Promise.all([
      getPointCloud(config, sceneId),
      getInstanceIds(config, sceneId),
      getInstances(config, sceneId),
    ])
      .then(([ply, instanceIds, instances]) => {
        if (cancelled) return
        const geometry = new PLYLoader().parse(ply)
        const color = geometry.getAttribute('color') as THREE.BufferAttribute | undefined
        const count = geometry.getAttribute('position').count
        const baseColors = color
          ? new Float32Array(color.array as ArrayLike<number>)
          : new Float32Array(count * 3).fill(0.8)
        if (!color) geometry.setAttribute('color', new THREE.BufferAttribute(baseColors.slice(), 3))
        setScene({
          geometry,
          baseColors,
          instanceIds,
          instances: new Map(instances.map((i) => [i.instance_id, i])),
        })
      })
      .catch((err) => !cancelled && setError(String(err)))
    return () => {
      cancelled = true
    }
  }, [config, sceneId])

  useEffect(() => () => scene?.geometry.dispose(), [scene])

  return { sceneSummary, scene, error, setError }
}
