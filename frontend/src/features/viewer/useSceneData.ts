import { useEffect, useState } from 'react'
import {
  getInstances,
  getViewerCloud,
  listScenes,
  type BackendConfig,
  type InstanceInfo,
  type SceneSummary,
} from '../../api/client'
import { decodeViewerCloud, type ViewerCloud } from './viewerCloud'

interface LoadedScene extends ViewerCloud {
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
    const controller = new AbortController()
    const { signal } = controller
    setScene(null)
    setError(null)
    Promise.all([getViewerCloud(config, sceneId, signal), getInstances(config, sceneId, signal)])
      .then(([cloud, instances]) => {
        if (signal.aborted) return
        setScene({
          ...decodeViewerCloud(cloud),
          instances: new Map(instances.map((i) => [i.instance_id, i])),
        })
      })
      .catch((err) => !signal.aborted && setError(String(err)))
    return () => controller.abort()
  }, [config, sceneId])

  useEffect(() => () => scene?.geometry.dispose(), [scene])

  return { sceneSummary, scene, error, setError }
}
