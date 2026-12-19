import type { InstanceInfo } from '../../api/client'

export function nameAtPoint(
  pointIndex: number,
  instanceIds: Int32Array,
  instances: Map<number, InstanceInfo>,
  shown: Set<number> | null,
): string | null {
  const instanceId = instanceIds[pointIndex]
  if (instanceId === undefined || instanceId < 0) return null
  if (shown && !shown.has(instanceId)) return null
  return instances.get(instanceId)?.name ?? null
}
