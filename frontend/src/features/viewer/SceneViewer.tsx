import { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import type { BackendConfig } from '../../api/client'
import { DisplayOptions } from './DisplayOptions'
import { heatmapGradient, highlightColors, namesColors } from './highlight'
import { nameAtPoint } from './hover'
import { PointCloudCanvas, type PointHit } from './PointCloudCanvas'
import { SearchPanel } from './SearchPanel'
import { usePointScale } from './usePointScale'
import { useSceneData } from './useSceneData'
import { useSceneQuery } from './useSceneQuery'
import markSvg from '../../assets/icons/mark.svg'
import iconArrowLeftSvg from '../../assets/icons/icon-arrow-left.svg'
import iconSlidersSvg from '../../assets/icons/icon-sliders.svg'
import iconResetSvg from '../../assets/icons/icon-reset.svg'
import iconMaximizeSvg from '../../assets/icons/icon-maximize.svg'

interface Props {
  config: BackendConfig
  sceneId: string
  onBack: () => void
}

interface HoverMode {
  shown: Set<number> | null
}

const HEATMAP_GRADIENT = heatmapGradient()

export function SceneViewer({ config, sceneId, onBack }: Props) {
  const viewerRef = useRef<HTMLDivElement>(null)
  const cameraRef = useRef<THREE.Camera | null>(null)
  const { sceneSummary, scene, error, setError } = useSceneData(config, sceneId)
  const query = useSceneQuery(config, sceneId, cameraRef)
  const { result } = query
  const [pointScale, setPointScale] = usePointScale()
  const [fullscreen, setFullscreen] = useState(false)
  const [showNames, setShowNames] = useState(false)
  const [resetCount, setResetCount] = useState(0)
  const [showDisplayOptions, setShowDisplayOptions] = useState(false)
  const [hovered, setHovered] = useState<{ hit: PointHit; mode: HoverMode } | null>(null)

  useEffect(() => setShowNames(false), [config, sceneId])

  useEffect(() => {
    if (result) setShowNames(false)
  }, [result])

  useEffect(() => {
    const sync = () => setFullscreen(document.fullscreenElement !== null)
    document.addEventListener('fullscreenchange', sync)
    return () => document.removeEventListener('fullscreenchange', sync)
  }, [])

  useEffect(() => {
    if (!scene) return
    const colors = showNames
      ? namesColors(scene.instanceIds)
      : highlightColors(scene.baseColors, scene.instanceIds, result?.matches ?? [])
    scene.geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3))
  }, [scene, result, showNames])

  const hoverable = useMemo<HoverMode | undefined>(() => {
    if (showNames) return { shown: null }
    return result ? { shown: new Set(result.matches.map((m) => m.instance_id)) } : undefined
  }, [result, showNames])

  const hoverName =
    scene && hovered && hoverable && hovered.mode === hoverable
      ? nameAtPoint(hovered.hit.index, scene.instanceIds, scene.instances, hoverable.shown)
      : null

  function resetScene() {
    query.clear()
    setShowNames(false)
    setHovered(null)
    setResetCount((count) => count + 1)
  }

  function toggleFullscreen() {
    const change = fullscreen ? document.exitFullscreen() : viewerRef.current?.requestFullscreen()
    change?.catch((err) => setError(String(err)))
  }

  return (
    <div className="scene-viewer-root" ref={viewerRef}>
      {scene && (
        <div className="viewer-canvas-wrap">
          <PointCloudCanvas
            geometry={scene.geometry}
            pointScale={pointScale}
            cameraRef={cameraRef}
            resetCount={resetCount}
            onPointHover={hoverable && ((hit) => setHovered(hit ? { hit, mode: hoverable } : null))}
          />
        </div>
      )}

      {hoverName && hovered && (
        <div className="hover-name-tag" style={{ left: hovered.hit.x, top: hovered.hit.y }}>
          {hoverName}
        </div>
      )}

      <div className="viewer-ui-overlay">
        <div className="scene-chip" onClick={onBack} role="button" tabIndex={0}>
          <div className="scene-chip-brand">
            <img src={markSvg} alt="SceneTIQ" width={28} height={28} />
          </div>
          <div className="scene-chip-divider" />
          <div className="scene-chip-back-icon">
            <img src={iconArrowLeftSvg} alt="" width={18} height={18} />
          </div>
          <div className="scene-chip-text">
            <span className="scene-chip-title">{sceneSummary?.name || 'Scene'}</span>
            <span className="scene-chip-objects">
              {sceneSummary?.instance_count != null
                ? `${sceneSummary.instance_count} objects`
                : `${scene?.instances.size ?? 0} objects`}
            </span>
          </div>
        </div>

        <SearchPanel query={query} ready={scene !== null} />

        <div className="viewer-tools">
          <button
            type="button"
            className="tool-icon-btn"
            onClick={resetScene}
            disabled={!scene}
            title="Reset scene"
            aria-label="Reset scene"
          >
            <img src={iconResetSvg} alt="" width={20} height={20} />
          </button>
          <button
            type="button"
            className={`tool-icon-btn ${showDisplayOptions ? 'tool-btn-active' : ''}`}
            onClick={() => setShowDisplayOptions(!showDisplayOptions)}
            title="Display options"
          >
            <img src={iconSlidersSvg} alt="" width={20} height={20} />
          </button>
          {document.fullscreenEnabled && (
            <button
              type="button"
              className="tool-icon-btn"
              onClick={toggleFullscreen}
              title={fullscreen ? 'Exit fullscreen' : 'Fullscreen'}
            >
              <img src={iconMaximizeSvg} alt="" width={20} height={20} />
            </button>
          )}
        </div>

        {showDisplayOptions && (
          <DisplayOptions
            pointScale={pointScale}
            onPointScaleChange={setPointScale}
            showNames={showNames}
            namesDisabled={!scene}
            onShowNamesChange={setShowNames}
          />
        )}

        {result && result.matches.length > 0 && !showNames && (
          <div className="heatmap-legend" aria-label="Match colours, best to lower">
            <span className="heatmap-legend-text">Best</span>
            <span className="heatmap-legend-bar" style={{ background: HEATMAP_GRADIENT }} />
            <span className="heatmap-legend-text">Lower</span>
          </div>
        )}

        <div className="controls-hint">
          <span>Drag to turn</span>
          <span>·</span>
          <span>Scroll to zoom</span>
          <span>·</span>
          <span>Right-drag to move</span>
        </div>

        {error && <div className="viewer-error-banner">{error}</div>}
        {query.error && <div className="viewer-error-banner">{query.error}</div>}
        {!scene && !error && (
          <div className="viewer-loading-overlay">
            <span className="muted">Loading reconstruction…</span>
          </div>
        )}
      </div>
    </div>
  )
}
