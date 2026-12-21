import { useCallback, useEffect, useRef, useState } from 'react'
import type { Stage } from '../../api/client'
import * as THREE from 'three'
import {
  createPreviewScenes,
  disposePreviewScene,
  PREVIEW_HEIGHT,
  PREVIEW_WIDTH,
  type PreviewScene,
  type PreviewSide,
} from './previewScenes'

const FRAME_INTERVAL_MS = 1000 / 30

function createRenderer(): THREE.WebGLRenderer | null {
  try {
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true })
    renderer.setSize(PREVIEW_WIDTH, PREVIEW_HEIGHT, false)
    return renderer
  } catch {
    return null
  }
}

function isOnScreen(element: Element): boolean {
  const { top, bottom } = element.getBoundingClientRect()
  return bottom > 0 && top < window.innerHeight
}

export type RegisterPreview = (
  canvas: HTMLCanvasElement,
  stage: Stage,
  side: PreviewSide,
) => () => void

interface PreviewTarget {
  stage: Stage
  side: PreviewSide
}

export function useStepPreviews(): { supported: boolean; register: RegisterPreview } {
  const [supported, setSupported] = useState(true)
  const canvases = useRef(new Map<HTMLCanvasElement, PreviewTarget>())

  const register = useCallback<RegisterPreview>((canvas, stage, side) => {
    canvases.current.set(canvas, { stage, side })
    return () => {
      canvases.current.delete(canvas)
    }
  }, [])

  useEffect(() => {
    const renderer = createRenderer()
    if (!renderer) {
      setSupported(false)
      return
    }
    const scenes = createPreviewScenes()
    const shown = canvases.current

    function draw(seconds: number, everything: boolean) {
      if (!renderer) return
      for (const [canvas, { stage, side }] of shown) {
        const context = canvas.getContext('2d')
        if (!context || (!everything && !isOnScreen(canvas))) continue
        const preview: PreviewScene = scenes[stage][side]
        preview.animate(seconds)
        renderer.render(preview.scene, preview.camera)
        context.globalCompositeOperation = 'copy'
        context.drawImage(renderer.domElement, 0, 0)
      }
    }

    let frame = 0
    let lastDraw = 0
    function loop(now: number) {
      frame = window.requestAnimationFrame(loop)
      if (now - lastDraw < FRAME_INTERVAL_MS) return
      lastDraw = now
      draw(now / 1000, false)
    }

    draw(0, true)
    if (!window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      frame = window.requestAnimationFrame(loop)
    }

    return () => {
      window.cancelAnimationFrame(frame)
      Object.values(scenes).forEach(({ input, output }) => {
        disposePreviewScene(input)
        disposePreviewScene(output)
      })
      renderer.dispose()
      renderer.forceContextLoss()
    }
  }, [])

  return { supported, register }
}
