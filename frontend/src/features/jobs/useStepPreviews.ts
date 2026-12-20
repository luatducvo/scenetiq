import { useEffect, useState, type RefObject } from 'react'
import * as THREE from 'three'
import {
  createPreviewScenes,
  disposePreviewScene,
  PREVIEW_HEIGHT,
  PREVIEW_WIDTH,
  type PreviewScene,
  type PreviewSide,
  type PreviewStage,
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

export function useStepPreviews(container: RefObject<HTMLElement | null>): boolean {
  const [supported, setSupported] = useState(true)

  useEffect(() => {
    const renderer = createRenderer()
    if (!renderer) {
      setSupported(false)
      return
    }
    const scenes = createPreviewScenes()
    const targets: { context: CanvasRenderingContext2D; preview: PreviewScene }[] = []
    container.current?.querySelectorAll<HTMLCanvasElement>('canvas[data-stage]').forEach((el) => {
      const context = el.getContext('2d')
      const preview = scenes[el.dataset.stage as PreviewStage][el.dataset.side as PreviewSide]
      if (context) targets.push({ context, preview })
    })

    function draw(seconds: number, everything: boolean) {
      if (!renderer) return
      for (const { context, preview } of targets) {
        if (!everything && !isOnScreen(context.canvas)) continue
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
  }, [container])

  return supported
}
