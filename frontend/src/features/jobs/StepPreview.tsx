import { useEffect, useRef } from 'react'
import type { Stage } from '../../api/client'
import { PREVIEW_HEIGHT, PREVIEW_WIDTH, type PreviewSide } from './previewScenes'
import type { RegisterPreview } from './useStepPreviews'

interface Props {
  stage: Stage
  input: string
  output: string
  register: RegisterPreview
}

interface CanvasProps {
  stage: Stage
  side: PreviewSide
  caption: string
  register: RegisterPreview
}

function PreviewFigure({ stage, side, caption, register }: CanvasProps) {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    if (!canvas.current) return
    return register(canvas.current, stage, side)
  }, [register, stage, side])
  return (
    <figure className="step-preview-figure">
      <canvas ref={canvas} width={PREVIEW_WIDTH} height={PREVIEW_HEIGHT} aria-hidden="true" />
      <figcaption>{caption}</figcaption>
    </figure>
  )
}

export function StepPreview({ stage, input, output, register }: Props) {
  return (
    <div className="step-preview">
      <PreviewFigure stage={stage} side="input" caption={input} register={register} />
      <span className="step-preview-arrow" aria-label="becomes">
        →
      </span>
      <PreviewFigure stage={stage} side="output" caption={output} register={register} />
    </div>
  )
}
