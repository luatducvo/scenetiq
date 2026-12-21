import { PREVIEW_HEIGHT, PREVIEW_WIDTH, type PreviewSide, type PreviewStage } from './previewScenes'

interface Props {
  stage: PreviewStage
  input: string
  output: string
}

export function StepPreview({ stage, input, output }: Props) {
  const figure = (side: PreviewSide, caption: string) => (
    <figure className="step-preview-figure">
      <canvas
        data-stage={stage}
        data-side={side}
        width={PREVIEW_WIDTH}
        height={PREVIEW_HEIGHT}
        aria-hidden="true"
      />
      <figcaption>{caption}</figcaption>
    </figure>
  )
  return (
    <div className="step-preview">
      {figure('input', input)}
      <span className="step-preview-arrow" aria-label="becomes">
        →
      </span>
      {figure('output', output)}
    </div>
  )
}
