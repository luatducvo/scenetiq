import { useEffect, useRef, useState } from 'react'
import { cancelJob, getJob, type BackendConfig, type Job } from '../../api/client'
import { formatDuration, secondsBetween } from '../../shared/duration'
import { StepPreview } from './StepPreview'
import type { PreviewStage } from './previewScenes'
import { useStepPreviews } from './useStepPreviews'
import iconArrowLeftSvg from '../../assets/icons/icon-arrow-left.svg'
import iconCheckSvg from '../../assets/icons/icon-check.svg'
import iconLoaderSvg from '../../assets/icons/icon-loader.svg'
import iconAlertSvg from '../../assets/icons/icon-alert.svg'
import iconCloudSvg from '../../assets/icons/icon-cloud.svg'

interface Props {
  config: BackendConfig
  jobId: string
  onSucceeded: (sceneId: string) => void
  onBack: () => void
}

const TERMINAL = new Set(['succeeded', 'failed', 'cancelled'])

interface PipelineStep {
  stage: PreviewStage
  action: string
  input: string
  output: string
}

const PIPELINE_STEPS: PipelineStep[] = [
  {
    stage: 'reconstructing',
    action: 'tái tạo không gian 3D',
    input: 'Ảnh chụp',
    output: 'Vị trí camera và độ sâu',
  },
  {
    stage: 'fusing',
    action: 'tạo đám mây điểm 3D',
    input: 'Vị trí camera và độ sâu',
    output: 'Đám mây điểm 3D',
  },
  {
    stage: 'aligning',
    action: 'căn chỉnh hướng không gian',
    input: 'Không gian bị nghiêng',
    output: 'Không gian đúng hướng',
  },
  {
    stage: 'masking',
    action: 'tách vật thể trong ảnh',
    input: 'Ảnh chụp',
    output: 'Mask từng vật thể',
  },
  {
    stage: 'merging',
    action: 'tìm các instance trong không gian 3D',
    input: 'Mask từ nhiều ảnh',
    output: 'Các instance 3D',
  },
  {
    stage: 'embedding',
    action: 'trích xuất đặc trưng instance',
    input: 'Ảnh từng instance',
    output: 'Vector đặc trưng',
  },
  {
    stage: 'captioning',
    action: 'tạo mô tả cho instance',
    input: 'Ảnh từng instance',
    output: 'Tên và mô tả',
  },
]

type StepState = 'completed' | 'current' | 'failed' | 'pending'

function stepLabel(action: string, state: StepState): string {
  return state === 'current' ? `Đang ${action}` : action[0].toUpperCase() + action.slice(1)
}

function headline(job: Job | null): string {
  switch (job?.status) {
    case 'succeeded':
      return 'Đã xử lý xong'
    case 'failed':
      return 'Xử lý thất bại'
    case 'cancelled':
      return 'Đã huỷ xử lý'
    default:
      return 'Đang xử lý scene'
  }
}

function elapsedText(job: Job | null): string {
  if (!job) return 'Đang tải tiến độ…'
  if (!job.started_at) return 'Đang chờ bắt đầu…'
  const elapsed = formatDuration(secondsBetween(job.started_at, job.finished_at))
  return TERMINAL.has(job.status) ? `Đã chạy ${elapsed}` : `Đã chạy được ${elapsed}`
}

function useTick(active: boolean): void {
  const [, setTick] = useState(0)
  useEffect(() => {
    if (!active) return
    const timer = window.setInterval(() => setTick((t) => t + 1), 1000)
    return () => window.clearInterval(timer)
  }, [active])
}

export function JobProgress({ config, jobId, onSucceeded, onBack }: Props) {
  const [job, setJob] = useState<Job | null>(null)
  const [pollError, setPollError] = useState<string | null>(null)
  const [stopping, setStopping] = useState(false)
  const [cancelError, setCancelError] = useState<string | null>(null)

  const stepsRef = useRef<HTMLOListElement>(null)
  const previewsSupported = useStepPreviews(stepsRef)

  useEffect(() => {
    let cancelled = false
    let timer: number | undefined
    async function poll() {
      try {
        const next = await getJob(config, jobId)
        if (cancelled) return
        setJob(next)
        setPollError(null)
        if (next.status === 'succeeded') {
          onSucceeded(next.scene_id)
          return
        }
        if (TERMINAL.has(next.status)) return
      } catch (err) {
        if (!cancelled) setPollError(String(err))
      }
      timer = window.setTimeout(poll, 1500)
    }
    poll()
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [config, jobId, onSucceeded])

  const running = job !== null && !TERMINAL.has(job.status)
  useTick(running)

  const isStopping = running && (stopping || job.cancel_requested)

  async function handleCancel() {
    if (!window.confirm('Huỷ xử lý? Ảnh và kết quả đang làm dở sẽ bị xoá.')) return
    setCancelError(null)
    try {
      await cancelJob(config, jobId)
      setStopping(true)
    } catch (err) {
      setCancelError(String(err))
    }
  }

  const totalSteps = PIPELINE_STEPS.length
  const succeeded = job?.status === 'succeeded'
  const stopped = job?.status === 'failed' || job?.status === 'cancelled'
  const stageIndex = PIPELINE_STEPS.findIndex((step) => step.stage === job?.stage)
  const completedSteps = succeeded ? totalSteps : Math.max(0, stageIndex)
  const activeStep = succeeded ? undefined : PIPELINE_STEPS[stageIndex]
  const progressPercent = activeStep
    ? ((completedSteps + 0.5) / totalSteps) * 100
    : (completedSteps / totalSteps) * 100

  const timings = new Map(job?.stages.map((s) => [s.stage, s]) ?? [])

  function stepState(index: number): StepState {
    if (index < completedSteps) return 'completed'
    if (!activeStep || index > stageIndex) return 'pending'
    return stopped ? 'failed' : 'current'
  }

  return (
    <div className="processing-page">
      <div className="processing-container">
        <button className="btn btn-ghost back-btn" onClick={onBack} type="button">
          <img src={iconArrowLeftSvg} alt="" width={18} height={18} />
          <span>Danh sách scene</span>
        </button>

        {pollError && <div className="banner error-banner">{pollError}</div>}
        {cancelError && <div className="banner error-banner">{cancelError}</div>}

        <div className="processing-card">
          <div className="processing-card-header">
            <h1 className="processing-scene-title">{headline(job)}</h1>
            <p className="processing-scene-meta">
              {elapsedText(job)}
              {isStopping && ' · đang dừng…'}
            </p>
          </div>

          {job?.error && <div className="banner error-banner">{job.error}</div>}

          <div className="processing-progress-section">
            <div className="progress-label-row">
              <span className="progress-step-text">
                {activeStep
                  ? `Bước ${stageIndex + 1}/${totalSteps}`
                  : `Đã xong ${completedSteps}/${totalSteps} bước`}
              </span>
            </div>
            <div className="progress-bar-track">
              <div className="progress-bar-fill" style={{ width: `${progressPercent}%` }} />
            </div>
          </div>

          <ol className="processing-steps-list" ref={stepsRef}>
            {PIPELINE_STEPS.map((step, idx) => {
              const state = stepState(idx)
              const timing = timings.get(step.stage)
              const duration = timing
                ? formatDuration(secondsBetween(timing.started_at, timing.finished_at))
                : ''

              return (
                <li
                  key={step.stage}
                  className={`processing-step-row step-row-${state}`}
                  aria-current={state === 'current' ? 'step' : undefined}
                >
                  <div className={`step-icon-wrap step-${state}`}>
                    {state === 'completed' && (
                      <img src={iconCheckSvg} alt="Đã xong" width={16} height={16} />
                    )}
                    {state === 'current' && (
                      <img
                        src={iconLoaderSvg}
                        alt="Đang chạy"
                        className="spin"
                        width={16}
                        height={16}
                      />
                    )}
                    {state === 'failed' && (
                      <img src={iconAlertSvg} alt="Dừng tại đây" width={16} height={16} />
                    )}
                    {state === 'pending' && idx + 1}
                  </div>

                  <div className="step-info">
                    <span
                      className={`step-title ${state === 'current' ? 'step-title-active' : ''}`}
                    >
                      {stepLabel(step.action, state)}
                    </span>
                  </div>

                  {previewsSupported && (
                    <StepPreview stage={step.stage} input={step.input} output={step.output} />
                  )}

                  <div className="step-time">
                    {state === 'current' ? (
                      <span className="step-time-active">{duration}</span>
                    ) : (
                      <span className="step-time-completed">{duration}</span>
                    )}
                  </div>
                </li>
              )
            })}
          </ol>

          {previewsSupported && (
            <p className="step-preview-note">
              Hình minh hoạ dùng một căn phòng mẫu, không phải ảnh của bạn.
            </p>
          )}

          {running && (
            <div className="cloud-note-banner">
              <img src={iconCloudSvg} alt="" width={18} height={18} />
              <p className="cloud-note-text">
                Bạn có thể đóng trang này, quá trình xử lý vẫn tiếp tục.
              </p>
            </div>
          )}

          {running && (
            <div className="processing-card-actions">
              <button
                type="button"
                className="btn btn-secondary danger"
                onClick={handleCancel}
                disabled={isStopping}
              >
                {isStopping ? 'Đang dừng…' : 'Huỷ xử lý'}
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
