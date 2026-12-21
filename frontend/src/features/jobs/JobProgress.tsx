import { useEffect, useState } from 'react'
import { cancelJob, getJob, type BackendConfig, type Job, type Stage } from '../../api/client'
import { formatDuration, secondsBetween } from '../../shared/duration'
import { StepPreview } from './StepPreview'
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
  stage: Stage
  title: string
  activeTitle: string
  input: string
  output: string
}

const PIPELINE_STEPS: PipelineStep[] = [
  {
    stage: 'reconstructing',
    title: 'Reconstruct the 3D space',
    activeTitle: 'Reconstructing the 3D space',
    input: 'Photos',
    output: 'Camera poses and depth',
  },
  {
    stage: 'fusing',
    title: 'Build the point cloud',
    activeTitle: 'Building the point cloud',
    input: 'Camera poses and depth',
    output: '3D point cloud',
  },
  {
    stage: 'aligning',
    title: 'Level the space',
    activeTitle: 'Leveling the space',
    input: 'Tilted space',
    output: 'Upright space',
  },
  {
    stage: 'masking',
    title: 'Separate objects in the photos',
    activeTitle: 'Separating objects in the photos',
    input: 'Photo',
    output: 'Object masks',
  },
  {
    stage: 'merging',
    title: 'Find the 3D Instances',
    activeTitle: 'Finding the 3D Instances',
    input: 'Masks from many photos',
    output: '3D Instances',
  },
  {
    stage: 'embedding',
    title: 'Extract Instance features',
    activeTitle: 'Extracting Instance features',
    input: 'Instance photos',
    output: 'Feature vectors',
  },
  {
    stage: 'captioning',
    title: 'Describe each Instance',
    activeTitle: 'Describing each Instance',
    input: 'Instance photos',
    output: 'Names and descriptions',
  },
]

type StepState = 'completed' | 'current' | 'failed' | 'pending'

function headline(job: Job | null): string {
  switch (job?.status) {
    case 'succeeded':
      return 'Scene built'
    case 'failed':
      return 'Build failed'
    case 'cancelled':
      return 'Build cancelled'
    default:
      return 'Building scene'
  }
}

function elapsedText(job: Job | null): string {
  if (!job) return 'Loading progress…'
  if (!job.started_at) return 'Waiting for worker…'
  const elapsed = formatDuration(secondsBetween(job.started_at, job.finished_at))
  return TERMINAL.has(job.status) ? `Took ${elapsed}` : `Running for ${elapsed}`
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

  const previews = useStepPreviews()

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
    if (
      !window.confirm('Cancel this job? Its photos and unfinished reconstruction will be deleted.')
    )
      return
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
          <span>Scenes</span>
        </button>

        {pollError && <div className="banner error-banner">{pollError}</div>}
        {cancelError && <div className="banner error-banner">{cancelError}</div>}

        <div className="processing-card">
          <div className="processing-card-header">
            <h1 className="processing-scene-title">{headline(job)}</h1>
            <p className="processing-scene-meta">
              {elapsedText(job)}
              {isStopping && ' · stopping…'}
            </p>
          </div>

          {job?.error && <div className="banner error-banner">{job.error}</div>}

          <div className="processing-progress-section">
            <div className="progress-label-row">
              <span className="progress-step-text">
                {activeStep
                  ? `Step ${stageIndex + 1} of ${totalSteps}`
                  : `${completedSteps} of ${totalSteps} steps done`}
              </span>
            </div>
            <div className="progress-bar-track">
              <div className="progress-bar-fill" style={{ width: `${progressPercent}%` }} />
            </div>
          </div>

          <ol className="processing-steps-list">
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
                      <img src={iconCheckSvg} alt="Done" width={16} height={16} />
                    )}
                    {state === 'current' && (
                      <img
                        src={iconLoaderSvg}
                        alt="Running"
                        className="spin"
                        width={16}
                        height={16}
                      />
                    )}
                    {state === 'failed' && (
                      <img src={iconAlertSvg} alt="Stopped here" width={16} height={16} />
                    )}
                    {state === 'pending' && idx + 1}
                  </div>

                  <div className="step-info">
                    <span
                      className={`step-title ${state === 'current' ? 'step-title-active' : ''}`}
                    >
                      {state === 'current' ? step.activeTitle : step.title}
                    </span>
                  </div>

                  {previews.supported && (
                    <StepPreview
                      stage={step.stage}
                      input={step.input}
                      output={step.output}
                      register={previews.register}
                    />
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

          {running && (
            <div className="cloud-note-banner">
              <img src={iconCloudSvg} alt="" width={18} height={18} />
              <p className="cloud-note-text">You can close this page. The build keeps running.</p>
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
                {isStopping ? 'Stopping…' : 'Cancel build'}
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
