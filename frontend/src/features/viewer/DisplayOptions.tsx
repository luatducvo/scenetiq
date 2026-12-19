import { POINT_SCALE_MAX, POINT_SCALE_MIN } from './usePointScale'

interface Props {
  pointScale: number
  onPointScaleChange: (value: number) => void
  showNames: boolean
  namesDisabled: boolean
  onShowNamesChange: (value: boolean) => void
}

export function DisplayOptions({
  pointScale,
  onPointScaleChange,
  showNames,
  namesDisabled,
  onShowNamesChange,
}: Props) {
  const pointSizeLabel = pointScale <= 0.6 ? 'Small' : pointScale <= 1.4 ? 'Medium' : 'Large'

  return (
    <div className="display-options-panel">
      <h3 className="display-options-title">Display</h3>

      <div className="display-option-group">
        <div className="display-option-label-row">
          <span className="option-name">Point size</span>
          <span className="option-val">{pointSizeLabel}</span>
        </div>
        <input
          type="range"
          className="option-slider"
          min={POINT_SCALE_MIN}
          max={POINT_SCALE_MAX}
          step={0.25}
          value={pointScale}
          onChange={(e) => onPointScaleChange(Number(e.target.value))}
        />
      </div>

      <div className="display-option-toggle-row">
        <div className="toggle-text-wrap">
          <span className="toggle-title">Instance labels</span>
          <span className="toggle-desc">Colour each object; hover to see its name</span>
        </div>
        <label className="switch">
          <input
            type="checkbox"
            checked={showNames}
            disabled={namesDisabled}
            onChange={(e) => onShowNamesChange(e.target.checked)}
          />
          <span className="switch-slider round" />
        </label>
      </div>
    </div>
  )
}
