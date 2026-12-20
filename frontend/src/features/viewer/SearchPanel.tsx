import type { FormEvent } from 'react'
import iconSearchSvg from '../../assets/icons/icon-search.svg'
import iconXSvg from '../../assets/icons/icon-x.svg'
import type { SceneQuery } from './useSceneQuery'

interface Props {
  query: SceneQuery
  ready: boolean
}

const SUGGESTIONS = ['red chair', 'something to sit on', 'the lamp near the sofa']

export function SearchPanel({ query, ready }: Props) {
  const { text, setText, result, querying, run, clear } = query

  function handleSubmit(e: FormEvent) {
    e.preventDefault()
    if (text.trim()) run(text.trim())
  }

  function applySuggestion(suggestion: string) {
    setText(suggestion)
    run(suggestion)
  }

  return (
    <div className="search-bar-container">
      <form className="viewer-search-bar" onSubmit={handleSubmit}>
        <div className="search-bar-icon">
          <img src={iconSearchSvg} alt="" width={20} height={20} />
        </div>
        <input
          type="text"
          className="search-bar-input"
          placeholder="Describe an object, like “red chair”"
          value={text}
          onChange={(e) => setText(e.target.value)}
          disabled={!ready}
        />
        {(text || result) && (
          <button type="button" className="search-clear-btn" onClick={clear} title="Clear query">
            <img src={iconXSvg} alt="" width={16} height={16} />
          </button>
        )}
        <button
          type="submit"
          className="search-find-btn"
          disabled={!ready || querying || !text.trim()}
        >
          {querying ? 'Finding…' : 'Find'}
        </button>
      </form>

      {!result && (
        <div className="suggestions-row">
          <span className="suggestions-try">Try</span>
          {SUGGESTIONS.map((s) => (
            <button
              key={s}
              type="button"
              className="suggestion-chip"
              onClick={() => applySuggestion(s)}
            >
              {s}
            </button>
          ))}
        </div>
      )}

      {result && (
        <div className="query-result-meta-row">
          <span
            className={`query-result-count ${result.matches.length === 0 ? 'query-result-empty' : ''}`}
          >
            {result.matches.length === 0
              ? 'No matching objects found in scene'
              : `${result.matches.length} ${result.matches.length === 1 ? 'object' : 'objects'} found`}
          </span>
          {result.relations_applied && (
            <span className="query-result-badge">Spatial relation applied</span>
          )}
        </div>
      )}
    </div>
  )
}
