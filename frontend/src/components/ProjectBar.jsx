import React, { useEffect, useState } from 'react'
import { FolderKanban, Loader2 } from 'lucide-react'

export default function ProjectBar({
  mode,
  onModeChange,
  activeProjectId,
  onProjectChange,
  onProjectUpdated,
}) {
  const [projects, setProjects] = useState([])
  const [name, setName] = useState('')
  const [rootDir, setRootDir] = useState('')
  const [videoFile, setVideoFile] = useState(null)
  const [videoOffsetSec, setVideoOffsetSec] = useState(0)
  const [busy, setBusy] = useState(false)
  const [loadingProjects, setLoadingProjects] = useState(false)
  const [error, setError] = useState('')

  const refreshProjects = async () => {
    setLoadingProjects(true)
    try {
      const response = await fetch('/api/projects')
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail || 'Could not load projects')
      setProjects(result.projects || [])
    } catch (err) {
      setError(err.message)
    } finally {
      setLoadingProjects(false)
    }
  }

  useEffect(() => {
    refreshProjects()
  }, [])

  const createProject = async (event) => {
    event.preventDefault()
    setBusy(true)
    setError('')
    try {
      const response = await fetch('/api/projects', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name, root_dir: rootDir, species_preset: 'marine_cetacean' }),
      })
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail || 'Could not create project')
      setName('')
      setRootDir('')
      onProjectChange(result.project.id)
      await refreshProjects()
      onProjectUpdated?.()
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  const attachVideo = async () => {
    if (!activeProjectId || !videoFile) return
    setBusy(true)
    setError('')
    try {
      const form = new FormData()
      form.append('file', videoFile)
      form.append('video_offset_sec', String(videoOffsetSec))
      const response = await fetch(`/api/projects/${activeProjectId}/video`, {
        method: 'POST',
        body: form,
      })
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail || 'Could not attach project video')
      setVideoFile(null)
      await refreshProjects()
      onProjectUpdated?.()
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="flex flex-wrap items-center gap-2">
      <label className="flex items-center gap-1.5 text-zinc-500">
        <FolderKanban className="h-3.5 w-3.5" />
        <span>Workspace</span>
        <select
          value={mode}
          onChange={(event) => onModeChange(event.target.value)}
          className="rounded border border-zinc-300 bg-white px-2 py-1 text-[11px] font-medium text-zinc-800"
        >
          <option value="quick">Single-File Quick Mode</option>
          <option value="deployment">Multi-File Deployment</option>
        </select>
      </label>
      {mode === 'deployment' && (
        <>
          <select
            value={activeProjectId || ''}
            onChange={(event) => onProjectChange(event.target.value || null)}
            className="max-w-44 rounded border border-zinc-300 bg-white px-2 py-1 text-[11px] font-medium text-zinc-800"
            aria-label="Select deployment project"
          >
            <option value="">{loadingProjects ? 'Loading projects…' : 'Select project'}</option>
            {projects.map((project) => (
              <option key={project.id} value={project.id}>
                {project.name} · {project.audio_file_count || 0} files
              </option>
            ))}
          </select>
          <form onSubmit={createProject} className="flex flex-wrap items-center gap-1.5">
            <input
              value={name}
              onChange={(event) => setName(event.target.value)}
              required
              placeholder="Project name"
              aria-label="Project name"
              className="w-28 rounded border border-zinc-300 bg-white px-2 py-1 text-[11px]"
            />
            <input
              value={rootDir}
              onChange={(event) => setRootDir(event.target.value)}
              required
              placeholder="Local audio folder path"
              aria-label="Local audio folder path"
              className="w-40 rounded border border-zinc-300 bg-white px-2 py-1 text-[11px]"
            />
            <button type="submit" disabled={busy} className="rounded border border-zinc-300 bg-zinc-50 px-2 py-1 text-[11px] font-medium text-zinc-700 disabled:opacity-50">
              {busy ? <Loader2 className="h-3 w-3 animate-spin" /> : 'Create / Index'}
            </button>
          </form>
          <label className="flex items-center gap-1 text-[11px] text-zinc-500">
            <span>Optional video</span>
            <input
              type="file"
              accept=".mp4,.mov,.avi,.mkv,.webm"
              onChange={(event) => setVideoFile(event.target.files?.[0] || null)}
              className="max-w-36 text-[10px]"
            />
          </label>
          <label className="flex items-center gap-1 text-[11px] text-zinc-500">
            <span>Video offset (s)</span>
            <input
              type="number"
              step="0.01"
              value={videoOffsetSec}
              onChange={(event) => setVideoOffsetSec(event.target.value)}
              className="w-20 rounded border border-zinc-300 bg-white px-1.5 py-1 font-mono text-[11px]"
            />
          </label>
          <button
            type="button"
            onClick={attachVideo}
            disabled={busy || !activeProjectId || !videoFile}
            className="rounded border border-zinc-300 bg-zinc-50 px-2 py-1 text-[11px] font-medium text-zinc-700 disabled:opacity-50"
          >
            Attach video
          </button>
          {error && <span className="w-full text-[10px] text-red-700">{error}</span>}
        </>
      )}
    </div>
  )
}
