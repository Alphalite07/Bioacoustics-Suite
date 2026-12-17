import React, { useState } from 'react'
import Workbench from './workbench/Workbench'
import LandingPage from './pages/LandingPage'
import './workbench.css'
import './landing.css'

const STATIC_DEMO = import.meta.env.VITE_STATIC_DEMO === 'true'

export default function App() {
  const [mode, setMode] = useState(STATIC_DEMO ? 'landing' : 'workbench')
  const [initialPreset, setInitialPreset] = useState('raven')

  if (STATIC_DEMO && mode === 'landing') {
    return (
      <LandingPage
        onLaunchWorkbench={(presetId = 'raven') => {
          setInitialPreset(presetId)
          setMode('workbench')
        }}
      />
    )
  }

  return (
    <Workbench
      initialPreset={initialPreset}
      onBackToOverview={STATIC_DEMO ? () => setMode('landing') : null}
    />
  )
}
