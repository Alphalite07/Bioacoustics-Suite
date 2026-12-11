import React, { lazy, Suspense } from 'react'

const PlotlyChartRuntime = lazy(() => import('./PlotlyChartRuntime'))

export default function PlotlyChart(props) {
  const className = props.className || 'w-full h-80'
  return (
    <Suspense
      fallback={
        <div role="status" className={`${className} flex items-center justify-center text-xs text-zinc-500`}>
          Loading chart…
        </div>
      }
    >
      <PlotlyChartRuntime {...props} />
    </Suspense>
  )
}
