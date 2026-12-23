<script setup>
import { computed } from 'vue'
import data from '../metrics/trackio.json'

const props = defineProps({ kind: { type: String, required: true } })
const colors = { 17: '#376749', 29: '#674395', 42: '#376749', 43: '#674395' }
const plot = { left: 52, right: 817, top: 36, bottom: 219 }
const axes = {
  tir: { end: 4000, x: [0, 1000, 2000, 3000, 4000], y: [0, 1, 2, 3], max: 3, label: 'Niveau du curriculum' },
  bruit: { end: 1700, x: [0, 400, 800, 1200, 1600], y: [0.5, 1, 1.5, 2, 2.5], min: 0.5, max: 2.5, label: 'Écart-type des actions (unités normalisées)' },
  reception: { end: 1500, x: [0, 300, 600, 900, 1200, 1500], y: [0, 1], max: 1, label: 'Niveau du curriculum' },
}
const axis = computed(() => axes[props.kind])
const seeds = computed(() => props.kind === 'tir' ? [42, 43] : [17, 29])
const x = step => plot.left + step / axis.value.end * (plot.right - plot.left)
const y = value => {
  const min = axis.value.min ?? 0
  return plot.bottom - (value - min) / (axis.value.max - min) * (plot.bottom - plot.top)
}

function path(points, end, stepped) {
  let drawing = ''
  let previous = null
  for (const [step, value] of points) {
    if (value === null) {
      if (previous !== null && stepped) drawing += ` H${x(step)}`
      previous = null
      continue
    }
    if (previous === null) drawing += ` M${x(step)},${y(value)}`
    else if (stepped) drawing += ` H${x(step)} V${y(value)}`
    else drawing += ` L${x(step)},${y(value)}`
    previous = value
  }
  if (previous !== null && stepped) drawing += ` H${x(end)}`
  return drawing
}

const series = computed(() => {
  const kind = props.kind
  const runs = kind === 'tir' ? data.tir : data.reception
  return runs
    .filter(run => kind !== 'reception' || run.phase !== 'initial')
    .map(run => ({
      ...run,
      drawing: path(kind === 'bruit' ? run.bruit : run.niveau, run.fin, kind !== 'bruit'),
    }))
})
const format = value => new Intl.NumberFormat('fr-FR').format(value)
</script>

<template>
  <div class="run-chart">
    <svg viewBox="0 0 850 268" role="img" :aria-label="axis.label + ' selon l’itération, par seed'">
      <text x="52" y="19" class="axis-label">{{ axis.label }}</text>
      <g v-for="tick in axis.y" :key="tick">
        <line :x1="plot.left" :x2="plot.right" :y1="y(tick)" :y2="y(tick)" stroke="#d6d2cc" />
        <text :x="plot.left - 10" :y="y(tick) + 5" text-anchor="end">{{ format(tick) }}</text>
      </g>
      <line :x1="plot.left" :x2="plot.left" :y1="plot.top" :y2="plot.bottom" stroke="#625e59" />
      <g v-for="tick in axis.x" :key="tick">
        <line :x1="x(tick)" :x2="x(tick)" :y1="plot.bottom" :y2="plot.bottom + 5" stroke="#625e59" />
        <text :x="x(tick)" :y="plot.bottom + 23" text-anchor="middle">{{ format(tick) }}</text>
      </g>
      <text :x="plot.right" y="263" class="axis-label" text-anchor="end">Itération d’entraînement</text>
      <path v-for="run in series" :key="run.run" :d="run.drawing" :stroke="colors[run.seed]"
        :stroke-dasharray="run.seed === 29 || run.seed === 43 ? '7 5' : undefined"
        fill="none" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" />
    </svg>
    <div class="chart-legend">
      <span v-for="(seed, index) in seeds" :key="seed">
        <i :style="{ borderColor: colors[seed], borderStyle: index ? 'dashed' : 'solid' }"></i> seed {{ seed }}
      </span>
      <span v-if="kind === 'bruit'">Courbes hautes · run initial</span>
      <span v-if="kind === 'bruit'">Courbes basses · run corrigé</span>
      <span v-if="kind === 'reception'">Interruption de traces avant la reprise à 1 000</span>
    </div>
  </div>
</template>

<style scoped>
.run-chart svg { display: block; width: 100%; max-height: 237px; }
.run-chart svg text { fill: #625e59; font-family: 'Jost', sans-serif; font-size: 16px; }
.run-chart .axis-label { fill: #262524; font-size: 17px; font-weight: 500; }
.chart-legend { display: flex; justify-content: center; gap: 20px; color: #625e59; font-size: 16px; }
.chart-legend i { display: inline-block; vertical-align: middle; width: 26px; border-width: 1px 0 0; }
</style>
