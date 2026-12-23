<script setup>
import data from '../metrics/trackio.json'

const format = new Intl.NumberFormat('fr-FR', { minimumFractionDigits: 1, maximumFractionDigits: 1 })
const pairs = [42, 43].map(seed => {
  const [before, after] = data.limiteur.filter(run => run.seed === seed)
  return {
    seed,
    goals: `${format.format(before.buts)} → ${format.format(after.buts)} %`,
    falls: `${format.format(before.chutes)} → ${format.format(after.chutes)} %`,
  }
})
</script>

<template>
  <table class="data-table">
    <thead><tr><th>Sans → avec</th><th>Buts</th><th>Chutes</th></tr></thead>
    <tbody>
      <tr v-for="pair in pairs" :key="pair.seed">
        <td>Seed {{ pair.seed }}</td><td>{{ pair.goals }}</td><td>{{ pair.falls }}</td>
      </tr>
    </tbody>
  </table>
</template>
