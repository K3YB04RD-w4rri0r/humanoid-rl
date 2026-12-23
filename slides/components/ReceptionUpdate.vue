<script setup>
import update from '../metrics/reception-en-cours.json'
const latest = update.dernierJalon
const integer = new Intl.NumberFormat('fr-FR')
const percent = new Intl.NumberFormat('fr-FR', { style: 'percent', maximumFractionDigits: 1 })
</script>

<template>
  <div>
    <table class="data-table">
      <thead><tr><th>Sans bruit · it. {{ integer.format(latest.iteration) }}</th><th>Niveau 0</th><th>Niveau 1</th><th>Niveau 2</th></tr></thead>
      <tbody>
        <tr v-for="row in latest.seeds" :key="row.seed">
          <td>Seed {{ row.seed }}</td>
          <td v-for="(successes, level) in row.reussites" :key="level">
            {{ percent.format(successes / latest.episodesParSeedEtNiveau) }}
          </td>
        </tr>
      </tbody>
    </table>
    <p class="caption">{{ latest.episodesParSeedEtNiveau }} épisodes par seed et par niveau · En cours, {{ update.date }}</p>
  </div>
</template>
