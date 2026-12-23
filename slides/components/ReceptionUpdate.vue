<script setup>
import update from '../metrics/reception-en-cours.json'
defineProps({ initial: Boolean })
const early = update.premiereEvaluation
const latest = update.dernierJalon
const integer = new Intl.NumberFormat('fr-FR')
</script>

<template>
  <div v-if="initial" class="caption">
    Niveau 0 sans bruit, {{ early.episodesParSeed }} épisodes par seed ·
    {{ early.reussites[0] }}/{{ early.episodesParSeed }} (s17) ·
    {{ early.reussites[1] }}/{{ early.episodesParSeed }} (s29) · En cours, {{ update.date }}
  </div>
  <div v-else>
    <table class="data-table">
      <thead><tr><th>Sans bruit · it. {{ integer.format(latest.iteration) }}</th><th>Niveau 0</th><th>Niveau 1</th></tr></thead>
      <tbody>
        <tr v-for="row in latest.seeds" :key="row.seed">
          <td>Seed {{ row.seed }}</td><td>{{ row.niveau0 }} %</td><td>{{ row.niveau1 }} %</td>
        </tr>
      </tbody>
    </table>
    <p class="caption">{{ latest.episodesParSeedEtNiveau }} épisodes par seed et par niveau · En cours, {{ update.date }}</p>
  </div>
</template>
