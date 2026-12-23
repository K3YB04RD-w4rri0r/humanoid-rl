---
theme: default
title: Apprendre le football au Booster K1
aspectRatio: '16/9'
canvasWidth: 960
fonts:
  provider: none
class: cover-slide
---

<div class="cover-grid">
  <div>
    <p class="eyebrow">Humanoid RL · Booster K1</p>
    <h1>Apprendre<br>le football<br>à un humanoïde</h1>
    <p>Voir le ballon, le frapper, le contrôler.</p>
  </div>
  <div>
    <img src="/tir-niveau3.jpg" alt="Booster K1 en simulation, près du ballon et face au but">
    <p class="caption">Tir au niveau 3 · capture de la simulation</p>
  </div>
</div>

<!--
Poser le problème. Comment apprendre au Booster K1 deux gestes de football en simulation, en lui donnant une perception qu’on pourrait construire à bord ? Dire qu’on entraîne avec PPO dans mjlab. Les exemples projetés sont simulés. Le récit suit les comportements surprenants qui ont forcé des modifications.

Sources · README.md du projet, « Play football » et « Receive football » ; vidéo tir_4000it_niveau3.mp4, capture à 3 s.
-->

---

<p class="eyebrow">Apprendre à agir</p>

# L’acteur commande le robot

<div class="sketch">
  <div class="sketch-row">
    <div class="sketch-box"><strong>Ce qu’il perçoit</strong><span>Corps, consigne, ballon estimé</span></div>
    <SketchArrow v-click="1"/>
    <div class="sketch-box green" v-click="1"><strong>Acteur</strong><span>Choisit une action</span></div>
    <SketchArrow v-click="2"/>
    <div class="sketch-box yellow" v-click="2"><strong>Robot</strong><span>Consignes des articulations, tête comprise</span></div>
  </div>
  <p class="sketch-note" v-click="3">Il tourne la tête → il change ce qu’il verra au pas suivant.</p>
</div>

<div class="formula" v-click="2">

$$
a_t=\mu_\theta(o_t^\pi)+\sigma_\theta\odot\xi_t,\qquad
\xi_t\sim\mathcal N(0,I).
$$

$$
q_t^{\mathrm{cible}}=q^{\mathrm{défaut}}+s\odot a_t
$$

<p>Entrée acteur <b>o<sup>π</sup></b> · proprioception, consigne, ballon estimé. Cibles pour 22 articulations à 50 Hz, avant un éventuel limiteur de pitch.</p>
</div>

<p class="takeaway" v-click="3">L’acteur fait tourner la boucle perception–action.</p>

<!--
Clic 1. La politique reçoit la proprioception (angles et vitesses articulaires, orientation), la consigne de frappe, l’action précédente et une estimation du ballon. Les observations sont empilées sur trois pas.
Clic 2. La sortie pilote les cibles de position des articulations. La tête bouge avec le reste du corps.
Clic 3. Faire suivre la boucle du regard. Après un mouvement de tête, la même position physique du ballon peut produire une autre observation.

Sources · src/humanoid_rl/tasks/play_football/play_football_env_cfg.py, actor_terms et actions ; config/k1/env_cfgs.py ; commit 3aa054b.
-->

---

<p class="eyebrow">Apprendre à agir</p>

# Le critique estime la suite

<div class="sketch">
  <div class="sketch-row">
    <div class="sketch-box"><strong>Même situation</strong><span>L’acteur a perdu le ballon de vue</span></div>
    <SketchArrow v-click="1"/>
    <div class="sketch-box purple" v-click="1"><strong>Critique</strong><span>Voit l’état réel dans le simulateur</span></div>
    <SketchArrow v-click="2"/>
    <div class="sketch-box yellow" v-click="2"><strong>Valeur attendue</strong><span>Estime les récompenses futures</span></div>
  </div>
  <p class="sketch-note" v-click="3">Il sait où est le ballon. Il ne commande aucune articulation.</p>
</div>

<div class="formula" v-click="2">

$$
V_\phi(o^V_t)\;\approx\;
\mathbb E_\pi\!\left[\sum_{k\geq0}\gamma^k r_{t+k}\,\middle|\,o^V_t\right]
$$

<p>Entrée critique <b>o<sup>V</sup></b> · observations sans bruit, état simulé privilégié et indicateurs de visibilité de l’acteur.</p>
</div>

<p class="takeaway" v-click="3">L’information privilégiée reste du côté entraînement.</p>

<!--
Clic 1. Reprendre le ballon caché. Le critique reçoit la vraie position et vitesse du ballon, l’état du robot et les indicateurs qui disent ce que l’acteur a vu. Les deux réseaux ont des entrées différentes.
Clic 2. Sa valeur est une estimation du cumul futur des récompenses, actualisées. Une chute imminente peut changer cette estimation même quand le ballon est masqué.
Clic 3. L’acteur est le réseau qui agit à l’exécution. Le critique sert à l’entraînement. L’information privilégiée du critique n’est pas, en soi, une fuite vers l’acteur.

Sources · src/humanoid_rl/tasks/play_football/play_football_env_cfg.py, critic_terms et ObservationGroupCfg ; docs/literature-review.md, « Asymmetric Actor Critic » ; Schulman et al., PPO (arXiv:1707.06347).
-->

---

<p class="eyebrow">Apprendre à agir</p>

# PPO compare le résultat à l’attente

<div class="sketch">
  <div class="sketch-row">
    <div class="sketch-box green"><strong>Acteur</strong><span>Essaie une action avec du bruit</span></div>
    <SketchArrow v-click="1"/>
    <div class="sketch-box yellow" v-click="1"><strong>Simulation</strong><span>Produit une trajectoire et des récompenses</span></div>
    <SketchArrow v-click="2"/>
    <div class="sketch-box purple" v-click="2"><strong>Avantage</strong><span>Résultat estimé par rapport à la valeur attendue</span></div>
  </div>
  <p class="sketch-note" v-click="3">↶ Mieux que prévu ? PPO augmente la probabilité de l’action.</p>
</div>

<div class="formula" v-click="2">

$$
\delta_t=r_t+\gamma(1-d_t)V_\phi(o^V_{t+1})-V_\phi(o^V_t),
\qquad \widehat A_t=\delta_t+\gamma\lambda(1-d_t)\widehat A_{t+1}.
$$

<p>GAE propage les écarts de prédiction. Ici, γ = 0,99 et λ = 0,95.</p>
</div>

<p class="takeaway" v-click="3">En évaluation sans bruit, l’acteur applique l’action moyenne.</p>

<!--
Clic 1. L’exploration vient de la distribution des actions. Le bruit dont on parlera en réception est l’écart-type de cette distribution.
Clic 2. Expliquer l’avantage intuitivement, comme un écart entre le résultat estimé localement à partir des trajectoires et le point de comparaison donné par le critique. Techniquement PPO utilise une estimation multi-pas de l’avantage. Le critique est lui aussi ajusté sur les trajectoires.
Clic 3. PPO ajuste la probabilité des actions échantillonnées et borne la contribution quand le ratio de probabilités s'écarte suffisamment. Une évaluation sans bruit d’action applique la moyenne et ne mesure pas directement le comportement exploratoire pendant l’entraînement.
Dans l’écriture GAE, d vaut 1 à toute fin d’épisode. Pour une fin de temps, RSL-RL ajoute d’abord γV(oᵛₜ) à la récompense avant de couper la récurrence. En réception, receive_trial_end est déclaré avec time_out=False. C’est l’avantage avant normalisation pour l’optimisation.

Sources · src/humanoid_rl/tasks/play_football/config/k1/rl_cfg.py ; tests/check_receiving.py, mode d’évaluation ; Schulman et al., PPO (arXiv:1707.06347).
-->

---

<p class="eyebrow">Apprendre à agir · mise à jour</p>

# PPO arbitre entre valeur et exploration

<div class="formula">

$$
\rho_t=\frac{\pi_\theta(a_t\mid o_t^\pi)}{\pi_{\mathrm{old}}(a_t\mid o_t^\pi)},\qquad
L^{\mathrm{clip}}=\mathbb E_t\!\left[\min\!\left(
\rho_t\widehat A_t,\,
\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\widehat A_t
\right)\right]
$$

$$
\mathcal L=-L^{\mathrm{clip}}+c_v L^V-c_e\,\mathcal H(\pi_\theta),\qquad
\mathcal H(\pi_\theta)=\sum_i\ln\sigma_i+\mathrm{const.}
$$

$$
L^V=\mathbb E_t\!\left[\max\!\left((V_t-R_t)^2,\ (V_t^{\mathrm{clip}}-R_t)^2\right)\right]
$$

<p>Critique · <b>R</b> est le retour cible, <b>V</b><sup>clip</sup> est la nouvelle valeur bornée autour de l’ancienne. Ici ε = 0,2, c<sub>v</sub> = 1 et la cible KL vaut 0,01.</p>
</div>
<div class="sketch" style="margin-top: 17px" v-click>
  <p class="sketch-note" style="margin-top: 0 !important">Le bonus d’entropie favorise un σ plus grand. En réception, c<sub>e</sub> passe de 0,01 à 0,002.</p>
</div>

<!--
Le ratio compare la vraisemblance de l’action sous la politique candidate à celle sous la politique de collecte. Pour un avantage positif, le terme ne récompense plus une hausse du ratio au-delà de 1 + ε. Pour le critique, le code borne le déplacement de la valeur par rapport à l’ancienne à ±ε et retient la plus grande des deux erreurs quadratiques. Le pas d’optimisation est adapté selon la KL mesurée et sa cible. Pour une gaussienne diagonale, la dérivée de l’entropie selon chaque log σ vaut 1, hors bornes de la distribution. Minimiser −cₑ H encourage donc des écarts-types plus grands.

Sources · Schulman et al., PPO (arXiv:1707.06347), équation 7 ; rsl_rl/algorithms/ppo.py, perte dans PPO.update ; modules/distribution.py ; config/k1/rl_cfg.py des deux tâches ; commit 8eb1215.
-->

---

<p class="eyebrow">Vision active</p>

# Où est le ballon entre deux images ?

<div class="sketch">
  <div class="sketch-row">
    <div class="sketch-box"><strong>Caméra de tête</strong><span>25 Hz · retard 20 ms<br>5 % de pertes simulées</span></div>
    <SketchArrow/>
    <div class="sketch-box yellow"><strong>Projection au sol</strong><span>Une mesure de position</span></div>
    <SketchArrow/>
    <div class="sketch-box green"><strong>Filtre de Kalman</strong><span>Position, vitesse et suivi entre mesures</span></div>
  </div>
  <p class="sketch-note">Quand la mesure manque, le filtre prédit. À la prochaine détection, il corrige.</p>
</div>

<div class="formula">

$$
\widehat x_{t\mid t-1}=
\begin{bmatrix}1&\Delta t\\0&1\end{bmatrix}\widehat x_{t-1\mid t-1},
\qquad
\widehat x_{t\mid t}=\widehat x_{t\mid t-1}
+K_t\bigl(z_t-H\widehat x_{t\mid t-1}\bigr).
$$

<p>Par axe, <b>z</b> est la position mesurée, <b>H</b> extrait la position et <b>K</b> pondère la correction.</p>
</div>

<p class="takeaway">L’acteur reçoit aussi l’âge de la dernière détection.</p>

<!--
Le détecteur simule des boîtes, avec cadence, retard, erreurs et détections manquées. Les boîtes sont rétroprojetées au sol. Le filtre maintient un état position-vitesse et distingue prédiction et correction. Avant la première détection, l’estimation de position-vitesse est remise à zéro. Expliquer pourquoi le robot a intérêt à chercher la balle avec la tête.
L’état est exprimé dans le repère du monde. H = [1, 0]. Le gain K découle de la covariance prédite et de la variance de mesure, dont le modèle dépend de la distance. En cas d’occultation, le filtre saute la correction et propage l’incertitude. Les mouvements brusques et les frappes violent le modèle à vitesse constante.

Sources · src/humanoid_rl/tasks/play_football/mdp/observations.py, ball_estimate ; ball_filter.py ; virtual_camera.py ; commits 65818f6, 0cca6c3 et 3aa054b.
-->

---

<p class="eyebrow">Fuite d’information · vision</p>

# La caméra voyait à travers le robot

<div class="split sketch leak-pair">
  <div>
    <h2>Détecteur initial</h2>
    <div class="sketch-row"><div class="sketch-box"><strong>Caméra</strong></div><SketchArrow/><div class="sketch-box red"><strong>Corps traversé</strong></div></div>
    <p class="sketch-note">Le ballon apparaît quand même.</p>
  </div>
  <div v-click="1">
    <h2>Après correction</h2>
    <div class="sketch-row"><div class="sketch-box"><strong>Caméra</strong></div><SketchArrow/><div class="sketch-box green"><strong>Rayon bloqué</strong></div></div>
    <p class="sketch-note">Le détecteur ne reçoit aucune mesure.</p>
  </div>
</div>

<p class="takeaway" v-click="1">Être dans le champ de vision ne suffit plus.</p>

<!--
La projection géométrique initiale acceptait un ballon dans le champ même derrière un obstacle. Le correctif trace un rayon entre la caméra et le centre du ballon, avec occultation par le corps et les poteaux. La tête porteuse de caméra et les filets sont exclus par conception. L’occultation s’applique au détecteur et au signal de visibilité. Les cas corps, tête, poteau et filet ont été couverts par un test CPU.

Sources · commit f8528db ; src/humanoid_rl/tasks/play_football/mdp/occlusion.py ; playfootball-vision-poc/logs/perception/check_ball_vision_loop.json.
-->

---

<p class="eyebrow">Fuite d’information · consigne</p>

# La consigne trahissait le ballon caché

<div class="split sketch leak-pair">
  <div>
    <h2>Consigne initiale</h2>
    <div class="sketch-row"><div class="sketch-box red"><strong>Ballon réel</strong><span>Même invisible</span></div><SketchArrow/><div class="sketch-box"><strong>Direction</strong><span>Recalculée vers le but</span></div></div>
    <p class="sketch-note">La flèche bouge quand le ballon bouge.</p>
  </div>
  <div v-click="1">
    <h2>Consigne observée corrigée</h2>
    <div class="sketch-row"><div class="sketch-box green"><strong>Ballon estimé</strong><span>Après la première détection</span></div><SketchArrow/><div class="sketch-box"><strong>Direction</strong><span>Issue de ce que voit l’acteur</span></div></div>
    <p class="sketch-note">Au départ, direction fixe pour l’épisode.</p>
  </div>
</div>

<p class="takeaway" v-click="1">Fuite confirmée par audit lorsque le ballon bouge · effet sur les scores inconnu.</p>

<!--
Lorsque le ballon invisible se déplace latéralement, la consigne calculée entre sa vraie position et le but pivote. Le but étant aligné sur la direction initiale du tir, la fuite ne transmet pas cette information tant que le ballon reste à son point de placement. Elle peut jouer lorsque le ballon roule ou a été déplacé par un contact. Le correctif conserve la direction initiale avant la première observation, puis utilise l’estimation. Aucun effet sur les scores n’a été isolé.

Sources · commits 768ca37 et f8528db ; src/humanoid_rl/tasks/play_football/mdp/commands.py ; test CPU de commande avec ballon déplacé hors vue.
-->

---

<p class="eyebrow">Protocole expérimental</p>

# Deux mesures répondent à deux questions

<div class="split">
  <div class="paper-card"><strong>Entraînement avec bruit</strong><p>Que fait la politique exploratoire pendant que le curriculum change ?</p></div>
  <div class="paper-card"><strong>Évaluation sans bruit d’action</strong><p>Que fait l’action moyenne à un niveau imposé, sur un lot d’épisodes ?</p></div>
</div>
<div class="formula">

$$
\text{Niveau 3 :}\quad 139/256=54{,}3\,\%,\qquad
\mathrm{IC}_{95\,\%}^{\mathrm{Wilson}}\approx[48{,}2\,\%;\ 60{,}3\,\%].
$$

<p>Illustration binomiale sur les épisodes des deux checkpoints fixes. Deux seeds ne quantifient pas la variabilité d’un nouvel entraînement.</p>
</div>

<p class="takeaway">Comparer les conditions par seed, avec le niveau et le protocole à l’écran.</p>

<!--
L’intervalle de Wilson utilise les 139 buts sur 256 et l’hypothèse illustrative d’essais binomiaux indépendants. Les départs d’évaluation peuvent être communs aux deux checkpoints ; cet intervalle décrit l’ordre de grandeur de l’incertitude d’échantillonnage sous ce modèle. Il n’est ni un test apparié ni un intervalle sur l’effet d’un changement entre entraînements. Dans la comparaison appariée du pitch, les buts sont une moyenne des taux par itération et les fins sont normalisées par la somme des terminaisons.

Sources · sources-evaluations.md, tir niveau 3 sans bruit ; lot5_pitch_limit/comparaison.md et compare_runs.py ; tests/check_receiving.py.
-->

---

<p class="eyebrow">Tir · curriculum et récompenses</p>

# Le robot apprenait à attendre

<div class="sketch">
  <div class="sketch-row">
    <div class="sketch-box yellow"><strong>Bonus d’approche</strong><span>Amener le ballon dans la zone de frappe</span></div>
    <SketchArrow/>
    <div class="sketch-box red"><strong>Le raccourci</strong><span>Rester dans la zone rapporte à chaque pas</span></div>
    <SketchArrow v-click="1"/>
    <div class="sketch-box green" v-click="1"><strong>Le correctif</strong><span>Faire décroître le bonus avec les itérations</span></div>
  </div>
</div>

<div class="formula" v-click="1">

$$
r_{\mathrm{zone}}=w(k)\,\mathbb 1_{\mathrm{pré}}\,e^{-6\lVert p-p^\star\rVert^2},
\qquad w(k):\ 1{,}5\xrightarrow{k=400}1{,}0\xrightarrow{k=1\,200}0{,}5
$$

<p>Distance entre ballon et zone de frappe dans le repère du robot. k compte les itérations.</p>
</div>

<p class="takeaway" v-click="1">Avant correction, les frappes sont passées de 5 % à 0,3 % en 5 000 itérations.</p>

<!--
Au départ, l’aide d’approche ne diminuait que si le robot montait de niveau. La politique y gagnait à stationner : zone + orientation − temps de frappe valaient jusqu’à 2,25 contre 2,0 pour le terme d’immobilité après frappe. Ce sont les contributions pondérées avant facteur temporel, pas les récompenses totales comparées. Le calendrier fixe dissocie la baisse du bonus des promotions.

Sources · commits 29bb962 et 5458b69 ; src/humanoid_rl/tasks/play_football/mdp/curriculums.py ; docs/playfootball-recompenses-cfd7c3d.excalidraw.
-->

---

<p class="eyebrow">Tir · récompenses</p>

# Regarder le ballon rapportait trop

<div class="sketch">
  <div class="sketch-row">
    <div class="sketch-box yellow"><strong>Bonus initial</strong><span>Récompenser le ballon dans l’image</span></div>
    <SketchArrow/>
    <div class="sketch-box red"><strong>Le raccourci</strong><span>Observer à distance, sans frapper</span></div>
    <SketchArrow v-click="1"/>
    <div class="sketch-box green" v-click="1"><strong>Coût de recherche</strong><span>Pénaliser l’absence de vue au début ou de loin</span></div>
  </div>
</div>

<div class="formula" v-click="1">

$$
r_{\mathrm{vue}}=-0{,}5\,\mathbb 1_{\mathrm{pré}}\,
\mathbb 1_{\neg\mathrm{vu}\,\lor\,d>1\,\mathrm m}\,(1-v_{\mathrm{centré}}),
\qquad v_{\mathrm{centré}}=v\left[0{,}5+0{,}5e^{-(c/0{,}5)^2}\right].
$$

<p>Le score combine visibilité géométrique v et distance c au centre de l’image.</p>
</div>

<p class="takeaway" v-click="1">Une fois le ballon trouvé, le coût disparaît à moins d’un mètre.</p>

<!--
L’image centrale valait un bonus à chaque pas avant frappe. La posture de frappe peut placer le ballon sous le champ de la caméra. Le coût corrigé se déclenche avant frappe jusqu’à la première observation et quand la balle est loin, en conservant une pondération du centrage lorsqu’elle est visible. Le score de visibilité de la récompense utilise la géométrie privilégiée du simulateur, avec occultation. Le signal « déjà vu » suit le détecteur simulé de l’acteur.

Sources · commits 3aa054b et 0f1da67 ; src/humanoid_rl/tasks/play_football/mdp/rewards.py, ball_out_of_view.
-->

---

<p class="eyebrow">Tir · récompenses</p>

# Une frappe devait devenir rentable

<div class="formula">

$$
\mathrm{frappe}=\mathbf 1\!\left[F_{\mathrm{pied}}>10\,\mathrm N\ \land\
\lVert\Delta v_{\mathrm{ballon},xy}\rVert_2>1\,\mathrm{m\,s^{-1}}\right].
$$

</div>
<table class="data-table reward-history">
  <thead><tr><th>Commit</th><th>Problème</th><th>Terme ajouté ou modifié</th><th>Effet observé</th></tr></thead>
  <tbody>
    <tr v-click="1"><td><code>5458b69</code></td><td>Attente en zone</td><td>Poids de la zone décroissant</td><td>Avant · 5 % → 0,3 % de frappes</td></tr>
    <tr v-click="1"><td><code>0f1da67</code></td><td>Observation à distance</td><td>Coût de recherche</td><td>Avant · les deux runs regardent sans frapper</td></tr>
    <tr v-click="2"><td><code>b3f8084</code></td><td>Touches légères comptées</td><td>Contact franc et stabilité sans facteur qualité</td><td>Avant · frapper coûte 3 à 8 points de retour</td></tr>
    <tr v-click="3"><td><code>cfd7c3d</code></td><td>Perte du bonus d’orientation</td><td>Orientation payée après la frappe</td><td>Avant · perte de 1,5 à 3,8 points par épisode</td></tr>
  </tbody>
</table>
<p class="caption" v-click="3">Diagnostics des versions précédentes. Effets individuels des correctifs sans ablation.</p>

<!--
Dans la formule, la force est testée sur l’un des contacts pied–ballon du dernier pas de politique. Le changement de vitesse horizontale est testé sur ce même pas. Revenir aux deux premiers diagnostics au clic 1. Clic 2 : la pondération par la qualité du tir avait évité le raccourci toucher puis se figer, mais rendait coûteux un vrai tir imparfait. La combinaison contact franc et bonus de stabilité non pondéré change cette incitation. Clic 3 : le bonus d’orientation vaut exp[−2(1−x)] avant frappe et 1 après, où x est le cosinus entre l’avant du robot et la direction du ballon. La vitesse de sortie et le but récompensent la précision. Les chiffres « avant » viennent des expériences qui ont motivé chaque changement.

Sources · commits 6c4f062, 41c215a, b3f8084 et cfd7c3d ; docs/playfootball-recompenses-cfd7c3d.excalidraw.
-->

---

<p class="eyebrow">Tir · limiteur de pitch</p>

# Le limiteur change peu les scores de jeu

<div class="split split-wide">
  <div>
    <PitchTable/>
    <p class="caption">Entraînement avec bruit · 1 500 it. · fenêtre finale de 100 itérations</p>
  </div>
  <div class="media video-short">
    <video src="/reference_vs_limiteur.mp4" poster="/reference_vs_limiteur.jpg" controls preload="metadata" playsinline aria-label="Rejeu comparatif avec et sans limiteur de tête"></video>
  </div>
</div>

<div class="split replay-summary">
  <div><strong>Temps en butée · sans → avec</strong><br>s42 · 72 → 1 %<br>s43 · 6 → 0 %</div>
  <div><strong>Fins anticipées · balle aux pieds</strong><br>s42 · 35/128 posé après coup → 3/64 entraîné<br>s43 · 0/64 après entraînement</div>
</div>
<p class="caption">Rejeux sans bruit · temps en butée moyenné sur 3 scénarios de 64 épisodes</p>

<!--
Comparer des paires par seed, au niveau 2 et sur les mêmes 100 dernières itérations d’entraînement. Buts = moyenne des lots d’épisodes terminés ; chutes = (fell_over + base_too_low) / terminaisons totales. Aucun effet net commun sur le jeu dans ces deux paires.
Les 35/128 fins anticipées concernent le checkpoint s42 sans limiteur auquel le limiteur est ajouté pour le rejeu. Les 3/64 et 0/64 concernent les politiques entraînées avec le limiteur. Ces deux campagnes ne constituent pas une comparaison appariée de trajectoires. Le temps en butée mesure des pas vivants à moins de 0,03 rad d’une butée, puis moyenne les trois scénarios. s43 butait peu au départ. Le carton vidéo rapporte aussi des buts en rejeu sans bruit, sur ces scénarios fixes, distincts des taux d’entraînement du tableau.

Sources · lot5_pitch_limit/comparaison.md, Trackio, video/render_video.py et replay_stats.json ; architecte_archive/logs/pitch_replay/smooth_table_c02.txt, near c0.2r2, checkpoint 0fb07a82.
-->

---

<p class="eyebrow">Tir · rejeu après 4 000 itérations</p>

# La demande de pitch dérive

<table class="data-table">
  <thead><tr><th>Rejeu sans bruit</th><th>Seed 42</th><th>Seed 43</th></tr></thead>
  <tbody>
    <tr><td>Pitch demandé, médiane</td><td>3,16 rad</td><td>3,23 rad</td></tr>
    <tr><td>Temps à la borne appliquée (0,594 rad)</td><td>84 %</td><td>91 %</td></tr>
  </tbody>
</table>
<p class="caption">32 environnements × 350 pas · butée mécanique à 0,794 rad</p>
<p class="caption">Paramètre appris · écart-type du canal pitch de 10,2 (s42) et 9,7 (s43)</p>

<div class="formula" v-click="1">

$$
q_{\mathrm{borné}}=\operatorname{clip}(q_{\mathrm{demandé}},q_{\min},q_{\max}),
\quad
c_{\mathrm{excès}}=(q_{\mathrm{demandé}}-q_{\mathrm{borné}})^2 .
$$

<p>Écriture de la borne de position, avant la limitation de vitesse.</p>
</div>

<p class="takeaway" v-click="1">Correctif testé sur CPU · pénaliser l’excès au carré.</p>

<!--
Pour deux demandes au-delà de la même borne, le moteur reçoit la même consigne. La tâche perd le moyen de distinguer ces demandes par leurs conséquences. La tête évite la butée mécanique, mais la politique continue de demander beaucoup trop.
L’écart-type de la seule action de pitch explique la hausse de la moyenne des canaux de 0,65 à 0,93. Pour s42, la moyenne des autres articulations baisse de 0,58 à 0,50. Ces écarts-types sont des paramètres appris, hors bruit injecté pendant le rejeu. Le coût quadratique rend l’excès mesurable. Correctif vérifié sur CPU et run préparé sur Kaggle, sans résultat disponible dans cet instantané. Aucune comparaison à 4 000 itérations sans limiteur n’est disponible ici.

Sources · pipeline-pitch, commit 55aef7e et son diff ; mesures de rejeu effectuées par le pipeline, dont la sortie brute n’a pas été conservée ; lot5_pitch_limit/REPORT.md, session Kaggle.
-->

---

<p class="eyebrow">Tir · entraînement long</p>

# Les deux seeds atteignent le niveau 3

<RunChart kind="tir"/>

<p class="caption">Niveau 3 · ballon arrêté jusqu’à 1,8 m · buts en fin de run : 52 % (s42) et 51 % (s43)</p>
<p class="takeaway">Le curriculum exige plus de 60 % de buts pour monter.</p>

<!--
Courbes du curriculum pendant l’entraînement avec bruit, séries vérifiées de l’itération 0 à 3999. Seeds 42 et 43. Premier niveau entier 1 aux itérations 904 / 971, 2 aux itérations 1376 / 1392 et 3 aux itérations 2606 / 2961. Les valeurs fractionnaires sont les moyennes Trackio lors d’une transition. Les scores de fin sont les moyennes de Metrics/kick/goal_scored aux itérations 3900–3999. La promotion utilise son propre bloc d’épisodes et son seuil goal_rate > 0,60. Les niveaux 0 à 5 ont une balle arrêtée. Le niveau 6 introduit un ballon roulant.

Sources · Trackio, playfootball_pitchlimit_c02r2_4000it_seed42 et seed43 ; src/humanoid_rl/tasks/play_football/mdp/curriculums.py et play_football_env_cfg.py.
-->

---

<p class="eyebrow">Tir · évaluation sans bruit</p>

# Le tir manque encore de précision

<div class="split split-wide">
  <div class="media">
    <video src="/tir_4000it_niveau3.mp4" poster="/tir-niveau3.jpg" controls preload="metadata" playsinline aria-label="Tir du Booster K1 sur ballon arrêté au niveau 3"></video>
    <p class="caption">Exemple filmé au niveau 3 · ballon arrêté</p>
  </div>
  <div>
    <table class="data-table">
      <thead><tr><th>Niveau</th><th>s42 · frappes / buts</th><th>s43 · frappes / buts</th></tr></thead>
      <tbody><tr><td>2</td><td>123 / 76</td><td>123 / 72</td></tr><tr><td>3</td><td>119 / 70</td><td>119 / 69</td></tr><tr><td>6</td><td>51 / 7</td><td>69 / 13</td></tr></tbody>
    </table>
    <p class="caption">128 épisodes par niveau et par seed</p>
  </div>
</div>

<p class="takeaway">Au niveau 6, hors entraînement, les deux seeds marquent moins.</p>

<!--
Tests CPU sans bruit, 128 épisodes par couple seed et niveau. Au niveau 3, 0 et 1 chute ; au niveau 6, 37 et 35. Au niveau 6, la balle peut rouler, la direction d’arrivée varie et la vitesse commandée passe de 2–4 à 3–6 m/s. La distance maximale change aussi de 1,8 à 1,5 m, ainsi que la fraction de ballons initialement hors champ. Les niveaux 4 et 5 n’ont pas été rencontrés. Le test mesure la généralisation au niveau 6 dans son ensemble.

Sources · sources-evaluations.md, eval4000.py ; play_football_env_cfg.py, niveaux du tir ; vidéo tir_4000it_niveau3.mp4.
-->

---

<p class="eyebrow">Réception · définir la réussite</p>

# Amortir le ballon, puis le garder jouable

<div class="sketch">
  <div class="sketch-row">
    <div class="sketch-box"><strong>Balle roulante</strong><span>Arrive par le sol</span></div>
    <SketchArrow/>
    <div class="sketch-box green"><strong>Premier contact</strong><span>Un pied ralentit le ballon</span></div>
    <SketchArrow/>
    <div class="sketch-box yellow"><strong>Contrôle</strong><span>Le ballon reste jouable sans second contact</span></div>
  </div>
</div>
<div class="grid-three" style="margin-top: 17px">
  <div class="paper-card"><strong>Niveau 0 · ±8°</strong><p>0,90–1,10 m/s au tirage<br>0,60 s de contrôle</p></div>
  <div class="paper-card"><strong>Niveau 1 · ±20°</strong><p>1,05–1,40 m/s au tirage<br>0,80 s de contrôle</p></div>
  <div class="paper-card"><strong>Niveau 2 · ±32°</strong><p>1,25–1,65 m/s au tirage<br>1,00 s de contrôle</p></div>
</div>

<p class="takeaway">Dès le niveau 1, le contrôle dure plus longtemps dans une zone plus serrée.</p>

<!--
La réception n’est pas un tir faible. Il faut prendre un ballon déjà mobile, lui retirer de la vitesse avec un pied, puis tenir une fenêtre de contrôle sans le pincer ni le retoucher. Le curriculum élargit notamment les angles, décalages et vitesses, puis resserre la fenêtre de contrôle.

Sources · architecte-skill/logs/next_skill/PLAN.md, sections « Contrat de la tâche » et « Curriculum et métriques » ; src/humanoid_rl/tasks/receiving/mdp/commands.py et receiving_env_cfg.py.
-->

---

<p class="eyebrow">Réception · règle de contact</p>

# Un pas de plus pour juger l’amorti

<div class="split">
  <div class="metric-list">
    <div class="metric-line"><strong>0/64 réussites</strong><span>Témoin à action nulle · niveau 0</span></div>
    <div class="metric-line"><strong>9/64 réussites</strong><span>Témoin maintenu debout · niveau 0</span></div>
  </div>
  <div class="sketch" v-click="1">
    <div class="sketch-row"><div class="sketch-box red"><strong>20/32</strong><span>Contacts valides au pas 1</span></div><SketchArrow/><div class="sketch-box green"><strong>27/32</strong><span>Contacts valides au pas 2</span></div></div>
    <p class="sketch-note">Au pas 2, 19 des 27 retouchent pendant la grâce.</p>
    <p class="caption">Robot passif · mêmes 32 départs · contact d’environ deux pas</p>
  </div>
</div>

<p class="takeaway" v-click="1">La fenêtre de contrôle s’ouvre seulement après la grâce, sans second contact.</p>

<!--
Les témoins ne sont pas des politiques apprises. Ils séparent la réussite mécanique passive de la réussite de la tâche. Les 32 cas sont appariés. Lorsque la mesure d’amorti passe à touch_step + 1, 28/32 passent le seuil de vitesse, un contact à deux pieds est rejeté, d’où 27/32 valides. Parmi eux 19 ont un second contact dans la fenêtre de grâce et ne livrent donc pas une réception valable. Le test vise le premier contact, pas le taux final de réception.

Sources · pipeline-reception/logs/receiving/REPORT.md, « Politique nulle » et « Décidé par Martin » ; commit 51d3e48.
-->

---

<p class="eyebrow">Réception · premier run</p>

# Le bruit d’exploration a dérivé

<RunChart kind="bruit"/>

<p class="caption">Run initial · premières traces à l’itération 300 (s17) et 200 (s29)</p>
<p class="takeaway">Les deux politiques initiales deviennent de plus en plus bruyantes.</p>

<!--
Lire l’axe vertical : il s’agit de l’écart-type de distribution des actions, en unités de l’action normalisée, et non d’un taux de réussite. Les deux courbes initiales commencent à leur première itération disponible sur Trackio, à 300 pour s17 et à 200 pour s29. À l’itération 1500, elles sont respectivement à 2,07 et 2,24. La comparaison avec les segments bas du run corrigé sera reprise après le balayage contrôlé.

Sources · Trackio, Policy/mean_std, receive-full-20261223-105021_s17/s29, receive-full-20261223-131433_s17/s29 et receive-full-20261223-135224_s17/s29. Un point toutes les dix itérations, extrémités conservées, aucune interpolation de la coupure de reprise.
-->

---

<p class="eyebrow">Réception · premier run</p>

# Avec le bruit, le contrôle se dégrade

<div class="split noise-test">
  <div>
    <table class="data-table">
      <thead><tr><th>Écart-type</th><th>Réussites</th><th>‖Δa‖² brut</th></tr></thead>
      <tbody><tr><td>0</td><td>96/96</td><td>33</td></tr><tr><td>0,62</td><td>95/96</td><td>74</td></tr><tr><td>1,03</td><td>90/96</td><td>139</td></tr><tr><td>2,07</td><td>51/96</td><td>334</td></tr></tbody>
    </table>
    <p class="caption">Même checkpoint · niveau 0 · plafond 25</p>
  </div>
  <div class="metric-list">
    <div class="metric-line"><strong>Niveau 0 · 99,8 % / 99,4 %</strong><span>Évaluation sans bruit, s17 / s29</span></div>
    <div class="metric-line"><strong>Niveau 1 · 28 % / 16 %</strong><span>512 épisodes par niveau et par seed · it. 1 500</span></div>
    <div class="metric-line"><strong>En entraînement</strong><span>s17 reste au niveau 0. s29 passe environ 35 itérations au niveau 1 puis redescend.</span></div>
  </div>
</div>

<div class="formula">

$$
r_{\Delta a,t}=-w\min\!\bigl(\lVert a_t-a_{t-1}\rVert_2^2,\ C\bigr)
$$

<p>La variation brute moyenne dépasse le plafond même sans bruit d’action.</p>
</div>

<p class="takeaway">L’entropie pousse σ vers le haut. La pénalité saturée cesse de le freiner.</p>

<!--
Le balayage garde un checkpoint et 96 épisodes par condition. L’écart-type 2,07 est celui du premier run s17 à 1500 selon la source. Une moyenne brute supérieure à 25 ne donne pas la fraction exacte des pas saturés. Sur chaque pas saturé, le terme action_rate ne distingue plus deux variations au-dessus du plafond. L’optimisation conserve néanmoins le bonus d’entropie, qui favorise une gaussienne plus large. s29 transite vers le niveau 1 à 1340, vaut exactement 1 de 1341 à 1375, transite vers le niveau 0 à 1376 et vaut exactement 0 à 1377. s17 reste au niveau 0.

Sources · Trackio, receive-full-20261223-105021_s17/s29 et eval_l0/eval_l1 ; sources-evaluations.md ; bruit.md ; commit d34747f.
-->

---

<p class="eyebrow">Réception · redémarrage depuis zéro</p>

# Après correction, le robot reçoit debout

<div class="video-pair media">
  <div>
    <video src="/controle_1500it_niveau0.mp4" poster="/controle_1500it_niveau0.jpg" controls preload="metadata" playsinline aria-label="Ancien run de réception, posture en grande fente"></video>
    <p class="caption">Ancien run · niveau 0 · it. 1 500 · grande fente</p>
  </div>
  <div>
    <video src="/nouveau_450it_s17_niveau0.mp4" poster="/nouveau_450it_s17_niveau0.jpg" controls preload="metadata" playsinline aria-label="Run de réception corrigé, seed 17, posture droite"></video>
    <p class="caption">Run corrigé · niveau 0 · s17, it. 450</p>
  </div>
</div>

<p class="caption">Coût brut moyen avant plafonnement, it. 440–459 · s17 : 1,25 → 0,38 · s29 : 0,96 → 0,44</p>

<p class="takeaway">Reparti de zéro, le bruit passe de 1,00 à 0,89 vers l’itération 450.</p>

<!--
Les vidéos illustrent deux postures à des itérations différentes. La seed de la vidéo ancienne n’est pas identifiée dans le fichier. En revanche la somme des cinq Metrics/receive/cost_*_per_s, moyennée sur les mêmes itérations 440–459 à chaque seed, baisse dans les deux cas. Elle inclut posture, vitesse angulaire du tronc, auto-collisions, limites articulaires et glissement du pied. Comparer les fréquences de saturation serait biaisé : le plafond a changé de 0,1 à 1. Les changements incluent action_rate, entropie, plafond de mouvement et pénalités d’échec. La comparaison groupée ne permet pas de les isoler.

Sources · commits d34747f, 8eb1215, fe9816e, 7aa3788 et b7214e8 ; pipeline-reception/logs/receiving/REPORT.md ; Trackio, receive-full-20261223-105021_s17/s29 et 131433_s17/s29 ; vidéos controle_1500it_niveau0.mp4 et nouveau_450it_s17_niveau0.mp4.
-->

---

<p class="eyebrow">Réception · entraînement avec bruit</p>

# Le niveau 1 demandait du temps

<RunChart kind="reception"/>

<p class="takeaway">La descente de niveau dépend désormais des chutes répétées.</p>

<!--
Première transition vers le niveau 1, it. 732 pour s17 (moyenne de niveau 0,958 sur le lot, premier niveau entièrement à 1 à 733) et 774 pour s29. Les deux seeds ont fait plusieurs allers-retours avec l’ancienne règle, qui rétrogradait dès que la réussite baissait. Le nouveau critère requiert une série prolongée de blocs avec trop de chutes. À partir de 1000, on retient la reprise avec la nouvelle règle et on écarte les pas superposés de l’ancienne branche s29. Les traces sont arrêtées à 1500 pour rester sur le même instantané que les évaluations.

Sources · Trackio, receive-full-20261223-131433_s17/s29 et receive-full-20261223-135224_s17/s29 ; journaux Modal correspondants ; commit 19fc0ae ; résultats en cours, 23/12/2026.
-->

---

<p class="eyebrow">Réception · évaluation provisoire</p>

# Après reprise, le niveau 0 recule

<ReceptionUpdate/>

<p class="takeaway">Les deux seeds reculent au niveau 0 par rapport au premier run, surtout s29.</p>

<!--
Évaluation sans bruit, niveau forcé, 512 départs par combinaison seed et niveau, seed de départ 701. Numérateurs s17 : 449, 166, 1 ; s29 : 275, 123, 5. Le premier run à 1500 avait 99,8 % / 99,4 % au niveau 0. Le recul est compatible avec un oubli, mais comparer deux runs aux réglages différents ne démontre pas à lui seul un oubli au sein du run corrigé. Les valeurs sont figées au checkpoint 1500, datées du 23 décembre 2026.

Sources · Trackio, receive-full-20261223-135224_s17/s29_eval_l0/l1/l2, step 1500 ; journal de lancement Modal et tests/check_receiving.py pour le protocole.
-->

---

<p class="eyebrow">Infrastructure</p>

# Reprendre une seed après une préemption

<div class="sketch">
  <div class="sketch-row">
    <div class="sketch-box"><strong>Kaggle</strong><span>Entraînements de tir</span></div>
    <div class="sketch-box purple"><strong>Modal</strong><span>Réception, checkpoints, reprises</span></div>
    <SketchArrow/>
    <div class="sketch-box green"><strong>Trackio local</strong><span>Ramener et comparer les traces</span></div>
  </div>
</div>
<p class="caption">Modal L4 · 512 env. par seed · 2,04 à 2,2 s/itération · ≈ 1,80 $/h pour deux seeds</p>

<p class="takeaway">La reprise s’appuie sur un checkpoint validé et son état associé.</p>

<!--
Les tentatives peuvent être préemptées au milieu d’un entraînement. Le runner conserve des états vérifiables et repart du dernier état exploitable. Les identifiants de tentative changent, l’axe correspond toujours aux itérations effectives du run. Pour la courbe corrigée, les deux plages d’itérations restent séparées : le changement de règle du curriculum est un redémarrage checkpoint explicite, distinct d’une préemption automatique.
Modal, deux seeds sur L4, environ 1,80 $/h ; relevé ponctuel de 4,38 $ le 23/12 à 15 h 09.

Sources · pipeline-reception/logs/receiving/HANDOFF.md ; logs/modal des runs ; scripts/modal_receiving.py, commits 5decf66 et afb6beb ; lot5_pitch_limit/REPORT.md, suivi Trackio ; relevé Modal du 23/12.
-->

---
class: closing-slide
---

<p class="eyebrow">Bilan · expériences en simulation</p>

# Les prochains tests doivent<br>préserver les acquis

<div class="grid-three">
  <div class="paper-card"><strong>Tir</strong><p>Mesurer la précision et la généralisation sur balle roulante.</p></div>
  <div class="paper-card"><strong>Réception</strong><p>Apprendre le niveau 1 et vérifier régulièrement le niveau 0.</p></div>
  <div class="paper-card"><strong>Pitch</strong><p>Entraîner avec le coût d’excès et mesurer la commande de tête.</p></div>
</div>

<p class="caption" style="margin-top: 20px !important">Échelle réception · ≈ 74 millions de pas par seed prévus ici · ≈ 8 milliards au dernier jalon Joga (MIT)</p>

<p class="takeaway">Quand le comportement surprend, examiner ce que l’acteur voit et ce que la récompense paie.</p>

<!--
Le run de réception planifié ici fait 512 × 24 × 6000 = 73 728 000 pas par seed. Pour Joga, notre fiche JogaSkill rapporte 16 384 environnements et 24 pas/env/itération dans le tableau IV ; le tableau VII place le dernier palier de réception à 20 000 itérations. Notre calcul donne 7 864 320 000 pas jusqu’à ce palier, pas le volume total du projet Joga. Les budgets ne suffisent pas à comparer les résultats : Joga utilise un autre robot et rapporte aussi des démonstrations sur matériel.

Sources · playfootball-vision-poc/docs/JogaSkill/README.md, tableaux IV et VII ; https://joga.csail.mit.edu/ ; architecte-skill/logs/next_skill/PLAN.md, run complet ; pipeline-pitch, commit 55aef7e.
-->
