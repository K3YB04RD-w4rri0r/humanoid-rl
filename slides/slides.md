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

<p>La moyenne dépend de l’observation. L’écart-type appris règle l’exploration par articulation.</p>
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

<p>Le critique prédit un retour actualisé avec son observation enrichie.</p>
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
Dans l’écriture GAE, d désigne ici une terminaison sans bootstrap. Les troncatures de temps ont un traitement distinct dans le runner. C’est la formule récursive de l’avantage avant sa normalisation pour l’optimisation.

Sources · src/humanoid_rl/tasks/play_football/config/k1/rl_cfg.py ; tests/check_receiving.py, mode d’évaluation ; Schulman et al., PPO (arXiv:1707.06347).
-->

---

<p class="eyebrow">Apprendre à agir · mise à jour</p>

# PPO borne le gain d’une mise à jour

<div class="formula">

$$
\rho_t(\theta)=\frac{\pi_\theta(a_t\mid o_t^\pi)}
 {\pi_{\theta_{\mathrm{old}}}(a_t\mid o_t^\pi)}
$$

$$
L^{\mathrm{clip}}(\theta)=\mathbb E_t
\!\left[\min\!\left(
\rho_t\widehat A_t,\,
\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\widehat A_t
\right)\right].
$$

</div>
<div class="sketch" style="margin-top: 17px" v-click>
  <p class="sketch-note" style="margin-top: 0 !important">Avantage positif ? Au-delà d’un ratio de 1,2, le terme ne paie plus d’augmentation.</p>
</div>

<p class="takeaway">Le clip porte sur l’objectif PPO. Les consignes moteur suivent un autre mécanisme.</p>

<!--
Le ratio compare la vraisemblance d’une action de la trajectoire sous la politique candidate à celle sous la politique de collecte. Pour un avantage positif, augmenter le ratio améliore le terme jusqu’à 1 + epsilon = 1,2. Pour un avantage négatif, diminuer le ratio améliore le terme jusqu’à 1 − epsilon. L’objectif complet ajoute un terme de perte du critique et un bonus d’entropie. Le clip est une modification de l’objectif, pas une contrainte stricte sur chaque ratio ni sur l’action.

Sources · Schulman et al., PPO (arXiv:1707.06347), équation 7 ; src/humanoid_rl/tasks/play_football/config/k1/rl_cfg.py, clip_param=0.2.
-->

---

<p class="eyebrow">Vision active</p>

# Où est le ballon entre deux images ?

<div class="sketch">
  <div class="sketch-row">
    <div class="sketch-box"><strong>Caméra de tête</strong><span>Boîte détectée simulée</span></div>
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

<p>Par axe, l’état contient position et vitesse. La mesure projetée observe la position.</p>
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

<p class="takeaway" v-click="1">Auditer aussi les variables dérivées que reçoit l’acteur.</p>

<!--
Cas concret. Si le ballon invisible se déplace latéralement, la consigne calculée entre sa position vraie et le but pivote. Même sans mesure caméra, ce pivot apporte un indice. Le correctif part d’une direction fixée pour l’épisode, puis oriente la consigne depuis l’estimation. La consigne vraie reste disponible pour juger la frappe et calculer la récompense.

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
\widehat p=\frac{\#\,\text{épisodes réussis}}{\#\,\text{épisodes évalués}}
$$

<p>Le nombre de seeds renseigne la variabilité de l’entraînement. Le nombre d’épisodes renseigne la mesure d’un checkpoint.</p>
</div>

<p class="takeaway">Comparer les conditions par seed, avec le niveau et le protocole à l’écran.</p>

<!--
Le taux d’évaluation estime une probabilité conditionnelle au checkpoint, au niveau forcé et aux départs choisis. Deux seeds fournissent deux réplications descriptives. Augmenter le nombre d’épisodes d’un checkpoint ne remplace pas d’autres entraînements. Dans la comparaison appariée du pitch, les buts sont une moyenne des taux par itération et les fins sont normalisées par la somme des terminaisons. Les échantillons sans bruit d’action ne sont pas directement comparables aux taux pendant le curriculum.

Sources · run-wandb-kaggle/logs/perception/lot5_pitch_limit/comparaison.md et compare_runs.py ; tests/check_receiving.py, évaluation sur départs fixes.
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

<p class="takeaway" v-click="1">Le curriculum de difficulté peut avancer quand les buts arrivent.</p>

<!--
Le curriculum augmente notamment la distance du ballon et la vitesse demandée. Au départ, l’aide d’approche ne diminuait que si le robot montait de niveau. Or la politique pouvait gagner en stationnant près du ballon. Le niveau ne montait jamais et le bonus ne baissait jamais. On a découplé le calendrier d’atténuation de cette aide du franchissement des niveaux.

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

<p class="takeaway" v-click="1">De près, le ballon peut sortir du cadre pendant l’approche.</p>

<!--
L’image centrale valait un bonus à chaque pas avant frappe. La posture de frappe peut placer le ballon sous le champ de la caméra. Le robot gagne alors à regarder la balle de loin. La correction introduit un coût quand la balle n’est pas encore trouvée ou quand elle est loin et hors champ. On distingue aussi une perte après plusieurs images manquées d’une détection manquée isolée.

Sources · commits 3aa054b et 0f1da67 ; src/humanoid_rl/tasks/play_football/mdp/rewards.py, ball_out_of_view.
-->

---

<p class="eyebrow">Tir · récompenses</p>

# Une frappe devait devenir rentable

<div class="grid-three">
  <div class="paper-card"><strong>Se placer</strong><p>Face au ballon, à distance de frappe.</p></div>
  <div class="paper-card" v-click="1"><strong>Frapper franchement</strong><p>Contact du pied et variation nette de vitesse du ballon.</p></div>
  <div class="paper-card" v-click="2"><strong>Finir stable</strong><p>Garder l’incitation à rester debout après la frappe.</p></div>
</div>
<div class="sketch" style="margin-top: 21px" v-click="3">
  <p class="sketch-note" style="margin-top: 0 !important">Le bonus d’orientation reste acquis après une frappe franche.</p>
</div>

<p class="takeaway" v-click="3">La direction du tir et le but récompensent toujours la précision.</p>

<!--
Clic 1. Au début, un contact léger comptait comme frappe et coupait les récompenses d’approche. Une frappe claire exige aussi un changement de vitesse du ballon. L’étape est importante pour empêcher la politique de toucher doucement et de se figer.
Clic 2. L’incitation à rester immobile debout avait été pondérée par la qualité du tir pour bloquer un premier raccourci. Avec la règle du contact franc, on peut rétablir le bonus de stabilité sans ce facteur. Les relectures CPU montrent que la stabilité après frappe reste un apprentissage.
Clic 3. Même après cette correction, le terme face_ball disparaissait lors de la frappe. Garder sa valeur après un contact franc évite de payer moins pour avoir frappé. La vitesse de sortie et le but gardent la charge de l’orientation du tir.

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

<p class="takeaway">Balle aux pieds, la politique doit s’adapter au limiteur.</p>

<!--
Comparer des paires par seed, au niveau 2 et sur les mêmes 100 dernières itérations d’entraînement. Buts = moyenne des lots d’épisodes terminés ; chutes = (fell_over + base_too_low) / terminaisons totales. Aucun effet net commun sur le jeu dans ces deux paires.
Dans le rejeu sans bruit, balle aux pieds, ajouter le limiteur à une ancienne politique donne 27 % de fins anticipées dans le cas signalé par le coordinateur. Après entraînement avec le limiteur, 5 % et 0 % pour les seeds 42 et 43. La synthèse ne documente pas la taille du lot de ce rejeu ciblé. La vidéo compare des politiques entraînées et montre un exemple par scénario.

Sources · run-wandb-kaggle/logs/perception/lot5_pitch_limit/comparaison.md ; extraction Trackio ; video/render_video.py et replay_stats.json ; brief du coordinateur pour le rejeu avec limiteur ajouté après coup.
-->

---

<p class="eyebrow">Tir · rejeu après 4 000 itérations</p>

# La tête est protégée, la demande dérive

<table class="data-table">
  <thead><tr><th>Rejeu sans bruit</th><th>Seed 42</th><th>Seed 43</th></tr></thead>
  <tbody>
    <tr><td>Pitch demandé, médiane</td><td>3,16 rad</td><td>3,23 rad</td></tr>
    <tr><td>Temps à la borne appliquée (0,594 rad)</td><td>84 %</td><td>91 %</td></tr>
    <tr><td>Écart-type appris du canal pitch</td><td>10,2</td><td>9,7</td></tr>
  </tbody>
</table>
<p class="caption">32 environnements × 350 pas · butée mécanique à 0,794 rad</p>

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
L’écart-type de la seule action de pitch explique la hausse de la moyenne des canaux de 0,65 à 0,93. Pour s42, la moyenne des autres articulations baisse de 0,58 à 0,50. Ces écarts-types sont des paramètres appris, pas du bruit injecté pendant le rejeu. Le coût quadratique rend à nouveau l’excès mesurable. Correctif vérifié sur CPU, entraînement avec la correction encore à faire. Il n’existe pas de comparaison à 4 000 itérations sans limiteur.

Sources · pipeline-pitch, commit 55aef7e et son diff ; mesures de rejeu transmises par le coordinateur.
-->

---

<p class="eyebrow">Tir · entraînement long</p>

# Les deux seeds atteignent le niveau 3

<RunChart kind="tir"/>

<p class="takeaway">Au niveau 3, le ballon est encore arrêté, jusqu’à 1,8 m du robot.</p>

<!--
Courbes du curriculum pendant l’entraînement avec bruit, séries vérifiées de l’itération 0 à 3999. Seeds 42 et 43. Premier niveau entier 1 aux itérations 904 / 971, 2 aux itérations 1376 / 1392 et 3 aux itérations 2606 / 2961. Les valeurs fractionnaires sont les moyennes Trackio lors d'une transition. Ici les niveaux 0 à 5 ont une balle arrêtée. À partir du niveau 6, elle roule.

Sources · trackio/humanoid-rl.db, runs playfootball_pitchlimit_c02r2_4000it_seed42 et seed43, Curriculum/kick_levels/level ; src/humanoid_rl/tasks/play_football/mdp/curriculums.py ; synthèse chiffrée du coordinateur.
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
      <thead><tr><th>Niveau</th><th>Frappes</th><th>Buts</th></tr></thead>
      <tbody><tr><td>2</td><td>96 %</td><td>58 %</td></tr><tr><td>3</td><td>93 %</td><td>54 %</td></tr><tr><td>6 · roulant</td><td>47 %</td><td>8 %</td></tr></tbody>
    </table>
    <p class="caption">256 épisodes par niveau · niveau 6 jamais entraîné</p>
  </div>
</div>

<p class="takeaway">Balle roulante, la qualité du geste se dégrade aussi.</p>

<!--
Montrer une frappe ou un raté. Les scores fournis pour l’évaluation sont des taux sur 256 épisodes par niveau sans bruit d’action. Le niveau 3 donne une chute sur 256. Au niveau 6, 28 % de chutes. Les seeds d’entraînement sont 42 et 43 ; la synthèse d’évaluation fournie n’identifie pas la seed du checkpoint ni ne ventile les scores par seed. Éviter d’interpréter ces chiffres comme une moyenne des deux.

Sources · synthèse chiffrée du coordinateur, « Tir, 4000 it. » ; vidéo tir_4000it_niveau3.mp4.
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
  <div class="paper-card"><strong>Niveau 0</strong><p>Trajectoires proches de l’axe.</p></div>
  <div class="paper-card"><strong>Niveau 1</strong><p>Angles et vitesses plus variés.</p></div>
  <div class="paper-card"><strong>Niveau 2</strong><p>Arrivées plus difficiles, contrôle plus serré.</p></div>
</div>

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
    <div class="metric-line"><strong>30/256 réussites</strong><span>Témoin maintenu debout · niveau 0</span></div>
  </div>
  <div class="sketch" v-click="1">
    <div class="sketch-row"><div class="sketch-box red"><strong>20/32</strong><span>Contacts valides au pas 1</span></div><SketchArrow/><div class="sketch-box green"><strong>27/32</strong><span>Contacts valides au pas 2</span></div></div>
    <p class="sketch-note">Mêmes départs, mesure après l’impact.</p>
  </div>
</div>

<p class="takeaway" v-click="1">Un contact valide ouvre le test de contrôle.</p>

<!--
Les témoins ne sont pas des politiques apprises. Ils séparent la réussite mécanique passive de la réussite de la tâche. Les 32 cas sont appariés. Lorsque la mesure d’amorti passe à touch_step + 1, 28/32 passent le seuil de vitesse, un contact à deux pieds est rejeté, d’où 27/32 valides. Parmi eux 19 ont un second contact dans la fenêtre de grâce et ne livrent donc pas une réception valable. Le test vise le premier contact, pas le taux final de réception.

Sources · pipeline-reception/logs/receiving/REPORT.md, « Politique nulle » et « Décidé par Martin » ; commit 51d3e48 ; témoin debout dans le brief du coordinateur.
-->

---

<p class="eyebrow">Réception · premier run</p>

# Le bruit d’exploration a dérivé

<RunChart kind="bruit"/>

<p class="takeaway">Les deux politiques initiales deviennent de plus en plus bruyantes.</p>

<!--
Lire l’axe vertical : il s’agit de l’écart-type de distribution des actions, en unités de l’action normalisée, et non d’un taux de réussite. Les deux courbes initiales commencent à leur première itération disponible sur Trackio, à 300 pour s17 et à 200 pour s29. À l’itération 1500, elles sont respectivement à 2,07 et 2,24. La comparaison avec les segments bas du run corrigé sera reprise après le balayage contrôlé.

Sources · Trackio, Policy/mean_std, receive-full-20261223-105021_s17/s29, receive-full-20261223-131433_s17/s29 et receive-full-20261223-135224_s17/s29. Un point toutes les dix itérations, extrémités conservées, aucune interpolation de la coupure de reprise.
-->

---

<p class="eyebrow">Réception · premier run</p>

# Avec le bruit, le contrôle se dégrade

<div class="split">
  <div>
    <table class="data-table">
      <thead><tr><th>Même politique · niveau 0</th><th>Réussites</th></tr></thead>
      <tbody><tr><td>Écart-type 0</td><td>96/96</td></tr><tr><td>0,62</td><td>95/96</td></tr><tr><td>1,03</td><td>90/96</td></tr><tr><td>2,07</td><td>51/96</td></tr></tbody>
    </table>
  </div>
  <div class="metric-list">
    <div class="metric-line"><strong>Niveau 0 · 99,8 % / 99,4 %</strong><span>Évaluation sans bruit, s17 / s29</span></div>
    <div class="metric-line"><strong>Niveau 1 · 28 % / 16 %</strong><span>512 épisodes par niveau et par seed · it. 1 500</span></div>
    <div class="metric-line"><strong>En entraînement</strong><span>Exploration montée à 2,07 / 2,24 · curriculum bloqué au niveau 0</span></div>
  </div>
</div>

<div class="formula">

$$
r_{\Delta a,t}=-w\min\!\bigl(\lVert a_t-a_{t-1}\rVert_2^2,\ C\bigr)
$$

<p>Au-dessus du plafond, augmenter la variation ne change plus cette pénalité.</p>
</div>

<p class="takeaway">À fort bruit, des actions très différentes coûtaient la même chose.</p>

<!--
Le balayage garde une politique et 96 épisodes par condition. La synthèse ne documente pas explicitement l’identifiant du checkpoint du balayage. Le rapport Pipeline identifie s17 à 1 500 pour une autre mesure à std 2,07. Ne pas fusionner ces protocoles sans preuve.
Expliquer le plafonnement : quand action_rate est déjà au plafond, agiter davantage les articulations ne coûte rien de plus sur ce terme. Même problème de signal pour la posture en grande fente : le coût restait voisin de sa borne sur presque tout l’épisode. C’est le même motif d’un signal devenu plat que pour le limiteur de pitch, avec une origine différente. Le rapport CPU à la configuration corrigée rapporte d’autres fréquences de saturation (selon sa mesure).

Sources · Trackio, receive-full-20261223-105021_s17 et s29, Policy/mean_std à 1500 (2,0664 et 2,2387), runs eval_l0/eval_l1 ; brief du coordinateur, balayage et diagnostic ; pipeline-reception/logs/receiving/REPORT.md, « Saturation ».
-->

---

<p class="eyebrow">Réception · redémarrage depuis zéro</p>

# Les coûts corrigés changent la posture

<div class="video-pair media">
  <div>
    <video src="/controle_1500it_niveau0.mp4" poster="/controle_1500it_niveau0.jpg" controls preload="metadata" playsinline aria-label="Ancien run de réception, posture en grande fente"></video>
    <p class="caption">Ancien run · niveau 0 · grande fente</p>
  </div>
  <div>
    <video src="/nouveau_450it_s17_niveau0.mp4" poster="/nouveau_450it_s17_niveau0.jpg" controls preload="metadata" playsinline aria-label="Run de réception corrigé, seed 17, posture droite"></video>
    <p class="caption">Run corrigé · niveau 0 · s17, it. 450</p>
  </div>
</div>

<div style="margin-top: 14px"><ReceptionUpdate initial/></div>

<p class="takeaway">L’écart-type redescend à 0,89 vers 450 itérations.</p>

<!--
Montrer d’abord la fente, puis la réception plus droite. Le cap de posture était presque constamment atteint selon la mesure initiale ; vers 450 itérations, il est atteint dans 5 à 7 % des cas selon la synthèse. Le run corrigé repart de zéro. Les changements sont groupés : coût de variation des actions réduit, bonus d’entropie réduit, plafond de mouvement relevé et échecs graves davantage pénalisés. On ne peut pas attribuer le résultat à un seul changement.

Sources · commits d34747f, 8eb1215, fe9816e, 7aa3788 et b7214e8 ; pipeline-reception/logs/receiving/REPORT.md ; Trackio, receive-full-20261223-131433_s17/s29, std vers itération 450 ; évaluations provisoires et médias transmis par le coordinateur.
-->

---

<p class="eyebrow">Réception · entraînement avec bruit</p>

# Le niveau 1 demandait du temps

<RunChart kind="reception"/>

<p class="takeaway">La descente de niveau dépend désormais des chutes répétées.</p>

<!--
Première transition vers le niveau 1, it. 732 pour s17 (moyenne de niveau 0,958 sur le lot, premier niveau entièrement à 1 à 733) et 774 pour s29. La règle initiale rétrogradait trop vite dès que la réussite baissait après la montée. Les deux seeds ont fait plusieurs allers-retours entre niveaux 0 et 1. Le nouveau critère requiert une série prolongée de blocs avec trop de chutes. Les segments de reprise démarrent à l’itération 1000 sur le même axe, sans interpolation entre les fichiers et avec un changement de code.

Sources · Trackio, receive-full-20261223-131433_s17/s29 et receive-full-20261223-135224_s17/s29 ; journaux Modal correspondants ; commit 19fc0ae ; résultats en cours, 23/12/2026.
-->

---

<p class="eyebrow">Réception · évaluation provisoire</p>

# Monter d’un niveau peut coûter le précédent

<ReceptionUpdate/>

<p class="takeaway">La seed 29 montre un signe d’oubli du niveau 0.</p>

<!--
Forcer les deux niveaux en évaluation sans bruit, avec 192 épisodes par combinaison seed-niveau. Le recul de s29 au niveau 0 par rapport au jalon initial est compatible avec un oubli pendant l’apprentissage du niveau 1. Les scores au niveau 1 restent modestes. Le run est encore en cours le 23 décembre 2026. Revoir les résultats avant la présentation en mettant à jour metrics/reception-en-cours.json.

Sources · résultats du jalon 1400 transmis par le coordinateur ; protocole d’évaluation tests/check_receiving.py.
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
Modal, deux seeds sur L4, environ 1,80 $/h ; coût mesuré de 4,38 $ le 23/12 à 15 h 09. C’est un relevé ponctuel du coordinateur.

Sources · pipeline-reception/logs/receiving/HANDOFF.md ; logs/modal des runs ; scripts/modal_receiving.py, commits 5decf66 et afb6beb ; run-wandb-kaggle/logs/perception/lot5_pitch_limit/REPORT.md, suivi Trackio ; relevé du coordinateur.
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
