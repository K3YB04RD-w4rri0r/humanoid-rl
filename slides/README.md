# Expériences humanoid-rl

Présentation Slidev en français, au format 16:9. Les notes orales, les protocoles et les sources sont dans [slides.md](slides.md).

## Ouvrir et présenter

Depuis la racine du dépôt, avec Node.js 22 et pnpm 10.

```sh
pnpm --dir slides install --frozen-lockfile
pnpm --dir slides dev --port 3030
```

Ouvrir [la projection](http://localhost:3030/1) et [la vue présentateur](http://localhost:3030/presenter/1) dans le même profil Chrome. Garder la projection côté public. Utiliser **→** pour révéler les étapes et avancer, **←** pour revenir. Lancer les vidéos avec leurs commandes intégrées.

Pour un essai rapide, avancer sur les slides de l’acteur et du critique. Les éléments du schéma apparaissent au fil des clics et les notes suivent le numéro de slide. Ouvrir ensuite la slide du tir au niveau 3 et lire quelques secondes de vidéo. Si la vue présentateur ne suit pas la projection, vérifier que les deux fenêtres utilisent le même profil et la même adresse `localhost:3030`.

## Construire et exporter

```sh
pnpm --dir slides build
pnpm --dir slides export --executable-path '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
```

L’export CLI écrit `slides/slides-export.pdf`. Adapter le chemin de Chrome sur les autres systèmes ou utiliser [l’exportateur Slidev dans Chrome](http://localhost:3030/export) pendant que le serveur tourne. Les vidéos ont des images fixes pour le PDF. Pour les animations et la lecture vidéo, présenter depuis Slidev.

## Mettre à jour la réception

- Modifier [metrics/reception-en-cours.json](metrics/reception-en-cours.json) pour les évaluations provisoires. Documenter le nouveau jalon et sa source dans les notes des slides concernées.
- Régénérer [metrics/trackio.json](metrics/trackio.json) à partir d’une copie locale de Trackio. Conserver la base dans `slides/.cache/` et vérifier son intégrité avant extraction.

```sh
mkdir -p slides/.cache
L=/Users/martinpotier/orca/workspaces/humanoid-rl/run-wandb-kaggle/logs/perception/lot5_pitch_limit
sqlite3 "file:$L/trackio/humanoid-rl.db?mode=ro" ".backup slides/.cache/trackio.db"
sqlite3 slides/.cache/trackio.db 'PRAGMA integrity_check'
python3 slides/scripts/extract_trackio.py slides/.cache/trackio.db slides/metrics/trackio.json
```

Si l’ouverture en lecture seule échoue avec une base WAL active ou sans accès aux fichiers associés, utiliser une sauvegarde cohérente fournie par le processus qui écrit. L’instantané de ce deck a été obtenu après un échec d’ouverture directe sous sandbox. La base principale a été copiée lorsque le WAL était absent et que taille, mtime et ctime restaient stables pendant la copie. Le backup SQLite et le contrôle d’intégrité ont ensuite tourné sur la copie locale.

L’extraction conserve l’axe `step` d’origine. Les runs de tir couvrent 0 à 3 999. Les courbes de réception sont figées au jalon 1 500. La reprise change la règle de descente du curriculum et fournit la série à compter de 1 000 pour chaque seed. Les pas de l’ancienne branche s29 qui se superposent à la reprise de 1 000 à 1 030 sont écartés. Les valeurs manquantes ne sont pas interpolées. Les trajectoires de bruit sont échantillonnées toutes les dix itérations, extrémités conservées.

## Points de provenance

- À l’itération 1 500, Trackio donne un écart-type de 2,07 pour s17 et de 2,24 pour s29. Le premier run s29 atteint brièvement le niveau 1 entre les transitions des itérations 1 340 et 1 376. s17 reste au niveau 0.
- La transition de réception s17 commence à 732. Le niveau agrégé est encore fractionnaire à ce pas et vaut exactement 1 à 733.
- La fiche locale de Joga attribue les 24 pas par itération au tableau IV. Le budget d’environ 8 milliards de pas est calculé jusqu’au dernier palier de réception du tableau VII.
- Le pipeline pitch a ensuite mesuré, à 4 000 itérations, une consigne appliquée proche de la borne la plupart du temps malgré la protection de la tête. Le coût quadratique du correctif a été testé sur CPU. Son effet après entraînement reste à mesurer.
- `sources-evaluations.md` donne les scores du tir long par seed et le balayage de bruit du premier run de réception. La comparaison au niveau 6 du tir modifie plusieurs paramètres du curriculum à la fois.

## Vérification de livraison

Build réussi. Les 25 slides révisées ont été contrôlées dans Chrome DevTools en 16:9 à 1 280 × 720, avec les révélations affichées. Les formules, les courbes et les numéros de slides ont été vérifiés. La lecture des quatre vidéos et le suivi des notes en mode présentateur ont été vérifiés lors de la première livraison.

L’export CLI avec Chrome a généré 25 pages au format 16:9. Le fichier d’essai `slides/.cache/revue-export.pdf` passe `qpdf --check`. Les résultats scientifiques sont documentés à partir des sources, sans nouvelle exécution des expériences.
