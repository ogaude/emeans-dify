# emeans-dify

English: [README.md](README.md)

**emeans-dify** apporte e-means à [Dify](https://dify.ai). e-means est un algorithme de
clustering sphérique de Meta FAIR ([article](https://arxiv.org/abs/2611.09501)). Ce dépôt ajoute
trois éléments à un espace de travail Dify : des outils qui dédupliquent et regroupent les chunks
dans les pipelines de connaissances (`plugins/emeans_tools`), un modèle de rerank qui garde des
résultats de recherche couvrant des sous-sujets différents (`plugins/emeans_diversity`), et un
service sidecar qui fait le calcul vectoriel (`emeans-server/`, CPU par défaut, GPU AMD en
option). Un script déduplique une base de connaissances existante entière
(`examples/dedup_knowledge_base.py`).

Vos données restent sur votre infrastructure. Le sidecar ne reçoit que des vecteurs ; le texte
va uniquement vers les points d'accès d'embedding (et le modèle de rerank amont optionnel) que vous
configurez vous-même. Les plugins Dify
sont de fins clients HTTP, sans torch, numpy ni ROCm à l'intérieur.

## Architecture

```mermaid
flowchart LR
  subgraph Dify
    API[API Dify] --> Daemon[Démon de plugins]
    Daemon --> Tools[emeans_tools<br/>dédup, clustering, diversification]
    Daemon --> Rerank[emeans_diversity<br/>modèle de rerank]
  end
  Tools -- vecteurs --> Sidecar
  Rerank -- vecteurs --> Sidecar
  Tools -- texte --> Embed[Point d'accès d'embedding<br/>modèle de l'espace, compatible OpenAI ou TEI]
  Rerank -- texte --> Embed
  subgraph Sidecar[sidecar emeans-server, FastAPI, un worker]
    CPU[Chemin CPU<br/>numpy, faiss, e-means]
    GPU[Chemin GPU, optionnel<br/>torch ROCm, emeans-rocm]
  end
  Script[examples/dedup_knowledge_base.py] -- vecteurs --> Sidecar
  Script -- texte --> Embed
  Script -- "liste les chunks, enabled: false" --> Dataset[API Dataset de Dify]
```

Le même schéma en image autonome : [docs/architecture.svg](docs/architecture.svg).

![Architecture](docs/architecture.svg)

## Démarrage rapide sur CPU

Prérequis : Docker avec Compose, un Dify en marche (1.9.0 ou plus récent ; testé sur 1.20.0) et
une copie locale de ce dépôt.

1. Démarrez le sidecar. Choisissez un secret pour la clé d'API ; le sidecar refuse de démarrer
   sans elle.

   ```bash
   cd emeans-server
   export EMEANS_API_KEY="$(openssl rand -hex 24)"
   docker compose -f compose.yaml up -d --build
   ```

   Pour l'atteindre depuis Dify, rejoignez le réseau Docker de Dify (`docker network ls` ;
   `docker_default` pour le dépôt `dify/docker` standard) afin que le démon de plugins voie
   `http://emeans-server:8000` :

   ```bash
   export DIFY_NETWORK=docker_default
   docker compose -f compose.yaml -f compose.dify.yaml up -d --build
   ```

   Si vous faites passer le démon de plugins par le `ssrf_proxy` de Dify, définissez
   `NO_PROXY=emeans-server` sur le service `plugin_daemon`, sinon les requêtes vers l'adresse
   privée reçoivent un 403. Pour un test rapide depuis l'hôte, décommentez la ligne `ports` de
   `compose.yaml` (elle ne lie que 127.0.0.1).

2. Construisez les deux paquets de plugins (le script télécharge le CLI `dify` épinglé et vérifie
   son sha256) :

   ```bash
   scripts/package_plugin.sh emeans_tools
   scripts/package_plugin.sh emeans_diversity
   ```

   Les paquets sont écrits dans `dist/`.

3. Installez-les dans Dify. Le plus simple est la Marketplace de Dify (Plugins > Marketplace,
   rechercher « e-means ») :
   [e-means Tools](https://marketplace.dify.ai/plugin/ogaude/emeans_tools) et
   [e-means Diversity Rerank](https://marketplace.dify.ai/plugin/ogaude/emeans_diversity) y sont
   publiés, signés par Dify, et l'étape 2 devient inutile. Pour installer votre propre build,
   passez par Plugins > Installer depuis un paquet local. Le démon de plugins de
   Dify refuse les paquets non signés par défaut. Pour des tests locaux uniquement, définissez
   `FORCE_VERIFYING_SIGNATURE=false` dans `dify/docker/.env` et redémarrez le démon de plugins.
   L'alternative qui garde la vérification active consiste à signer les paquets avec votre
   propre clé (`dify signature generate`, puis
   `dify signature sign <pkg> -p <key>.private.pem -c community`) et à enregistrer la clé
   publique avec `THIRD_PARTY_SIGNATURE_VERIFICATION_ENABLED=true` et
   `THIRD_PARTY_SIGNATURE_VERIFICATION_PUBLIC_KEYS`. Voir [Statut Marketplace](#statut-marketplace)
   pour les versions qui y sont publiées.

4. Saisissez les identifiants. Pour **e-means Tools** : URL du sidecar
   `http://emeans-server:8000` et la clé d'API. Pour le modèle **e-means Diversity Rerank**
   (Paramètres > Fournisseur de modèles) : la même URL et la même clé, plus un point d'accès
   d'embedding (compatible OpenAI, ou Hugging Face TEI). L'enregistrement vérifie le `/health`
   authentifié du sidecar et renvoie une erreur qui nomme l'étape en échec sans jamais afficher
   une clé.

Détails du sidecar (API, limites, configuration, erreurs) :
[emeans-server/README.md](emeans-server/README.md).

## ROCm (GPU AMD)

L'image par défaut est CPU seul et tourne sur n'importe quel hôte. La cible d'image `rocm` ajoute
torch avec l'espace utilisateur ROCm (`torch[device-gfx1200]==2.14.0+rocm10.1.0` depuis l'index de
wheels d'AMD, jamais le torch de PyPI), `emeans-rocm` et un compilateur C pour la compilation de
Triton au premier usage. Elle pèse environ 9 Go et se construit en local ; aucune image n'est
publiée.

```bash
cd emeans-server
getent group video render        # ids numériques des groupes de /dev/kfd et /dev/dri
export VIDEO_GID=983 RENDER_GID=987 EMEANS_API_KEY="$(openssl rand -hex 24)"
docker compose -f compose.yaml -f compose.rocm.yaml up -d --build
```

Le Dockerfile installe le torch AMD épinglé avec uv `--index-strategy unsafe-best-match`, pour
que uv trouve cette version exacte sur l'index d'AMD tandis que les autres dépendances viennent de
PyPI.

- **Ce qui tourne sur le GPU.** Avec `EMEANS_DEVICE=auto` (défini par `compose.rocm.yaml`), un GPU
  utilisable et au moins `EMEANS_GPU_MIN_N` lignes (20000 par défaut) : `/dedup` exact et
  `/cluster` avec `k < n`. La dédup hybride et `/diversify` tournent toujours sur le CPU.
- **Repli.** Le GPU est un chemin rapide, jamais une obligation. Toute erreur GPU renvoie le
  résultat CPU (`meta.backend: "cpu"`, `meta.fallback_reason: "gpu_error"`) et met le GPU de côté
  pendant `EMEANS_GPU_COOLDOWN_S` secondes (300 par défaut). Une dédup exacte ou un clustering qui
  demanderait plus de `EMEANS_GPU_VRAM_FRACTION` (0,5 par défaut) de la VRAM libre, ou qui manque de
  mémoire GPU, tourne sur le CPU (`meta.fallback_reason: "gpu_vram"`, sans mise de côté).
- **Accès du conteneur.** `compose.rocm.yaml` ne transmet que `/dev/kfd`, `/dev/dri` et les deux
  groupes numériques, à un utilisateur non root. Ni `privileged`, ni `seccomp=unconfined`.
- **gfx1200 (RX 9060 XT).** L'extra de wheel `device-gfx1200` contient les noyaux de cette carte :
  `HSA_OVERRIDE_GFX_VERSION` n'est pas nécessaire et ne doit pas être défini. Pour une carte que la
  wheel ne cible pas, il fait charger à ROCm des noyaux d'une autre ISA (dernier recours non testé,
  pour cartes non prises en charge uniquement). `hipErrorNoBinaryForGPU` signifie que l'extra de
  wheel ne correspond pas à la carte ; vérifiez `rocminfo | grep gfx`.
- **Carte partagée.** Lancez `rocm-smi --showuse --showmemuse --showpids` avant les gros travaux :
  le sidecar partage le GPU avec tout ce que vous exécutez, et apparaît comme processus KFD dès
  son premier `/health`.

Même résultat que le CPU, précisément : mêmes ensembles conservés et supprimés sur des données à
marge sûre (aucune paire à moins de 1e-5 du seuil) et similarités à 1e-5 près ; les paires à moins
de 1e-6 du seuil peuvent différer, car les produits matriciels FP32 du GPU n'arrondissent pas comme
le BLAS du CPU.

**NVIDIA et autres GPU.** Le chemin CPU fonctionne partout. La sonde de backend du sidecar nomme
aussi une version CUDA de torch (`backend` dans `/health`), mais seul ROCm sur gfx1200 a été exécuté
et mesuré ici ; le chemin CUDA n'est pas testé.

## Utiliser les plugins

- **e-means Tools** ([plugins/emeans_tools/README.md](plugins/emeans_tools/README.md)) : cinq
  outils pour les pipelines de connaissances et les chatflows : e-means Dedup et Dedup
  (parent-child) suppriment les chunks en double ; e-means Cluster et Cluster (parent-child)
  regroupent les chunks par thème, les réordonnent ou gardent des représentants ; e-means
  Diversify garde les résultats de recherche qui couvrent des sujets différents. Les vecteurs
  viennent du modèle d'embedding propre à l'espace de travail.
- **e-means Diversity Rerank** ([plugins/emeans_diversity/README.md](plugins/emeans_diversity/README.md)) :
  un modèle de rerank qui calcule l'embedding de la requête et des chunks trouvés avec votre point
  d'accès d'embedding, les note par similarité cosinus et demande au sidecar un sous-ensemble
  diversifié (clusters e-means ou MMR). Il peut s'enchaîner après un reranker amont. Il ne renvoie
  un sous-ensemble que lorsque Dify demande moins de résultats qu'il n'en transmet.

Dify n'autorise pas un fournisseur d'outils et un fournisseur de modèles dans un même plugin,
d'où deux plugins.

## Dédup d'une base de connaissances entière

Les outils de pipeline ne voient qu'un document à la fois.
[examples/dedup_knowledge_base.py](examples/README.md) compare chaque chunk de chaque document
d'une base de connaissances : une exécution à blanc écrit un rapport et ne change rien ; une
seconde commande explicite, `--apply --from-report <rapport>`, désactive exactement les chunks
listés. Le script désactive, ne supprime jamais, et vous pouvez réactiver les chunks. La copie la
plus ancienne est conservée.

```bash
uv run examples/dedup_knowledge_base.py --dataset-id <uuid du dataset>                  # à blanc
uv run examples/dedup_knowledge_base.py --dataset-id <uuid du dataset> \
  --apply --from-report dedup-report-<uuid du dataset>.json                             # désactive
```

Vérification réelle sur une pile Dify 1.20.0 locale (deux documents de 12 chunks) : l'exécution à
blanc a trouvé 8 doublons (5 textes identiques, 3 reformulés à un cosinus de 0,9992, 0,9970 et
0,9918), l'application a désactivé 8 segments sur 8, le nombre de segments est resté à 24 et aucune
requête `DELETE` n'a été faite. Détails et lacunes : [docs/e2e/phase4/README.md](docs/e2e/phase4/README.md).

## Benchmarks

e-means (CPU, et ROCm sur GPU AMD) face à Lloyd (scikit-learn) et Lloyd (faiss), sur des
embeddings synthétiques à graine fixe en d = 768, tous les moteurs étant notés par un même
évaluateur. Le temps mural compare des quantités de travail différentes (5 époques e-means contre
jusqu'à 25 itérations de Lloyd ; la colonne des itérations donne le nombre), ce n'est donc pas un
coût par itération. Mesuré sur un Intel Core Ultra 5 225 (10 threads) et un AMD Radeon RX 9060 XT ;
l'hôte était partagé avec environ 25 conteneurs sans rapport (charge moyenne de 3 à 10), donc les
temps inférieurs à environ 1 s sont bruités.

<!-- bench:start -->
### Latency on synthetic data

**Cluster count k = ceil(N / 50)**

| N | k | Engine | Iterations | Wall s (median) | Inertia per point | Status |
|---:|---:|---|---:|---:|---:|---|
| 50 | 1 | e-means (CPU) | 5 | 0.004 | 0.33292 | ok |
| 50 | 1 | Lloyd's (scikit-learn) | 2 | 0.005 | 0.33292 | ok |
| 50 | 1 | Lloyd's (faiss) | 25 | 0.000 | 0.33292 | ok |
| 50 | 1 | e-means ROCm (centered BF16) | 5 | 0.029 | 0.33292 | ok |
| 50 | 1 | e-means ROCm (FP32) | 5 | 0.022 | 0.33292 | ok |
| 500 | 10 | e-means (CPU) | 5 | 0.030 | 0.31808 | ok |
| 500 | 10 | Lloyd's (scikit-learn) | 13 | 0.008 | 0.32104 | ok |
| 500 | 10 | Lloyd's (faiss) | 25 | 0.001 | 0.32534 | ok |
| 500 | 10 | e-means ROCm (centered BF16) | 5 | 0.042 | 0.31743 | ok |
| 500 | 10 | e-means ROCm (FP32) | 5 | 0.033 | 0.31733 | ok |
| 10000 | 200 | e-means (CPU) | 5 | 0.374 | 0.18044 | ok |
| 10000 | 200 | Lloyd's (scikit-learn) | 22 | 0.148 | 0.18953 | ok |
| 10000 | 200 | Lloyd's (faiss) | 25 | 0.137 | 0.19263 | ok |
| 10000 | 200 | e-means ROCm (centered BF16) | 5 | 0.027 | 0.17593 | ok |
| 10000 | 200 | e-means ROCm (FP32) | 5 | 0.024 | 0.17636 | ok |
| 100000 | 2000 | e-means (CPU) | 5 | 7.731 | 0.15819 | ok |
| 100000 | 2000 | Lloyd's (scikit-learn) | 15 | 5.841 | 0.15876 | ok |
| 100000 | 2000 | Lloyd's (faiss) | 25 | 10.095 | 0.15885 | ok |
| 100000 | 2000 | e-means ROCm (centered BF16) | 5 | 0.567 | 0.15846 | ok |
| 100000 | 2000 | e-means ROCm (FP32) | 5 | 0.566 | 0.15848 | ok |
| 1000000 | 20000 | e-means (CPU) | 5 | 644.958 | 0.15687 | ok |
| 1000000 | 20000 | Lloyd's (scikit-learn) | 20 | 896.485 | 0.15761 | ok |
| 1000000 | 20000 | Lloyd's (faiss) | - | - | - | timeout > 1800 s |
| 1000000 | 20000 | e-means ROCm (centered BF16) | 5 | 3.278 | 0.15713 | ok |
| 1000000 | 20000 | e-means ROCm (FP32) | 5 | 23.760 | 0.15713 | ok |

**Cluster count k = 100**

| N | k | Engine | Iterations | Wall s (median) | Inertia per point | Status |
|---:|---:|---|---:|---:|---:|---|
| 50 | 100 | e-means (CPU) | - | - | - | skipped (k >= N) |
| 50 | 100 | Lloyd's (scikit-learn) | - | - | - | skipped (k >= N) |
| 50 | 100 | Lloyd's (faiss) | - | - | - | skipped (k >= N) |
| 50 | 100 | e-means ROCm (centered BF16) | - | - | - | skipped (k >= N) |
| 50 | 100 | e-means ROCm (FP32) | - | - | - | skipped (k >= N) |
| 500 | 100 | e-means (CPU) | 5 | 0.021 | 0.19725 | ok |
| 500 | 100 | Lloyd's (scikit-learn) | 8 | 0.008 | 0.19526 | ok |
| 500 | 100 | Lloyd's (faiss) | 25 | 0.006 | 0.20029 | ok |
| 500 | 100 | e-means ROCm (centered BF16) | 5 | 0.021 | 0.19745 | ok |
| 500 | 100 | e-means ROCm (FP32) | 5 | 0.017 | 0.19626 | ok |
| 10000 | 100 | e-means (CPU) | 5 | 0.340 | 0.21802 | ok |
| 10000 | 100 | Lloyd's (scikit-learn) | 25 | 0.103 | 0.22503 | ok |
| 10000 | 100 | Lloyd's (faiss) | 25 | 0.168 | 0.23031 | ok |
| 10000 | 100 | e-means ROCm (centered BF16) | 5 | 0.027 | 0.21971 | ok |
| 10000 | 100 | e-means ROCm (FP32) | 5 | 0.023 | 0.21913 | ok |
| 100000 | 100 | e-means (CPU) | 5 | 2.439 | 0.22184 | ok |
| 100000 | 100 | Lloyd's (scikit-learn) | 25 | 1.154 | 0.22744 | ok |
| 100000 | 100 | Lloyd's (faiss) | 25 | 2.223 | 0.23018 | ok |
| 100000 | 100 | e-means ROCm (centered BF16) | 5 | 0.366 | 0.22316 | ok |
| 100000 | 100 | e-means ROCm (FP32) | 5 | 0.295 | 0.22260 | ok |
| 1000000 | 100 | e-means (CPU) | 5 | 26.483 | 0.22081 | ok |
| 1000000 | 100 | Lloyd's (scikit-learn) | 25 | 17.228 | 0.22984 | ok |
| 1000000 | 100 | Lloyd's (faiss) | 25 | 26.507 | 0.22693 | ok |
| 1000000 | 100 | e-means ROCm (centered BF16) | 5 | 0.850 | 0.22067 | ok |
| 1000000 | 100 | e-means ROCm (FP32) | 5 | 0.618 | 0.22052 | ok |
<!-- bench:end -->

Points saillants de ces tableaux :

- À N = 1 000 000 et k = 20 000, e-means sur CPU a pris 645 s, Lloyd (scikit-learn) 896 s, et
  Lloyd (faiss) n'a pas fini dans le budget de 1800 s (enregistré comme dépassement). e-means a la
  plus faible inertie par point dans chaque cellule avec N >= 10k où il a été comparé (à
  N = 1M, k = 20 000 face à Lloyd (scikit-learn), la seule référence qui a fini).
- Lloyd (scikit-learn) est plus rapide que e-means sur CPU dans chaque cellule sauf N = 1M,
  k = 20 000 (par exemple 17,2 s contre 26,5 s à N = 1M, k = 100). L'argument de e-means sur CPU est la qualité par
  point, et la cellule à l'échelle du corpus ci-dessus.
- Réserve de parité : les moteurs font des quantités de travail différentes et les données sont
  synthétiques ; lisez les tableaux comme des mesures de ce dispositif, non comme un classement des
  algorithmes.

**Contrôle sur données réelles.** Les données synthétiques trompent-elles ? Les mêmes moteurs ont
tourné sur 10 000 paragraphes de livres du domaine public, avec embeddings `BAAI/bge-base-en-v1.5`
(768 dimensions), N = 10 000. Verdict, selon un critère écrit avant l'exécution : **les données
synthétiques trompent à k = 200 seulement.** À k = 200, l'ordre des moteurs par temps mural
diffère (Lloyd (scikit-learn) < e-means < Lloyd (faiss) sur données réelles, contre
Lloyd (faiss) < Lloyd (scikit-learn) < e-means en synthétique) et le rapport de temps
e-means / Lloyd (faiss) passe de 2,72 à 0,96. À k = 100, l'ordre est le même sur les deux. Dans
les deux régimes, e-means a la plus faible inertie par point sur les deux jeux de données. Une
partie de l'écart à k = 200 peut venir du bruit de charge de l'hôte partagé. Discussion complète :
[benchmarks/README.md](benchmarks/README.md) ; tous les tableaux, y compris données réelles, dédup
GPU et latence : [benchmarks/RESULTS.md](benchmarks/RESULTS.md) ; enregistrements bruts dans
`benchmarks/results/*.jsonl`.

Pour rafraîchir le tableau ci-dessus à partir des enregistrements versionnés :

```bash
cd benchmarks
uv run --frozen python report.py --in results/cpu.jsonl results/rocm.jsonl --readme ../README.fr.md
```

## Latence du rerank

Le rerank de diversité ajoute un coût au moment de la requête. Mesuré avec le code même du plugin
face à un TEI réel (`BAAI/bge-small-en-v1.5`) et au sidecar CPU, 20 appels chronométrés après 3
échauffements :

- **À 50 candidats, le reranker de diversité ajoute 874 ms (p50, cluster, top_n 3)** sur CPU :
  840 ms d'embedding, 20 ms de sidecar, le reste est le flux lui-même. Une référence `embed only`
  vaut 831 ms à 50 candidats ; presque tout le temps ajouté est donc l'appel d'embedding, non la
  diversification ; l'étape sidecar reste entre 2,6 et 20,6 ms (p50) sur toute la grille (10 à 100
  candidats). L'hôte était chargé (charge moyenne d'environ 10 à 12) : lisez ces valeurs comme une
  borne haute.
- **Via Dify** (test de récupération sur un Dify 1.20.0 local, CPU, petite base de connaissances) :
  à top_k 3, le rerank de diversité ajoute 44,7 ms par rapport à l'absence de reranker,
  `bge-reranker-base` seul ajoute 96,4 ms et le rerank de diversité enchaîné après bge ajoute
  219,2 ms. À top_k 10, les valeurs sont 120,8 ms, 300,2 ms et 368,7 ms. Les lots sont minuscules
  (4 et 11 chunks) : cela ne dit rien pour 50 ou 100 candidats, et les valeurs absolues incluent le
  surcoût de l'outil de mesure.

Tableaux et méthode : [benchmarks/README.md](benchmarks/README.md), « Rerank latency ».

## Là où le GPU compte

**Les tailles par document et de rerank relèvent du CPU. Seuls les travaux à l'échelle du corpus
profitent du GPU.** Mesuré sur un AMD Radeon RX 9060 XT (gfx1200, 16 Go), torch 2.14.0+rocm10.1.0,
emeans-rocm 0.2.11 :

| Travail | CPU mesuré | GPU mesuré | Verdict |
|---|---|---|---|
| Rerank, `/diversify` à 10 à 100 candidats | étape sidecar de 2,6 à 20,6 ms (p50) | pas sur le GPU (tourne sur CPU) | CPU ; l'embedding domine (184 à 1 708 ms au total) |
| `/dedup` par document, 100 à 2 000 chunks | 3,1 ms (n = 100) à 49,4 ms (n = 2 000) par requête | dédup exacte 0,39x à n = 100, 1,01x à n = 1 000, 1,25x à n = 2 000 (d = 384) | CPU ; au plus environ 0,007 s à gagner |
| `/cluster` par document, 100 à 2 000 chunks | 8,1 ms (n = 100) à 46,3 ms (n = 2 000) par requête | rien qui vaille la peine | CPU |
| Dédup exacte, n = 20 000 | 0,640 s (d = 384), 0,811 s (d = 768) | 0,282 s, 0,300 s | GPU à partir d'environ ici (premier n qui économise plus de 0,1 s) |
| Dédup exacte, n = 200 000 | 31,2 s (d = 384), 50,5 s (d = 768) | 4,89 s, 6,46 s (6,4x, 7,8x) | GPU |
| Clustering e-means, N = 10 000, k = 200 | 0,374 s | 0,027 s (BF16 centré) | GPU, 13,6x |
| Clustering e-means, N = 1 000 000, k = 20 000 | 645 s | 3,3 s (BF16 centré), 23,8 s (FP32) | GPU, environ 197x |

Les lignes de dédup exacte ont été mesurées avec le code exact de la v1.0 ; la dédup exacte passe
désormais par emeans-core sur le CPU et sur le GPU (voir [emeans-server/README.md](emeans-server/README.md)).

La dédup exacte sur GPU a donné la même liste conservée et la même table de suppressions que le
CPU dans les 18 cellules mesurées (données à marge sûre ; les paires limites peuvent différer, voir
plus haut). L'inertie par point du clustering GPU reste à moins de 0,005 de celle d'e-means sur
CPU dans chaque cellule avec N >= 10k. Le pic de VRAM à N = 1M, k = 20 000 était de 4,34 Go (BF16
centré). Sous environ 1 000 lignes, le GPU n'est pas plus rapide, et un processus à froid paie un
surcoût au premier appel (un premier `/cluster` de 3 191 ms à n = 25 000 incluait la compilation
des noyaux Triton ; c'est une valeur de test de fumée, pas un benchmark). Sources :
`benchmarks/results/rocm.jsonl`, `gpu_dedup.jsonl`, `latency.jsonl`, `pipeline_sizes.jsonl`, et la
section « GPU results » de [emeans-server/README.md](emeans-server/README.md).

## CI

Les GitHub Actions (`.github/workflows/ci.yml`, actions épinglées à des SHA de commit) lancent
ruff, les tests du sidecar, des plugins, des exemples et des benchmarks (`pytest -m "not gpu and not slow"` pour
le sidecar), une vérification que les copies du client partagé dans les deux plugins sont
synchronisées, une vérification que les actions de workflow sont épinglées, et le paquetage des
deux plugins. Rien dans la CI n'utilise de GPU ; les tests GPU sont marqués `gpu` et ne tournent
qu'en local.

## Statut Marketplace

Les deux plugins sont sur la Marketplace de Dify depuis le 2026-12-03 :

| Plugin | Version | Fiche | Soumission |
|--------|---------|-------|------------|
| `ogaude/emeans_tools` | 0.1.6 | <https://marketplace.dify.ai/plugin/ogaude/emeans_tools> | [langgenius/dify-plugins#4081](https://github.com/langgenius/dify-plugins/pull/4081) |
| `ogaude/emeans_diversity` | 0.1.2 | <https://marketplace.dify.ai/plugin/ogaude/emeans_diversity> | [langgenius/dify-plugins#4082](https://github.com/langgenius/dify-plugins/pull/4082) |

Les mêmes paquets sont joints à la release GitHub
[v1.0.1](https://github.com/ogaude/emeans-dify/releases/tag/v1.0.1). Les vérifications faites
avant la soumission et l'historique de la revue sont dans [UPSTREAM.md](UPSTREAM.md). Chaque
nouvelle version demande sa propre PR Marketplace. Le sidecar n'est pas sur la Marketplace : vous
faites toujours tourner `emeans-server` vous-même.

## Attribution

- **e-means** est (c) Meta Platforms, Inc. et ses affiliés, sous licence MIT. Article :
  <https://arxiv.org/abs/2611.09501>. Le chemin CPU utilise `emeans-core`, qui fait tourner
  `faiss.contrib.e_means` de `faiss-cpu`.
- **emeans-rocm**, l'implémentation GPU utilisée par l'image ROCm, est du propriétaire de ce
  dépôt.
- **Dify** est de LangGenius ; ce projet est une intégration indépendante.

## Licence

MIT, voir [LICENSE](LICENSE). Copyright (c) 2026 ogaude.
