# Falak Docs

**Posez une question, l'assistant cherche la réponse dans les documents de l'entreprise et vous dit où il l'a trouvée.**

Dans toute entreprise industrielle, les réponses existent déjà : dans les
procédures qualité, les consignes de sécurité, la politique d'achats, le
rapport financier. Le problème, c'est que personne ne les relit. Falak Docs les lit pour vous et
répond en citant le passage exact, avec la page.

Ce type d'assistant s'appelle un **RAG** (*retrieval-augmented generation*) :
d'abord on cherche les bons passages, ensuite seulement on demande à une IA de
rédiger la réponse à partir d'eux, et uniquement d'eux.

![Architecture](docs/architecture.svg)

## Un exemple

```
$ falak-docs ask "Qui doit approuver un achat de 20 000 euros ?"

[1] Un achat de moins de 5 000 € HT est approuvé par le chef de service. De
5 000 € à 50 000 € HT, il faut l'approbation du directeur de site. [...]
Donc, un achat de 20 000 euros approuverait par le directeur de site.
  [1] Politique d'achats et de trésorerie — Seuils d'approbation des achats
```

C'est la sortie brute du petit modèle 3B, français approximatif compris : la
réponse est juste et sourcée, la tournure se corrige avec un modèle plus grand.

Et quand la réponse n'est pas dans les documents, il le dit au lieu d'inventer :

```
$ falak-docs ask "Quel est le cours de l'action Garonne Aérostructures ?"
Je ne trouve pas cette information dans les documents disponibles.
```

## En local ou dans le cloud, au choix

La recherche se fait toujours sur la machine : les documents ne partent nulle
part. Pour la rédaction, on choisit :

- **En local, avec Ollama.** Rien ne sort de l'entreprise. Idéal pour les
  documents sensibles.
- **Dans le cloud, avec l'API Claude.** Seuls les cinq passages retenus pour
  la question sont envoyés, jamais le reste des documents. On gagne la qualité
  de rédaction d'un grand modèle, et c'est l'API elle-même qui relie chaque
  phrase de la réponse à sa source.

On passe de l'un à l'autre avec une option, sans rien réindexer.

## Comment il trouve les bons passages

1. **Il lit** les documents en Markdown, HTML et PDF, en gardant les titres et
   les numéros de page.
2. **Il découpe** chaque document en passages qui suivent ses sections, pour
   qu'un passage ne mélange jamais deux sujets.
3. **Il cherche de deux façons** à la fois : par le sens (les embeddings, pour
   retrouver une question formulée autrement) et par les mots exacts (BM25,
   pour retrouver « PQ-07 », « FFP3 » ou « 8D »). Les deux résultats sont ensuite
   fusionnés.
4. **Il ne demande rien à l'IA** si aucun passage n'est assez proche : c'est la
   meilleure protection contre une réponse inventée.

## Ce que les mesures m'ont appris

Je mesure séparément la recherche et la rédaction, sur 15 questions : six pour
l'atelier, trois pour les achats, deux pour l'informatique, deux pour la
finance, et deux sans réponse dans les documents.

- **La recherche est parfaite** : pour chacune des 13 questions qui ont une
  réponse, le bon document arrive en premier.
- **La rédaction, avec un petit modèle (Qwen2.5 3B sur processeur), ne l'est
  pas** : 11 réponses conformes sur 15, soit 73 %. Sur l'ancien corpus, plus
  simple, j'étais monté à 93 % en retravaillant le prompt.

Les quatre échecs sont instructifs :

- **Deux chiffres proches dans deux documents.** La politique de trésorerie
  demande de couvrir 70 % des ventes en dollars ; le rapport financier dit qu'au
  30 juin, 78 % l'étaient. Le modèle a répondu avec le second. Les deux passages
  étaient fournis : c'est la rédaction qui a choisi le mauvais.
- **Le réflexe du refus revient.** Pour la clé USB et le nettoyage de la résine,
  le modèle répond « je ne trouve pas » alors que le bon passage est le premier
  de la liste.
- **Une réponse noyée.** Pour « qui décide de retoucher une pièce ? », le modèle
  recopie l'en-tête de la procédure avant d'arriver à la commission de revue.

C'est la limite d'un modèle de 3 milliards de paramètres, pas de la recherche.
Le 7B en local ou Claude par l'API sont les vraies cibles ; l'évaluation est là
pour le vérifier avant chaque changement.

Le dossier complet est dans [docs/falak-docs.pdf](docs/falak-docs.pdf).

## L'essayer

```bash
pip install -e .
ollama pull bge-m3
ollama pull qwen2.5:7b-instruct-q4_K_S

falak-docs ingest corpus/
falak-docs ask "Puis-je brancher ma clé USB personnelle sur mon poste ?"
falak-docs eval --answers
```

Avec l'API Claude pour la rédaction :

```bash
export ANTHROPIC_API_KEY=...
falak-docs ask --provider claude "Quelle part des ventes en dollars doit être couverte ?"
```

Le modèle utilisé par défaut est `claude-opus-5-5`, modifiable avec
`FALAKDOCS_CLAUDE_MODEL`. Si un filtre de sécurité refuse une requête, l'API la
rejoue sur un autre modèle au lieu de renvoyer une réponse vide.

Pour une API web : `falak-docs serve`, puis `POST /v1/ask`.

## Les documents d'exemple

Le dossier `corpus/` contient cinq documents d'un sous-traitant aéronautique
imaginaire, Garonne Aérostructures, dans trois formats :

- la procédure de traitement des non-conformités (EN 9100) et les consignes de
  sécurité de l'atelier composites, en Markdown ;
- la politique d'achats et de trésorerie (seuils d'approbation, délais de
  paiement, couverture du dollar), en Markdown ;
- la charte informatique, en PDF ;
- le rapport financier du premier semestre 2026, en page web.

Le mélange est voulu : un même assistant sert l'atelier, les achats et la
finance. Remplacez-les par les vôtres.

## Sous le capot

- **bge-m3** (via Ollama) pour transformer les textes en vecteurs, en local.
- **ChromaDB** pour stocker et chercher ces vecteurs.
- **BM25** pour la recherche par mots exacts, et une fusion par rang (RRF).
- **Ollama** ou le **SDK officiel Anthropic** pour la rédaction.
- **FastAPI** pour l'API.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

Les 21 tests n'appellent aucun modèle : les API d'Ollama et d'Anthropic sont
simulées, ce qui vérifie aussi la forme exacte des requêtes envoyées.

---

Garonne Aérostructures est une entreprise inventée pour l'exemple.
Projet sous licence MIT, par Sassi Benalouache ([Falakion](https://falakion.com)).
