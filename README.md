# penguin-predict

Predict a class label for the test rows of a numeric CSV with the tabular
foundation model TabICL. The default target column is `species` (Palmer Penguins).
It also works on other datasets, for example Iris. The package runs as a
command-line tool, as an API, and in Docker.

- Member: Yuan-Hong Lin (GitHub: [Andy0211112](https://github.com/Andy0211112))
- Frontend repo: https://github.com/Andy0211112/penguin-frontend (tag `v1.1.0`)
- Docker Hub Release: https://hub.docker.com/r/andy0211112/penguin_predict (tags `0.1.0`, `0.2.0`)

## Use case

A field team measures penguins (bill length, bill depth, flipper length, body mass)
but is not always sure about the species. They upload measurements of penguins
with known species (train rows) together with new penguins (test rows). The tool
predicts the species of the test rows and reports how often it is right, so the
team can decide whether measurements alone are reliable enough to label species.
The same tool works for any table of numeric measurements with a class column.

## Data

- Main dataset: Palmer Penguins, collected by Dr. Kristen Gorman and the Palmer
  Station LTER, distributed in the `palmerpenguins` package
  (https://github.com/allisonhorst/palmerpenguins). Licence: CC0 (public domain).
- `data/penguins.csv` is the raw file. `tools/make_dataset.py` builds
  `data/penguins_split.csv` (rows with missing measurements removed, stratified
  70/30 train/test split, seed 42), `tests/data/penguins_small.csv` and the invalid
  demo file `data/penguins_bad.csv`.
- Second dataset: Iris (Fisher, 1936; UCI Machine Learning Repository, CC BY 4.0),
  bundled in scikit-learn. `tools/make_iris.py` builds `data/iris_split.csv`
  (stratified 70/30 split, seed 42).
- No personal data.

## Input CSV

| column | meaning | rule |
| --- | --- | --- |
| `id` | row identifier | unique |
| `split` | `train` or `test` | at least one of each |
| target column (default `species`) | true class | needed for train and test rows; at least two classes in the train rows |
| every other column | features | numeric; at least one feature column |

Choose another target column with `--target` (CLI) or the `target` form field (API).

Invalid input raises a clear `ValueError` (HTTP 422 in the API): missing columns,
missing values (missing is not zero), duplicate ids, other split values, no feature
column, non-numeric feature columns, or fewer than two classes in the train rows.

## Output

JSON with `n_train`, `n_test`, `n_correct`, `accuracy` (= `n_correct / n_test`) and
one entry per test row: `id`, `actual`, `predicted`, `correct`.

## How to run

Local (Python 3.12):

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e ".[test]"
penguin_predict --input data/penguins_split.csv
penguin_predict --input data/iris_split.csv
penguin_predict --input my_data.csv --target label    # another target column
uvicorn penguin_predict.api:app --port 8000           # then open http://127.0.0.1:8000/docs
make test-all
```

Release image:

```bash
docker run --rm -v "$PWD/data:/data" andy0211112/penguin_predict:0.2.0 \
  --input /data/penguins_split.csv
```

Full application (backend API + Streamlit page):

```bash
docker compose up --build
# page: http://127.0.0.1:8501   API docs: http://127.0.0.1:8000/docs
docker compose down
```

## Release

Merging a version bump and pushing a tag such as `v0.2.0` starts the `release` job
in GitHub Actions. It checks that the tag matches `__version__`, then builds and
pushes `andy0211112/penguin_predict:0.2.0` to Docker Hub.

## Agreement rules and evidence

Every field must match exactly: ids, class labels, `correct`, counts and
`accuracy`. Accuracy is a ratio of two integers, so it also matches exactly and
needs no tolerance. TabICL uses a fixed checkpoint
(`tabicl-classifier-v2-20260212.ckpt`), seed 42 and CPU.

| comparison | files | result |
| --- | --- | --- |
| Repeatability: local run 1 vs run 2 | `evidence/local_run1.json`, `evidence/local_run2.json` | identical |
| Replicability: local vs Release CLI | `evidence/release_cli.json` | identical |
| Replicability: local vs Release API | `evidence/release_api.json` | identical |
| Backward compatibility: v0.1.0 vs v0.2.0 (penguins) | `evidence/v0.1.0_local.json`, `evidence/local_run1.json` | identical |
| Second dataset: Iris, local vs Release CLI | `evidence/iris_local.json`, `evidence/iris_release_cli.json` | identical |

Commit, data hashes, image digest and environment: `evidence/fingerprints.txt`.
Compose status and backend log: `evidence/compose_ps.txt`, `evidence/compose_backend_log.txt`.

## Pull requests

All changes were merged through pull requests:
https://github.com/Andy0211112/penguin-predict/pulls?q=is%3Apr+is%3Amerged
