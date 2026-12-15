# ABC dataset preparation

This package turns one chunk of the [ABC dataset](https://deep-geometry.github.io/abc-dataset/)
(Koch et al., CVPR 2019) into a list of models that are usable for telekinesis-illusion.

The archives come from the official ABC download lists, which point to `archive.nyu.edu`.
The pipeline never contacts Onshape.

> **TODO (licence): ABC models are not cleared for commercial use.**
> Every model is still `needs_review`, or `excluded`.
> See [TODO: licence verification](#todo-licence-verification-blocks-commercial-use).

## Installation

The pipeline reads the 7z archives with py7zr, which comes with the `abc` extra:

```bash
python -m pip install "telekinesis-illusion[abc]"
```

From a source checkout:

```bash
python -m pip install -e ".[abc]"
```

## Usage

```bash
python -m telekinesis.illusion.scripts.prepare_abc_assets download --chunk 14 --root E:/assets [--dry-run]
python -m telekinesis.illusion.scripts.prepare_abc_assets prepare --chunk 14 --root E:/assets [--max-models 20]
```

`download` downloads and verifies the chunk's meta, step and obj archives (several GB). `prepare`
only reads these archives and fails if they are missing; it runs these steps in order:

| Step | Status | What it does |
|---|---|---|
| licence | done | Summarises every metadata field. Applies `configs/abc_licence_policy.yaml`. |
| quality | done | Reads units, topology and surface types from STEP, and checks and measures the obj meshes. Whole chunk, whatever `--max-models` is. |
| conversion | done | Converts the obj meshes that passed the quality step to GLB files in meters and records them in the shared asset index (see [../GUIDE.md](../GUIDE.md)). `--max-models` limits the number of models. |
| dedup | planned | Removes exact and near duplicates using CAD-native signatures. Writes `usable_models.yaml`. |

`prepare` can be run again: the quality checks resume where they stopped, and prepared models are
skipped.

Outputs go under `<root>/raw/abc/`:

- `archives/`: verified archives. Each has a `.verified` marker with its MD5 and size.
- `lists/`: cached ABC download lists, `md5.yml` and `size.yml`.
- `chunks/<chunk>/report_meta.md`, `report_quality.md`: field summary, licence decisions and quality
  results.
- `chunks/<chunk>/state/`: licence decision, attribution and quality result of each model.
- `logs/`: one log file per run.
- `<index>.obj`: raw file of each converted model. The GLB files go to `<root>/processed/abc/`.

The settings are in `configs/abc_pipeline.yaml`.

## TODO: licence verification (blocks commercial use)

Status on 2026-12-11: **open**. This was set aside so that the geometry steps can be built. Until it
is resolved, no ABC model may be used commercially.

### What the Onshape terms say

ABC does not relicense its models. They are covered by the
[Onshape Terms of Use](https://www.onshape.com/en/legal/terms-of-use#your_content), version
effective 15 July 2020, §1(g)(ii). This is our reading of the terms and has not been confirmed by
counsel:

- **Free Plan owners:** a public document owned by a Free Plan User grants everyone a worldwide,
  royalty-free, non-exclusive licence to use, copy, modify, merge, publish, distribute, sublicense
  and/or sell copies of it, "inside or outside the Service".
- **Documents created before 7 Aug 2018** (all of ABC): if the document contained a LICENSE tab that
  reserved more rights, the tab's terms apply instead.
- **Education-plan users** are not Free Plan Users.
- **Paid-plan owners:** no clear grant covers their public documents.
- **§1(a):** users stay responsible for the legality of their content, and Onshape gives no
  guarantee.
- **§4(b)(9):** forbids robots, scrapers, data mining and extraction on the Service. API access is
  governed by a separate API Agreement, which we have not read.

### Candidate rule

A model is commercially usable only if **all** of these hold:

1. The document is `public`. This is true for every ABC model, so it is known.
2. `createdWithEducationPlan` is false. This is known; such models are `excluded` by the policy.
3. The owner is on the Free plan. **Unknown:** no ABC field records the plan. `owner.type == 1`
   (company owner) is set to `needs_review`.
4. The document has no LICENSE tab that reserves rights. **Unknown:** each ABC meta file is Onshape's
   `document-summary` object, which does not list a document's tabs.

Further risks:

- **Copies:** the document may be a copy of another person's design (`parentId` is set). The owner
  then may not hold the rights.
- **Third-party designs:** a model may depict a third party's branded product or logo.
- **Changed documents:** the document may have changed or been deleted since 2018. If it can't be
  reached, leave its models out.

### Open questions for counsel or Onshape/PTC

1. Does the 2020 version of the terms apply to documents published in 2016, or the version in force
   then?
2. Do public documents without a LICENSE tab carry the §1(g)(ii)(2) licence whatever the owner's
   plan is?
3. Is training machine-learning models, or rendering synthetic training images, covered? The terms
   do not mention AI training.
4. Is checking the LICENSE tab of thousands of documents through the Onshape API allowed under the
   API Agreement and §4(b)(9)?

### Planned verification (on hold)

1. **Sample, with no network calls:** a `licence-sample` command writes a seeded random sample of about
   300 documents to `chunks/<chunk>/licence_sample.csv`. It includes their URLs
   (`https://cad.onshape.com/documents/<document_id>`) and empty columns for the person checking:
   `reachable`, `licence_tab`, `licence_text`, `notes`, `checked_at`, `checked_by`. Someone checks the
   documents by hand in the browser to estimate how common LICENSE tabs are.
2. **Evidence import:** the filled-in results become policy fields such as `evidence.reachable` and
   `evidence.licence_tab`. A rule may then set `allowed`.
3. **API checker:** only if counsel clears question 4.

### Until then

- **Licence policy:** `configs/abc_licence_policy.yaml` marks nothing as `allowed`.
- **Processing unverified models:** `licence.process_statuses: [allowed, needs_review]` in
  `configs/abc_pipeline.yaml` lets the quality and dedup steps also process `needs_review` models.
- **Labelling:** every model in `usable_models.yaml` keeps its real licence status, so a model that
  still needs review can never be mistaken for a cleared one.
- **Restoring the safe default:** after verification, change `process_statuses` back to `[allowed]`.
