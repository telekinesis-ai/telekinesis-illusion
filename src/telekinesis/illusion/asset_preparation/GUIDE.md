# Asset preparation

This package downloads 3D models from public datasets and turns them into normalized GLB files for
telekinesis-illusion. Each dataset is an *asset source*. All sources share one asset root and one
index.

| Source | Module | Script | License |
|---|---|---|---|
| Google Scanned Objects | `gso_source.py` | `scripts/prepare_gso_assets.py` | CC-BY 4.0 |
| ABC | `abc_source.py`, `abc/` | `scripts/prepare_abc_assets.py` | Not cleared for commercial use, see [abc/README.md](abc/README.md) |

ABC is prepared per chunk. `download` fetches the chunk's archives into `<root>/raw/abc/`. `prepare`
then selects the models by licence and mesh quality, and writes them into the shared layout.

## Usage

### GSO

Download and prepare a small chunk of Google Scanned Objects:

```bash
python -m telekinesis.illusion.scripts.prepare_gso_assets --root E:/assets --page 1 --page-size 5
```

A run skips the assets that are already prepared, so chunks can be added one after another.

Download and prepare all Google Scanned Objects:

```bash
python -m telekinesis.illusion.scripts.prepare_gso_assets --root E:/assets
```

### ABC

ABC archives are 7z files. Install the `abc` extra once before preparing ABC models:

```bash
python -m pip install "telekinesis-illusion[abc]"
```

From a source checkout, use `python -m pip install -e ".[abc]"`.

Download ABC chunk 14 and prepare the first 20 of its models that pass the quality checks:

```bash
python -m telekinesis.illusion.scripts.prepare_abc_assets download --chunk 14 --root E:/assets
python -m telekinesis.illusion.scripts.prepare_abc_assets prepare --chunk 14 --root E:/assets --max-models 20
```

### Floor-drop dataset

Write a BOP worker config that drops 5 random prepared ABC models and 5 random Google Scanned Objects
onto a floor, each labeled with its model ID:

```bash
python -m telekinesis.illusion.scripts.sample_floor_drop_config --root E:/assets --output floor_drop.yaml --seed 1
```

The scene comes from `examples/configs/floor_drop_bop_template.yaml`. Google Scanned Objects keep
their scanned textures; ABC models get procedural metal. Run the config with
`examples/generate_synthetic_data_with_bin_picking_worker.py --config-file floor_drop.yaml`.

### All steps in one run (Windows)

`scripts/prepare_assets_and_generate_floor_drop.bat` runs the steps above in order:

1. Download and prepare `GSO_COUNT` Google Scanned Objects.
2. Download the archives of ABC chunk `ABC_CHUNK`.
3. Prepare `ABC_COUNT` ABC models of that chunk.
4. Sample the floor-drop worker config `CONFIG` from the prepared models.
5. Generate the dataset of that config, without preview, into `output/` of the current directory.

Set `ROOT`, `GSO_COUNT`, `ABC_CHUNK`, `ABC_COUNT` and `CONFIG` at the top of the file, then run it
from a terminal where conda is available:

```bat
src\telekinesis\illusion\scripts\prepare_assets_and_generate_floor_drop.bat
```

The script activates the `telekinesis-illusion` conda environment and stops at the first step that
fails. The environment must have the `abc` extra installed, see [ABC](#abc). It can be run again: prepared models and downloaded archives are skipped.

With the default settings (20 Google Scanned Objects, ABC chunk 14, 20 ABC models), the asset root
holds approximately 6.33 GB after the run. Most of it is the raw ABC chunk archives.

## Layout

```
<root>/index.jsonl                         status of every asset of all sources
<root>/model_ids.jsonl                     model ID of every raw file
<root>/raw/<source>/<raw file>             downloaded files, as published by the source
<root>/processed/<source>/<asset_id>.glb   prepared models
<root>/processed/<source>/ATTRIBUTION.json dataset attribution and author, source and license of each model
```

Worker configs reference the prepared GLB files in their `models` section, by path relative to
`dataset.asset_directory` or by absolute path. Use the index to find them.

Each prepared model holds one mesh. It is centered on the XY origin with its bottom at z = 0.
Models keep their real size in meters; ABC obj files are converted from millimetres.

## Index

`index.jsonl` has one JSON record per asset and source. It shows which raw assets are available and
whether they are processed, without opening any model file. Read it with
`index.AssetIndex(path).records(source=..., status=...)` or any JSON Lines tool.

| Field | Meaning |
|---|---|
| `source`, `asset_id` | Source name and asset ID within the source. |
| `category_id` | Model ID of the raw file, from `model_ids.jsonl`. See [Model IDs](#model-ids). |
| `name`, `source_category`, `license`, `author`, `author_url`, `source_url` | What the asset is and its attribution. `source_category` is the category given by the source. `license` is an SPDX identifier. |
| `source_version` | Version of the asset in its source. |
| `raw_path`, `raw_bytes`, `raw_sha256` | Raw file relative to the root, its size and its SHA-256 checksum. |
| `status` | `raw` (downloaded, not processed), `processed` or `rejected`. |
| `reason` | Why the asset was rejected. |
| `processing_version` | Version of the processing that produced `status`. |
| `processed_path`, `processed_sha256`, `face_count`, `dimensions_m` | Prepared GLB file relative to the root, its SHA-256 checksum, its face count and its size along X, Y and Z in meters. |
| `updated_at` | UTC time of the last change. |

An asset is downloaded again when its raw file is missing or its `source_version` changed. It is
processed again when its raw file, its `source_version` or the source's `processing_version` changed,
or when its processed file is missing.

## Model IDs

Every distinct raw file has a model ID, unique across all sources. IDs count up from 1; 0 is the
background. Use the ID as the model's `category_id` in the worker config; the BOP export writes it
as `obj_id`. One ID always means one mesh, so classes can be formed later by grouping IDs.

`model_ids.jsonl` holds one entry per raw file: `category_id`, `raw_sha256`, the `source` and
`asset_id` where the file was first found, and `added_at`. A raw file gets the ID of the entry with
its checksum; a file that is not listed yet gets the next unused ID. Entries are only added, never
changed or removed. A changed raw file, e.g. a new version of an asset, is a different model and
gets a new ID. The index copies the ID of each record from this list.

IDs are keyed by the raw file, because every user downloads the same bytes from the source. The
processed GLB files are not suitable keys: Blender does not guarantee byte-identical exports across
machines or versions.

To label assets with the same IDs as someone else, use their `model_ids.jsonl`:

- Copy it into an empty asset root, then run the sources, e.g. the same GSO pages. Each downloaded
  raw file gets the ID of its checksum. Raw files that are not in the list get new IDs after the
  highest listed one.
- Or take their `model_ids.jsonl`, `index.jsonl` and `processed/` folder as they are, without
  running anything. Check the processed files against `processed_sha256` in the index.

Only one ID list should hand out new IDs. Two users who add IDs to copies of the same list assign
the same new IDs to different models. A list that holds an ID or a checksum twice is rejected when
it is read.

## Adding a source

Subclass `source.AssetSource`, set `name`, `processing_version` and `dataset_attribution`, and
implement:

- `list_assets(client)`: select the chunk of this run, with metadata and licenses.
- `raw_file_name(entry)`: the file name of an asset's raw file.
- `download_asset(entry, path, client)`: write the raw file to `path`.
- `convert_asset(raw_path, output_path)`: validate the raw file and write the GLB file, usually with
  `prepare.prepare_model`. Raise `source.InvalidAssetError` for source-specific validation failures.

`AssetSource.run(root)` handles the order of the steps, parallel downloads, change detection, the
index and `ATTRIBUTION.json`.
