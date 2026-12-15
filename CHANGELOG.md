# Changelog

Notable changes to `telekinesis-illusion` are recorded here, newest first.

This file follows the [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) format.

## Unreleased

### Added

- ABC dataset preparation, per chunk. `python -m
  telekinesis.illusion.scripts.prepare_abc_assets download --chunk <chunk>
  --root <root>` downloads and verifies the chunk's meta, step and obj
  archives into `<root>/raw/abc/archives/`. `download` and every step of
  `prepare` show progress bars. `prepare --chunk <chunk>
  --root <root>` requires these archives. It decides each model's
  licence status, checks the STEP files and obj meshes, converts the models
  that pass to GLB files in meters, keeping their real size, with their
  bottom at z = 0, and records them in the shared asset index as source
  `abc`. `--max-models` limits the number of converted models. Reports and
  state of the chunk go to `<root>/raw/abc/chunks/<chunk>/`. ABC models are
  not cleared for commercial use. ABC preparation requires the new `abc`
  extra, `python -m pip install "telekinesis-illusion[abc]"`; without it,
  the ABC commands fail with an error that names this install command.
- Google Scanned Objects preparation. `python -m
  telekinesis.illusion.scripts.prepare_gso_assets --root <root>` downloads
  all CC-BY 4.0 models of the Gazebo Fuel listing, or one page of it with
  `--page` and `--page-size`, and converts each to a GLB file in meters, keeping its real
  size, with its bottom at z = 0.
- Floor-drop config sampling. `python -m
  telekinesis.illusion.scripts.sample_floor_drop_config --root <root>
  --output <config>` picks random processed ABC and Google Scanned Objects
  models from the asset index (`--num-abc`, `--num-gso`, default 5 each;
  `--seed` for reproducible picks) and writes a BOP worker config that
  drops `--instances MIN MAX` instances of each onto a floor. Every model is
  a part labeled with its model ID. Google Scanned Objects keep their
  scanned textures; ABC models get procedural metal. The scene is set in
  the new template `examples/configs/floor_drop_bop_template.yaml`.
- `src/telekinesis/illusion/scripts/prepare_assets_and_generate_floor_drop.bat`
  in the repository prepares Google Scanned Objects and ABC models, samples
  a floor-drop config and generates its dataset in one run on Windows,
  stopping at the first step that fails. The asset root, model counts, ABC
  chunk and config path are set at the top of the file.
- Shared asset layout and index for asset preparation. Raw files go to
  `<root>/raw/<source>/`, prepared models with their `ATTRIBUTION.json` to
  `<root>/processed/<source>/`, and
  `<root>/index.jsonl` records the attribution, versions, raw file and
  processing status of every asset of all sources. Already prepared assets
  are skipped; an asset is processed again when its raw file, its source
  version or the processing version changes. New sources subclass
  `asset_preparation.source.AssetSource`. `asset_preparation.index.AssetIndex`
  reads and filters the index.
- Model IDs of prepared assets. `<root>/model_ids.jsonl` gives every
  distinct raw file a model ID, unique across all sources and counted up
  from 1, keyed by the file's SHA-256 checksum. Entries are only added; a
  changed raw file gets a new ID. Each index record holds the `category_id`
  of its raw file, to be used as the model's `category_id` in the worker
  config, and the `processed_sha256` of its GLB file. Users who copy the same
  `model_ids.jsonl` into their asset root before running get the same IDs
  for the same raw files. An ID list that holds an ID or a checksum twice is
  rejected. The category given by the source is the record's
  `source_category`. `asset_preparation.model_ids.ModelIdList` reads and
  extends the ID list.
- `prepare_model` accepts `target_size=None`, which keeps the model's size,
  and `import_options`, which are passed to the Blender importer.
- `models[].model_path` in worker YAML accepts the https URL of a public S3
  object, e.g. `https://<bucket>.s3.<region>.amazonaws.com/<key>.glb`. The
  file is downloaded once to
  `~/.cache/telekinesis/telekinesis-illusion/assets/public/<file name>` and
  reused by later runs that reference a URL with the same file name;
  delete it to download it again. Only single-file models are supported, such
  as `.glb`, `.usdz` or `.stl`. Companion files such as the `.mtl` of an
  `.obj` or the `.bin` of a `.gltf` are not downloaded.
- The BOP export (`dataset_format: bop`) writes the complete BOP dataset
  format, as read by the BOP toolkit. Next to `camera.json` and the
  `train/`, `val/` and `test/` splits, `dataset_bop/` contains
  `dataset_info.json` (dataset name, generator version, creation time,
  units, category names and split sizes), `test_targets_bop19.json`,
  `test_targets_bop24.json`, `models/` with `models_info.json` and one
  ASCII `obj_<obj_id>.ply` per object ID, and a `scene_gt_coco.json` in
  every scene. `BinPickingWorker.generate()` writes the models once per run
  to `shards/models/`. Different meshes with the same category ID, or
  models that differ from those of an earlier run into the same dataset,
  raise a `ValueError` before rendering. `BopShardMerger` takes the extra
  `dataset_info.json` entries as `dataset_info`.
- `scene_gt_info.json` entries written by `BopWriter` contain all fields of
  the BOP format: `bbox_obj`, `px_count_all` and `px_count_valid` in addition
  to `bbox_visib`, `px_count_visib` and `visib_fract`.
  `compute_scene_gt_info_entry()` takes the frame's depth image to count
  pixels with valid depth.
- The bundled `connector_bin_picking_0.4.0_v2.yaml` stores depth with 0.1 mm
  precision (`depth_scale: 0.1`), as its comment and the xyzibd reference
  state; it used 1 mm before.
- `python -m telekinesis.illusion.examples.view_dataset <dataset_dir>` opens
  a generated dataset in the built-in viewer. It accepts, for COCO, YOLO and
  BOP, the exported dataset, a single train/val/test split of it, the
  `shards/` directory and a single shard, and detects the layout from the
  directory contents. The viewer shows all images; when the directory holds
  several splits or shards, a selector shows a single one.
- The COCO viewer displays YOLO exports (`data.yaml` with `images/<split>`
  and `labels/<split>`) and their splits, converting segmentation and
  detection labels to masks and boxes.
- `BinPickingWorker.generate()` saves the configuration file to
  `shards/config.yaml` in the task directory, headed by a comment with the
  installed telekinesis-illusion version and the generation time.
  `merge_shards()` copies it into the exported `dataset_<format>/` directory.
  The copy can be used to rerun the generation as-is.
- `Randomizer.add()` appends a randomizer node, matching `Environment.add()`.
  `add_randomizer()` remains as an alias, so existing code keeps working.
- `ModelConfig.collision_max_vertices` (default `2000`) and the matching
  `Model` argument set the largest number of convex-hull vertices that a
  `CONVEX_HULL` model collides with. `None` keeps every hull vertex.
- `Model.get_collision_mesh_object()` returns the mesh object a model collides
  with.
- `ModelConfig.location` (meters) and `ModelConfig.rotation` (XYZ Euler,
  degrees) place the model file's frame in the world when the model is
  loaded, so containers and props authored in another frame can be
  positioned from the configuration. Both default to zero, which keeps the
  pose from the file. Models whose poses are randomized for each scene are
  moved away from this pose.
- `BinPickingWorker.generate(save_blender_scene=True)`, and `--save-blender-scene`
  of `generate_synthetic_data_with_bin_picking_worker`, save the first scene
  of the run, after it is rendered, as `scene_<uuid>.blend` in the first
  shard's directory.
- `.usdz` models are supported, including the textures packed in the file.

### Changed

- **Breaking:** `manifest.write_manifest(output_dir, prepared)` and
  `manifest.MODELS_FILE` are removed, and asset preparation no longer writes
  `models.yaml`. `manifest.write_attribution(output_dir, root, records,
  dataset_attribution)` writes only `ATTRIBUTION.json`, from index records of
  processed assets whose `processed_path` is relative to `root`. To
  migrate, list the models in the worker config's `models` section; find
  processed models with `asset_preparation.index.AssetIndex`.
- `SyntheticDataGenerator.generate(save_blender_scene=True)` saves the first
  scene of the call, right after it is rendered, instead of the last one.
- A model file holding several meshes is merged into one mesh in the file's
  coordinate frame. Before, only the first imported object was used.
- **Breaking:** `shard_viewer.view_coco(dataset_dir, *, title)` detects the
  layout itself; the `images_subdir` and `annotations_filename` arguments
  and `detect_dataset_layout()`/`DatasetLayout` are removed. Pass only the
  directory: `view_coco(path, title=...)`. `CocoShardMerger.preview()` shows
  the shard directories, with a selector per shard, and no longer requires
  `merge()` first.
- **Breaking:** `BopConfig.annotation_unit` defaults to `"mm"`, the unit of
  the BOP format, instead of `"m"`, and the bundled
  `connector_bin_picking_0.4.0_v2.yaml` sets `mm`. Pose translations,
  `cam_t_w2c` and the object models are in millimetres. Set
  `annotation_unit: m` to keep the old values.
- **Breaking:** The quickstart examples generate 10 images by default and
  export a dataset split into train, validation and test (70/20/10):
  - `quickstart_object_based_data_generation` writes
    `<output-dir>/simple_object_based_quickstart/` with `shards/` and the
    YOLO export `dataset_yolo/`.
  - `quickstart_parts_in_bin` writes
    `<output-dir>/simple_bin_picking_quickstart/` with `shards/` and the
    COCO export `dataset_coco/`.

  `--output-dir` now names the directory the dataset directory is created
  in (default `output`) instead of the shard directory; results are no
  longer written to `output/synthetic_data_<timestamp>_<id>/`. Each run adds
  a shard and rebuilds the export from all shards. At least three images
  are needed for the split.
- Viewer windows opened by the quickstarts and by
  `BinPickingWorker.merge_shards()` are titled `<dataset name> - <FORMAT>`,
  for example `simple_object_based_quickstart - YOLO`.
  `CocoShardMerger.preview()` and `BopShardMerger.preview()` take an
  optional `title`.
- **Breaking:** The BOP export (`dataset_format: bop`) is split into train,
  validation and test like the COCO and YOLO exports. `dataset_bop/` holds
  `camera.json`, `config.yaml` and the split directories `train/`, `val/`
  and `test/`, each with its own chunk directories numbered from `000000`;
  chunk directories are no longer written to the root of `dataset_bop/`.
  The split uses `dataset.writer.split_ratios`, `split_seed` and
  `stratify`; stratification uses each frame's most frequent object ID.
  `BopShardMerger` takes the matching `ratios`, `stratify` and `seed`
  arguments. Like the COCO and YOLO exports, `merge_shards()` asks before
  replacing an existing `dataset_bop/`.
  Migration: read chunks from `dataset_bop/<split>/` instead of
  `dataset_bop/`; `camera.json` stays at the root. To build README images
  with `scripts/generate_bop_readme_images.py`, pass a BOP shard directory
  (`6D_pose/shards/<shard>`) instead of `dataset_bop/`.
- **Breaking:** `BinPickingWorker` writes each dataset into a task directory
  per canonical shard format, so changing `dataset_format` without changing
  the dataset name no longer mixes COCO and BOP shards in one merge:
  - `dataset_format` `null`, `coco` or `yolo`:
    `<output_directory>/<name>/instance_segmentation/` with `shards/` (COCO
    shards and `merged_coco_annotations.json`) and the exports
    `dataset_coco/` or `dataset_yolo/`.
  - `dataset_format: bop`: `<output_directory>/<name>/6D_pose/` with
    `shards/` (BOP shards) and the merged dataset `dataset_bop/`.

  Old → new locations: shards `<name>/shard_*` → `<name>/<task>/shards/shard_*`;
  `<name>/merged_coco_annotations.json` →
  `<name>/instance_segmentation/shards/merged_coco_annotations.json`;
  `<name>/coco_format/` and `<name>/yolo_format/` →
  `<name>/instance_segmentation/dataset_coco/` and `dataset_yolo/`;
  To keep adding shards to a dataset created by an earlier version, move its
  shard directories into the matching `shards/` directory.
  `get_output_base_directory()` returns the task directory.
- The examples and their YAML configs are included in the installed package,
  so they run without a Git checkout. Run them from any directory with
  `python -m telekinesis.illusion.examples.<name>`, for example
  `python -m telekinesis.illusion.examples.quickstart_parts_in_bin`. In the
  repository they moved:
  - `examples/quickstart_object_based_data_generation.py`,
    `examples/quickstart_parts_in_bin.py` and
    `examples/generate_synthetic_data_with_bin_picking_worker.py` →
    `src/telekinesis/illusion/examples/`
  - `configs/connector_bin_picking_0.4.0_v2.yaml` and
    `configs/gearwheel_bin_picking_0.4.0_v1.yaml` →
    `src/telekinesis/illusion/examples/configs/`

  Replace `python examples/<name>.py` with the `python -m` command above, and
  update `--config-file` paths that point at the old `configs/` location. The
  bin-picking worker example uses the bundled
  `connector_bin_picking_0.4.0_v2.yaml` when `--config-file` is omitted.
- `CONVEX_HULL` models collide with the convex hull of their mesh vertices,
  reduced to at most `collision_max_vertices` evenly spread hull vertices, in
  the physics simulation and in collision-free placement. Bullet's cost grows
  with the number of points of a convex-hull shape, so dense CAD meshes
  simulate much faster: on a bin-picking scene with 12-24 parts of up to 143k
  vertices, generation took 12.6 s instead of 31.9 s per scene. The reduced
  hull lies inside the exact hull (at least 99.95% of its volume in that
  test), so settled poses match the previous behaviour. A mesh without volume
  collides with its mesh vertices as before.
- Adding and removing rigid bodies no longer updates the view layer before and
  after each operation, which saves about 0.2 s per scene.
- `examples/generate_synthetic_data_with_bin_picking_worker.py` defaults to
  `configs/connector_bin_picking_0.3.3_v2.yaml`, the production-parts eurobox scene,
  instead of `configs/bin_picking_example.yaml`; the README and the
  development guide reference it too. It merges shards without exporting
  (`dataset_format: null`) to `output/bin_picking_0.3.3_v2/`. Pass
  `--config-file configs/bin_picking_example.yaml` to run the gearwheel
  example.

### Fixed

- Physics no longer displaces instances of a model that has several
  instances in a scene. Moving the origins to the center of mass before the
  simulation shifted the mesh shared by the instances once per instance, so
  all but one instance started the simulation moved by the center-of-mass
  offset (often several centimeters) and kept an offset from their simulated
  pose afterwards. Models started inside each other and the floor, and
  settled interpenetrating. `physics.use_volume_com: true` no longer fails
  with an unknown origin mode.
- The docstrings of `Model.set_rotation()` and `Model.get_rotation()` state
  that the XYZ Euler angles are in radians. The quickstart examples, the
  `ModelPoseRandomizer` docstring example and the random pose sampling of
  `BinPickingWorker` sample rotations in [-π, π] instead of [-180, 180];
  both ranges were interpreted as radians and give random orientations.
- `.usd`, `.usda` and `.usdc` models load. USD Xforms and scopes are no
  longer returned as model objects, and instanced prims are imported as
  meshes of their own. A dome light in the file no longer replaces the scene
  background with an empty environment texture.
- The BOP viewer shows all frames of the given directory instead of only the
  first chunk, which for a merged dataset was the small `test` split. When
  the chunks belong to several splits (`dataset_bop/`) or shards
  (`shards/`), the selector above the viewer restricts the view to one of
  them; "All" is selected initially. The depth of each frame is scaled with
  that frame's own `depth_scale`.
- The "completely inside" collision check uses world-space normals, so it is
  also correct for objects with a parent.
- `MaterialRandomizer` accepts textured material choices (mappings with a
  `texture` key) in `materials` and `material_slots`. Previously a
  configuration with such a choice failed with an `AttributeError` when the
  randomizer was created.
- Downloading the public assets no longer fails with `FileNotFoundError`
  after extraction. The archive holds a top-level folder named after the
  archive (e.g. `assets-v2/`), not `assets/`. The cache directory moved from
  `~/.cache/telekinesis/telekinesis-illusion/assets-<VERSION>/assets` to
  `~/.cache/telekinesis/telekinesis-illusion/assets/assets-<VERSION>`; an
  existing cache at the old location is not reused and can be deleted.
- `configs/bin_picking_example.yaml` and
  `configs/example_bin_picking_gearwheel_2.yaml` load again: both use the
  public asset layout (`models/parts/...`, `models/environment/bins/...`) and
  no longer set `dataset.asset_directory`, and the gearwheel configuration is
  migrated to the current configuration format. The quickstart examples and
  the tutorial use the same asset layout and find the assets with
  `resolve_asset_dir()`.

## 0.3.0 - 2026-10-27

### Added

- `resolve_asset_dir()`, and therefore `Environment()` and the quickstarts,
  fall back to the public example assets when no explicit directory,
  `./assets`, or checkout `assets/` exists. The first lookup downloads
  `https://assets.telekinesis.ai/telekinesis-illusion/assets-<VERSION>.zip` and
  extracts it to `~/.cache/telekinesis//telekinesis-illusion/assets-<VERSION>/assets`; later
  lookups reuse the cache. Archive members with paths outside the extraction
  directory are rejected, and an interrupted download leaves no partial
  cache. `resolve_asset_dir()` no longer raises `FileNotFoundError` when no
  local directory is found; a failed download raises `httpx.HTTPError`.
- Added the `telekinesis.illusion.config` module. Every config derives from
  `BaseConfig`, is immutable, validates its values on construction, converts to
  and from plain dictionaries with `to_dict()` and `from_dict()`, and returns a
  validated copy with `replace()`. `from_dict()` rejects unknown and missing
  keys. Invalid values raise `ValueError` or `TypeError` with the key path of
  the value, for example `params.radius_min: must be a number >= 0.0, got -1.`.
  The module does not import Blender.
- Added randomizer configs `InstanceRandomizerConfig`,
  `ModelPoseRandomizerConfig`, `MaterialRandomizerConfig`,
  `PrincipledMaterialConfig`, `BackgroundRandomizerConfig`,
  `LightRandomizerConfig`, `LightPoseRandomizerConfig` and
  `CameraPoseRandomizerConfig`, and the pose sampler parameter configs
  `ShellSamplerConfig` and `VolumeSamplerConfig`.
- Added the worker section configs `DatasetConfig`, `CocoConfig`,
  `CocoLicenseConfig`, `ShardConfig`, `WriterConfig`, `PoseSamplingConfig` and
  `GridSamplingConfig`. `DatasetConfig` holds the `shard` and `writer`
  configs; `WriterConfig` holds the COCO info and licenses as `coco`.
- Added `configs/bin_picking_example.yaml`, the gearwheel bin-picking example in
  the new configuration format. The worker example uses it by default.
- `shell_sampler` accepts a `center` list of three numbers as coordinates.
- Added `ModelManager` in `telekinesis.illusion.core.model_manager`, exposed as
  `environment.model_manager`. It owns model registration, annotation
  categories, fixed-capacity instance pools, activation, sample resets, and
  model cleanup state. Existing `Environment` model methods delegate to it;
  the environment coordinates shared Blender scene initialization and teardown.
  Preparation and cleanup state are available as `is_prepared` and `is_closed`
  on the manager. Worker capacity updates use `is_prepared` instead of the
  removed private `Environment._prepared` field.
- Added Blender-independent, immutable `MaterialAsset` and `BackgroundAsset`
  descriptors, exported alongside `ModelAsset` from `telekinesis.illusion.types`.
  All three support local `from_path()` and deterministic recursive `discover()`.
  Material discovery recognizes the existing color-texture convention and stops
  descending at an asset directory; model formats match the existing loader.
  Background discovery accepts `.hdr` and `.exr`.
- Added normalized selection groups with forward-slash ancestor membership.
  Discovery derives groups from relative parent directories and accepts
  `group_prefix`; material/background assets directly in the collection root
  require this prefix. Direct material/background creation requires groups.
  `ModelAsset` adds optional groups after all existing positional fields and
  read-only `path`/`name` properties; annotation categories are unchanged.
- Added `MaterialManager.add()` and `BackgroundManager`, with unique-name
  descriptor storage and ordered group indexes. `Environment.add()` accepts a
  model, material, background, light, or an iterable of them, such as the list
  returned by `discover()`. Registration does not load textures or activate
  HDRIs; randomizers select registered assets later.
- Added `AssetManager`, the shared base of `ModelManager`, `MaterialManager`,
  and `BackgroundManager`. `get_names(groups, names)` selects the union of the
  requested groups and names, or every asset when neither is given, and
  raises `ValueError` for unknown groups or names. `ModelManager` now indexes
  `ModelAsset.groups` through it.

- Added `LightManager` and `CameraManager` in
  `telekinesis.illusion.core`, exposed as `environment.light_manager` and
  `environment.camera_manager`. They own the lifecycle of the lights and the
  camera. `Environment.get_light()`, `get_lights()` and `get_camera()` delegate
  to them.
- Added `LightConfig` in `telekinesis.illusion.types.light`, a validated
  description of a light that creates nothing in Blender until it is registered.

### Changed

- The package installs on any Python 3.11 release. The minimum was previously
  3.11.14.
- **Breaking:** All configs live in `telekinesis.illusion.config` and derive
  from `BaseConfig`. Import the module and use `config.<Name>`:

  | Old | New |
  | --- | --- |
  | `types.model_asset.ModelAsset` | `config.ModelConfig` |
  | `types.material_asset.MaterialAsset` | `config.MaterialConfig` |
  | `types.background_asset.BackgroundAsset` | `config.BackgroundConfig` |
  | `types.asset.Asset` | `config.AssetConfig` |
  | `types.material_asset.find_color_texture` | `config.find_color_texture` |
  | `types.camera.CameraConfig` | `config.CameraConfig` |
  | `types.light.LightConfig` | `config.LightConfig` |
  | `types.light.LIGHT_TYPES`, `AREA_SHAPES` | `config.LIGHT_TYPES`, `config.AREA_SHAPES` |
  | `types.model.UV_MAPPING_METHODS` | `config.UV_MAPPING_METHODS` |
  | `core.engine.RenderConfig`, `PhysicsConfig` | `config.RenderConfig`, `config.PhysicsConfig` |

  `telekinesis.illusion.types` no longer exports asset classes. `CameraConfig`
  is now frozen; use `replace()` to change it. Model configs validate the
  category ID, collision shape, shading, material preprocessing, UV mapping and
  scale on construction instead of on registration. Renamed parameters:
  `Camera(camera_config)`, `Camera.apply_config(camera_config)`,
  `CameraManager.add(camera_config)`, `LightManager.add(light_config)` and
  `BlenderEngine.simulate(scene, physics_config)`.
- **Breaking:** Randomizer nodes take their config as the first argument.
  Sampler functions are selected by name in the config; their keyword arguments
  move into the config's `params`:

  | Old | New |
  | --- | --- |
  | `ModelInstanceRandomizer(counts, min_num_total_models, max_num_total_models)` | `ModelInstanceRandomizer(config.InstanceRandomizerConfig(counts, ...))` |
  | `ModelPoseRandomizer(fn, target_models, max_tries, sample_on_surface, resolver)` | `ModelPoseRandomizer(config.ModelPoseRandomizerConfig(max_tries, sample_on_surface), fn, target_models, resolver)` |
  | `MaterialRandomizer(target_models, environment, groups, names, ...)` | `MaterialRandomizer(config.MaterialRandomizerConfig(target_models=..., groups=...), environment)` |
  | `BackgroundRandomizer(groups, names)` | `BackgroundRandomizer(config.BackgroundRandomizerConfig(groups, names))` |
  | `LightRandomizer(target_lights, seed=..., power=uniform(1, 2))` | `LightRandomizer(config.LightRandomizerConfig(properties={"power": {"min": 1, "max": 2}}, seed=...), target_lights)` |
  | `LightPoseRandomizer(shell_sampler, target_lights, min_distance, max_tries, **kwargs)` | `LightPoseRandomizer(config.LightPoseRandomizerConfig(sampler="shell_sampler", min_distance=..., max_tries=..., params=kwargs), target_lights)` |
  | `CameraPoseRandomizer(volume_sampler, number_of_views, **kwargs)` | `CameraPoseRandomizer(config.CameraPoseRandomizerConfig(sampler="volume_sampler", number_of_views=..., params=kwargs))` |

  `MaterialRandomizer` targets the instances of the models named in
  `target_models` or carrying a group in `target_groups`, by exact registered
  model name instead of instance-name prefix. `materials` and
  `material_slots` choices are PBR group names or `PrincipledMaterialConfig`
  recipes. `CameraPoseRandomizerConfig.number_of_views` defaults to 1.
- **Breaking:** `BinPickingWorker` reads a new configuration format and rejects
  the previous one; `configs/example_bin_picking_gearwheel_2.yaml` is kept but
  no longer loads. Each section is validated as its config before anything is
  built. Migrate configuration files as follows (see
  `configs/bin_picking_example.yaml`):

  | Old key | New key |
  | --- | --- |
  | `metadata.dataset_name`, `num_images`, `asset_directory` | `dataset.name`, `num_images`, `asset_directory` |
  | `metadata.info.*`, `metadata.licenses` | `dataset.writer.coco.*`, `dataset.writer.coco.licenses` |
  | `metadata.base_output_directory` | `dataset.output_directory` |
  | `shard.size`, `output.shard_name_template` | `dataset.shard.size`, `dataset.shard.name_template` |
  | `renderer.image_format`, `renderer.jpg_quality` | `dataset.writer.image_format`, `dataset.writer.jpg_quality` |
  | `output.max_size_gb`, `output.dataset_format`, `output.stratify` | `dataset.writer.max_size_gb`, `dataset.writer.dataset_format`, `dataset.writer.stratify` |
  | `output.train_val_tes_ratio`, `output.seed` | `dataset.writer.split_ratios`, `dataset.writer.split_seed` |
  | `physics_simulator` | `physics` |
  | `models[]` and `distractors[]` | `models[]` with one role group: `groups: [part]`, `[container]` or `[distractor]` |
  | `models[].name`, `path`, `id` | `models[].model_name`, `model_path`, `category_id` |
  | `models[].simulation.active`, `simulation.collision_shape` | `models[].active_in_simulation`, `collision_shape` |
  | `models[].supercategory` | the model's role group |
  | `models[].instances` and `instance_randomizer.<role>` | `randomizers.instance.<role>.counts`, `min_num_total_models`, `max_num_total_models` |
  | `min/max_number_visible_models`, `min/max_number_visible_distractors` | `randomizers.instance.part` and `.distractor` totals |
  | `pose_sampling.params.*` | `pose_sampling.*` |
  | `pose_sampling.sample_on_surface` | `randomizers.model_pose.sample_on_surface` |
  | `material_randomizer.<role>: [groups]` | `randomizers.material.<name>: {target_groups: [<role>], groups: [...]}` |
  | `material_randomizer.rules[]` with `target_models` | `randomizers.material.<name>` with `target_models` |
  | `material_randomizer` `types` | `groups` |
  | `background_randomizer.categories` | `randomizers.background.groups` |
  | `light_randomizer.lights[].name`, `type` | `lights[].light_name`, `light_type` |
  | `light_randomizer.lights[].properties`, `seed` | `randomizers.light.<light>.properties`, `seed` |
  | `light_randomizer.lights[].pose` | `randomizers.light_pose.<light>` |
  | `camera_pose_randomizer` | `randomizers.camera_pose` |

  Required keys no longer have implicit defaults, so `dataset`, `dataset.shard`,
  `models` and `randomizers.instance` must be present. Material and background
  randomization run only when configured. `apply_config_updates()` takes the
  edited configuration dictionary in the same format.
- **Breaking:** `Environment.add()` no longer accepts a constructed `Light`; it
  accepts a `LightConfig`, and the light manager creates the `Light`. Replace
  `environment.add(Light("key", "POINT", power=40.0))` with
  `environment.add(LightConfig("key", "POINT", properties={"power": 40.0}))`.
  Light properties move into the `properties` mapping; `location` and `rotation`
  stay keyword fields. `add()` now returns a copy of the config; use
  `get_light()` to obtain the created `Light`. `Light` itself takes a
  `LightConfig`, like `Camera` takes a `CameraConfig`: replace
  `Light("key", "POINT", power=40.0)` with
  `Light(LightConfig("key", "POINT", properties={"power": 40.0}))`.
- **Breaking:** `Environment` no longer takes `camera_config`. Add the camera
  like any other resource: replace `Environment(camera_config=cfg)` with
  `environment = Environment()` followed by `environment.add(cfg)`. The
  environment has no camera until a `CameraConfig` is added; `get_camera()`
  raises `RuntimeError` before that, and adding a second camera raises
  `ValueError`. An environment that previously relied on the default camera
  must add `CameraConfig()`. `asset_dir` is now the first positional
  parameter.
- Moved `MaterialManager` to `telekinesis.illusion.core.material_manager`,
  alongside `BackgroundManager` in its own module. The existing
  `telekinesis.illusion.core.environment.MaterialManager` import remains
  supported; manager behavior is unchanged.
- **Breaking:** `Environment` and `MaterialManager` no longer discover the
  `materials/` and `hdris/` collections on construction. Register them
  explicitly, for example
  `environment.add(MaterialAsset.discover(assets_dir / "materials"))` and
  `environment.add(BackgroundAsset.discover(assets_dir / "hdris"))`. Randomizers
  only select from registered assets. Duplicate names within a type raise
  `ValueError`, even across folders; give colliding descriptors distinct names.
  Discovery no longer drops materials with an opacity texture; filter the
  discovered list if transparent sets should be excluded. The bin-picking
  worker keeps excluding them. `MaterialManager(asset_dir=...)` now only
  resolves relative surface-imperfection directories.
- **Breaking:** `MaterialRandomizer(types=...)` is now `groups=...` and accepts
  `names=...` for individual materials; `PBRMaterial(types)` takes
  `groups, names`, `MaterialManager.update_materials()` and
  `get_random_material()` take `groups, names`, and `MaterialRandomizer.types`
  is replaced by `groups` and `names`. Selection is the union of groups and
  names; with only groups, a group is drawn first, then a material within it.
  YAML configurations keep the `types` key. Procedural `PrincipledMaterial`
  recipes and their value ranges are unchanged.
- `MaterialManager.get_random_material()` selects registered assets and loads
  an uncached selection on demand. With no selection, it considers all
  registered top-level groups. Callers that previously relied on loading only a
  subset with `update_materials()` must also pass that subset when sampling.
- `Background()` now only creates the live world shader setup. Construct it and
  call `set_background_texture(path)`, or use `BackgroundRandomizer` with
  registered backgrounds. Asset lookup belongs to the environment;
  `Background.assets_path` and `Background.DEFAULT_HDRI_CATEGORY` are removed,
  and no default HDRI is selected.
- **Breaking:** `BackgroundRandomizer(categories=..., hdris_root=...)` is now
  `BackgroundRandomizer(groups=..., names=...)`. It selects from the
  environment's registered backgrounds by exact group (such as
  `indoor/industrial` or `indoor`) or name, and no longer accepts a root, keeps
  a private catalog, or discovers files. Replace `hdris_root` with
  `Environment.add(BackgroundAsset.discover(root))`. `get_random_hdri()`,
  `catalog`, and `categories` are removed; the requested selection is exposed
  as `groups` and `names`. YAML configurations keep the `categories` key.
- Removed the unused `Environment.get_materials()` and `set_materials()`.
- Updated quickstarts, the tutorial, and asset documentation for local creation
  and registration. Deterministic material ordering may change previously
  seeded material choices; category-first sampling remains unchanged.
- Renamed the live scene-instance API from `Object` to `Model`. Import `Model`
  and `compute_poi` from `telekinesis.illusion.types.model`. `ModelAsset` remains
  the frozen reference and import configuration; one asset can produce multiple
  linked `Model` instances with mutable transforms, materials, visibility, and
  physics. Models still contain a single mesh; multi-mesh support is not added.
- Renamed `object_name` to `model_name` in `ModelAsset` and model APIs. The
  `Model` constructor accepts `mesh_object=` instead of `object=`, its mesh
  accessor is `get_mesh_object()` instead of `get_object()`, and `hide()` accepts
  `hide_model=` instead of `hide_object=`. `compute_poi()` now accepts `models=`
  instead of `objects=`.
- Renamed environment accessors to `get_models()`, `get_models_by_name()`,
  `get_model_group()`, `get_visible_model_names()`, and
  `set_visible_model_names()`. Replace the corresponding `object`/`objects`
  names in existing calls. `activate()` and `deactivate()` now accept `model=`
  instead of `obj=`; visibility setters use `visible_model_names=`.
- Renamed `ObjectPoseRandomizer` and `ObjectInstanceRandomizer` to
  `ModelPoseRandomizer` and `ModelInstanceRandomizer`. Pose sampling uses
  `target_models`, `models_to_sample`, and `models_to_check_collisions` instead
  of their `objects` counterparts, and `surface_model` instead of `surface`.
  Instance limits are now `min_num_total_models` and `max_num_total_models`.
- Renamed material targeting to `MaterialTarget.models` and
  `MaterialRandomizer(target_models=...)`; material mode `"object"` is now
  `"model"`. Worker material rules use the `target_models` key. Camera bounding
  box sampling also uses `target_models`; region sampling uses
  `model_names_to_sample_on`, and grid sampling uses `target_model_names`.
- Renamed physics settings to `check_model_interval`,
  `model_stopped_location_threshold`, and `model_stopped_rotation_threshold`
  in `PhysicsConfig`, generator keyword arguments, worker defaults, and YAML
  configuration. Catch-plane configuration uses `tracked_model_names` instead
  of `tracked_object_names`. Defaults and simulation behavior are unchanged.
- Renamed the bin-picking worker's `instance_randomizer_objects` node to
  `instance_randomizer_models`; update custom node lookups accordingly.
- Updated examples, configuration, documentation, and model-related messages
  to use the model API. Native Blender APIs, Python's `object`, and dataset
  object-detection terminology remain unchanged.
- Renamed `Scene` to `Environment`. Import `Environment` and `MaterialManager`
  from `telekinesis.illusion.core.environment`. The environment represents the
  active Blender scene and owns reusable resources; a scene is one realization
  produced by the randomizer tree.
- Renamed `SyntheticDataGenerator`'s `scene` constructor argument and attribute
  to `environment`. Its constructor now explicitly requires `environment`,
  `randomizer`, and `writer` arguments.
- Renamed `clean_up_scene` to `clean_up_environment` in
  `SyntheticDataGenerator.generate()`, `blender.initialization.init()`, and
  the bin-picking worker's defaults and generator calls.
- Renamed the `context` argument to `environment` throughout randomizers,
  nodes, material targets, samplers, and worker APIs. Custom camera and light
  pose samplers must accept `environment=`. The bin-picking worker now exposes
  `get_environment()` instead of `get_context()`.
- Updated quickstart examples, the tutorial, architecture and development
  documentation, and API docstrings to use the environment API and distinguish
  reusable environments from scene realizations. A realization lives in the
  environment's mutable Blender state; there is no separate `Scene` class.

### Fixed

- Saving a Blender scene with `save_blender_scene=True` now writes
  `scene_<uuid>.blend` with a fresh UUID in the writer's output directory,
  avoiding overwrites of the previous fixed `scene.blend` filename.
- The physics stop check now detects movement in every direction. Before, only
  movement toward negative coordinates and positive rotation changes counted,
  so a simulation could stop while models were still moving.
- Models that fall below the lowest point of every static model, such as parts
  that miss the container, no longer keep the physics simulation running until
  its maximum time. `BlenderEngine.simulate()` deactivates them afterwards, so
  they are neither rendered nor annotated. No configuration is needed.

### Removed

- **Breaking:** Removed the physics catch plane: the `PhysicsConfig.catch_plane`
  field and the `physics_simulator.catch_plane` YAML section. Remove the section
  from configuration files; models that fall below the container are now
  detected and deactivated automatically.
- **Breaking:** Removed the legacy keyword arguments of
  `SyntheticDataGenerator.generate()` (`simulate_physics`,
  `physics_catch_plane`, `render_max_retries`, `render_verbose` and the
  `PhysicsConfig` field names). Set them on the engine's `physics_config` and
  `render_config` instead.
- Removed `MaterialRandomizer.from_config()` and its `configuration` attribute,
  `randomizer.materials.material_choices_from_config()` and `MaterialTarget`;
  build a `config.MaterialRandomizerConfig` instead. Material choices that are
  Blender `Material` objects or custom material sources are no longer accepted.
- Removed `Light._validate_properties()`; use
  `config.validate_light_properties()`.
- Removed the unused YAML keys `metadata.package_version`, `metadata.use_case`,
  `metadata.annotation_format`, `output.write_manifest` and
  `physics_simulator.clean_up_scene`.
- Removed the `Object` class and `telekinesis.illusion.types.object` module.
  The model API renames above are breaking changes without compatibility
  aliases; migrate external imports, keyword arguments, node lookups, and YAML
  keys to the new names.
- Removed the unused `ProceduralSceneWorker` and its
  `workers.procedural_scene_worker` module.
- Removed the deprecated `Context` alias and `core.context` module, and the old
  `core.scene` module. Pass `environment=` to `SyntheticDataGenerator`;
  its old `scene=` and deprecated `context=` keywords are no longer accepted.
- Removed the unused `auto_config` constructor argument when renaming `Scene`
  to `Environment`. Remove this argument from existing calls; `camera_config`
  is now the first constructor parameter.

## 0.2.0 - 2026-10-21

### Changed

- Introduced the BlenderProc-free version of Illusion: rendering uses
  Blender's Python API (`bpy`) without requiring the `blenderproc` package.
