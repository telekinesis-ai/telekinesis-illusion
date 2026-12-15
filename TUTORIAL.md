# Generate your first dataset

Create six images of two to three gears with randomized poses, materials and
camera positions, with COCO instance-segmentation annotations. This tutorial
introduces the environment, randomizer, engine, writer, generator and viewer
through one small dataset run.

The environment owns reusable assets and represents the active Blender scene.
Each execution of the randomizer tree realizes a scene within that environment;
the generator renders that scene from the configured camera views.

## 1. Prepare your environment

Use a source checkout with its `assets/` directory and install the package as
described in [Getting started](DEVELOPMENT.md#get-started). Without a local
`assets/` directory, the public example assets are downloaded on first use and
cached in `~/.cache/telekinesis/telekinesis-illusion/assets/assets-<VERSION>`. Activate that
environment and run the following steps from the repository root.

The example uses CPU rendering, a 512-by-512 image size, and eight Cycles
samples to keep the first run small. The scene uses the supplied gear model, PBR metal
materials and studio HDRI backgrounds. After the run, the generated images open
in the interactive viewer.

## 2. Create the generation script

Save this as `generate_gears.py` in the repository root:

```python
import numpy as np

from telekinesis.illusion import config
from telekinesis.illusion.core.environment import Environment
from telekinesis.illusion.core.engine import BlenderEngine
from telekinesis.illusion.core.synthetic_data_generator import (
    SyntheticDataGenerator,
)
from telekinesis.illusion.randomizer.randomizer import Randomizer
from telekinesis.illusion.randomizer.randomizer_node import (
    BackgroundRandomizer,
    CameraPoseRandomizer,
    MaterialRandomizer,
    ModelInstanceRandomizer,
    ModelPoseRandomizer,
)
from telekinesis.illusion.utils.assets import resolve_asset_dir
from telekinesis.illusion.viewer import shard_viewer
from telekinesis.illusion.writer.writer import CocoWriter

# Prepare asset directory
asset_dir = resolve_asset_dir()

# Prepare environment
environment = Environment()
environment.add(config.CameraConfig(image_width=512, image_height=512))
environment.add(
    config.ModelConfig.from_path(
        asset_dir / "models/parts/mechanical_parts/gearwheels/gearwheel_1.glb",
        model_name="gear",
        category_name="gear",
        category_id=1,
        uv_mapping="smart",
    )
)
environment.add(config.BackgroundConfig.discover(asset_dir / "hdris"))
environment.add(config.MaterialConfig.discover(asset_dir / "materials"))
environment.add(
    config.LightConfig(
        "key",
        "POINT",
        location=(0.0, 0.0, 1.0),
        properties={"power": 40.0},
    )
)

# Prepare randomizers
randomizer = Randomizer()
randomizer.add(
    ModelInstanceRandomizer(
        config.InstanceRandomizerConfig(counts={"gear": (2, 3)})
    ),
    "counts",
)


def sample_gear_pose(gear):
    """Place a gear at a random location and orientation above the origin."""
    gear.set_location(np.random.uniform((-0.1, -0.1, 0.1), (0.1, 0.1, 0.1)))
    gear.set_rotation(np.random.uniform(-np.pi, np.pi, size=3))


randomizer.add(
    ModelPoseRandomizer(
        config.ModelPoseRandomizerConfig(),
        pose_sampling_function=sample_gear_pose,
        target_models=["gear"],
    ),
    "poses",
)
randomizer.add(
    MaterialRandomizer(
        config.MaterialRandomizerConfig(
            target_models=("gear",), groups=("metal",)
        )
    ),
    "material",
)
randomizer.add(
    BackgroundRandomizer(
        config.BackgroundRandomizerConfig(groups=("indoor/studio",))
    ),
    "background",
)
randomizer.add(
    CameraPoseRandomizer(
        config.CameraPoseRandomizerConfig(
            sampler="shell_sampler",
            number_of_views=2,
            params={"radius_min": 0.5, "radius_max": 0.7},
        )
    ),
    "camera",
)

# Start data generation
generator = SyntheticDataGenerator(
    environment=environment,
    randomizer=randomizer,
    engine=BlenderEngine(
        config.RenderConfig(device="CPU", samples=8),
    ),
    writer=CocoWriter(output_dir="output/tutorial-gears"),
)
generator.generate(num_images=6)

# View results
shard_viewer.view_coco("output/tutorial-gears", title="tutorial-gears")
```

The script builds the run in this order:

1. **Register a model, materials, backgrounds and a light.** `model_name="gear"`
   identifies the model to the randomizer. The category name and ID identify it
   in the annotations. `uv_mapping="smart"` unwraps the gear's surface when the
   model is prepared, so the material textures map onto it. The PBR materials are the texture sets in the asset `materials/`
   directory and the backgrounds are the HDRIs in the asset `hdris/` directory,
   both grouped by their subdirectory, such as `metal` or `indoor/studio`.
   Create the environment before constructing its lights.
2. **Choose the active instances.** The `(2, 3)` bounds activate two or three
   gears per sample. Counts belong to the randomizer rather than model metadata.
3. **Place the gears.** The pose node calls `sample_gear_pose` for each active
   gear, which sets a random location within 10 centimeters of the origin and a
   random orientation. A gear that collides with an already placed one is
   sampled again; a gear that cannot be placed within the configured number of
   tries is hidden for that scene.
4. **Choose a material.** The material node applies a random PBR material from
   the `metal` group to the gears in each scene.
5. **Choose a background.** The background node selects one HDRI from the
   `indoor/studio` group for each scene. The environment applies no background
   by itself, so without this node the world has no image.
6. **Choose camera views.** The camera node runs after the background node,
   sampling two positions 0.5 to 0.7 meters from the active models' point of
   interest. The gears stay fixed while the camera changes position.
7. **Render and write.** The engine renders RGB and segmentation data; the
   writer saves images and COCO annotations. Physics is disabled by default.
8. **Preview.** `shard_viewer.view_coco` opens the written dataset in the
   interactive viewer, with each image's annotations drawn over it. Use the
   left and right arrow keys to move between images. The script ends when the
   viewer window is closed.

`generate()` prepares the environment automatically, runs the randomizers,
renders each scene's views, writes the results, and cleans up the environment.
With two views per scene, `num_images=6` produces three scene realizations.
`num_samples=6` would instead produce six scenes and twelve images; pass only
one of these count arguments.

## 3. Run and inspect the result

```bash
python generate_gears.py
```

After a successful run, the viewer opens with the six images. The files are
written to:

```text
output/tutorial-gears/
  coco_annotations.json
  images/
```

Open an image to see the textured gears and background. The JSON contains six
image records, the `gear` category with ID `1`, and annotations for visible
instances. Each annotation links an image to a category and contains its
segmentation, bounding box, and area. Gear poses, materials, backgrounds and
camera positions are random, so the images vary between runs.

Use a fresh `output_dir` when repeating the tutorial: the COCO writer appends to
existing output. The low sample count can produce noisy images. Increase the
resolution and render samples when you move on to image-quality experiments.
For CUDA-capable hardware, change the render device to `"CUDA"`.

If a run fails, consult [Troubleshooting](DEVELOPMENT.md#troubleshooting),
including the known Windows `bpy` shutdown issue.

## Continue with the examples

- [Flying things](src/telekinesis/illusion/examples/quickstart_object_based_data_generation.py) adds randomized model
  counts, poses, materials, backgrounds, and lights.
- [Parts in a bin](src/telekinesis/illusion/examples/quickstart_parts_in_bin.py) adds physics and shows
  explicit preparation before setting a fixed container transform.
- [YAML-driven bin picking](DEVELOPMENT.md#yaml-driven-bin-picking) covers
  configuration, shards, and export.
- [Architecture](ARCHITECTURE.md) explains ownership, preparation, instance
  pools, and the generation lifecycle.
