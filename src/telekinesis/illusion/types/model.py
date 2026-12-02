from loguru import logger
import numpy as np
from typing import List, Union

from telekinesis.illusion import config
from telekinesis.illusion.utils.blender_env import isolate_user_extensions

# Must run before bpy is imported. See blender_env.py for why.
isolate_user_extensions()

import bpy
from mathutils import Euler, Vector, Matrix
from scipy import spatial

from telekinesis.illusion.blender.types.mesh_object import MeshObject

from telekinesis.illusion.blender.loaders.object_loader import load_obj


class Model:
    """Mutable model instance in the active Blender scene.

    A model exposes its transform, materials, visibility, and physics state.
    It currently contains one mesh; input files must contain one mesh object
    without empties. Linked duplicates share mesh geometry while keeping
    independent transforms and materials.

    Example:
        model = Model("gear", "mechanical_part", model_path="gear.glb")
        model.set_location(np.array([0.0, 0.0, 0.1]))
    """

    def __init__(
        self,
        model_name: str,
        category_name: str,
        category_id: int | None = 0,
        model_path: str | None = None,
        mesh_object: MeshObject | None = None,
        active_in_simulation: bool = False,
        collision_shape: str = "CONVEX_HULL",
        scale: float | np.ndarray = 1.0,
        preprocess_model: bool = True,
        shading: str = "FLAT",
        material_preprocessing: str = "replace",
        uv_mapping: str = "smart",
        collision_max_vertices: int | None = 2000,
        location: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ):
        """
        Initialize the internal parameters.

        Args:
            model_name: str
                Unique name for the model within the scene.
            category_name: str or None
                Name of the category for annotation. Required for the
                LabelIdMapping in the context. Not specifcally used in this
                class, rather an attribute.
            category_id: int or None
                Optional explicit category ID. 'None' indicates a distractor.
            model_path: str
                Path to the 3D model file on disk. If 'None', a MeshObject needs
                to be provided
            mesh_object: MeshObject
                MeshObject to be assigned to the Model. If None, it attempts
            active_in_simulation: bool
                Whether this model actively participates in the physics
                simulation.
            collision_shape: str
                Collision shape of the model for collision checks and physics
                simulation. Defaults to "CONVEX_HULL". Available collision
                shapes: "BOX", "SPHERE", "CAPSULE", "CYLINDER", "CONE",
                "CONVEX_HULL", "MESH"
            scale: float or np.ndarray
                Scale factor when adding the model. If a float is provided, the
                model is scaled uniformly along its x, y and z axes with the
                provided value. If a np.ndarray is provided, the model is
                scaled with (scale_x, scale_y, scale_z).
            preprocess_model: bool
                Whether to preprocess the model upon loading.
                Applies UV/material preprocessing, shading and initial hiding.
            shading: str
                Shading mode applied to the mesh when it is loaded. One of
                "FLAT", "SMOOTH", "AUTO_SMOOTH". Only applied when
                'preprocess_model' is True. Defaults to "FLAT".
            material_preprocessing: str
                "replace" keeps legacy dummy-material preprocessing;
                "preserve" keeps imported slots for slot-level randomization.
            uv_mapping: str
                UV projection used during preprocessing. One of "smart",
                "cube", "cylinder", or "sphere". Defaults to "smart".
            collision_max_vertices: int or None
                Largest number of vertices of the convex hull that a
                "CONVEX_HULL" model loaded from 'model_path', and its linked
                duplicates, collide with in physics and in collision-free
                placement. The hull of the mesh vertices is reduced to this
                many evenly spread hull vertices and lies inside the exact
                hull. Fewer vertices simulate faster. 'None' keeps every hull
                vertex. A mesh without volume, such as a plane, collides with
                its mesh vertices. Defaults to 2000.
            location: tuple of three floats
                XYZ position in meters at which the origin of the model file
                is placed. Only applied when loading from 'model_path'.
            rotation: tuple of three floats
                XYZ Euler rotation in degrees of the model file's frame. Only
                applied when loading from 'model_path'.
        """
        if material_preprocessing not in ("replace", "preserve"):
            raise ValueError(
                "material_preprocessing must be 'replace' or 'preserve'."
            )
        self._material_preprocessing = material_preprocessing
        if uv_mapping not in config.UV_MAPPING_METHODS:
            raise ValueError(
                f"uv_mapping must be one of {config.UV_MAPPING_METHODS}; "
                f"got {uv_mapping!r}."
            )
        self._uv_mapping = uv_mapping
        self._material_slots_collapsed = False
        self._mesh_object = None
        self._category_name = category_name
        self._model_path = model_path  # Store original model path for reference
        self._original_blender_name = None
        self._model_name = None
        self._preprocess_model = preprocess_model
        self._instance_number = 0
        self._active_in_simulation = active_in_simulation
        self._collision_shape = collision_shape
        self._collision_max_vertices = collision_max_vertices
        self._collision_object: MeshObject | None = None
        self._scale = scale

        # If model_path is provided, load the model. Else assign the provided
        # MeshObject
        if model_path:
            self.load_model(model_path, model_name, preprocess_model)
            # Scaling is only applied when the model is loaded
            if np.any(np.asarray(scale) != 1.0):
                if isinstance(scale, float):
                    self._scale_vector = Vector((scale, scale, scale))
                elif isinstance(scale, np.ndarray):
                    self._scale_vector = Vector(scale)
                else:
                    raise ValueError(
                        "Provided scale needs to be either a float or np.ndarray."
                    )
                self._mesh_object.blender_obj.scale = self._scale_vector

            # Apply transform so the scale is at 1.0
            obj = self._mesh_object.blender_obj
            # Bake scale into mesh vertices directly
            scale_matrix = Matrix.Diagonal(obj.scale).to_4x4()
            obj.data.transform(scale_matrix)
            obj.scale = (1.0, 1.0, 1.0)

            # Composed with the pose the object has in its file, so the whole
            # file frame is placed. Kept on the object rather than baked into
            # the mesh, so rescaling stays about the model origin and linked
            # duplicates share the pose.
            pose = (
                Matrix.Translation(location)
                @ Euler(np.deg2rad(rotation), "XYZ").to_matrix().to_4x4()
            )
            obj.matrix_basis = pose @ obj.matrix_basis

            # Bullet simulates a CONVEX_HULL body with every point it is given,
            # so collide with the (capped) hull instead of all mesh vertices.
            if collision_shape == "CONVEX_HULL" and len(obj.data.vertices):
                try:
                    hull_mesh = self._mesh_object.create_convex_hull_mesh(
                        collision_max_vertices
                    )
                except spatial.QhullError:
                    logger.warning(
                        f"{self._model_name} has no volume, so it collides "
                        "with its mesh vertices."
                    )
                else:
                    self._collision_object = self._create_collision_object(
                        hull_mesh
                    )

            # Clear custom split normals and apply the requested shading
            if self._preprocess_model:
                # Deselct everything
                bpy.ops.object.select_all(action="DESELECT")
                # Select and activate object
                blender_obj = bpy.data.objects[self._model_name]
                blender_obj.select_set(True)
                bpy.context.view_layer.objects.active = blender_obj
                # Remove custom normals
                bpy.ops.mesh.customdata_custom_splitnormals_clear()
                # Apply shading
                if shading == "FLAT":
                    bpy.ops.object.shade_flat()
                elif shading == "SMOOTH":
                    bpy.ops.object.shade_smooth()
                elif shading == "AUTO_SMOOTH":
                    bpy.ops.object.shade_auto_smooth()
                else:
                    raise ValueError(
                        f"Unsupported shading mode '{shading}'. Supported "
                        "modes are: FLAT, SMOOTH, AUTO_SMOOTH."
                    )
                # Deselct everything
                bpy.ops.object.select_all(action="DESELECT")

        elif mesh_object:
            # This method is only used for creating linked duplicates
            self._mesh_object = mesh_object
            self.set_name(model_name=model_name)
            if self._preprocess_model:
                logger.info("Preprocessing model...")
                # self._mesh_object.add_uv_mapping('smart', overwrite=True)
                self.hide(True)
                # self.enable_rigid_body()
        else:
            raise ValueError(
                "Provide either a path to the model or a MeshObject."
            )

        self._category_id = category_id
        if category_id:
            self.set_category_id(category_id)
        self.refresh_material_slot_names()

    def __repr__(self):
        representation = (
            f"<{self.__class__} '{self.get_name()}' at {hex(id(self))}>"
        )
        return representation

    def get_mesh_object(self) -> MeshObject:
        return self._mesh_object

    def get_collision_mesh_object(self) -> MeshObject:
        """
        Return the mesh object the model collides with.

        For a "CONVEX_HULL" model this is a hidden mesh object that holds the
        model's convex hull, reduced to at most collision_max_vertices
        vertices, and follows the model's pose. Other models collide with
        their own mesh object.
        """
        if self._collision_object is None:
            return self._mesh_object
        return self._collision_object

    def _create_collision_object(self, hull_mesh: bpy.types.Mesh) -> MeshObject:
        """
        Create the hidden child object that carries the model's collision hull.

        The child follows the model's pose, is never rendered and is hidden in
        the viewport, so ray casts against the scene do not hit it.

        Args:
            hull_mesh: bpy.types.Mesh
                Convex hull in the model's local coordinates. Linked duplicates
                share it.

        Returns:
            The child mesh object.
        """
        parent = self._mesh_object.blender_obj
        child = bpy.data.objects.new(f"{self._model_name}_collision", hull_mesh)
        parent.users_collection[0].objects.link(child)
        child.parent = parent
        child.matrix_parent_inverse.identity()
        child.hide_render = True
        child.hide_set(True)
        return MeshObject(child)

    def ensure_uv_mapping(self) -> None:
        """Smart-project only meshes without UVs, preserving existing layouts.

        A missing map is added to a private mesh when geometry is shared, so
        assigning a UV-based material cannot change an untargeted instance.
        """
        blender_obj = self._mesh_object.blender_obj
        if blender_obj.data.uv_layers:
            return
        if blender_obj.data.users > 1:
            blender_obj.data = blender_obj.data.copy()

        # Projection uses edit-mode operators, including for hidden pool items.
        active = bpy.context.view_layer.objects.active
        previous_mode = active.mode if active is not None else "OBJECT"
        selected = tuple(bpy.context.selected_objects)
        hidden = blender_obj.hide_get()
        viewport_hidden = blender_obj.hide_viewport
        try:
            blender_obj.hide_viewport = False
            blender_obj.hide_set(False)
            self._mesh_object.add_uv_mapping("smart")
        finally:
            if blender_obj.mode == "EDIT":
                self._mesh_object.object_mode()
            bpy.ops.object.select_all(action="DESELECT")
            for obj in selected:
                obj.select_set(True)
            bpy.context.view_layer.objects.active = active
            blender_obj.hide_set(hidden)
            blender_obj.hide_viewport = viewport_hidden
            if active is not None and previous_mode != "OBJECT":
                bpy.ops.object.mode_set(mode=previous_mode)

    def refresh_material_slot_names(self) -> None:
        """Capture slot identities after import or an intentional layout edit.

        Blender slot names follow their assigned materials. Keep import-time
        identities so repeated randomizations can still select the same slot.
        """
        self._material_slot_names = tuple(
            slot.name for slot in self._mesh_object.blender_obj.material_slots
        )

    def get_material_slot_names(self) -> tuple[str, ...]:
        if len(self._material_slot_names) != len(
            self._mesh_object.blender_obj.material_slots
        ):
            raise ValueError(
                f"Material slot layout changed on {self.get_name()!r}; "
                "call refresh_material_slot_names() after editing the layout."
            )
        return self._material_slot_names

    def require_preserved_material_slots(self) -> None:
        if self._material_slots_collapsed:
            raise ValueError(
                f"Slots on {self.get_name()!r} were collapsed by preprocessing. "
                "Reload with material_preprocessing='preserve' for slot selection."
            )

    def get_name(self) -> str:
        return self._model_name

    def get_scale(self) -> float | np.ndarray:
        """
        The scale this model's mesh was baked at when it was loaded.

        __init__ applies the scale to the mesh vertices and resets the model
        transform to 1, so this is the only record of it - a caller wanting to
        re-scale later needs it to work out the relative factor.
        """
        return self._scale

    def set_scale(self, scale: float | np.ndarray) -> None:
        """
        Record a new baked scale.

        Bookkeeping only - this does NOT transform the mesh. Callers that
        re-scale the mesh data themselves use this to keep the baseline in
        step (see BinPickingWorker._apply_model_scales).

        Args:
            scale: float or np.ndarray
                The scale the mesh is now baked at.
        """
        self._scale = scale

    def set_name(self, model_name: str) -> None:
        self._mesh_object.set_name(model_name)
        self._model_name = model_name

    def get_category_name(self) -> str:
        return self._category_name

    def get_model_path(self) -> str:
        """Returns the original model file path."""
        return self._model_path

    def set_category_name(self, category_name: str | None = None) -> None:
        self._category_name = category_name

    def set_category_id(self, category_id: int) -> None:
        """
        Set category ID for annotation

        Args:
        category_id: int
            Category ID for the model.

        Returns:
            None

        Raises:
            None
        """
        self._mesh_object.set_cp("category_id", category_id)
        self._category_id = category_id

    def get_category_id(self) -> int:
        """
        Return the set category id.

        Returns:
            Either the provided category id or 'None', which indicates a
            distractor.
        """
        if self._category_id:
            return self._mesh_object.get_cp("category_id")
        return self._category_id

    def get_location(self) -> np.ndarray:
        """
        Return the model location.

        Returns:
            The model location as a np.ndarray.
        """
        return np.array(self._mesh_object.blender_obj.location)

    def set_location(self, location: np.ndarray) -> None:
        """
        Set the model location.

        Args:
            location: np.ndarray
                The location to set as a 3D XYZ-array.
        """

        self._mesh_object.blender_obj.location = Vector(location)

    def get_rotation(self) -> np.ndarray:
        """
        Returns the rotation of the model as XYZ Euler angles in radians.
        TODO: Extend this to also optionally return the rotation matrix.

        Returns:
            The model rotation as XYZ Euler angles in radians.
        """
        self._mesh_object.blender_obj.rotation_mode = "XYZ"
        return np.array(self._mesh_object.blender_obj.rotation_euler)

    def set_rotation(self, rotation: np.ndarray) -> None:
        """
        Set the model rotation as XYZ Euler angles in radians.
        TODO: Extend this to also accepts rotation matrices.

        Args:
            rotation: np.ndarray
                Rotation as XYZ Euler angles in radians.
        """
        self._mesh_object.blender_obj.rotation_mode = "XYZ"
        self._mesh_object.blender_obj.rotation_euler = rotation

    def load_model(
        self, model_path: str, model_name: str, preprocess: bool = True
    ) -> None:
        """
        Loads the model into the context from the provided 'model_path' and ads
        it to the models dictionary with the 'model_name' as the prefix.
        All the models are added with the name
        'model_name'_INSTANCE_'self._instance_number', where
        'self._instance_number' starts from 0 and is incremented up to the
        number of instances.
        A file holding several meshes is merged into one mesh whose origin
        and coordinate frame are those of the file.
        Optional preprocessing applies smart UV mapping and the configured
        material policy, then hides the model.

        Args:
            model_path: str
                Path to the model file, in any format supported by
                ModelConfig.
            model_name: str
                Prefix for the model name.
            preprocess: bool
                Whether to preprocess the added model.
        """
        mesh_objects = load_obj(model_path)
        self._mesh_object = mesh_objects[0]
        if len(mesh_objects) > 1:
            self._mesh_object.join_with_other_objects(mesh_objects[1:])
            # Places the origin and frame of the merged mesh at the file's.
            self._mesh_object.persist_transformation_into_mesh()
        self._material_slots_collapsed = False

        # Store original Blender object name for reference (before category name is set)
        self._original_blender_name = self._mesh_object.blender_obj.name_full

        # Update the name
        model_name_suffix = "_INSTANCE_" + str(
            self._instance_number
        )  # Add always the suffix
        self._instance_number += 1
        new_model_name = model_name + model_name_suffix
        self.set_name(model_name=new_model_name)

        # Preprocessing for data generation
        if preprocess:
            logger.info("Preprocessing model...")
            uv_layer_count = len(self._mesh_object.blender_obj.data.uv_layers)
            if uv_layer_count <= 1:
                self._mesh_object.add_uv_mapping(self._uv_mapping, overwrite=True)
            else:
                logger.info(
                    f"Model already has {uv_layer_count} UV layers — "
                    "skipping smart projection and using existing UVs."
                )
            self.hide(True)
            # self.enable_rigid_body()
            if self._material_preprocessing == "replace":
                logger.info("Replacing material slots with a dummy material...")
                self._mesh_object.blender_obj.data.materials.clear()
                dummy_mat = bpy.data.materials.new(name="DummyMaterial")
                self._mesh_object.blender_obj.data.materials.append(dummy_mat)
                self._material_slots_collapsed = True
        self.refresh_material_slot_names()

    def enable_rigid_body(self) -> None:
        """
        Enable rigid body properties of the model to participate in collision
        checking and physics simulation.

        A "CONVEX_HULL" model collides with its convex hull of at most
        collision_max_vertices vertices.
        """
        if self._collision_object is None:
            self._mesh_object.enable_rigidbody(
                active=self._active_in_simulation,
                collision_shape=self._collision_shape,
            )
            return
        # The model's body takes its collision shape from the hull child.
        self._mesh_object.enable_rigidbody(
            active=self._active_in_simulation, collision_shape="COMPOUND"
        )
        self._collision_object.enable_rigidbody(
            active=self._active_in_simulation, collision_shape="CONVEX_HULL"
        )

    def disable_rigid_body(self) -> None:
        """
        Disable rigid body properties of the model to not participate in
        collision checking and physics simulation.
        """
        if self._mesh_object.has_rigidbody_enabled():
            self._mesh_object.disable_rigidbody()
        if (
            self._collision_object is not None
            and self._collision_object.has_rigidbody_enabled()
        ):
            self._collision_object.disable_rigidbody()

    def get_bound_box(self, local_coords: bool = False) -> np.ndarray:
        """
        Return an 8x3 array describing the model-aligned bounding box
        coordinates in world coordinates
        """
        return self._mesh_object.get_bound_box(local_coords)

    def get_local2world_mat(self) -> np.ndarray:
        """
        Return the model pose as a 4x4 local-to-world matrix.
        """
        return self._mesh_object.get_local2world_mat()

    def set_local2world_mat(self, matrix_world: Union[np.ndarray, Matrix]):
        """Set the model pose from a local-to-world matrix.

        :param matrix_world: A 4x4 matrix.
        """
        return self._mesh_object.set_local2world_mat(matrix_world)

    def hide(self, hide_model: bool = True):
        """
        Set the visibility of the model.

        Args:
            hide_model: bool
                Whether the model should be hidden in rendering.
        """
        self._mesh_object.hide(hide_model)

    def is_hidden(self) -> bool:
        """
        Return whether the model is hidden in rendering.

        Return:
            True, if it is hidden.
        """
        return self._mesh_object.is_hidden()

    def replace_material(self, material: bpy.types.Material) -> None:
        """
        Replace all model materials with the given material.

        Args:
            material: bpy.types.Material
                A material that should exclusively be used as new material for
                the model.
        """

        self._mesh_object.replace_materials(material)

    def create_linked_duplicate(
        self,
    ) -> "Model":
        """
        Creates a linked duplicate of this Model instance. The geometry data is
        shared, but the material and transformation can be modified independently.

        Returns:
            The newly created Model instance.
        """
        new_obj = self._mesh_object.blender_obj.copy()
        bpy.context.collection.objects.link(new_obj)

        for slot in new_obj.material_slots:
            material = slot.material
            slot.link = "OBJECT"
            slot.material = material

        # Convert to the mesh wrapper.
        new_entity = MeshObject(new_obj)

        # Convert to illusion subclass
        base, _ = self._model_name.rsplit("_", 1)
        new_model_name = f"{base}_{self._instance_number}"
        self._instance_number += 1

        new_model = Model(
            model_name=new_model_name,
            category_name=self.get_category_name(),
            category_id=self.get_category_id(),
            active_in_simulation=self._active_in_simulation,
            preprocess_model=self._preprocess_model,
            mesh_object=new_entity,
            collision_shape=self._collision_shape,
            scale=self.get_scale(),
            material_preprocessing=self._material_preprocessing,
            uv_mapping=self._uv_mapping,
            collision_max_vertices=self._collision_max_vertices,
        )

        if self._collision_object is not None:
            new_model._collision_object = new_model._create_collision_object(
                self._collision_object.get_mesh()
            )
        new_model._model_path = self._model_path
        new_model._material_slot_names = self._material_slot_names
        new_model._material_slots_collapsed = (
            self._material_slots_collapsed
        )
        return new_model


def compute_poi(models: List[Model]) -> np.ndarray:
    """
    Computes a point of interest in the scene. Point is defined as a location of
    the selected model closest to the mean location of their bounding boxes.

    Args:
        models: List[Model]
            The list of models that should be considered.

    Returns:
        A np.ndarray as the point of interest in the scene.
    """
    # Init matrix for all points of all bounding boxes
    mean_bb_points = []

    for model in models:
        # Get MeshObject
        mesh_obj = model.get_mesh_object()
        # Get bounding box corners
        bb_points = mesh_obj.get_bound_box()
        # Compute mean coords of bounding box
        mean_bb_points.append(np.mean(bb_points, axis=0))
    # Query point - mean of means
    mean_bb_point = np.mean(mean_bb_points, axis=0)
    # Closest point (from means) to query point (mean of means)
    poi = mean_bb_points[
        np.argmin(np.linalg.norm(mean_bb_points - mean_bb_point, axis=1))
    ]

    return poi
