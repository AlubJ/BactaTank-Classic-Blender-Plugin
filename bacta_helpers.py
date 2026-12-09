### Shared code for the armature and mesh modules.
###
### Game coordinate space: Y up left handed
### Blender coordinate space: Z up right handed

import json
import re

from mathutils import Matrix, Vector


MESH_MAGIC = "BMES"
ARMATURE_MAGIC = "BARM"
VERSION = 1

BONE_LIMIT = 64
PALETTE_SIZE = 8
VERTEX_LIMIT = 65535
UNUSED_BONE = 255
STRIP = 6

ATTRIBUTES = {
    "position": 3, "normal": 4, "tangent": 4, "binormal": 4,
    "color0": 4, "color1": 4,
    "uv0": 2, "uv1": 2, "uv2": 2, "uv3": 2,
    "blendWeights": 4, "blendIndices": 4,
    "extra0": 4, "extra1": 4,
}

IDENTITY = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]


class BactaError(Exception):
    pass


def read(path, magic, kind):
    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, ValueError) as error:
        raise BactaError(f"Couldn't read the {kind} file: {error}")

    if not isinstance(data, dict) or data.get("magic") != magic or data.get("version") != VERSION:
        raise BactaError(f"This isn't a version {VERSION} BactaTank {kind} file.")

    return data


def write(path, data):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, separators=(",", ":"))


def to_blender(values):
    return Vector((-values[0], -values[2], values[1]))


def to_game(vector):
    return [-vector[0], vector[2], -vector[1]]


def to_matrix(values):
    return Matrix((values[0:4], values[4:8], values[8:12], values[12:16]))


def to_values(matrix):
    return [value for row in matrix for value in row]


def bone_order(bones):
    pending = sorted(bones, key=lambda bone: bone.get("bacta_index", 1 << 30))
    order = []

    while pending:
        bone = next(bone for bone in pending if bone.parent is None or bone.parent in order)
        pending.remove(bone)
        order.append(bone)

    return order


def bone_lookup(armature):
    if armature is None:
        return {}

    return {bone.name: index for index, bone in enumerate(bone_order(armature.data.bones))}


def bone_from_group(name, lookup):
    if name in lookup:
        return lookup[name]

    match = re.fullmatch(r"bone_(\d+)", name)
    return int(match.group(1)) if match else None


def find_armature(context):
    objects = [context.active_object] + list(context.selected_objects)
    return next((obj for obj in objects if obj is not None and obj.type == 'ARMATURE'), None)


def link(context, obj):
    context.collection.objects.link(obj)

    for other in context.selected_objects:
        other.select_set(False)

    obj.select_set(True)
    context.view_layer.objects.active = obj
