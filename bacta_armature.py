# Armature import and export (.barm)

import bpy
from mathutils import Matrix, Vector

from . import bacta_helpers as helpers


MIN_LENGTH = 0.01
MOVE_TOLERANCE = 1e-4


def import_armature(context, path):
    data = helpers.read(path, helpers.ARMATURE_MAGIC, "armature")
    entries = data.get("bones") or []

    if not entries or len(entries) > helpers.BONE_LIMIT:
        raise helpers.BactaError(f"The armature needs between 1 and {helpers.BONE_LIMIT} bones.")

    worlds = []

    for entry in entries:
        local = helpers.to_matrix(entry["bindMatrix"])
        parent = entry["fields"]["parent"]
        worlds.append(local @ worlds[parent] if parent >= 0 else local)

    name = bpy.path.display_name_from_filepath(path)
    obj = bpy.data.objects.new(name, bpy.data.armatures.new(name))
    obj.show_in_front = True
    helpers.link(context, obj)

    bpy.ops.object.mode_set(mode='EDIT')

    bones = []

    for index, entry in enumerate(entries):
        bone = obj.data.edit_bones.new(entry.get("name") or f"bone_{index}")
        bone.head = helpers.to_blender(worlds[index][3])
        bone.tail = bone.head + Vector((0.0, 0.0, MIN_LENGTH))
        parent = entry["fields"]["parent"]

        if parent >= 0:
            bone.parent = bones[parent]

        bones.append(bone)

    for bone in bones:
        place_tail(bone)

    names = [bone.name for bone in bones]

    bpy.ops.object.mode_set(mode='OBJECT')

    for index, entry in enumerate(entries):
        bone = obj.data.bones[names[index]]
        fields = entry["fields"]

        bone["bacta_index"] = index
        bone["bacta_rotation"] = [value for row in worlds[index].to_3x3() for value in row]
        bone["bacta_matrix"] = [float(value) for value in fields.get("matrix", helpers.IDENTITY)]
        bone["bacta_locator_offset"] = [float(value) for value in fields.get("locatorOffset", [0.0, 0.0, 0.0])]
        bone["bacta_flags"] = int(fields.get("flags", 0))
        bone["bacta_parent"] = int(fields["parent"])
        bone["bacta_bind"] = [float(value) for value in entry["bindMatrix"]]
        bone["bacta_inverse_bind"] = [float(value) for value in entry["inverseBindMatrix"]]
        bone["bacta_head"] = list(worlds[index][3][0:3])

    obj.data["bacta_override_bones"] = [int(value) for value in data.get("overrideBones", [])]

    return obj


def place_tail(bone):
    children = [child for child in bone.children if (child.head - bone.head).length > MIN_LENGTH]

    if len(children) == 1:
        bone.tail = children[0].head
        children[0].use_connect = True
        return

    if children:
        target = sum((child.head for child in children), Vector()) / len(children)
    elif bone.parent is not None:
        target = bone.head + (bone.head - bone.parent.head) * 0.5
    else:
        target = bone.head

    if (target - bone.head).length > MIN_LENGTH:
        bone.tail = target


def rotation_rows(world):
    return [(*world[row][0:3], 0.0) for row in range(3)]


def export_armature(obj, path, report):
    order = helpers.bone_order(obj.data.bones)

    if len(order) > helpers.BONE_LIMIT:
        raise helpers.BactaError(f"The armature has {len(order)} bones, the limit is {helpers.BONE_LIMIT}.")

    if any(bone.get("bacta_index", index) != index for index, bone in enumerate(order)):
        report({'WARNING'}, "The armature has been changed and manual bone reassignment may be required.")

    worlds = []
    changed = []
    entries = []

    for bone in order:
        parent = order.index(bone.parent) if bone.parent is not None else -1
        head = helpers.to_game(bone.head_local)

        if "bacta_rotation" in bone:
            rotation = Matrix((bone["bacta_rotation"][0:3], bone["bacta_rotation"][3:6], bone["bacta_rotation"][6:9]))
        elif parent >= 0:
            rotation = worlds[parent].to_3x3()
        else:
            rotation = Matrix.Identity(3)

        world = Matrix((
            (*rotation[0], 0.0),
            (*rotation[1], 0.0),
            (*rotation[2], 0.0),
            (*head, 1.0),
        ))

        moved = "bacta_head" not in bone or (Vector(head) - Vector(bone["bacta_head"])).length > MOVE_TOLERANCE
        original_parent = bone.parent.get("bacta_index", -2) if bone.parent is not None else -1
        dirty = moved or original_parent != bone.get("bacta_parent", -2) or (parent >= 0 and changed[parent])

        if dirty:
            bind = helpers.to_values(world @ worlds[parent].inverted() if parent >= 0 else world)
            inverse = helpers.to_values(world.inverted())
        else:
            world = Matrix((*rotation_rows(world), (*bone["bacta_head"], 1.0)))
            bind = list(bone["bacta_bind"])
            inverse = list(bone["bacta_inverse_bind"])

        worlds.append(world)
        changed.append(dirty)

        entries.append({
            "name": bone.name,
            "fields": {
                "matrix": list(bone.get("bacta_matrix", helpers.IDENTITY)),
                "locatorOffset": list(bone.get("bacta_locator_offset", [0.0, 0.0, 0.0])),
                "parent": parent,
                "flags": int(bone.get("bacta_flags", 0)),
            },
            "bindMatrix": bind,
            "inverseBindMatrix": inverse,
        })

    helpers.write(path, {
        "magic": helpers.ARMATURE_MAGIC,
        "version": helpers.VERSION,
        "bones": entries,
        "overrideBones": list(obj.data.get("bacta_override_bones", [])),
    })

    return len(entries)
