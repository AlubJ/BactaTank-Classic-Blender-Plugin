# Mesh import and export (.bmesh)
# blender script programming is horrible.

import os

import bpy

from . import bacta_helpers as helpers
from . import tristrip


# Import

def import_mesh(context, path, armature):
    source = helpers.read(path, helpers.MESH_MAGIC, "mesh")["mesh"]
    count = source["vertexCount"]
    data = {name: entry["data"] for name, entry in source["vertices"].items() if entry.get("used")}

    if "position" not in data:
        raise helpers.BactaError("The mesh has no positions.")

    indices = source["indices"]

    if source["primitiveType"] == helpers.STRIP:
        triangles = tristrip.triangulate([indices])
    else:
        triangles = [indices[start:start + 3] for start in range(0, len(indices) - 2, 3)]

    def values(name, index):
        width = helpers.ATTRIBUTES[name]
        return data[name][index * width:index * width + width]

    name = bpy.path.display_name_from_filepath(path)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([helpers.to_blender(values("position", index)) for index in range(count)], [], [triangle[::-1] for triangle in triangles])
    mesh.validate()

    obj = bpy.data.objects.new(name, mesh)
    helpers.link(context, obj)

    if hasattr(mesh, "shade_smooth"):
        mesh.shade_smooth()
    else:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))

    for layer in range(4):
        if f"uv{layer}" in data:
            uvs = mesh.uv_layers.new(name=f"uv{layer}")

            for loop in mesh.loops:
                u, v = values(f"uv{layer}", loop.vertex_index)
                uvs.data[loop.index].uv = (u, 1.0 - v)

    for layer in range(2):
        if f"color{layer}" in data:
            mesh.color_attributes.new(f"color{layer}", 'FLOAT_COLOR', 'POINT').data.foreach_set("color", data[f"color{layer}"])

    if "normal" in data:
        if hasattr(mesh, "use_auto_smooth"):
            mesh.use_auto_smooth = True

        mesh.normals_split_custom_set_from_vertices([helpers.to_blender(values("normal", index)).normalized() for index in range(count)])

    import_weights(obj, source, data, armature)

    for index, deltas in enumerate(source.get("shapes", [])):
        if index == 0:
            obj.shape_key_add(name="Basis", from_mix=False)

        key = obj.shape_key_add(name=f"Key {index + 1}", from_mix=False)
        key.value = 0.0

        for vertex in range(count if deltas else 0):
            key.data[vertex].co += helpers.to_blender(deltas[vertex * 3:vertex * 3 + 3])

    if armature is not None:
        obj.parent = armature
        obj.modifiers.new("Armature", 'ARMATURE').object = armature

    return obj


def import_weights(obj, source, data, armature):
    palette = source["bones"]
    order = list(helpers.bone_lookup(armature))

    for vertex in range(source["vertexCount"]):
        if "blendIndices" in data:
            slots = data["blendIndices"][vertex * 4:vertex * 4 + 3]
            x, y = data["blendWeights"][vertex * 4:vertex * 4 + 2] if "blendWeights" in data else (1.0, 0.0)
            weights = (x, y, 1.0 - x - y)
        else:
            slots, weights = (0,), (1.0,)

        for slot, weight in zip(slots, weights):
            bone = palette[int(slot)]

            if weight <= 1e-6 or bone == helpers.UNUSED_BONE:
                continue

            name = order[bone] if bone < len(order) else f"bone_{bone}"
            group = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
            group.add([vertex], weight, 'ADD')


# Export

def export_meshes(objects, path, use_tangents, report):
    folder = os.path.dirname(path)
    exports = [(obj, collect(obj, use_tangents, report)) for obj in objects]
    exports = [(obj, meshes) for obj, meshes in exports if meshes]
    single = len(exports) == 1 and len(exports[0][1]) == 1
    used = set()
    count = 0

    for obj, meshes in exports:
        for index, mesh in enumerate(meshes):
            if single:
                name = os.path.splitext(os.path.basename(path))[0]
            else:
                name = unique_name(bpy.path.clean_name(obj.name) if len(meshes) == 1 else f"{bpy.path.clean_name(obj.name)}_{index}", used)

            mesh["name"] = name
            helpers.write(os.path.join(folder, f"{name}.bmesh"), {"magic": helpers.MESH_MAGIC, "version": helpers.VERSION, "mesh": mesh})
            count += 1

    return count

def unique_name(name, used):
    result = name
    index = 1

    while result.lower() in used:
        result = f"{name}_{index}"
        index += 1

    used.add(result.lower())
    return result

def collect(obj, use_tangents, report):
    mesh = obj.data
    armature = obj.find_armature()
    space = armature.matrix_world.inverted() @ obj.matrix_world if armature is not None else obj.matrix_world
    rotation = space.to_3x3()
    normal_space = rotation.inverted_safe().transposed()

    uvs = list(mesh.uv_layers)[:4]
    colors = list(mesh.color_attributes)[:2]
    tangents = use_tangents and len(uvs) > 0

    if tangents:
        try:
            mesh.calc_tangents(uvmap=uvs[0].name)
        except RuntimeError:
            report({'WARNING'}, f"{obj.name}: tangents could not be exported.")
            tangents = False

    if not tangents and hasattr(mesh, "calc_normals_split"):
        mesh.calc_normals_split()

    lookup = helpers.bone_lookup(armature)
    group_bones = {group.index: helpers.bone_from_group(group.name, lookup) for group in obj.vertex_groups}
    influences = []

    for vertex in mesh.vertices:
        weights = [(group_bones[element.group], element.weight) for element in vertex.groups if group_bones[element.group] is not None and element.weight > 0.0]
        weights = sorted(weights, key=lambda entry: -entry[1])[:3]
        total = sum(weight for _, weight in weights)
        influences.append([(bone, weight / total) for bone, weight in weights])

    vertices = []
    lookup = {}
    triangles = []

    mesh.calc_loop_triangles()

    for triangle in mesh.loop_triangles:
        corners = []

        for loop_index in triangle.loops:
            loop = mesh.loops[loop_index]
            vertex = loop.vertex_index
            values = {
                "position": helpers.to_game(space @ mesh.vertices[vertex].co),
                "normal": helpers.to_game((normal_space @ loop.normal).normalized()) + [0.0],
            }

            if tangents:
                values["tangent"] = helpers.to_game((rotation @ loop.tangent).normalized()) + [0.0]
                values["binormal"] = helpers.to_game(-(rotation @ loop.bitangent).normalized()) + [0.0]

            for layer, uv in enumerate(uvs):
                u, v = uv.data[loop_index].uv
                values[f"uv{layer}"] = [u, 1.0 - v]

            for layer, color in enumerate(colors):
                values[f"color{layer}"] = list(color.data[loop_index if color.domain == 'CORNER' else vertex].color)

            key = (vertex,) + tuple(round(value, 6) for entry in values.values() for value in entry)

            if key not in lookup:
                lookup[key] = len(vertices)
                vertices.append((vertex, values))

            corners.append(lookup[key])

        if len(set(corners)) == 3:
            triangles.append(tuple(corners[::-1]))

    if hasattr(mesh, "free_tangents"):
        mesh.free_tangents()

    if not triangles:
        report({'WARNING'}, f"{obj.name} has no faces.")
        return []

    shapes = []

    if mesh.shape_keys is not None:
        basis = mesh.shape_keys.reference_key

        for key in mesh.shape_keys.key_blocks:
            if key != basis:
                shapes.append([rotation @ (point.co - base.co) for point, base in zip(key.data, basis.data)])

    def bones_of(triangle):
        return sorted({bone for corner in triangle for bone, _ in influences[vertices[corner][0]]})

    trimmed = 0

    for triangle in triangles:
        while len(bones_of(triangle)) > helpers.PALETTE_SIZE:
            vertex = min((vertices[corner][0] for corner in triangle if len(influences[vertices[corner][0]]) > 1), key=lambda vertex: influences[vertex][-1][1])
            kept = influences[vertex][:-1]
            total = sum(weight for _, weight in kept)
            influences[vertex] = [(bone, weight / total) for bone, weight in kept]
            trimmed += 1

    if trimmed:
        report({'WARNING'}, f"{obj.name}: {trimmed} weak weights have been removed, every triangle fits in {helpers.PALETTE_SIZE} bones.")

    all_bones = sorted({bone for triangle in triangles for bone in bones_of(triangle)})

    if len(all_bones) <= helpers.PALETTE_SIZE and len(vertices) <= helpers.VERTEX_LIMIT:
        return [build(triangles, all_bones, vertices, influences, shapes)]

    meshes = []
    chunk = []
    bones = set()
    used = set()

    for triangle in sorted(triangles, key=bones_of):
        new_bones = bones | set(bones_of(triangle))
        new_used = used | set(triangle)

        if chunk and (len(new_bones) > helpers.PALETTE_SIZE or len(new_used) > helpers.VERTEX_LIMIT):
            meshes.append(build(chunk, sorted(bones), vertices, influences, shapes))
            chunk, new_bones, new_used = [], set(bones_of(triangle)), set(triangle)

        chunk.append(triangle)
        bones, used = new_bones, new_used

    if chunk:
        meshes.append(build(chunk, sorted(bones), vertices, influences, shapes))

    if len(meshes) > 1:
        report({'INFO'}, f"{obj.name} has been split into {len(meshes)} meshes.")

    return meshes


def build(triangles, bones, vertices, influences, shapes):
    order = list(dict.fromkeys(corner for triangle in triangles for corner in triangle))
    remap = {corner: index for index, corner in enumerate(order)}
    strip = tristrip.stripify([[remap[corner] for corner in triangle] for triangle in triangles], stitchstrips=True)[0]

    names = vertices[order[0]][1].keys()
    data = {name: [value for corner in order for value in vertices[corner][1][name]] for name in names}

    if bones:
        slots = {bone: slot for slot, bone in enumerate(bones)}
        data["blendWeights"] = []
        data["blendIndices"] = []

        for corner in order:
            entry = influences[vertices[corner][0]] or [(bones[0], 1.0)]
            weights = [weight for _, weight in entry] + [0.0] * (3 - len(entry))
            indices = [slots[bone] for bone, _ in entry] + [slots[entry[0][0]]] * (3 - len(entry))
            data["blendWeights"] += weights + [0.0]
            data["blendIndices"] += indices + [helpers.UNUSED_BONE]

    shape_data = []

    for deltas in shapes:
        values = [value for corner in order for value in helpers.to_game(deltas[vertices[corner][0]])]
        shape_data.append(values if any(abs(value) > 1e-7 for value in values) else [])

    return {
        "name": "",
        "primitiveType": helpers.STRIP,
        "vertexCount": len(order),
        "indexCount": len(strip),
        "vertices": {name: {"used": name in data, "data": data.get(name, [])} for name in helpers.ATTRIBUTES},
        "indices": list(strip),
        "bones": bones + [helpers.UNUSED_BONE] * (helpers.PALETTE_SIZE - len(bones)),
        "shapes": shape_data,
    }
