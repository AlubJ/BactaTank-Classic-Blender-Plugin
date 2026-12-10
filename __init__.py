bl_info = {
    "name": "BactaTank Classic",
    "author": "Alub",
    "version": (2027, 0, 0),
    "blender": (4, 0, 0),
    "location": "File > Import/Export",
    "description": "BactaTank Classic",
    "support": 'COMMUNITY',
    "category": "Import-Export",
}

if "bpy" in locals():
    import importlib
    importlib.reload(bacta_helpers)
    importlib.reload(bacta_armature)
    importlib.reload(bacta_mesh)

import os

import bpy
from bpy.props import BoolProperty, CollectionProperty, StringProperty
from bpy.types import Operator, OperatorFileListElement
from bpy_extras.io_utils import ExportHelper, ImportHelper

from . import bacta_helpers
from . import bacta_armature
from . import bacta_mesh


class BactaOperator:
    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        try:
            message = self.run(context)
        except bacta_helpers.BactaError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}

        self.report({'INFO'}, message)
        return {'FINISHED'}


class IMPORT_OT_bacta_armature(BactaOperator, Operator, ImportHelper):
    """Import a BactaTank Classic armature"""
    bl_idname = "import_armature.barm"
    bl_label = "Import BactaTank Armature"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".barm"
    filter_glob: StringProperty(default="*.barm", options={'HIDDEN'})

    def run(self, context):
        obj = bacta_armature.import_armature(context, self.filepath)
        return f"Imported {len(obj.data.bones)} bones."


class IMPORT_OT_bacta_mesh(BactaOperator, Operator, ImportHelper):
    """Import BactaTank Classic meshes"""
    bl_idname = "import_mesh.bmesh"
    bl_label = "Import BactaTank Mesh"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".bmesh"
    filter_glob: StringProperty(default="*.bmesh", options={'HIDDEN'})
    files: CollectionProperty(type=OperatorFileListElement, options={'HIDDEN', 'SKIP_SAVE'})
    directory: StringProperty(subtype='DIR_PATH', options={'HIDDEN', 'SKIP_SAVE'})

    def run(self, context):
        armature = bacta_helpers.find_armature(context)
        paths = [os.path.join(self.directory, file.name) for file in self.files if file.name] or [self.filepath]
        imported = []

        for path in paths:
            try:
                imported.append(bacta_mesh.import_mesh(context, path, armature))
            except bacta_helpers.BactaError as error:
                self.report({'WARNING'}, f"{os.path.basename(path)}: {error}")

        for obj in imported:
            obj.select_set(True)

        return f"Imported {len(imported)} of {len(paths)} meshes."


class EXPORT_OT_bacta_armature(BactaOperator, Operator, ExportHelper):
    """Export the selected armature for BactaTank Classic"""
    bl_idname = "export_armature.barm"
    bl_label = "Export BactaTank Armature"

    filename_ext = ".barm"
    filter_glob: StringProperty(default="*.barm", options={'HIDDEN'})

    @classmethod
    def poll(cls, context):
        return bacta_helpers.find_armature(context) is not None

    def run(self, context):
        count = bacta_armature.export_armature(bacta_helpers.find_armature(context), self.filepath, self.report)
        return f"Exported {count} bones."


class EXPORT_OT_bacta_mesh(BactaOperator, Operator, ExportHelper):
    """Export meshes for BactaTank Classic"""
    bl_idname = "export_mesh.bmesh"
    bl_label = "Export BactaTank Mesh"

    filename_ext = ".bmesh"
    filter_glob: StringProperty(default="*.bmesh", options={'HIDDEN'})

    selected_only: BoolProperty(name="Selected Only", description="Only export selected objects", default=True)
    use_tangents: BoolProperty(name="Tangents", description="Write tangents and binormals", default=True)

    def run(self, context):
        source = context.selected_objects if self.selected_only else context.visible_objects
        objects = [obj for obj in source if obj.type == 'MESH']

        if not objects:
            raise bacta_helpers.BactaError("There are no meshes to export.")

        count = bacta_mesh.export_meshes(objects, self.filepath, self.use_tangents, self.report)
        return f"Exported {count} mesh files."


class TOPBAR_MT_bacta_import(bpy.types.Menu):
    bl_idname = "TOPBAR_MT_bacta_import"
    bl_label = "BactaTank Classic"

    def draw(self, context):
        self.layout.operator(IMPORT_OT_bacta_mesh.bl_idname, text="Mesh (.bmesh)")
        self.layout.operator(IMPORT_OT_bacta_armature.bl_idname, text="Armature (.barm)")


class TOPBAR_MT_bacta_export(bpy.types.Menu):
    bl_idname = "TOPBAR_MT_bacta_export"
    bl_label = "BactaTank Classic"

    def draw(self, context):
        self.layout.operator(EXPORT_OT_bacta_mesh.bl_idname, text="Mesh (.bmesh)")
        self.layout.operator(EXPORT_OT_bacta_armature.bl_idname, text="Armature (.barm)")


classes = (
    IMPORT_OT_bacta_armature,
    IMPORT_OT_bacta_mesh,
    EXPORT_OT_bacta_armature,
    EXPORT_OT_bacta_mesh,
    TOPBAR_MT_bacta_import,
    TOPBAR_MT_bacta_export,
)


def menu_import(self, context):
    self.layout.menu(TOPBAR_MT_bacta_import.bl_idname)


def menu_export(self, context):
    self.layout.menu(TOPBAR_MT_bacta_export.bl_idname)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)

    bpy.types.TOPBAR_MT_file_import.append(menu_import)
    bpy.types.TOPBAR_MT_file_export.append(menu_export)


def unregister():
    bpy.types.TOPBAR_MT_file_export.remove(menu_export)
    bpy.types.TOPBAR_MT_file_import.remove(menu_import)

    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
