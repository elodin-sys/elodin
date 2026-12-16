"""Run with Unreal's Python commandlet. Only the cooked material ships with the game."""

import unreal as ue

# UV0 is body X/Y in metres. UV1 is height in metres and part index. Paint is
# continuous over the body, independent of the package mesh's triangulation.
paint = """
float x = Plan.x, y = abs(Plan.y), z = Detail.x;
int part = (int)round(Detail.y);
float4 pearl = float4(0.67,0.70,0.73,0.29);
float4 ink = float4(0.012,0.024,0.048,0.29);
float4 red = float4(0.68,0.028,0.008,0.27);
float4 gold = float4(1.0,0.38,0.024,0.23);
float4 coat = pearl;
if (part == 0) {
    float chine = z - 0.035*x + 0.036*sin(3*x);
    if (chine < -0.045) coat = ink;
    if (abs(chine + 0.02) < 0.023 || x > 1.17) coat = red;
    if (abs(chine + 0.052) < 0.004) coat = gold;
    // Brushed tail pipe, two retaining bands, and a dark inner lip.
    if (x < -1.19) {
        coat = float4(0.047,0.055,0.062,0.28);
        if (abs(x+1.216)<0.009 || abs(x+1.321)<0.006)
            coat = float4(0.28,0.29,0.30,0.22);
        if (x < -1.34) coat = float4(0.003,0.004,0.006,0.53);
    }
    if (abs(x+0.59)<0.003 || abs(x-1.02)<0.003) coat.rgb *= 0.56;
    // A smoked, framed canopy painted on the original forebody.
    float glass = pow(abs((x-0.59)/0.43),2) + pow(y/0.15,2) + max(0,0.135-z)*9;
    if (glass < 1.03 && z > 0.068)
        coat = (glass > 0.92 || abs(x - 0.42) < 0.012) ? ink : float4(0.013,0.045,0.077,0.095);
} else {
    float s = part == 1 ? (y + x * 0.40) : part == 2 ? (y + (x+1.0)*0.5)*1.60 : (z+(x+1.0)*0.20)*2.4;
    if (s > 0.52) coat = ink;
    if (s > 0.57) coat = red;
    if (s > 0.74) coat = pearl;
    if (s > 0.78) coat = ink;
    if (s > 0.93) coat = gold;
    if (s > 0.96) coat = red;
    // Hinge lines follow the swept trailing edges of the original model.
    float hinge = part == 1 ? x + 0.216 + y*0.046 :
                  part == 2 ? x + 1.18 + y*0.09 : x + 1.214 + z*0.13;
    float edge = max(fwidth(hinge),0.0005);
    coat.rgb *= 0.43 + 0.57*smoothstep(0.001,0.0025+edge,abs(hinge));
    if (part == 1) {
        float leading = 0.2944 - 0.221*y - x;
        if (leading < 0.019) coat.rgb *= 0.54;
        // Matching concentric wing badges with a white centre line.
        float2 uv = float2(x+0.062, y-0.355);
        float r = length(uv);
        if (r < 0.095) coat = ink;
        if (r < 0.083 && r > 0.074) coat = pearl;
        if (r < 0.053) coat = red;
        if (abs(uv.x) < 0.006 && abs(uv.y) < 0.065) coat = pearl;
    }
}
return coat;
"""

lib = ue.MaterialEditingLibrary
if ue.EditorAssetLibrary.does_asset_exist("/Game/Flight/M_BDX"):
    asset = ue.load_asset("/Game/Flight/M_BDX")
    lib.delete_all_material_expressions(asset)
else:
    asset = ue.AssetToolsHelpers.get_asset_tools().create_asset(
        "M_BDX", "/Game/Flight", ue.Material, ue.MaterialFactoryNew()
    )
asset.set_editor_property("two_sided", True)


def node(kind, x, y):
    return lib.create_material_expression(asset, kind, x, y)


shader = node(ue.MaterialExpressionCustom, -530, 0)
inputs = []
for name in ("Plan", "Detail"):
    pin = ue.CustomInput()
    pin.set_editor_property("input_name", name)
    inputs.append(pin)
shader.set_editor_property("inputs", inputs)
shader.set_editor_property("code", paint)
shader.set_editor_property("output_type", ue.CustomMaterialOutputType.CMOT_FLOAT4)
for index, name in enumerate(("Plan", "Detail")):
    uv = node(ue.MaterialExpressionTextureCoordinate, -830, 160 * index)
    uv.set_editor_property("coordinate_index", index)
    assert lib.connect_material_expressions(uv, "", shader, name)
for alpha, prop in enumerate((ue.MaterialProperty.MP_BASE_COLOR, ue.MaterialProperty.MP_ROUGHNESS)):
    mask = node(ue.MaterialExpressionComponentMask, -250, alpha * 200)
    for key in "rgba":
        mask.set_editor_property(key, (key == "a") == bool(alpha))
    assert lib.connect_material_expressions(shader, "", mask, "")
    assert lib.connect_material_property(mask, "", prop)
metal = node(ue.MaterialExpressionConstant, -225, 410)
metal.set_editor_property("r", 0.26)
assert lib.connect_material_property(metal, "", ue.MaterialProperty.MP_METALLIC)
# The cooker compiles the saved graph for the target RHI.
assert ue.EditorAssetLibrary.save_loaded_asset(asset, False)
