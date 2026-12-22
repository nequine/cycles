/* SPDX-FileCopyrightText: 2022 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "hydra/material.h"
#include "hydra/node_util.h"
#include "hydra/session.h"
#include "hydra/util.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

#include <pxr/base/tf/getenv.h>
#include <pxr/imaging/hd/material.h>
#include <pxr/imaging/hd/materialConnectionSchema.h>
#include <pxr/imaging/hd/materialNetworkSchema.h>
#include <pxr/imaging/hd/materialNodeParameterSchema.h>
#include <pxr/imaging/hd/materialNodeSchema.h>
#include <pxr/imaging/hd/materialSchema.h>
#include <pxr/imaging/hd/sceneDelegate.h>
#include <pxr/usd/sdf/assetPath.h>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <unordered_set>
#include <vector>

HDCYCLES_NAMESPACE_OPEN_SCOPE

/* Atelier patch 0050: expand <UDIM> asset paths into ImageTextureNode::tiles.
 * Cycles' ImageManager::add_image(filename, params, tiles) natively replaces
 * "<UDIM>" with "%04d" for each tile id in `tiles`, but only when `tiles` is
 * non-empty; otherwise it passes the literal "<UDIM>" path to OIIO and fails.
 * Scan the parent directory for matching 4-digit tile files (>= 1001) and
 * populate `tiles` in sorted order. */
static void PopulateUdimTiles(ImageTextureNode *imageNode)
{
  if (!imageNode) {
    return;
  }
  const std::string path = imageNode->get_filename().string();
  const size_t udimPos = path.find("<UDIM>");
  if (udimPos == std::string::npos) {
    if (!imageNode->get_tiles().empty()) {
      array<int> empty;
      imageNode->set_tiles(empty);
    }
    return;
  }

  const std::filesystem::path fsPath(path);
  const std::filesystem::path parent = fsPath.parent_path();
  const std::string base = fsPath.filename().string();
  const size_t basePos = base.find("<UDIM>");
  if (basePos == std::string::npos) {
    return;
  }

  const std::string prefix = base.substr(0, basePos);
  const std::string suffix = base.substr(basePos + 6);
  const size_t expectedLen = prefix.size() + 4 + suffix.size();

  std::vector<int> found;
  std::error_code ec;
  const std::filesystem::path scanDir = parent.empty() ? std::filesystem::path(".") : parent;
  for (std::filesystem::directory_iterator it(scanDir, ec);
       !ec && it != std::filesystem::directory_iterator();
       it.increment(ec))
  {
    const std::string name = it->path().filename().string();
    if (name.size() != expectedLen) {
      continue;
    }
    if (name.compare(0, prefix.size(), prefix) != 0 ||
        name.compare(prefix.size() + 4, suffix.size(), suffix) != 0)
    {
      continue;
    }
    const unsigned char d0 = static_cast<unsigned char>(name[prefix.size()]);
    const unsigned char d1 = static_cast<unsigned char>(name[prefix.size() + 1]);
    const unsigned char d2 = static_cast<unsigned char>(name[prefix.size() + 2]);
    const unsigned char d3 = static_cast<unsigned char>(name[prefix.size() + 3]);
    if (!std::isdigit(d0) || !std::isdigit(d1) || !std::isdigit(d2) || !std::isdigit(d3)) {
      continue;
    }
    const int tile = (d0 - '0') * 1000 + (d1 - '0') * 100 + (d2 - '0') * 10 + (d3 - '0');
    if (tile >= 1001) {
      found.push_back(tile);
    }
  }

  std::sort(found.begin(), found.end());
  found.erase(std::unique(found.begin(), found.end()), found.end());

  array<int> tiles;
  tiles.resize(found.size());
  for (size_t i = 0; i < found.size(); ++i) {
    tiles[i] = found[i];
  }
  imageNode->set_tiles(tiles);
}

static bool ExtractVec4f(const VtValue &value, GfVec4f &out)
{
  if (value.IsHolding<GfVec4f>()) {
    out = value.UncheckedGet<GfVec4f>();
    return true;
  }
  if (value.IsHolding<GfVec4d>()) {
    const GfVec4d v = value.UncheckedGet<GfVec4d>();
    out = GfVec4f(static_cast<float>(v[0]),
                  static_cast<float>(v[1]),
                  static_cast<float>(v[2]),
                  static_cast<float>(v[3]));
    return true;
  }
  if (value.IsHolding<GfVec3f>()) {
    const GfVec3f v = value.UncheckedGet<GfVec3f>();
    out = GfVec4f(v[0], v[1], v[2], 1.0f);
    return true;
  }
  if (value.IsHolding<GfVec3d>()) {
    const GfVec3d v = value.UncheckedGet<GfVec3d>();
    out = GfVec4f(static_cast<float>(v[0]),
                  static_cast<float>(v[1]),
                  static_cast<float>(v[2]),
                  1.0f);
    return true;
  }
  if (value.IsHolding<float>()) {
    const float s = value.UncheckedGet<float>();
    out = GfVec4f(s, s, s, s);
    return true;
  }
  if (value.IsHolding<double>()) {
    const float s = static_cast<float>(value.UncheckedGet<double>());
    out = GfVec4f(s, s, s, s);
    return true;
  }
  return false;
}

static bool ExtractFloat(const VtValue &value, float &out)
{
  if (value.IsHolding<float>()) {
    out = value.UncheckedGet<float>();
    return true;
  }
  if (value.IsHolding<double>()) {
    out = static_cast<float>(value.UncheckedGet<double>());
    return true;
  }
  if (value.IsHolding<int>()) {
    out = static_cast<float>(value.UncheckedGet<int>());
    return true;
  }
  return false;
}

/* Normalize a material network node name to a full SdfPath. The schema may
 * provide a full path, a bare identifier, or a path relative to the material
 * for a node inside a node graph. */
static SdfPath MaterialNodeNameToSdfPath(const TfToken &nodeName)
{
  const std::string &s = nodeName.GetString();
  if (!SdfPath::IsValidPathString(s)) {
    return SdfPath::EmptyPath();
  }
  return SdfPath(s).MakeAbsolutePath(SdfPath::AbsoluteRootPath());
}

/* USD property names cannot contain '.', so replace '.' with '_'. */
std::string SanitizeName(const std::string &name)
{
  std::string sanitized = name;
  std::replace(sanitized.begin(), sanitized.end(), '.', '_');
  return sanitized;
}

// clang-format off
TF_DEFINE_PRIVATE_TOKENS(CyclesMaterialTokens,
    (cycles)
    ((cyclesSurface, "cycles:surface"))
    ((cyclesDisplacement, "cycles:displacement"))
    ((cyclesVolume, "cycles:volume"))
    (UsdPreviewSurface)
    (UsdUVTexture)
    (UsdPrimvarReader_float)
    (UsdPrimvarReader_float2)
    (UsdPrimvarReader_float3)
    (UsdPrimvarReader_float4)
    (UsdPrimvarReader_int)
    (UsdTransform2d)
    (a)
    (in)
    (rotation)
    (scale)
    (bias)
    (translation)
    (displacement)
    (occlusion)
    (fallback)
    (opacityThreshold)
    (useSpecularWorkflow)
    (rgb)
    (r)
    (g)
    (b)
    (result)
    (st)
    (wrapS)
    (wrapT)
    (periodic)
);
// clang-format on

/* Simple class to handle remapping of USDPreviewSurface nodes and parameters to Cycles
 * equivalents. */
class UsdToCyclesMapping {
  using ParamMap = std::unordered_map<TfToken, ustring, TfToken::HashFunctor>;

 public:
  UsdToCyclesMapping(const char *nodeType, ParamMap paramMap)
      : _nodeType(nodeType), _paramMap(std::move(paramMap))
  {
  }

  ustring nodeType() const
  {
    return _nodeType;
  }

  bool hasParameterMapping(const TfToken &name) const
  {
    return _paramMap.find(name) != _paramMap.end();
  }

  virtual std::string parameterName(const TfToken &name,
                                    const ShaderInput *inputConnection,
                                    VtValue * /*value*/ = nullptr) const
  {
    /* UsdNode.name -> Node.input. These all follow a simple pattern that we can just
     * remap based on the name or 'Node.input' type. */
    if (inputConnection) {
      if (name == CyclesMaterialTokens->a) {
        return "alpha";
      }
      if (name == CyclesMaterialTokens->rgb) {
        return "color";
      }
      /* TODO: Is there a better mapping than 'color'? */
      if (name == CyclesMaterialTokens->r || name == CyclesMaterialTokens->g ||
          name == CyclesMaterialTokens->b)
      {
        return "color";
      }

      if (name == CyclesMaterialTokens->result) {
        switch (inputConnection->socket_type.type) {
          case SocketType::BOOLEAN:
          case SocketType::FLOAT:
          case SocketType::INT:
          case SocketType::UINT:
            return "alpha";
          case SocketType::COLOR:
          case SocketType::VECTOR:
          case SocketType::POINT:
          case SocketType::NORMAL:
          default:
            return "color";
        }
      }
    }

    /* Simple mapping case */
    const auto it = _paramMap.find(name);
    return it != _paramMap.end() ? it->second.string() : name.GetString();
  }

  /* Socket defaults applied when a node is created with this mapping,
   * before UpdateParameters (authored parameters still win). */
  virtual void applySocketDefaults(ShaderNode * /*node*/) const {}

 private:
  const ustring _nodeType;
  ParamMap _paramMap;
};

class UsdToCyclesTexture : public UsdToCyclesMapping {
 public:
  using UsdToCyclesMapping::UsdToCyclesMapping;

  std::string parameterName(const TfToken &name,
                            const ShaderInput *inputConnection,
                            VtValue *value) const override
  {
    if (value) {
      /* Remap UsdUVTexture.wrapS and UsdUVTexture.wrapT to cycles_image_texture.extension. */
      if (name == CyclesMaterialTokens->wrapS || name == CyclesMaterialTokens->wrapT) {
        const std::string valueString = VtValue::Cast<std::string>(*value).Get<std::string>();

        /* A value of 'repeat' in USD is equivalent to 'periodic' in Cycles. */
        if (valueString == "repeat") {
          *value = VtValue(CyclesMaterialTokens->periodic);
        }

        return "extension";
      }
    }

    return UsdToCyclesMapping::parameterName(name, inputConnection, value);
  }
};

/* UsdTransform2d (UsdShade standard shader): transforms 2D coordinates.
 * The USD contract (pxr/usd/plugin/usdShaders/shaders/shaderDefs.usda) is
 * result = in * scale * rotate + translation, rotation counter-clockwise in
 * degrees. Cycles' mapping node computes exactly that when its Type enum
 * is left at the default "point": svm_mapping(POINT) is
 * transform_direction(R, vector * scale) + location, and a pure-z Euler
 * is the standard CCW rotation. The value shapes differ though - USD
 * authors float2 (float for rotation), the mapping node wants float3
 * radians - so the parameter values are converted here.
 */
class UsdToCyclesTransform2d : public UsdToCyclesMapping {
 public:
  using UsdToCyclesMapping::UsdToCyclesMapping;

  std::string parameterName(const TfToken &name,
                            const ShaderInput *inputConnection,
                            VtValue *value) const override
  {
    if (name == CyclesMaterialTokens->in) {
      if (value) {
        const GfVec2f in = GetValue<GfVec2f>(*value);
        *value = VtValue(GfVec3f(in[0], in[1], 0.0f));
      }
      return "Vector";
    }
    if (name == CyclesMaterialTokens->rotation) {
      if (value) {
        const float degrees = GetValue<float>(*value);
        *value = VtValue(GfVec3f(0.0f, 0.0f, degrees * M_PI_F / 180.0f));
      }
      return "Rotation";
    }
    if (name == CyclesMaterialTokens->scale) {
      if (value) {
        const GfVec2f scale = GetValue<GfVec2f>(*value);
        /* z = 1 keeps the matrix well-conditioned; the z row of the
         * coordinate is 0 throughout, so it never affects the result. */
        *value = VtValue(GfVec3f(scale[0], scale[1], 1.0f));
      }
      return "Scale";
    }
    if (name == CyclesMaterialTokens->translation) {
      if (value) {
        const GfVec2f translation = GetValue<GfVec2f>(*value);
        *value = VtValue(GfVec3f(translation[0], translation[1], 0.0f));
      }
      return "Location";
    }
    if (name == CyclesMaterialTokens->result) {
      /* The mapping node's only output; the base class would pick "color"
       * from the destination socket type, which does not exist here. */
      return "Vector";
    }

    return UsdToCyclesMapping::parameterName(name, inputConnection, value);
  }

 private:
  /* Authored values arrive as the schema's declared types (float, float2);
   * accept the double-typed variants usda files can carry as well. */
  template<typename T>
  static T GetValue(const VtValue &value)
  {
    if (value.IsHolding<T>()) {
      return value.UncheckedGet<T>();
    }
    const VtValue cast = VtValue::Cast<T>(value);
    if (cast.IsHolding<T>()) {
      return cast.UncheckedGet<T>();
    }
    TF_WARN("UsdTransform2d: could not convert parameter value to %s",
            TfType::Find<T>().GetTypeName().c_str());
    return T();
  }
};

/* UsdPreviewSurface emissiveColor is a full-strength emission — the USD
 * schema has no weight input. Cycles' principled BSDF splits emission into
 * an "Emission Color" and an "Emission Strength" socket and the strength
 * defaults to 0, so the color alone would never emit. */
class UsdPreviewSurfaceMapping : public UsdToCyclesMapping {
 public:
  using UsdToCyclesMapping::UsdToCyclesMapping;

  void applySocketDefaults(ShaderNode *node) const override
  {
    /* ShaderIO::name() is the socket's ui_name ("Emission Strength"), the
     * same convention PrincipledBsdfNode's own code uses. Cycles' emission
     * color socket defaults to white, so the strength default must come
     * with the USD default (black) or every UsdPreviewSurface without an
     * authored emissiveColor would glow. */
    if (ShaderInput *strength = node->input("Emission Strength")) {
      strength->set(1.0f);
    }
    if (ShaderInput *color = node->input("Emission Color")) {
      color->set(zero_float3());
    }
  }
};

namespace {

class UsdToCycles {
  const UsdPreviewSurfaceMapping UsdPreviewSurface = {
      "principled_bsdf",
      {
          {TfToken("diffuseColor"), ustring("base_color")},
          {TfToken("emissiveColor"), ustring("emission_color")},
          {TfToken("specularColor"), ustring("specular_tint")},
          {TfToken("clearcoat"), ustring("coat_weight")},
          {TfToken("clearcoatRoughness"), ustring("coat_roughness")},
          {TfToken("opacity"), ustring("alpha")},
          /* opacityThreshold, useSpecularWorkflow, occlusion: handled in UpdateParameters/UpdateConnections */
          /* displacement: synthesized as DisplacementNode in UpdateParameters/UpdateConnections/BuildShaderGraph */
      }};
  const UsdToCyclesTexture UsdUVTexture = {
      "image_texture",
      {
          {CyclesMaterialTokens->st, ustring("vector")},
          {CyclesMaterialTokens->wrapS, ustring("extension")},
          {CyclesMaterialTokens->wrapT, ustring("extension")},
          {TfToken("file"), ustring("filename")},
          {TfToken("sourceColorSpace"), ustring("colorspace")},
      }};
  const UsdToCyclesMapping UsdPrimvarReader = {"attribute",
                                               {{TfToken("varname"), ustring("attribute")}}};
  /* UsdTransform2d maps to Cycles' mapping node; the value conversions
   * (degrees to radians, float2 to float3) live in the class. */
  const UsdToCyclesTransform2d UsdTransform2d = {"mapping", {}};
  /* MaterialX standard_surface (USD info:id ND_standard_surface_surfaceshader,
   * node definition from MaterialX pbrlib, version 1.0.x). Cycles' principled
   * BSDF is a standard_surface derivative, so most inputs map one-to-one.
   * Unmapped inputs (e.g. 'base' weight multiplier, 'opacity' which is a
   * color3 in MaterialX but a float 'alpha' socket in Cycles, transmission
   * volume parameters) are ignored by the parameter mapping fallback. */
  const UsdToCyclesMapping MaterialXStandardSurface = {
      "principled_bsdf",
      {
          {TfToken("base_color"), ustring("base_color")},
          {TfToken("metalness"), ustring("metallic")},
          {TfToken("specular_roughness"), ustring("roughness")},
          {TfToken("diffuse_roughness"), ustring("diffuse_roughness")},
          {TfToken("specular"), ustring("specular_ior_level")},
          {TfToken("specular_color"), ustring("specular_tint")},
          {TfToken("specular_IOR"), ustring("ior")},
          {TfToken("specular_anisotropy"), ustring("anisotropic")},
          {TfToken("specular_rotation"), ustring("anisotropic_rotation")},
          {TfToken("transmission"), ustring("transmission_weight")},
          {TfToken("subsurface"), ustring("subsurface_weight")},
          {TfToken("subsurface_radius"), ustring("subsurface_radius")},
          {TfToken("subsurface_scale"), ustring("subsurface_scale")},
          {TfToken("subsurface_anisotropy"), ustring("subsurface_anisotropy")},
          {TfToken("sheen"), ustring("sheen_weight")},
          {TfToken("sheen_color"), ustring("sheen_tint")},
          {TfToken("sheen_roughness"), ustring("sheen_roughness")},
          {TfToken("coat"), ustring("coat_weight")},
          {TfToken("coat_color"), ustring("coat_tint")},
          {TfToken("coat_roughness"), ustring("coat_roughness")},
          {TfToken("coat_IOR"), ustring("coat_ior")},
          {TfToken("coat_normal"), ustring("coat_normal")},
          {TfToken("thin_film_thickness"), ustring("thin_film_thickness")},
          {TfToken("thin_film_IOR"), ustring("thin_film_ior")},
          {TfToken("emission"), ustring("emission_strength")},
          {TfToken("emission_color"), ustring("emission_color")},
          {TfToken("normal"), ustring("normal")},
          {TfToken("tangent"), ustring("tangent")},
      }};

 public:
  const UsdToCyclesMapping *findUsd(const TfToken &usdNodeType)
  {
    if (usdNodeType == CyclesMaterialTokens->UsdPreviewSurface) {
      return &UsdPreviewSurface;
    }
    if (usdNodeType == CyclesMaterialTokens->UsdUVTexture) {
      return &UsdUVTexture;
    }
    if (usdNodeType == CyclesMaterialTokens->UsdPrimvarReader_float ||
        usdNodeType == CyclesMaterialTokens->UsdPrimvarReader_float2 ||
        usdNodeType == CyclesMaterialTokens->UsdPrimvarReader_float3 ||
        usdNodeType == CyclesMaterialTokens->UsdPrimvarReader_float4 ||
        usdNodeType == CyclesMaterialTokens->UsdPrimvarReader_int)
    {
      return &UsdPrimvarReader;
    }
    if (usdNodeType == CyclesMaterialTokens->UsdTransform2d) {
      return &UsdTransform2d;
    }

    /* MaterialX standard_surface, any version (e.g.
     * ND_standard_surface_surfaceshader or ..._surfaceshader_101). */
    if (usdNodeType.GetString().starts_with("ND_standard_surface")) {
      return &MaterialXStandardSurface;
    }

    return nullptr;
  }
  const UsdToCyclesMapping *findCycles(const ustring & /*cyclesNodeType*/)
  {
    return nullptr;
  }

  bool isUsdPreviewSurface(const UsdToCyclesMapping *mapping) const
  {
    return mapping == &UsdPreviewSurface;
  }

  bool isUsdUVTexture(const UsdToCyclesMapping *mapping) const
  {
    return mapping == &UsdUVTexture;
  }

  bool isUsdPrimvarReader(const UsdToCyclesMapping *mapping) const
  {
    return mapping == &UsdPrimvarReader;
  }
};
TfStaticData<UsdToCycles> sUsdToCyles;

}  // namespace

/* Find a node output by name, ignoring case as is done for inputs. */
static ShaderOutput *FindOutput(ShaderNode *node, const std::string &name)
{
  for (ShaderOutput *out : node->outputs) {
    if (string_iequals(out->socket_type.name.string(), name)) {
      return out;
    }
  }
  return nullptr;
}

/* Atelier patch 0027: Houdini exports USD-native VOP subnets as VEX
 * sourceCode (info:implementationSource = "sourceCode") when the subnet
 * cannot be represented as a USD NodeGraph - e.g. when the material is
 * published per prim instead of shared. The generated VEX is mechanical: a
 * straight-line body of named-argument calls to the three UsdShade standard
 * node functions (UsdPrimvarReader, UsdTransform2d, UsdUVTexture), with
 * the subnet's promoted parameters passed as function defaults and the
 * results assigned to subnet output variables in an epilogue. Karma
 * renders this natively (VEX); every other consumer sees a node with no
 * shader identifier, which upstream hdCycles dropped with a runtime error
 * - the downstream UsdPreviewSurface inputs then fall back to their
 * authored defaults and the prim renders untextured.
 *
 * The interpreter below understands exactly that codegen subset - not VEX
 * in general. Anything else fails the translation and the node is treated
 * as untranslatable (outputs unresolved, consumers fall back), which is the
 * same behavior as before, minus the error. */

namespace {

struct VexValue {
  enum class Type {
    Number,
    String,
    Vector2,
    Vector3,
    Output,
  };

  Type type = Type::Number;
  float number = 0.0f;
  GfVec2f vector2 = GfVec2f(0.0f);
  GfVec3f vector3 = GfVec3f(0.0f);
  std::string str;
  ShaderOutput *output = nullptr;

  static VexValue makeNumber(float f)
  {
    VexValue v;
    v.type = Type::Number;
    v.number = f;
    return v;
  }

  static VexValue makeString(std::string s)
  {
    VexValue v;
    v.type = Type::String;
    v.str = std::move(s);
    return v;
  }

  static VexValue makeOutput(ShaderOutput *output)
  {
    VexValue v;
    v.type = Type::Output;
    v.output = output;
    return v;
  }
};

class VexTokenizer {
 public:
  VexTokenizer(const std::string &source) : _source(source) {}

  enum class Kind {
    Identifier,
    Number,
    String,
    Punctuation,
    End,
  };

  struct Token {
    Kind kind = Kind::End;
    std::string text;
  };

  /* One-token pushback, for lookahead. */
  void push(Token token)
  {
    _pushback = std::move(token);
    _hasPushback = true;
  }

  Token next()
  {
    if (_hasPushback) {
      _hasPushback = false;
      return std::move(_pushback);
    }
    while (_pos < _source.size()) {
      const char c = _source[_pos];
      if (isspace(c)) {
        ++_pos;
        continue;
      }
      /* Houdini writes the generated body with \\t (and \\n) escape
       * sequences rather than literal whitespace, so a tab reaches this
       * tokenizer as the two characters backslash and 't'. */
      if (c == '\\' && _pos + 1 < _source.size() &&
          (_source[_pos + 1] == 't' || _source[_pos + 1] == 'n'))
      {
        _pos += 2;
        continue;
      }
      /* Line and block comments. */
      if (c == '/' && _pos + 1 < _source.size()) {
        if (_source[_pos + 1] == '/') {
          while (_pos < _source.size() && _source[_pos] != '\n') {
            ++_pos;
          }
          continue;
        }
        if (_source[_pos + 1] == '*') {
          _pos += 2;
          while (_pos + 1 < _source.size() &&
                 !(_source[_pos] == '*' && _source[_pos + 1] == '/'))
          {
            ++_pos;
          }
          _pos = std::min(_pos + 2, _source.size());
          continue;
        }
      }
      break;
    }
    if (_pos >= _source.size()) {
      return Token{Kind::End, ""};
    }
    const char c = _source[_pos];
    if (isalpha(c) || c == '_') {
      const size_t start = _pos;
      while (_pos < _source.size() && (isalnum(_source[_pos]) || _source[_pos] == '_')) {
        ++_pos;
      }
      return Token{Kind::Identifier, _source.substr(start, _pos - start)};
    }
    if (isdigit(c) ||
        ((c == '-' || c == '+' || c == '.') && _pos + 1 < _source.size() &&
         isdigit(_source[_pos + 1])))
    {
      const size_t start = _pos;
      while (_pos < _source.size() &&
             (isdigit(_source[_pos]) || _source[_pos] == '.' || _source[_pos] == 'e' ||
              _source[_pos] == 'E' ||
              ((_source[_pos] == '-' || _source[_pos] == '+') && _pos > start &&
               (_source[_pos - 1] == 'e' || _source[_pos - 1] == 'E'))))
      {
        ++_pos;
      }
      return Token{Kind::Number, _source.substr(start, _pos - start)};
    }
    if (c == '"') {
      ++_pos;
      std::string value;
      while (_pos < _source.size() && _source[_pos] != '"') {
        if (_source[_pos] == '\\' && _pos + 1 < _source.size()) {
          ++_pos;
        }
        value += _source[_pos++];
      }
      ++_pos;
      return Token{Kind::String, std::move(value)};
    }
    ++_pos;
    return Token{Kind::Punctuation, std::string(1, c)};
  }

 private:
  const std::string &_source;
  size_t _pos = 0;
  Token _pushback;
  bool _hasPushback = false;
};

class VexCodegenInterpreter {
 public:
  VexCodegenInterpreter(ShaderGraph *graph, HdMaterialNodeParameterContainerSchema params)
      : _graph(graph), _params(params)
  {
  }

  /* Returns false if the source is not the codegen subset. */
  bool run(const std::string &source, HdMaterialNodeParameterContainerSchema params)
  {
    _params = params;

    VexTokenizer tokenizer(source);

    /* Find the surface shader signature: "surface <name> ( <params> )".
     * Record the export parameter names; defaults are ignored because the
     * USD input attributes (always authored for promoted parameters) carry
     * the values. */
    while (true) {
      const VexTokenizer::Token token = tokenizer.next();
      if (token.kind == VexTokenizer::Kind::End) {
        return fail("no surface signature found");
      }
      if (token.kind == VexTokenizer::Kind::Identifier && token.text == "surface") {
        const VexTokenizer::Token name = tokenizer.next();
        if (name.kind != VexTokenizer::Kind::Identifier) {
          return fail("missing shader name after 'surface'");
        }
        if (!parseParameterList(tokenizer)) {
          return false;
        }
        break;
      }
    }

    /* The body: statements up to the end of the source. */
    while (true) {
      const VexTokenizer::Token token = tokenizer.next();
      if (token.kind == VexTokenizer::Kind::End) {
        break;
      }
      if (token.kind == VexTokenizer::Kind::Punctuation) {
        /* Statement separators and bare block braces. */
        continue;
      }
      if (token.kind != VexTokenizer::Kind::Identifier) {
        return fail("unexpected token '" + token.text + "'");
      }
      const VexTokenizer::Token after = tokenizer.next();
      if (after.kind == VexTokenizer::Kind::Punctuation && after.text == "=") {
        if (!parseAssignment(tokenizer, token.text)) {
          return false;
        }
      }
      else if (after.kind == VexTokenizer::Kind::Punctuation && after.text == "(") {
        if (!parseCall(tokenizer, token.text)) {
          return false;
        }
      }
      else if (after.kind == VexTokenizer::Kind::Identifier && isTypeName(token.text)) {
        /* A type keyword followed by an identifier is a declaration; a
         * type keyword followed by anything else is a variable name that
         * happens to collide with a VEX type (the codegen names an
         * export "normal"). */
        tokenizer.push(after);
        if (!parseDeclaration(tokenizer, token.text)) {
          return false;
        }
      }
      else {
        return fail("unexpected token after identifier '" + token.text + "'");
      }
    }

    /* Register outputs under the names a USD connection can ask for: every
     * variable that holds a node output, plus digit-stripped aliases (the
     * codegen appends indices to local names, e.g. "normal1" carries the
     * value of the subnet output "normal"). */
    for (const auto &entry : _env) {
      if (entry.second.type != VexValue::Type::Output || entry.second.output == nullptr) {
        continue;
      }
      _outputs[TfToken(entry.first)] = entry.second.output;
      std::string stripped = entry.first;
      while (!stripped.empty() && isdigit(stripped.back())) {
        stripped.pop_back();
      }
      if (stripped != entry.first) {
        _outputs.emplace(TfToken(stripped), entry.second.output);
      }
    }
    return true;
  }

  const std::map<TfToken, ShaderOutput *> &outputs() const
  {
    return _outputs;
  }

  const std::string &failReason() const
  {
    return _failReason;
  }

 private:
  static bool isTypeName(const std::string &name)
  {
    static const std::unordered_set<std::string> types = {
        "string", "int",    "float",   "vector", "vector2", "vector4",
        "point",  "point2", "point4",  "normal", "matrix",  "matrix3",
        "bsdf",   "color",  "surface", "light",  "array",
    };
    return types.count(name) != 0;
  }

  /* Extract a parameter value from the USD node parameters (the shader
   * prim's inputs, e.g. "_autopromote_diffuse_file"). */
  std::string parameterValue(const std::string &name) const
  {
    if (_params) {
      if (const HdMaterialNodeParameterSchema param = _params.Get(TfToken(name))) {
        if (const auto valueDs = param.GetValue()) {
          const VtValue value = valueDs->GetValue(0.0f);
          if (value.IsHolding<SdfAssetPath>()) {
            const SdfAssetPath &assetPath = value.UncheckedGet<SdfAssetPath>();
            const std::string &resolved = assetPath.GetResolvedPath();
            if (!resolved.empty()) {
              return resolved;
            }
            return assetPath.GetAssetPath();
          }
          const VtValue cast = VtValue::Cast<std::string>(value);
          if (cast.IsHolding<std::string>()) {
            return cast.UncheckedGet<std::string>();
          }
        }
      }
    }
    return {};
  }

  bool parseParameterList(VexTokenizer &tokenizer)
  {
    /* The opening '(' raises depth to 1; the signature ends when it is
     * matched. Nested parens inside default initializers are balanced. */
    int depth = 0;
    while (true) {
      const VexTokenizer::Token token = tokenizer.next();
      if (token.kind == VexTokenizer::Kind::End) {
        return fail("unterminated parameter list");
      }
      if (token.kind == VexTokenizer::Kind::Punctuation) {
        if (token.text == "(") {
          ++depth;
        }
        else if (token.text == ")") {
          if (--depth == 0) {
            return true;
          }
        }
      }
      else if (token.kind == VexTokenizer::Kind::Identifier && token.text == "export") {
        /* "export" only appears in the signature; the identifiers that
         * follow are the parameter's type and name. */
        const VexTokenizer::Token type = tokenizer.next();
        const VexTokenizer::Token name = tokenizer.next();
        if (type.kind == VexTokenizer::Kind::Identifier &&
            name.kind == VexTokenizer::Kind::Identifier)
        {
          _exportNames.insert(name.text);
        }
      }
      /* Default initializers are consumed as ordinary tokens. */
    }
  }

  bool parseDeclaration(VexTokenizer &tokenizer, const std::string &type)
  {
    const VexTokenizer::Token name = tokenizer.next();
    if (name.kind != VexTokenizer::Kind::Identifier) {
      return fail("missing name in declaration");
    }
    const VexTokenizer::Token after = tokenizer.next();
    if (after.kind == VexTokenizer::Kind::Punctuation && after.text == "=") {
      _env[name.text] = parseExpression(tokenizer, type);
    }
    else if (after.kind == VexTokenizer::Kind::Punctuation && after.text == ";") {
      _env[name.text] = defaultValue(type);
    }
    else {
      return fail("unsupported declaration of '" + name.text + "'");
    }
    return true;
  }

  bool parseAssignment(VexTokenizer &tokenizer, const std::string &name)
  {
    const VexTokenizer::Token token = tokenizer.next();
    if (token.kind == VexTokenizer::Kind::Punctuation && token.text == "{") {
      float components[3] = {0.0f, 0.0f, 0.0f};
      for (int i = 0; i < 3; ++i) {
        const VexTokenizer::Token value = tokenizer.next();
        if (value.kind == VexTokenizer::Kind::Number) {
          components[i] = static_cast<float>(atof(value.text.c_str()));
        }
        tokenizer.next();  // ',' or '}'
      }
      VexValue v;
      v.type = VexValue::Type::Vector3;
      v.vector3 = GfVec3f(components[0], components[1], components[2]);
      _env[name] = v;
      return true;
    }
    if (token.kind == VexTokenizer::Kind::Number) {
      _env[name] = VexValue::makeNumber(static_cast<float>(atof(token.text.c_str())));
      return true;
    }
    if (token.kind == VexTokenizer::Kind::String) {
      _env[name] = VexValue::makeString(token.text);
      return true;
    }
    if (token.kind == VexTokenizer::Kind::Identifier) {
      const auto it = _env.find(token.text);
      if (it != _env.end()) {
        _env[name] = it->second;
        return true;
      }
      /* Unknown identifier: a promoted parameter reference or a VEX global.
       * Parameters resolve from the USD inputs; globals become defaults. */
      const std::string param = parameterValue(token.text);
      _env[name] = !param.empty() ? VexValue::makeString(param) : defaultValue("");
      return true;
    }
    return fail("unsupported assignment to '" + name + "'");
  }

  VexValue parseExpression(VexTokenizer &tokenizer, const std::string &declaredType)
  {
    const VexTokenizer::Token token = tokenizer.next();
    if (token.kind == VexTokenizer::Kind::Number) {
      return VexValue::makeNumber(static_cast<float>(atof(token.text.c_str())));
    }
    if (token.kind == VexTokenizer::Kind::String) {
      return VexValue::makeString(token.text);
    }
    if (token.kind == VexTokenizer::Kind::Punctuation && token.text == "{") {
      float components[3] = {0.0f, 0.0f, 0.0f};
      for (int i = 0; i < 3; ++i) {
        const VexTokenizer::Token value = tokenizer.next();
        if (value.kind == VexTokenizer::Kind::Number) {
          components[i] = static_cast<float>(atof(value.text.c_str()));
        }
        tokenizer.next();  // ',' or '}'
      }
      VexValue v;
      v.type = VexValue::Type::Vector3;
      v.vector3 = GfVec3f(components[0], components[1], components[2]);
      return v;
    }
    if (token.kind == VexTokenizer::Kind::Identifier) {
      const auto it = _env.find(token.text);
      if (it != _env.end()) {
        return it->second;
      }
      /* Unknown identifier: a promoted parameter reference or a VEX global.
       * Constructors (vector2() etc.) also land here and read as zeros via
       * the declared type. */
      const std::string param = parameterValue(token.text);
      if (!param.empty()) {
        return VexValue::makeString(param);
      }
      return defaultValue(declaredType);
    }
    return defaultValue(declaredType);
  }

  VexValue defaultValue(const std::string &type) const
  {
    VexValue v;
    if (type == "string") {
      v.type = VexValue::Type::String;
    }
    else if (type == "vector2" || type == "point2") {
      v.type = VexValue::Type::Vector2;
    }
    else if (type == "vector" || type == "vector4" || type == "point" || type == "point4" ||
             type == "normal" || type == "color")
    {
      v.type = VexValue::Type::Vector3;
    }
    else {
      v.type = VexValue::Type::Number;
    }
    return v;
  }

  /* Call argument: a pair of (slot name, receiving value). The receiving
   * token is either a variable name (output slots like "result"/"rgb") or
   * an input value (slots like "varname"/"file"/"in"). */
  struct CallArg {
    std::string varName;  // receiving variable name, empty for literals
    VexValue value;       // evaluated input value, default for output slots
  };

  /* Call statement: Ident("slotname", value, "slotname", value, ...). */
  bool parseCall(VexTokenizer &tokenizer, const std::string &function)
  {
    std::map<std::string, CallArg> args;
    while (true) {
      VexTokenizer::Token token = tokenizer.next();
      if (token.kind == VexTokenizer::Kind::End) {
        return fail("unterminated call to " + function);
      }
      if (token.kind == VexTokenizer::Kind::Punctuation && token.text == ")") {
        break;
      }
      /* Pair separators between the (slot, value) arguments. */
      if (token.kind == VexTokenizer::Kind::Punctuation && token.text == ",") {
        continue;
      }
      if (token.kind != VexTokenizer::Kind::String) {
        return fail("expected slot name in call to " + function);
      }
      const std::string slotName = token.text;
      /* Skip the separator between the slot name and its value. */
      do {
        token = tokenizer.next();
      } while (token.kind == VexTokenizer::Kind::Punctuation && token.text == ",");
      if (token.kind == VexTokenizer::Kind::End) {
        return fail("unterminated call to " + function);
      }
      CallArg arg;
      if (token.kind == VexTokenizer::Kind::Number) {
        arg.value = VexValue::makeNumber(static_cast<float>(atof(token.text.c_str())));
      }
      else if (token.kind == VexTokenizer::Kind::String) {
        arg.value = VexValue::makeString(token.text);
      }
      else if (token.kind == VexTokenizer::Kind::Identifier) {
        arg.varName = token.text;
        const auto it = _env.find(token.text);
        if (it != _env.end()) {
          arg.value = it->second;
        }
        else {
          const std::string param = parameterValue(token.text);
          arg.value = !param.empty() ? VexValue::makeString(param) : defaultValue("");
        }
      }
      else {
        return fail("unsupported argument '" + slotName + "' in call to " + function);
      }
      args[slotName] = std::move(arg);
    }

    if (function == "UsdPrimvarReader") {
      return createPrimvarReader(args);
    }
    if (function == "UsdTransform2d") {
      return createTransform2d(args);
    }
    if (function == "UsdUVTexture") {
      return createUVTexture(args);
    }
    /* The codegen does not emit other calls; anything else is outside the
     * subset (a hand-written or Houdini-specific VEX body). */
    return fail("unsupported call to " + function);
  }

  ShaderNode *createNode(const char *cyclesType)
  {
    const NodeType *nodeType = NodeType::find(ustring(cyclesType));
    if (!nodeType) {
      return nullptr;
    }
    return _graph->create_node(nodeType);
  }

  bool createPrimvarReader(const std::map<std::string, CallArg> &args)
  {
    const auto varname = args.find("varname");
    const auto result = args.find("result");
    const auto signature = args.find("signature");
    if (varname == args.end() || result == args.end() ||
        varname->second.value.type != VexValue::Type::String)
    {
      return fail("UsdPrimvarReader: missing varname/result");
    }
    ShaderNode *node = createNode("attribute");
    if (!node) {
      return fail("UsdPrimvarReader: could not create attribute node");
    }
    for (const SocketType &socket : node->type->inputs) {
      if (string_iequals(socket.name.string(), "attribute")) {
        SetNodeValue(node, socket, VtValue(varname->second.value.str));
        break;
      }
    }
    /* float2/float3 signatures read through the Vector output, float/int
     * through Fac - the same resolution the UsdPrimvarReader mapping makes
     * from the connected socket type. */
    const char *outputName = "Vector";
    if (signature != args.end() && signature->second.value.type == VexValue::Type::String &&
        (signature->second.value.str == "float" || signature->second.value.str == "int"))
    {
      outputName = "Fac";
    }
    _env[result->second.varName] = VexValue::makeOutput(node->output(outputName));
    return true;
  }

  bool createTransform2d(const std::map<std::string, CallArg> &args)
  {
    const auto in = args.find("in");
    const auto result = args.find("result");
    if (in == args.end() || result == args.end()) {
      return fail("UsdTransform2d: missing in/result");
    }
    ShaderNode *node = createNode("mapping");
    if (!node) {
      return fail("UsdTransform2d: could not create mapping node");
    }
    if (const auto rotation = args.find("rotation");
        rotation != args.end() && rotation->second.value.type == VexValue::Type::Number)
    {
      node->input("Rotation")
          ->set(make_float3(0.0f, 0.0f, rotation->second.value.number * M_PI_F / 180.0f));
    }
    if (const auto scale = args.find("scale");
        scale != args.end() && scale->second.value.type == VexValue::Type::Vector2)
    {
      node->input("Scale")
          ->set(make_float3(scale->second.value.vector2[0], scale->second.value.vector2[1], 1.0f));
    }
    if (const auto translation = args.find("translation");
        translation != args.end() && translation->second.value.type == VexValue::Type::Vector2)
    {
      node->input("Location")
          ->set(make_float3(
              translation->second.value.vector2[0], translation->second.value.vector2[1], 0.0f));
    }
    if (in->second.value.type == VexValue::Type::Output && in->second.value.output != nullptr) {
      _graph->connect(in->second.value.output, node->input("Vector"));
    }
    else if (in->second.value.type == VexValue::Type::Vector2) {
      node->input("Vector")
          ->set(make_float3(in->second.value.vector2[0], in->second.value.vector2[1], 0.0f));
    }
    _env[result->second.varName] = VexValue::makeOutput(node->output("Vector"));
    return true;
  }

  bool createUVTexture(const std::map<std::string, CallArg> &args)
  {
    const auto file = args.find("file");
    const auto st = args.find("st");
    if (file == args.end() || st == args.end() ||
        file->second.value.type != VexValue::Type::String)
    {
      return fail("UsdUVTexture: missing file/st");
    }
    ShaderNode *node = createNode("image_texture");
    if (!node) {
      return fail("UsdUVTexture: could not create image_texture node");
    }
    for (const SocketType &socket : node->type->inputs) {
      if (string_iequals(socket.name.string(), "filename")) {
        SetNodeValue(node, socket, VtValue(file->second.value.str));
        if (node->type == ImageTextureNode::get_node_type()) {
          PopulateUdimTiles(static_cast<ImageTextureNode *>(node));
        }
        break;
      }
    }
    if (st->second.value.type == VexValue::Type::Output && st->second.value.output != nullptr) {
      _graph->connect(st->second.value.output, node->input("Vector"));
    }
    else if (st->second.value.type == VexValue::Type::Vector2) {
      node->input("Vector")
          ->set(make_float3(st->second.value.vector2[0], st->second.value.vector2[1], 0.0f));
    }
    /* "rgb" (and r/g/b, which the codegen pairs with the same texture)
     * read the Color output; "a"/"rgba" read Alpha. Other slots (VEX
     * globals plumbing) receive nothing. */
    ShaderOutput *color = node->output("Color");
    ShaderOutput *alpha = node->output("Alpha");
    for (const auto &arg : args) {
      if (arg.first == "a" || arg.first == "rgba") {
        if (!arg.second.varName.empty()) {
          _env[arg.second.varName] = VexValue::makeOutput(alpha);
        }
      }
      else if (arg.first == "r" || arg.first == "g" || arg.first == "b" || arg.first == "rgb") {
        if (!arg.second.varName.empty()) {
          _env[arg.second.varName] = VexValue::makeOutput(color);
        }
      }
    }
    return true;
  }

  bool fail(const std::string &reason)
  {
    _failReason = reason;
    return false;
  }

  ShaderGraph *_graph;
  HdMaterialNodeParameterContainerSchema _params;
  std::map<std::string, VexValue> _env;
  std::unordered_set<std::string> _exportNames;
  std::map<TfToken, ShaderOutput *> _outputs;
  std::string _failReason;
};

}  // namespace

/* Atelier patch 0029: digest of a sourceCode node's translation inputs -
 * the node parameters plus the sourceCode text - so a params-only sync can
 * tell whether the baked subgraph is stale without retranslating every
 * time. The parameters are sorted by name; the data sources arrive in
 * schema order, which is not guaranteed stable across syncs. */
static std::string SourceCodeNodeDigest(HdMaterialNodeSchema nodeSchema)
{
  std::string digest;

  HdMaterialNodeParameterContainerSchema params = nodeSchema.GetParameters();
  if (params) {
    TfTokenVector names = params.GetNames();
    std::sort(names.begin(), names.end());
    for (const TfToken &name : names) {
      if (const HdMaterialNodeParameterSchema param = params.Get(name)) {
        if (const auto valueDs = param.GetValue()) {
          digest += name.GetString();
          digest += '=';
          digest += TfStringify(valueDs->GetValue(0.0f));
          digest += '\x1f';
        }
      }
    }
  }

  if (const HdContainerDataSourceHandle nodeTypeInfo = nodeSchema.GetNodeTypeInfo()) {
    if (const HdSampledDataSourceHandle sourceValueDs = HdSampledDataSource::Cast(
            nodeTypeInfo->Get(TfToken("sourceCode"))))
    {
      digest += '\x1e';
      digest += TfStringify(sourceValueDs->GetValue(0.0f));
    }
  }

  return digest;
}

static void AddInstanceIdAOV(ShaderGraph *graph)
{
  /* Instance AOV is provided for every network, to make picking work. */
  const ustring instanceId(HdAovTokens->instanceId.GetString());

  OutputAOVNode *aovNode = graph->create_node<OutputAOVNode>();
  aovNode->set_name(instanceId);

  AttributeNode *instanceIdNode = graph->create_node<AttributeNode>();
  instanceIdNode->set_attribute(instanceId);

  graph->connect(instanceIdNode->output("Fac"), aovNode->input("Value"));
}

HdCyclesMaterial::HdCyclesMaterial(const SdfPath &sprimId) : HdMaterial(sprimId) {}

HdCyclesMaterial::~HdCyclesMaterial() = default;

HdDirtyBits HdCyclesMaterial::GetInitialDirtyBitsMask() const
{
  return DirtyBits::DirtyResource | DirtyBits::DirtyParams;
}

/* Atelier patch 0053: env kill-switch HD_CYCLES_DEDUP_MATERIALS=0 restores
 * per-prim shader creation for A/B comparison and parity testing. */
static bool material_dedup_enabled()
{
  static const bool enabled = []() {
    const std::string env = TfGetenv("HD_CYCLES_DEDUP_MATERIALS", "1");
    return !(env == "0" || env == "false");
  }();
  return enabled;
}

/* Atelier patch 0053: canonical, path-independent content digest of an
 * HdMaterialNetworkSchema. Walks reachable nodes from sorted terminals
 * assigning deterministic local IDs (0, 1, ...) so identical material
 * networks at different USD prim paths hash to the exact same digest.
 * SdfAssetPath values use their resolved path when available so relative
 * textures in different directories never collide. */
static std::string MaterialNetworkDigest(HdMaterialNetworkSchema network)
{
  if (!network) {
    return "<empty>";
  }

  HdMaterialNodeContainerSchema nodes = network.GetNodes();
  HdMaterialConnectionContainerSchema terminals = network.GetTerminals();
  if (!nodes || !terminals) {
    return "<empty>";
  }

  /* Map normalized node SdfPath -> original TfToken key in `nodes`. */
  std::unordered_map<SdfPath, TfToken, SdfPath::Hash> pathToToken;
  for (const TfToken &nodeName : nodes.GetNames()) {
    pathToToken.emplace(MaterialNodeNameToSdfPath(nodeName), nodeName);
  }

  std::string out;
  out.reserve(512);

  std::unordered_map<SdfPath, int, SdfPath::Hash> localIds;
  int nextLocalId = 0;

  std::function<int(const SdfPath &)> visit = [&](const SdfPath &nodePath) -> int {
    auto it = localIds.find(nodePath);
    if (it != localIds.end()) {
      return it->second;
    }
    const int myId = nextLocalId++;
    localIds.emplace(nodePath, myId);

    out += "N";
    out += std::to_string(myId);
    out += '{';

    auto tokIt = pathToToken.find(nodePath);
    if (tokIt != pathToToken.end()) {
      HdMaterialNodeSchema nodeSchema = nodes.Get(tokIt->second);
      if (nodeSchema) {
        if (auto idDs = nodeSchema.GetNodeIdentifier()) {
          out += "id=";
          out += idDs->GetTypedValue(0.0f).GetString();
          out += ';';
        }
        if (const HdContainerDataSourceHandle nodeTypeInfo = nodeSchema.GetNodeTypeInfo()) {
          if (const HdSampledDataSourceHandle sourceDs = HdSampledDataSource::Cast(
                  nodeTypeInfo->Get(TfToken("sourceCode"))))
          {
            out += "src=";
            out += TfStringify(sourceDs->GetValue(0.0f));
            out += ';';
          }
        }
        if (HdMaterialNodeParameterContainerSchema params = nodeSchema.GetParameters()) {
          TfTokenVector paramNames = params.GetNames();
          std::sort(paramNames.begin(), paramNames.end());
          for (const TfToken &pName : paramNames) {
            if (auto pSchema = params.Get(pName)) {
              if (auto valDs = pSchema.GetValue()) {
                const VtValue val = valDs->GetValue(0.0f);
                out += "p:";
                out += pName.GetString();
                out += ':';
                out += val.GetTypeName();
                out += '=';
                if (val.IsHolding<SdfAssetPath>()) {
                  const SdfAssetPath &ap = val.UncheckedGet<SdfAssetPath>();
                  out += !ap.GetResolvedPath().empty() ? ap.GetResolvedPath() : ap.GetAssetPath();
                }
                else {
                  out += TfStringify(val);
                }
                out += '\x1f';
              }
            }
          }
        }
        if (HdMaterialConnectionVectorContainerSchema conns = nodeSchema.GetInputConnections()) {
          TfTokenVector dstNames = conns.GetNames();
          std::sort(dstNames.begin(), dstNames.end());
          for (const TfToken &dstName : dstNames) {
            HdMaterialConnectionVectorSchema connVec = conns.Get(dstName);
            if (!connVec || connVec.GetNumElements() == 0) {
              continue;
            }
            HdMaterialConnectionSchema conn = connVec.GetElement(0);
            const SdfPath upPath =
                conn.GetUpstreamNodePath() ?
                    MaterialNodeNameToSdfPath(conn.GetUpstreamNodePath()->GetTypedValue(0.0f)) :
                    SdfPath();
            const TfToken upOut = conn.GetUpstreamNodeOutputName() ?
                                      conn.GetUpstreamNodeOutputName()->GetTypedValue(0.0f) :
                                      TfToken();
            const int upId = visit(upPath);
            out += "c:";
            out += dstName.GetString();
            out += "<-";
            out += std::to_string(upId);
            out += '.';
            out += upOut.GetString();
            out += '\x1f';
          }
        }
      }
    }
    out += '}';
    return myId;
  };

  TfTokenVector termNames = terminals.GetNames();
  std::sort(termNames.begin(), termNames.end());
  if (termNames.empty()) {
    return "<empty>";
  }
  for (const TfToken &termName : termNames) {
    HdMaterialConnectionSchema conn = terminals.Get(termName);
    if (!conn) {
      continue;
    }
    const SdfPath upPath =
        conn.GetUpstreamNodePath() ?
            MaterialNodeNameToSdfPath(conn.GetUpstreamNodePath()->GetTypedValue(0.0f)) :
            SdfPath();
    const TfToken upOut = conn.GetUpstreamNodeOutputName() ?
                              conn.GetUpstreamNodeOutputName()->GetTypedValue(0.0f) :
                              TfToken();
    const int upId = visit(upPath);
    out += "T:";
    out += termName.GetString();
    out += '=';
    out += std::to_string(upId);
    out += '.';
    out += upOut.GetString();
    out += '\x1e';
  }
  return out;
}

void HdCyclesMaterial::Sync(HdSceneDelegate *sceneDelegate,
                            HdRenderParam *renderParam,
                            HdDirtyBits *dirtyBits)
{
  if (*dirtyBits == DirtyBits::Clean) {
    return;
  }

  const bool dirtyParams = (*dirtyBits & DirtyBits::DirtyParams);
  const bool dirtyResource = (*dirtyBits & DirtyBits::DirtyResource);

  const SdfPath &id = GetId();

  if (dirtyResource || dirtyParams) {
    const HdSceneIndexPrim prim = GetPrim(sceneDelegate, id);
    const HdContainerDataSourceHandle &primDs = prim.dataSource;

    HdMaterialSchema matSchema = HdMaterialSchema::GetFromParent(primDs);
    /* Prefer cycles network if it exists, otherwise use universal network. */
    HdMaterialNetworkSchema network = matSchema.GetMaterialNetwork(CyclesMaterialTokens->cycles);
    if (!network) {
      network = matSchema.GetMaterialNetwork();
    }
    /* Atelier patch (docs/cycles-instancing.md): production scenes may
     * publish no universal surface network at all, only renderer-prefixed
     * ones (the island's materials carry ri:surface for RenderMan and
     * glslfx:surface for Hydra's preview). The glslfx context is the
     * network Storm consumes — typically a UsdPreviewSurface subtree,
     * which translates. Without this fallback every such material lands
     * on the default shader and the whole scene renders flat white. */
    if (!network) {
      network = matSchema.GetMaterialNetwork(TfToken("glslfx"));
    }

    const bool dedup = material_dedup_enabled();
    /* Compute the canonical digest unlocked so parallel Hydra material syncs
     * serialize only on the O(1) cache lookup under SceneLock. */
    const std::string digest = dedup ? MaterialNetworkDigest(network) : std::string();

    auto *const session = static_cast<HdCyclesSession *>(renderParam);
    const SceneLock lock(renderParam);

    if (dedup && _shaderShared && _shader && digest == _shaderDigest) {
      *dirtyBits = DirtyBits::Clean;
      return;
    }

    auto releaseOldShader = [&](Shader *oldShader,
                                const std::string &oldDigest,
                                const bool wasShared) {
      if (!oldShader) {
        return;
      }
      if (wasShared) {
        if (session->ReleaseSharedShader(oldDigest, oldShader) && !session->keep_nodes) {
          lock.scene->delete_node(oldShader);
          session->MarkSceneOrderDirty();
          session->MarkGlobalAttributesDirty();
        }
      }
      else if (!session->keep_nodes) {
        lock.scene->delete_node(oldShader);
        session->MarkSceneOrderDirty();
        session->MarkGlobalAttributesDirty();
      }
    };

    const bool soleOwner = !_shaderShared ||
                           session->SharedShaderRefCount(_shaderDigest) <= 1;

    bool needRebuild = true;
    if (network && !_nodes.empty() && !dirtyResource && soleOwner) {
      if (UpdateParameters(network)) {
        if (dedup && _shaderShared && digest != _shaderDigest) {
          if (Shader *existing = session->AcquireSharedShader(digest)) {
            Shader *oldShader = _shader;
            std::string oldDigest = std::move(_shaderDigest);
            _nodes.clear();
            _untranslatedNodes.clear();
            _shader = existing;
            _shaderDigest = digest;
            _shaderShared = true;
            session->RebindMaterialGeometries(id, oldShader, existing);
            releaseOldShader(oldShader, oldDigest, true);
          }
          else {
            session->ReleaseSharedShader(_shaderDigest, _shader);
            session->RegisterSharedShader(digest, _shader);
            session->MarkSceneOrderDirty();
            _shaderDigest = digest;
            _shader->tag_update(lock.scene);
            session->NotifyMaterialModified(id);
            session->MarkGlobalAttributesDirty();
          }
        }
        else {
          _shader->tag_update(lock.scene);
          session->NotifyMaterialModified(id);
          session->MarkGlobalAttributesDirty();
        }
        needRebuild = false;
      }
      /* else: a sourceCode node's inputs (or its sourceCode) changed;
       * the params-only path cannot apply that in place - fall through
       * to the rebuild, which retranslates. */
    }
    if (needRebuild) {
      if (dedup) {
        if (Shader *existing = session->AcquireSharedShader(digest)) {
          Shader *oldShader = _shader;
          std::string oldDigest = std::move(_shaderDigest);
          const bool wasShared = _shaderShared;
          _nodes.clear();
          _untranslatedNodes.clear();
          _shader = existing;
          _shaderDigest = digest;
          _shaderShared = true;
          if (oldShader && oldShader != existing) {
            session->RebindMaterialGeometries(id, oldShader, existing);
            releaseOldShader(oldShader, oldDigest, wasShared);
          }
          *dirtyBits = DirtyBits::Clean;
          return;
        }
      }

      unique_ptr<ShaderGraph> graph;
      if (!network) {
        /* Atelier patch: production scenes carry thousands of per-prim
         * material networks that all fail translation (the island has one
         * material prim per prototype mesh, every one of them untranslatable
         * today) — TF_WARN per prim floods stderr with blocking stdio writes
         * on the render thread and re-fires on every resync. Warn once per
         * material prim path instead. */
        static std::mutex s_warned_mutex;
        static std::unordered_set<SdfPath, SdfPath::Hash> s_warned;
        bool already_warned = false;
        {
          std::lock_guard<std::mutex> lock(s_warned_mutex);
          already_warned = !s_warned.insert(id).second;
        }
        if (!already_warned) {
          TF_WARN("Could not get a material network for %s.", id.GetText());
        }
      }
      else {
        graph = BuildShaderGraph(network);
        if (!graph) {
          TF_WARN("Could not build a shader graph for %s.", id.GetText());
        }
      }

      if (!graph) {
        /* Default shader if translation failed, so something is visible. */
        graph = make_unique<ShaderGraph>();
        PrincipledBsdfNode *bsdf = graph->create_node<PrincipledBsdfNode>();
        graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));
      }

      AddInstanceIdAOV(graph.get());

      if (dedup) {
        if (_shader && soleOwner) {
          if (_shaderShared) {
            session->ReleaseSharedShader(_shaderDigest, _shader);
          }
          _shader->set_graph(std::move(graph));
          _shader->tag_update(lock.scene);
          session->NotifyMaterialModified(id);
          session->RegisterSharedShader(digest, _shader);
          session->MarkSceneOrderDirty();
          session->MarkGlobalAttributesDirty();
          _shaderDigest = digest;
          _shaderShared = true;
        }
        else {
          Shader *oldShader = _shader;
          std::string oldDigest = std::move(_shaderDigest);
          const bool wasShared = _shaderShared;
          Shader *newShader = lock.scene->create_node<Shader>();
          newShader->name = ustring("shared:" + digest);
          newShader->set_graph(std::move(graph));
          newShader->tag_update(lock.scene);
          session->RegisterSharedShader(digest, newShader);
          session->MarkSceneOrderDirty();
          session->MarkGlobalAttributesDirty();
          _shader = newShader;
          _shaderDigest = digest;
          _shaderShared = true;
          if (oldShader) {
            session->RebindMaterialGeometries(id, oldShader, newShader);
            releaseOldShader(oldShader, oldDigest, wasShared);
          }
        }
      }
      else {
        if (!_shader) {
          _shader = lock.scene->create_node<Shader>();
          _shader->name = ustring(id.GetString());
          session->MarkSceneOrderDirty();
        }
        _shader->set_graph(std::move(graph));
        _shader->tag_update(lock.scene);
        session->NotifyMaterialModified(id);
        session->MarkGlobalAttributesDirty();
      }
    }
  }

  *dirtyBits = DirtyBits::Clean;
}

bool HdCyclesMaterial::UpdateParameters(NodeDesc &nodeDesc,
                                        HdMaterialNodeParameterContainerSchema params,
                                        const SdfPath &nodePath,
                                        ShaderGraph *shaderGraph)
{
  const UsdToCyclesMapping *inputMapping = nodeDesc.mapping;
  const bool isPreviewSurface = sUsdToCyles->isUsdPreviewSurface(inputMapping);
  const bool isUvTexture = sUsdToCyles->isUsdUVTexture(inputMapping);
  const bool isPrimvarReader = sUsdToCyles->isUsdPrimvarReader(inputMapping);

  bool hasScale = false;
  bool hasBias = false;
  GfVec4f texScale(1.0f, 1.0f, 1.0f, 1.0f);
  GfVec4f texBias(0.0f, 0.0f, 0.0f, 0.0f);

  for (const TfToken &paramName : params.GetNames()) {
    auto valueDs = params.Get(paramName).GetValue();
    if (!valueDs) {
      continue;
    }
    VtValue value = valueDs->GetValue(0.0f);

    /* Atelier patch 0050: handle UsdUVTexture scale/bias via multiply-add
     * nodes rather than dropping them as unsupported image_texture inputs. */
    if (isUvTexture) {
      if (paramName == CyclesMaterialTokens->scale) {
        if (ExtractVec4f(value, texScale)) {
          hasScale = true;
        }
        continue;
      }
      if (paramName == CyclesMaterialTokens->bias) {
        if (ExtractVec4f(value, texBias)) {
          hasBias = true;
        }
        continue;
      }
      if (paramName == CyclesMaterialTokens->fallback) {
        continue;
      }
    }

    /* Atelier patch 0050: UsdPreviewSurface scalar displacement synthesizes
     * a Cycles DisplacementNode (midlevel=0, scale=1, object space). Known
     * USD-only inputs with no Cycles Principled BSDF equivalent (occlusion,
     * opacityThreshold, useSpecularWorkflow) are skipped quietly. */
    if (isPreviewSurface) {
      if (paramName == CyclesMaterialTokens->displacement) {
        float height = 0.0f;
        if (ExtractFloat(value, height)) {
          if (nodeDesc.displacementNode) {
            nodeDesc.displacementNode->set_height(height);
          }
          else if (height != 0.0f) {
            if (!shaderGraph) {
              return false;
            }
            DisplacementNode *disp = shaderGraph->create_node<DisplacementNode>();
            disp->set_space(NODE_NORMAL_MAP_OBJECT);
            disp->set_midlevel(0.0f);
            disp->set_scale(1.0f);
            disp->set_height(height);
            nodeDesc.displacementNode = disp;
          }
        }
        continue;
      }
      if (paramName == CyclesMaterialTokens->occlusion ||
          paramName == CyclesMaterialTokens->opacityThreshold ||
          paramName == CyclesMaterialTokens->useSpecularWorkflow)
      {
        continue;
      }
    }

    if (isPrimvarReader && paramName == CyclesMaterialTokens->fallback) {
      continue;
    }

    /* See if the parameter name is in USDPreviewSurface terms, and needs to be converted .*/
    const std::string inputName = inputMapping ?
                                      inputMapping->parameterName(paramName, nullptr, &value) :
                                      paramName.GetString();

    /* Find the input to write the parameter value to. */
    const SocketType *input = nullptr;
    for (const SocketType &socket : nodeDesc.node->type->inputs) {
      std::string sanitizedName = SanitizeName(socket.name.string());
      if (string_iequals(socket.name.string(), inputName) ||
          string_iequals(sanitizedName, inputName) || socket.ui_name == inputName)
      {
        input = &socket;
        break;
      }
    }

    if (!input) {
      if (inputMapping) {
        if (inputMapping->hasParameterMapping(paramName)) {
          TF_WARN("USD input '%s' on node '%s' maps to unavailable Cycles input '%s' on '%s'",
                  paramName.GetText(),
                  nodePath.GetText(),
                  inputName.c_str(),
                  nodeDesc.node->name.c_str());
        }
        else {
          TF_WARN("Unsupported USD input '%s' on node '%s' ('%s'); value ignored",
                  paramName.GetText(),
                  nodePath.GetText(),
                  nodeDesc.node->name.c_str());
        }
      }
      else {
        TF_WARN("Could not find parameter '%s' on node '%s' ('%s')",
                paramName.GetText(),
                nodePath.GetText(),
                nodeDesc.node->name.c_str());
      }
      continue;
    }

    SetNodeValue(nodeDesc.node, *input, value);

    /* Atelier patch 0050: expand <UDIM> tile sequences on ImageTextureNode. */
    if (nodeDesc.node->type == ImageTextureNode::get_node_type() &&
        string_iequals(input->name.string(), "filename"))
    {
      PopulateUdimTiles(static_cast<ImageTextureNode *>(nodeDesc.node));
    }
  }

  /* Apply UsdUVTexture scale/bias multiply-add nodes when non-identity. */
  if (isUvTexture && (hasScale || hasBias)) {
    const bool rgbNonIdentity = (texScale[0] != 1.0f || texScale[1] != 1.0f ||
                                 texScale[2] != 1.0f || texBias[0] != 0.0f ||
                                 texBias[1] != 0.0f || texBias[2] != 0.0f);
    if (nodeDesc.scaleBiasColorNode) {
      nodeDesc.scaleBiasColorNode->set_vector2(make_float3(texScale[0], texScale[1], texScale[2]));
      nodeDesc.scaleBiasColorNode->set_vector3(make_float3(texBias[0], texBias[1], texBias[2]));
    }
    else if (rgbNonIdentity) {
      if (!shaderGraph) {
        return false;
      }
      VectorMathNode *vmath = shaderGraph->create_node<VectorMathNode>();
      vmath->set_math_type(NODE_VECTOR_MATH_MULTIPLY_ADD);
      vmath->set_vector2(make_float3(texScale[0], texScale[1], texScale[2]));
      vmath->set_vector3(make_float3(texBias[0], texBias[1], texBias[2]));
      shaderGraph->connect(nodeDesc.node->output("Color"), vmath->input("Vector1"));
      nodeDesc.scaleBiasColorNode = vmath;
    }

    const bool alphaNonIdentity = (texScale[3] != 1.0f || texBias[3] != 0.0f);
    if (nodeDesc.scaleBiasAlphaNode) {
      nodeDesc.scaleBiasAlphaNode->set_value2(texScale[3]);
      nodeDesc.scaleBiasAlphaNode->set_value3(texBias[3]);
    }
    else if (alphaNonIdentity) {
      if (!shaderGraph) {
        return false;
      }
      MathNode *math = shaderGraph->create_node<MathNode>();
      math->set_math_type(NODE_MATH_MULTIPLY_ADD);
      math->set_value2(texScale[3]);
      math->set_value3(texBias[3]);
      shaderGraph->connect(nodeDesc.node->output("Alpha"), math->input("Value1"));
      nodeDesc.scaleBiasAlphaNode = math;
    }
  }

  return true;
}

bool HdCyclesMaterial::UpdateParameters(HdMaterialNetworkSchema network)
{
  HdMaterialNodeContainerSchema nodes = network.GetNodes();
  for (const TfToken &nodeName : nodes.GetNames()) {
    const SdfPath nodePath = MaterialNodeNameToSdfPath(nodeName);

    const auto nodeIt = _nodes.find(nodePath);
    if (nodeIt == _nodes.end()) {
      if (_untranslatedNodes.find(nodePath) == _untranslatedNodes.end()) {
        TF_RUNTIME_ERROR("Could not update parameters on missing node '%s'", nodePath.GetText());
      }
      continue;
    }

    /* SourceCode-translated nodes bake their parameters at translation
     * time. The params-only path cannot apply changes to them in place;
     * compare the digest of what they were translated from, and when it
     * changed, tell the caller to rebuild (which retranslates). */
    if (nodeIt->second.node == nullptr) {
      if (!nodeIt->second.translatedOutputs.empty()) {
        if (SourceCodeNodeDigest(nodes.Get(nodeName)) != nodeIt->second.paramDigest) {
          return false;
        }
      }
      continue;
    }

    if (!UpdateParameters(nodeIt->second, nodes.Get(nodeName).GetParameters(), nodePath, nullptr))
    {
      return false;
    }
  }
  return true;
}

bool HdCyclesMaterial::TranslateSourceCodeNode(HdMaterialNodeSchema nodeSchema,
                                               const SdfPath &nodePath,
                                               ShaderGraph *shaderGraph,
                                               NodeDesc &nodeDesc)
{
  /* info:sourceCode lives in nodeTypeInfo, which UsdImaging only publishes
   * when the implementation source is not info:id (see
   * dataSourceMaterial.cpp). */
  const HdContainerDataSourceHandle nodeTypeInfo = nodeSchema.GetNodeTypeInfo();
  if (!nodeTypeInfo) {
    return false;
  }
  const HdDataSourceBaseHandle sourceDs = nodeTypeInfo->Get(TfToken("sourceCode"));
  const HdSampledDataSourceHandle sourceValueDs = HdSampledDataSource::Cast(sourceDs);
  if (!sourceValueDs) {
    return false;
  }
  const VtValue sourceValue = sourceValueDs->GetValue(0.0f);
  if (!sourceValue.IsHolding<std::string>()) {
    return false;
  }

  VexCodegenInterpreter interpreter(shaderGraph, nodeSchema.GetParameters());
  if (!interpreter.run(sourceValue.UncheckedGet<std::string>(), nodeSchema.GetParameters())) {
    TF_WARN("Could not translate sourceCode of node '%s' (%s); its outputs fall back to defaults",
            nodePath.GetText(),
            interpreter.failReason().c_str());
    return false;
  }

  nodeDesc.translatedOutputs = interpreter.outputs();
  /* Record what the subgraph was translated from, so params-only syncs
   * can detect a stale translation (patch 0029). */
  nodeDesc.paramDigest = SourceCodeNodeDigest(nodeSchema);
  return true;
}

void HdCyclesMaterial::UpdateConnections(NodeDesc &nodeDesc,
                                         HdMaterialNodeSchema nodeSchema,
                                         const SdfPath &nodePath,
                                         ShaderGraph *shaderGraph)
{
  HdMaterialConnectionVectorContainerSchema conns = nodeSchema.GetInputConnections();
  for (const TfToken &dstSocketName : conns.GetNames()) {
    HdMaterialConnectionVectorSchema connVec = conns.Get(dstSocketName);
    const size_t count = connVec.GetNumElements();
    if (count == 0) {
      continue;
    }

    /* SourceCode-translated nodes have no single Cycles node; their wiring
     * was established during translation. USD input connections on such a
     * node are outside the codegen pattern and remain unsupported. */
    if (nodeDesc.node == nullptr) {
      if (!nodeDesc.translatedOutputs.empty()) {
        TF_WARN("Ignoring %zu input connections on sourceCode node '%s'",
                count,
                nodePath.GetText());
      }
      continue;
    }

    const UsdToCyclesMapping *inputMapping = nodeDesc.mapping;
    ShaderInput *input = nullptr;

    /* Atelier patch 0050: UsdPreviewSurface displacement connects into the
     * synthesized DisplacementNode's Height socket; occlusion has no Cycles
     * Principled BSDF equivalent (path tracing computes GI occlusion directly)
     * and is skipped quietly. */
    if (sUsdToCyles->isUsdPreviewSurface(inputMapping)) {
      if (dstSocketName == CyclesMaterialTokens->displacement) {
        if (!nodeDesc.displacementNode) {
          DisplacementNode *disp = shaderGraph->create_node<DisplacementNode>();
          disp->set_space(NODE_NORMAL_MAP_OBJECT);
          disp->set_midlevel(0.0f);
          disp->set_scale(1.0f);
          disp->set_height(0.0f);
          nodeDesc.displacementNode = disp;
        }
        input = nodeDesc.displacementNode->input("Height");
      }
      else if (dstSocketName == CyclesMaterialTokens->occlusion) {
        continue;
      }
    }

    const std::string inputName = inputMapping ?
                                      inputMapping->parameterName(dstSocketName, nullptr) :
                                      dstSocketName.GetString();

    if (!input) {
      /* Find the input to connect to on the passed in node. */
      for (ShaderInput *in : nodeDesc.node->inputs) {
        if (string_iequals(in->socket_type.name.string(), inputName)) {
          input = in;
          break;
        }
      }
    }

    if (!input) {
      if (inputMapping) {
        if (inputMapping->hasParameterMapping(dstSocketName)) {
          TF_WARN("USD input '%s' on node '%s' maps to unavailable Cycles input '%s' on '%s'",
                  dstSocketName.GetText(),
                  nodePath.GetText(),
                  inputName.c_str(),
                  nodeDesc.node->name.c_str());
        }
        else {
          TF_WARN("Unsupported USD input '%s' on node '%s' ('%s'); connection ignored",
                  dstSocketName.GetText(),
                  nodePath.GetText(),
                  nodeDesc.node->name.c_str());
        }
      }
      else {
        TF_WARN("Ignoring connection on '%s.%s', input '%s' was not found",
                nodePath.GetText(),
                dstSocketName.GetText(),
                inputName.c_str());
      }
      continue;
    }

    /* USD allows N connections per input (MaterialX <switch>, <combine>, struct
     * inputs etc). Cycles inputs are single-connection, and the right lowering
     * depends on the node type, so just take the first and warn. */
    if (count > 1) {
      TF_WARN(
          "Ignoring multiple connections to '%s.%s'", nodePath.GetText(), dstSocketName.GetText());
    }

    HdMaterialConnectionSchema connSchema = connVec.GetElement(0);
    const SdfPath upstreamNodePath =
        connSchema.GetUpstreamNodePath() ?
            MaterialNodeNameToSdfPath(connSchema.GetUpstreamNodePath()->GetTypedValue(0.0f)) :
            SdfPath();
    const TfToken upstreamOutputName = connSchema.GetUpstreamNodeOutputName() ?
                                           connSchema.GetUpstreamNodeOutputName()->GetTypedValue(
                                               0.0f) :
                                           TfToken();

    const auto srcNodeIt = _nodes.find(upstreamNodePath);
    if (srcNodeIt == _nodes.end()) {
      TF_WARN("Ignoring connection from '%s.%s' to '%s.%s', node '%s' was not found",
              upstreamNodePath.GetText(),
              upstreamOutputName.GetText(),
              nodePath.GetText(),
              dstSocketName.GetText(),
              upstreamNodePath.GetText());
      continue;
    }

    const UsdToCyclesMapping *outputMapping = srcNodeIt->second.mapping;
    const std::string outputName = outputMapping ?
                                       outputMapping->parameterName(upstreamOutputName, input) :
                                       upstreamOutputName.GetString();

    ShaderOutput *output = nullptr;
    if (!srcNodeIt->second.translatedOutputs.empty()) {
      /* A sourceCode node resolves its USD outputs through the translated
       * subgraph, keyed by the output name (e.g. "base"). */
      const auto translatedIt = srcNodeIt->second.translatedOutputs.find(upstreamOutputName);
      if (translatedIt != srcNodeIt->second.translatedOutputs.end()) {
        output = translatedIt->second;
      }
      else {
        TF_WARN("Ignoring connection from '%s.%s' to '%s.%s', output '%s' was not translated",
                upstreamNodePath.GetText(),
                upstreamOutputName.GetText(),
                nodePath.GetText(),
                dstSocketName.GetText(),
                upstreamOutputName.GetText());
        continue;
      }
    }
    else if (srcNodeIt->second.scaleBiasColorNode && string_iequals(outputName, "color")) {
      output = srcNodeIt->second.scaleBiasColorNode->output("Vector");
    }
    else if (srcNodeIt->second.scaleBiasAlphaNode && string_iequals(outputName, "alpha")) {
      output = srcNodeIt->second.scaleBiasAlphaNode->output("Value");
    }
    else {
      output = FindOutput(srcNodeIt->second.node, outputName);
    }

    if (!output) {
      TF_WARN("Ignoring connection from '%s.%s' to '%s.%s', output '%s' was not found",
              upstreamNodePath.GetText(),
              upstreamOutputName.GetText(),
              nodePath.GetText(),
              dstSocketName.GetText(),
              outputName.c_str());
      continue;
    }

    shaderGraph->connect(output, input);
  }
}

unique_ptr<ShaderGraph> HdCyclesMaterial::BuildShaderGraph(HdMaterialNetworkSchema network)
{
  _nodes.clear();

  unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();

  HdMaterialNodeContainerSchema nodes = network.GetNodes();

  /* Iterate all the nodes first and build a complete but unconnected graph with parameters set. */
  for (const TfToken &nodeName : nodes.GetNames()) {
    HdMaterialNodeSchema nodeSchema = nodes.Get(nodeName);
    const SdfPath nodePath = MaterialNodeNameToSdfPath(nodeName);
    NodeDesc nodeDesc = {};

    const auto nodeIt = _nodes.find(nodePath);
    /* Create new node only if it does not exist yet. */
    if (nodeIt != _nodes.end()) {
      nodeDesc = nodeIt->second;
    }
    else {
      /* E.g. cycles_principled_bsdf or UsdPreviewSurface. */
      const TfToken nodeTypeIdToken = nodeSchema.GetNodeIdentifier() ?
                                          nodeSchema.GetNodeIdentifier()->GetTypedValue(0.0f) :
                                          TfToken();
      const std::string &nodeTypeId = nodeTypeIdToken.GetString();

      ustring cyclesType(nodeTypeId);
      if (nodeTypeId.starts_with("cycles_") || nodeTypeId.starts_with("cycles:")) {
        /* Native Cycles note embedded in USDShade. */
        cyclesType = nodeTypeId.substr(strlen("cycles_"));
        nodeDesc.mapping = sUsdToCyles->findCycles(cyclesType);
      }
      else {
        /* Check if any remapping is needed (e.g. for USDPreviewSurface to Cycles nodes). */
        nodeDesc.mapping = sUsdToCyles->findUsd(nodeTypeIdToken);
        if (nodeDesc.mapping) {
          cyclesType = nodeDesc.mapping->nodeType();
        }
      }

      /* If it's a native Cycles' node-type, just do the lookup now. */
      if (const NodeType *nodeType = NodeType::find(cyclesType)) {
        nodeDesc.node = graph->create_node(nodeType);
        if (nodeDesc.mapping) {
          nodeDesc.mapping->applySocketDefaults(nodeDesc.node);
        }
        _nodes.emplace(nodePath, nodeDesc);
      }
      else if (TranslateSourceCodeNode(nodeSchema, nodePath, graph.get(), nodeDesc)) {
        /* A Houdini sourceCode node translated to a subgraph; its outputs
         * resolve through nodeDesc.translatedOutputs at connection time. */
        _nodes.emplace(nodePath, nodeDesc);
      }
      else {
        /* Untranslatable: no usable identifier (Houdini exports shaders
         * with an empty sourceAsset, or VEX sourceCode outside the
         * codegen subset), or a type Cycles has no node for. Warn once per
         * path and skip; consumers of its outputs fall back to their
         * defaults, which is the same result upstream's runtime error
         * produced, without the per-sync error noise. */
        if (_untranslatedNodes.insert(nodePath).second) {
          TF_WARN("Could not translate node '%s' (id '%s'); its outputs fall back to defaults",
                  nodePath.GetText(),
                  nodeTypeId.c_str());
        }
        continue;
      }
    }

    /* SourceCode-translated nodes consume their parameters during
     * translation; they have no single node to apply them to. */
    if (nodeDesc.node) {
      UpdateParameters(_nodes[nodePath], nodeSchema.GetParameters(), nodePath, graph.get());
    }
  }

  /* Now that all nodes have been constructed, iterate the network again and build up any
   * connections between nodes. */
  for (const TfToken &nodeName : nodes.GetNames()) {
    const SdfPath nodePath = MaterialNodeNameToSdfPath(nodeName);

    const auto nodeIt = _nodes.find(nodePath);
    if (nodeIt == _nodes.end()) {
      /* Known-untranslatable nodes were warned about during creation. */
      if (_untranslatedNodes.find(nodePath) == _untranslatedNodes.end()) {
        TF_RUNTIME_ERROR("Could not find node '%s' to connect", nodePath.GetText());
      }
      continue;
    }

    UpdateConnections(nodeIt->second, nodes.Get(nodeName), nodePath, graph.get());
  }

  /* Finally connect the terminals to the graph output (Surface, Volume, Displacement). */
  HdMaterialConnectionContainerSchema terminals = network.GetTerminals();
  for (const TfToken &terminalName : terminals.GetNames()) {
    HdMaterialConnectionSchema termSchema = terminals.Get(terminalName);
    const SdfPath upstreamNodePath =
        termSchema.GetUpstreamNodePath() ?
            MaterialNodeNameToSdfPath(termSchema.GetUpstreamNodePath()->GetTypedValue(0.0f)) :
            SdfPath();
    const TfToken upstreamOutputName = termSchema.GetUpstreamNodeOutputName() ?
                                           termSchema.GetUpstreamNodeOutputName()->GetTypedValue(
                                               0.0f) :
                                           TfToken();

    const auto nodeIt = _nodes.find(upstreamNodePath);
    if (nodeIt == _nodes.end()) {
      TF_RUNTIME_ERROR("Could not find terminal node '%s'", upstreamNodePath.GetText());
      continue;
    }

    ShaderNode *const node = nodeIt->second.node;
    if (node == nullptr) {
      /* A sourceCode node cannot be a terminal; there is no single node
       * to close over and no Closure output to connect. */
      if (!nodeIt->second.translatedOutputs.empty()) {
        TF_WARN("Ignoring terminal '%s': node '%s' is a translated sourceCode subgraph",
                terminalName.GetText(),
                upstreamNodePath.GetText());
      }
      continue;
    }

    const char *inputName = nullptr;
    const char *outputName = nullptr;
    if (terminalName == HdMaterialTerminalTokens->surface ||
        terminalName == CyclesMaterialTokens->cyclesSurface)
    {
      inputName = "Surface";
      /* Find default output name based on the node if none is provided. */
      if (node->type->name == "add_closure" || node->type->name == "mix_closure") {
        outputName = "Closure";
      }
      else if (node->type->name == "emission") {
        outputName = "Emission";
      }
      else {
        outputName = "BSDF";
      }
    }
    else if (terminalName == HdMaterialTerminalTokens->displacement ||
             terminalName == CyclesMaterialTokens->cyclesDisplacement)
    {
      /* Atelier patch 0050: UsdPreviewSurface exposes outputs:displacement on
       * the same shader prim as outputs:surface. Connect the synthesized
       * DisplacementNode when inputs:displacement was authored or connected,
       * and skip quietly when the material connects outputs:displacement with
       * no displacement input (standard USD export boilerplate). */
      if (sUsdToCyles->isUsdPreviewSurface(nodeIt->second.mapping)) {
        if (nodeIt->second.displacementNode) {
          if (ShaderInput *dispInput = graph->output()->input("Displacement")) {
            graph->connect(nodeIt->second.displacementNode->output("Displacement"), dispInput);
          }
        }
        continue;
      }
      if (nodeIt->second.mapping) {
        /* Unsupported mapped USD inputs and connections are reported while
         * processing the node. */
        continue;
      }
      inputName = outputName = "Displacement";
    }
    else if (terminalName == HdMaterialTerminalTokens->volume ||
             terminalName == CyclesMaterialTokens->cyclesVolume)
    {
      inputName = outputName = "Volume";
    }

    /* For native Cycles nodes we use the upstream output name as is, for
     * mapping from e.g. UsdPreviewSurface we need to use the default output
     * name that is known to exist. */
    if (!upstreamOutputName.IsEmpty() && nodeIt->second.mapping == nullptr) {
      outputName = upstreamOutputName.GetText();
    }

    ShaderInput *const input = inputName ? graph->output()->input(inputName) : nullptr;
    if (!input) {
      TF_WARN("Could not find terminal input '%s.%s'",
                       upstreamNodePath.GetText(),
                       inputName ? inputName : "<null>");
      continue;
    }

    ShaderOutput *const output = outputName ? FindOutput(node, outputName) : nullptr;
    if (!output) {
      TF_WARN("Could not find terminal output '%s.%s'",
                       upstreamNodePath.GetText(),
                       outputName ? outputName : "<null>");
      continue;
    }

    graph->connect(output, input);
  }

  /* Return no graph if nothing got successfully linked due unsupported nodes,
   * avoids the surface becoming transparent then. */
  bool any_output_linked = false;
  for (ShaderInput *input : graph->output()->inputs) {
    any_output_linked |= input->link != nullptr;
  }
  if (!any_output_linked) {
    _nodes.clear();
    return nullptr;
  }

  return graph;
}

void HdCyclesMaterial::Finalize(HdRenderParam *renderParam)
{
  if (!_shader) {
    return;
  }

  auto *const session = static_cast<HdCyclesSession *>(renderParam);
  const SceneLock lock(renderParam);
  const bool keep_nodes = session->keep_nodes;

  _nodes.clear();
  _untranslatedNodes.clear();

  if (_shaderShared) {
    if (session->ReleaseSharedShader(_shaderDigest, _shader) && !keep_nodes) {
      session->DeleteNode(_shader);
      session->MarkGlobalAttributesDirty();
    }
  }
  else if (!keep_nodes) {
    session->DeleteNode(_shader);
    session->MarkGlobalAttributesDirty();
  }
  _shader = nullptr;
  _shaderDigest.clear();
  _shaderShared = false;
}

HDCYCLES_NAMESPACE_CLOSE_SCOPE
