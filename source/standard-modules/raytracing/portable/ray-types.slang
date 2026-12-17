implementing portable;

namespace rt
{

/// Identifies the motion supported by a portable acceleration structure.
///
/// Applications select one of the standard motion types below. The interface is sealed because
/// lowering must map each motion model to a known target ABI.
///
/// @par Constraints
/// Only the standard library can add conforming types. Selecting a motion type also selects its
/// target and shader-stage capability requirements.
[sealed]
public interface IRayMotion {}

/// Marks a motion model that exposes the ray time through stage-input properties.
///
/// This compiler-owned distinction lets the input API omit `time` for `NoMotion` while sharing the
/// same property implementation between the supported motion-enabled models.
///
/// @par Constraints
/// Inherits `IRayMotion` and is sealed. `PrimitiveMotion`, `InstanceMotion`, and
/// `PrimitiveAndInstanceMotion` satisfy this contract; `NoMotion` does not.
[sealed]
public interface IEnabledRayMotion : IRayMotion {}

/// Selects ordinary traversal without a ray-time parameter.
///
/// @par Constraints
/// Conforms to `IRayMotion`, but not `IEnabledRayMotion`, so hit and miss inputs do not expose
/// `time` for this motion model.
[KnownBuiltin("RayTracingNoMotion")]
public struct NoMotion : IRayMotion {}

/// Selects Metal primitive motion without moving acceleration-structure instances.
///
/// @par Constraints
/// Conforms to `IEnabledRayMotion` and requires Metal library version 2.4 or later.
[require(metallib_2_4)]
[KnownBuiltin("RayTracingPrimitiveMotion")]
public struct PrimitiveMotion : IEnabledRayMotion {}

/// Selects instance motion and passes `RayTraversalDesc.time` to native traversal.
///
/// Vulkan and OptiX carry the time in their motion trace operation. Metal uses it with a
/// motion-enabled intersector. The D3D `TraceRay` operation has no ray-time parameter, so D3D
/// programs use `NoMotion` instead; this capability requirement excludes D3D.
///
/// @par Constraints
/// Conforms to `IEnabledRayMotion` and requires `portable_raytracing_instance_motion`.
[require(portable_raytracing_instance_motion)]
[KnownBuiltin("RayTracingInstanceMotion")]
public struct InstanceMotion : IEnabledRayMotion {}

/// Selects Metal traversal with both primitive and instance motion enabled.
///
/// @par Constraints
/// Conforms to `IEnabledRayMotion` and requires Metal library version 2.4 or later.
[require(metallib_2_4)]
[KnownBuiltin("RayTracingPrimitiveAndInstanceMotion")]
public struct PrimitiveAndInstanceMotion : IEnabledRayMotion {}

/// Describes a ray origin, interval, and direction.
///
/// This alias reuses the existing ray representation in the core module so trace calls need no
/// data conversion. Its fields are defined as follows:
///
/// ```slang
/// struct RayDesc
/// {
///     float3 Origin;
///     float TMin;
///     float3 Direction;
///     float TMax;
/// };
/// ```
///
/// @par Origin
/// The `float3` ray origin, expressed in the coordinate space of the acceleration structure passed
/// to the trace call. This alias adds no constraint to the core field.
///
/// @par TMin
/// The `float` lower bound of the ray parameter used for traversal. The caller supplies an interval
/// valid for the selected native traversal operation; this alias adds no range validation.
///
/// @par Direction
/// The `float3` ray direction in the same coordinate space as `Origin`. A point at parameter `t`
/// is `Origin + t * Direction`; this alias does not normalize or constrain the vector.
///
/// @par TMax
/// The `float` upper bound of the ray parameter used for traversal. The caller supplies an interval
/// valid for the selected native traversal operation; this alias adds no range validation.
///
/// @par Constraints
/// Exactly the core `RayDesc` type, with no additional conformance or representation requirement.
public typealias RayDesc = RayDesc;

/// Supplies the per-call traversal controls and native SBT selectors.
///
/// A program schema defines which stage programs are available. The descriptor fixes the geometry
/// multiplier; `rayType` and `missIndex` select runtime records from the host-built SBT. `time` is
/// consumed when tracing a motion-enabled acceleration structure.
public struct RayTraversalDesc
{
    /// Supplies the ray origin, direction, and traversal interval.
    ///
    /// @par Constraints
    /// Uses the core `RayDesc` representation. Coordinates are relative to the acceleration
    /// structure passed to the trace call; this field adds no validation to the native ray data.
    public RayDesc ray;

    /// Supplies the sampling time for a motion-enabled trace call.
    ///
    /// @par Constraints
    /// Consumed when the selected AS motion type implements `IEnabledRayMotion`. The caller must
    /// use the time domain expected by the target acceleration structure.
    public float time;

    /// Combines the core module's `RAY_FLAG` constants with bitwise OR; `RAY_FLAG` is a `uint`.
    ///
    /// `RAY_FLAG_NONE` selects default traversal. The other constants control:
    /// - Opacity: `RAY_FLAG_FORCE_OPAQUE` disables any-hit execution;
    ///   `RAY_FLAG_FORCE_NON_OPAQUE` treats geometry as non-opaque.
    /// - Early exit: `RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH` accepts the first hit found.
    /// - Stage execution: `RAY_FLAG_SKIP_CLOSEST_HIT_SHADER` skips the closest-hit stage.
    /// - Face culling: `RAY_FLAG_CULL_BACK_FACING_TRIANGLES` and
    ///   `RAY_FLAG_CULL_FRONT_FACING_TRIANGLES` exclude the selected triangle faces.
    /// - Opacity culling: `RAY_FLAG_CULL_OPAQUE` and `RAY_FLAG_CULL_NON_OPAQUE` exclude the
    ///   selected geometry opacity.
    /// - Geometry culling: `RAY_FLAG_SKIP_TRIANGLES` and `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES`
    ///   exclude the selected geometry kind.
    /// - Opacity micromaps: `RAY_FLAG_FORCE_OMM_2_STATE` treats unknown opaque and unknown
    ///   transparent states as opaque and transparent, respectively, on supporting targets.
    ///
    /// @par Constraints
    /// The caller must select flag combinations supported by the target's traversal operation.
    /// This field has type `RAY_FLAG` and does not itself validate combinations or target support.
    public RAY_FLAG rayFlags;

    /// Selects which instances traversal can consider using their instance masks.
    ///
    /// @par Constraints
    /// Uses a `uint`; the caller must choose mask bits supported by the native traversal API and
    /// consistent with the instance masks stored in the acceleration structure.
    public uint instanceMask;

    /// Selects the ray-type column of the descriptor's hit-record table.
    ///
    /// @par Constraints
    /// Uses a runtime `uint`, not a schema-list index. The caller supplies a valid ray type for the
    /// descriptor and a compatible host-built table. This field adds no runtime bounds check.
    public uint rayType;

    /// Selects the miss record used when traversal finds no accepted hit.
    ///
    /// @par Constraints
    /// Uses a runtime `uint`, not a type position in the schema's miss-shader list. The caller
    /// must select a valid miss record in the host-built shader binding table.
    public uint missIndex;
}

/// Identifies the topology and motion supported by a portable acceleration structure.
///
/// Metal includes motion in the shader type of a bound acceleration structure. If each trace
/// chose its own motion mode, two calls could require different types for the same binding.
/// Declaring `Motion` on the AS gives the bound resource, the intersector, and separately
/// compiled intersection callbacks consistent motion tags.
///
/// On Metal, the host fills the same two argument-buffer fields for every motion mode. It
/// supplies a compatible native AS and a pointer to that AS's instance contribution data for
/// hit-record lookup. For example, an `AccelerationStructure<InstanceMotion>` binding expects
/// `acceleration_structure<instancing, instance_motion>` in the native AS field.
///
/// D3D keeps its acceleration-structure SRV, Vulkan (SPIR-V) its acceleration-structure
/// descriptor, and OptiX its `OptixTraversableHandle`. Each target uses the same host binding
/// for every motion mode it supports.
///
/// @par Constraints
/// Only the standard library can add conforming types so the compiler can map each topology
/// and motion mode to its native representation.
[sealed]
public interface IAccelerationStructure
{
    /// Selects whether primitives, instances, both, or neither can move. Each ray can sample
    /// the same motion-enabled AS at a different `RayTraversalDesc.time`, including zero.
    associatedtype Motion : IRayMotion;
}

/// Selects the scalar instance accessors for every motion mode of the portable two-level AS.
[sealed]
internal interface ITwoLevelAccelerationStructure : IAccelerationStructure {}

/// Represents two-level TLAS-to-BLAS traversal, or Metal IAS-to-primitive-AS traversal.
///
/// On native ray-tracing targets this has the same representation as the core
/// `RaytracingAccelerationStructure`. On Metal the host binds an argument buffer containing
/// the native acceleration structure and its instance-contribution data. Keeping them together
/// lets one trace program select different acceleration structures with different instance data.
/// The core type retains its native Metal representation for APIs such as `RayQuery`.
///
/// @tparam M Motion supported by this AS, defaulting to `NoMotion`.
/// @par Constraints
/// Conforms to the sealed `IAccelerationStructure` contract. `Handle` can be stored in ordinary
/// buffer data and resolves to this resource through the usual descriptor-handle operations.
__intrinsic_type(RaytracingAccelerationStructure, 2)
[KnownBuiltin("RayTracingAccelerationStructure")]
public struct AccelerationStructure<M : IRayMotion = NoMotion>
    : ITwoLevelAccelerationStructure, __IDynamicResourceCastable<__DynamicResourceKind.General>
{
    public typealias Motion = M;
    public static const DescriptorKind kind = DescriptorKind.AccelerationStructure;
    public static const DescriptorAccess descriptorAccess = DescriptorAccess.Read;
    public typealias Handle = DescriptorHandle<AccelerationStructure<M>>;

    // Match kConversionCost_ImplicitDereference in the core resource Handle constructors.
    __implicit_conversion(10)
    [ForceInline]
    public __init(Handle handle)
    {
        return getDescriptorFromHandle(handle);
    }
}

/// Refines `IAccelerationStructure` for handles with a maximum traversal depth.
///
/// Extension lookup cannot infer a depth appearing only in a nested associated-type equality.
/// This internal contract lets those extensions select the whole handle family without requiring
/// shader code to supply a second depth argument when reading an instance path.
///
/// @par Constraints
/// Internal and sealed. Every conforming type is also an `IAccelerationStructure`.
/// `MultiLevelAccelerationStructure<N>` supplies this conformance; the portable
/// `AccelerationStructure` type does not.
[sealed]
internal interface IMultiLevelAccelerationStructure : IAccelerationStructure
{
    /// Gives the maximum depth, including the primitive acceleration structure and instance levels.
    ///
    /// @par Constraints
    /// Requires a static `uint` constant. The multilevel handle supplies its `maxLevelCount`
    /// argument; this interface does not impose a separate numeric bound.
    static const uint levelCount;
}

/// Represents Metal traversal with an explicit maximum acceleration-structure depth.
///
/// `maxLevelCount` includes the primitive acceleration structure and every instance level on the
/// path to it. One represents direct primitive-AS traversal, two uses ordinary instancing,
/// and larger values enable Metal's multi-level traversal. A hit path therefore contains at most `maxLevelCount - 1`
/// instances. Like `AccelerationStructure`, this binds a Metal argument buffer containing the
/// native acceleration structure and its instance-contribution data for the whole path.
///
/// @tparam maxLevelCount Maximum depth, including the final primitive acceleration structure.
/// This integer parameter is a type-level constant, not the runtime number of instances hit.
/// @tparam M Motion supported by this AS, defaulting to `NoMotion`.
///
/// @par Constraints
/// Requires Metal and conforms to the internal `IMultiLevelAccelerationStructure` contract,
/// which inherits `IAccelerationStructure`. The level count must be in [1, 32]. A generic or
/// link-time count is checked when specialization or linking supplies its concrete value.
[require(metal)]
__intrinsic_type(RaytracingAccelerationStructure)
[KnownBuiltin("RayTracingMultiLevelAccelerationStructure")]
public struct MultiLevelAccelerationStructure<let maxLevelCount : int, M : IRayMotion = NoMotion>
    : IMultiLevelAccelerationStructure
{
    public typealias Motion = M;

    /// Gives the maximum acceleration-structure depth, including the primitive level.
    ///
    /// @par Constraints
    /// Implements `IMultiLevelAccelerationStructure.levelCount` as a static `uint` constant equal
    /// to `maxLevelCount`. A hit contains at most `levelCount - 1` instance entries; this constant
    /// does not describe the actual path length of a particular hit.
    public static const uint levelCount = maxLevelCount;
}

/// Reads candidate or committed triangle orientation from the current Metal invocation.
[require(metal, portable_anyhit_closesthit)]
__intrinsic_op(metalRTGetTriangleFrontFacing)
internal bool __metalRTGetTriangleFrontFacing();

/// Exposes the built-in attributes of a triangle hit as a zero-storage property view.
///
/// Each property maps independently to native stage state; the aggregate is not transported as one
/// ABI parameter.
public struct TriangleData
{
    /// Reads the two barycentric coordinates supplied for the triangle hit.
    ///
    /// @par Constraints
    /// Requires `portable_anyhit_closesthit`, so access is available only in supported
    /// any-hit and closest-hit stages. The coordinates describe built-in triangle intersection
    /// state, rather than application-defined procedural attributes.
    ///
    /// Native adapters read this value from their triangle hit attributes. Metal adapters obtain
    /// it from candidate or committed-hit state.
    [require(portable_anyhit_closesthit)]
    public property float2 barycentricCoord
    {
        __intrinsic_op(portableRTGetTriangleBarycentricCoord)
        get;
    }

    /// Reports whether the ray hit the triangle's front face according to native face orientation.
    ///
    /// @par Constraints
    /// Requires `portable_anyhit_closesthit`, so access is available only in supported
    /// any-hit and closest-hit stages. Reads built-in triangle state for the current hit.
    ///
    /// Metal adapters supply candidate or committed-hit facing state independently of barycentrics.
    [require(portable_anyhit_closesthit)]
    public property bool frontFacing
    {
        get
        {
            __target_switch
            {
            case hlsl:
            case glsl:
            case spirv:
            case cuda:
                return HitKind() == HIT_KIND_TRIANGLE_FRONT_FACE;
            case metal:
                return __metalRTGetTriangleFrontFacing();
            }
        }
    }
}

/// Exposes Metal's built-in curve parameter as a zero-storage property view.
///
/// @par Constraints
/// Requires Metal library version 3.1 or later. `CurvePrimitive.Attributes` selects this view for
/// built-in curve hits.
[require(metallib_3_1)]
public struct CurveData
{
    /// Reads the native curve parameter at the hit point.
    ///
    /// @par Constraints
    /// Uses a `float` and inherits `CurveData`'s Metal library version 3.1 requirement. The getter
    /// has no additional declared stage or numeric-range constraint.
    ///
    /// Metal adapters supply this value from candidate or committed curve data.
    public property float parameter
    {
        __intrinsic_op(portableRTGetCurveParameter)
        get;
    }
}

/// Associates a known geometry kind with the attributes read by its hit stages.
///
/// The interface is sealed because primitive selection controls native signatures and Metal
/// intersection tags. Applications select one of the standard primitive types below.
[sealed]
public interface IIntersectionPrimitive
{
    /// Names the attributes read by the primitive's any-hit and closest-hit stages.
    ///
    /// @par Constraints
    /// This associated type has no conformance constraint. Built-in primitives select their
    /// zero-storage `TriangleData` or `CurveData` view; procedural primitives select the value
    /// type reported by their intersection shader.
    [KnownBuiltin("RayTracingPrimitiveAttributes")]
    associatedtype Attributes;
}

/// Marks primitives whose intersection is supplied by the target instead of a user shader.
///
/// The interface is sealed so `NoIntersection` can use it to admit exactly the built-in triangle
/// and curve primitives. A procedural bounding box must instead provide an intersection shader
/// that reports an actual hit.
/// For example, a context with `Primitive = TrianglePrimitive` can select `NoIntersection`;
/// one with `Primitive = BoundingBoxPrimitive<MyAttributes>` fails that generic constraint.
///
/// @par Constraints
/// Inherits `IIntersectionPrimitive`, including its `Attributes` requirement, and is sealed.
[sealed]
public interface IBuiltinIntersectionPrimitive : IIntersectionPrimitive {}

/// Marks procedural primitives whose intersection stage reports application-defined attributes.
///
/// `IIntersectionShader` requires this category: a `BoundingBoxPrimitive<MyAttributes>` context
/// supplies the `MyAttributes` value that its intersection shader reports. The any-hit and
/// closest-hit inputs read that value through `attributes`; built-in primitives expose their
/// built-in attribute views through the same property but cannot provide an intersection shader.
///
/// @par Constraints
/// Inherits `IIntersectionPrimitive`, including its `Attributes` requirement, and is sealed.
/// `BoundingBoxPrimitive<CustomAttributes>` supplies this conformance; built-in primitives do not.
[sealed]
public interface ICustomIntersectionPrimitive : IIntersectionPrimitive {}

/// Selects hardware triangle intersection and the built-in `TriangleData` view.
///
/// @par Constraints
/// Conforms to `IBuiltinIntersectionPrimitive`, so a matching hit group uses `NoIntersection`.
[KnownBuiltin("RayTracingTrianglePrimitive")]
public struct TrianglePrimitive : IBuiltinIntersectionPrimitive
{
    /// Selects the built-in triangle attribute view for matching hit-stage inputs.
    ///
    /// @par Constraints
    /// Implements `IIntersectionPrimitive.Attributes` with exactly `TriangleData`. Access to that
    /// view's properties is subject to their any-hit and closest-hit capability requirements.
    public typealias Attributes = TriangleData;
}

/// Selects Metal's built-in curve intersection and `CurveData` view.
///
/// @par Constraints
/// Conforms to `IBuiltinIntersectionPrimitive`, so a matching hit group uses `NoIntersection`.
/// Requires Metal library version 3.1 or later.
[require(metallib_3_1)]
[KnownBuiltin("RayTracingCurvePrimitive")]
public struct CurvePrimitive : IBuiltinIntersectionPrimitive
{
    /// Selects the built-in curve attribute view for matching hit-stage inputs.
    ///
    /// @par Constraints
    /// Implements `IIntersectionPrimitive.Attributes` with exactly `CurveData`, which also
    /// requires Metal library version 3.1 or later.
    public typealias Attributes = CurveData;
}

/// Selects procedural AABB intersection with application-defined hit attributes.
///
/// An intersection stage reports `CustomAttributes`; the matching any-hit and closest-hit stages
/// read that same type through their stage input.
///
/// @par Temporary Metal limitation
/// `CustomAttributes` must fit in 32 bytes, including padding in its native Metal layout.
/// For example, two `float4` values fit exactly. A separately compiled intersection shader
/// cannot see the other hit groups, so it and the caller reserve the same fixed-size slot
/// for the accepted hit. We plan to lift this limit soon.
///
/// @tparam CustomAttributes Attribute value type passed to `reportHit` and read by the matching
/// any-hit and closest-hit stages. The parameter has no declared conformance constraint.
///
/// @par Constraints
/// Conforms to `ICustomIntersectionPrimitive`. A matching hit group must supply an intersection
/// shader; `NoIntersection` requires a built-in primitive and cannot be selected for this type.
[KnownBuiltin("RayTracingBoundingBoxPrimitive")]
public struct BoundingBoxPrimitive<CustomAttributes> : ICustomIntersectionPrimitive
{
    /// Selects the application-defined attributes reported by the intersection shader.
    ///
    /// @par Constraints
    /// Implements `IIntersectionPrimitive.Attributes` with exactly `CustomAttributes`. The
    /// matching intersection stage must report values of that same type.
    public typealias Attributes = CustomAttributes;
}

} // namespace rt
