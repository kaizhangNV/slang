implementing portable;

/// Reserves `bytes` in each Metal ray payload for the accepted procedural hit's attributes.
/// See `rt::IHitGroup` for how to select a capacity across a schema.
__attributeTarget(StructDecl)
attribute_syntax [__MetalHitAttributeCapacity(bytes: int)] : MetalHitAttributeCapacityAttribute;

namespace rt
{

/// Describes the closest-hit, any-hit, and intersection stages available as one logical hit group.
///
/// The group describes executable code and its shared context, not a physical SBT record. A host
/// may place the same group in any number of records and provide different `Context.Record` values.
///
/// Metal reserves 32 bytes per ray for the attributes of the accepted procedural hit. Different
/// groups may report different types. Each type's native Metal representation must fit in the
/// slot. For example, a group that reports 48 bytes can use `[__MetalHitAttributeCapacity(64)]`.
/// Apply the same capacity to every hit group in that schema, including triangle groups. This
/// gives all native intersection callbacks the same ray-data layout for a given user payload.
/// If you compile a callback separately from RayGen, put the same attribute on the shader
/// struct that implements procedural Intersection or triangle/curve AnyHit. For example, a
/// standalone triangle AnyHit in the 64-byte schema must also declare 64, even though it never
/// writes procedural attributes. When the callback and trace compile together, the compiler
/// can read the capacity from the hit group.
/// This annotation is temporary until the compiler can specialize callbacks with the entire schema.
public interface IHitGroup
{
    /// Defines the payload, primitive, and shader-record types shared by the hit stages.
    ///
    /// @par Constraints
    /// Must conform to `IHitContext`. Each of `ClosestHit.Context`, `AnyHit.Context`, and
    /// `Intersection.Context` must equal this type.
    [KnownBuiltin("RayTracingHitGroupContext")]
    associatedtype Context : IHitContext;

    /// Selects the closest-hit implementation, or `NoClosestHit<Context>` to omit that stage.
    ///
    /// @par Constraints
    /// Must conform to `IClosestHitShader`, with `ClosestHit.Context == Context`.
    [KnownBuiltin("RayTracingHitGroupClosestHit")]
    associatedtype ClosestHit : IClosestHitShader;

    /// Selects the any-hit implementation, or `NoAnyHit<Context>` to omit that stage.
    ///
    /// @par Constraints
    /// Must conform to `IAnyHitShader`, with `AnyHit.Context == Context`.
    [KnownBuiltin("RayTracingHitGroupAnyHit")]
    associatedtype AnyHit : IAnyHitShader;

    /// Selects a procedural intersection implementation or the hardware-intersection placeholder.
    ///
    /// @par Constraints
    /// Must conform to `IIntersectionStage`, with `Intersection.Context == Context`. Procedural
    /// implementations conform to `IIntersectionShader`; hardware-intersected primitives use
    /// `NoIntersection<Context>`.
    [KnownBuiltin("RayTracingHitGroupIntersection")]
    associatedtype Intersection : IIntersectionStage;
    __constraint ClosestHit.Context == Context;
    __constraint AnyHit.Context == Context;
    __constraint Intersection.Context == Context;
}

/// Represents a compile-time list of `IHitGroup` implementation types.
///
/// Use this interface as a generic or associated-type constraint. Supply `HitGroupList<...>` for
/// explicit entries or `EmptyHitGroupList` (an alias for `HitGroupList<>`) for an empty list.
/// It is sealed because the compiler reads the `HitGroupList` type pack directly; the interface
/// provides no way for a user-defined list to expose its entries.
[sealed]
public interface IHitGroupList
{
    /// Gives the number of hit-group types in the list.
    ///
    /// @par Constraints
    /// Must be a compile-time constant equal to the number of entries, including zero for an
    /// empty list.
    static const int count;
}

/// Represents a compile-time list of `IMissShader` implementation types.
///
/// Use this interface as a generic or associated-type constraint. Supply `MissShaderList<...>` for
/// explicit entries or `EmptyMissShaderList` (an alias for `MissShaderList<>`) for an empty list.
/// It is sealed because the compiler reads the `MissShaderList` type pack directly; the interface
/// provides no way for a user-defined list to expose its entries.
[sealed]
public interface IMissShaderList
{
    /// Gives the number of miss-stage types in the list.
    ///
    /// @par Constraints
    /// Must be a compile-time constant equal to the number of entries, including zero for an
    /// empty list.
    static const int count;
}

/// Represents a compile-time list of `ICallableShader` implementation types.
///
/// Use this interface as a generic or associated-type constraint. Supply `CallableShaderList<...>`
/// for explicit entries or `EmptyCallableShaderList` (an alias for `CallableShaderList<>`) for an
/// empty list. It is sealed because the compiler reads the `CallableShaderList` type pack
/// directly; the interface provides no way for a user-defined list to expose its entries.
[sealed]
public interface ICallableShaderList
{
    /// Gives the number of callable-stage types in the list.
    ///
    /// @par Constraints
    /// Must be a compile-time constant equal to the number of entries, including zero for an
    /// empty list.
    static const int count;
}

/// Lists the hit-group implementations available to a trace program schema.
///
/// The planned target layout assigns dense function indices in declaration order across the
/// schema's entire hit section, including groups with different payload types. These indices do
/// not determine where a host places records in the runtime SBT.
/// @tparam Group The type pack of hit-group implementations in declaration order.
///
/// @par Constraints
/// Every type in `Group` must conform to `IHitGroup`. This list conforms to `IHitGroupList`.
[KnownBuiltin("RayTracingHitGroupList")]
public struct HitGroupList<each Group> : IHitGroupList
    where expand each Group : IHitGroup
{
    /// Gives the number of hit-group types in `Group`.
    ///
    /// @par Constraints
    /// A compile-time constant equal to `countof(Group)`, including zero for an empty pack.
    public static const int count = countof(Group);
}

/// Lists the miss-stage implementations available to a trace program schema.
///
/// The planned target layout assigns dense function indices in declaration order across the
/// schema's entire miss section, including shaders with different payload types. Runtime miss
/// record indices remain host-selected positions in one shared miss section.
/// @tparam Shader The type pack of miss-stage implementations in declaration order.
///
/// @par Constraints
/// Every type in `Shader` must conform to `IMissShader`. This list conforms to `IMissShaderList`.
[KnownBuiltin("RayTracingMissShaderList")]
public struct MissShaderList<each Shader> : IMissShaderList
    where expand each Shader : IMissShader
{
    /// Gives the number of miss-stage types in `Shader`.
    ///
    /// @par Constraints
    /// A compile-time constant equal to `countof(Shader)`, including zero for an empty pack.
    public static const int count = countof(Shader);
}

/// Lists the callable-stage implementations available to a trace program schema.
///
/// Declaration order determines the program-wide dense function index.
/// @tparam Shader The type pack of callable-stage implementations in declaration order.
///
/// @par Constraints
/// Every type in `Shader` must conform to `ICallableShader`. This list conforms to
/// `ICallableShaderList`.
[KnownBuiltin("RayTracingCallableShaderList")]
public struct CallableShaderList<each Shader> : ICallableShaderList
    where expand each Shader : ICallableShader
{
    /// Gives the number of callable-stage types in `Shader`.
    ///
    /// @par Constraints
    /// A compile-time constant equal to `countof(Shader)`, including zero for an empty pack.
    public static const int count = countof(Shader);
}

/// Names an empty list of hit-group types.
///
/// @par Constraints
/// Identical to `HitGroupList<>`; conforms to `IHitGroupList` with `count == 0`.
public typealias EmptyHitGroupList = HitGroupList<>;

/// Names an empty list of miss-shader types.
///
/// @par Constraints
/// Identical to `MissShaderList<>`; conforms to `IMissShaderList` with `count == 0`.
public typealias EmptyMissShaderList = MissShaderList<>;

/// Names an empty list of callable-shader types.
///
/// @par Constraints
/// Identical to `CallableShaderList<>`; conforms to `ICallableShaderList` with `count == 0`.
public typealias EmptyCallableShaderList = CallableShaderList<>;

/// Describes the finite set of ray-tracing code available to one linked program.
///
/// The schema contains no physical SBT positions. Reflection maps these entry types to target
/// identifiers or link-specific function indices that the host writes into runtime records.
/// Each section names an explicit list or the corresponding empty-list alias.
public interface ITraceProgramSchema
{
    /// Selects the type of acceleration structure passed to `RayTracer.trace`. Its topology
    /// and motion mode determine the traversal operation and Metal intersection callback tags.
    [KnownBuiltin("RayTracingProgramAS")]
    associatedtype AS : IAccelerationStructure;

    /// Selects the finite list of hit groups available to this program.
    ///
    /// @par Constraints
    /// Must conform to the sealed `IHitGroupList`: use `HitGroupList<...>` or `EmptyHitGroupList`.
    [KnownBuiltin("RayTracingProgramHitGroups")]
    associatedtype HitGroups : IHitGroupList;

    /// Selects the finite list of miss stages available to this program.
    ///
    /// @par Constraints
    /// Must conform to the sealed `IMissShaderList`: use `MissShaderList<...>` or
    /// `EmptyMissShaderList`.
    [KnownBuiltin("RayTracingProgramMissShaders")]
    associatedtype MissShaders : IMissShaderList;

    /// Selects the finite list of callable stages available to this program.
    ///
    /// @par Constraints
    /// Must conform to the sealed `ICallableShaderList`: use `CallableShaderList<...>` or
    /// `EmptyCallableShaderList`.
    [KnownBuiltin("RayTracingProgramCallableShaders")]
    associatedtype CallableShaders : ICallableShaderList;
}

} // namespace rt
