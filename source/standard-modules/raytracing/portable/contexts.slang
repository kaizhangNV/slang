implementing portable;

namespace rt
{

/// Describes the acceleration structure and shader-record data used by a stage.
public interface IStageContext
{
    /// Names the AS type used for the incoming ray. Hit stages use its topology to select
    /// instance accessors, and hit and miss stages use its motion mode to expose ray time.
    /// The shader receives traversal data through its input view.
    [KnownBuiltin("RayTracingContextAS")]
    associatedtype AS : IAccelerationStructure;

    /// Describes the host-supplied record bytes that this stage reads through `input.record`.
    ///
    /// @par Constraints
    /// This associated type has no conformance constraint. Use `void` when the stage has no
    /// record data. For a non-void type, the application must supply matching record data using
    /// the target's record layout; this declaration does not validate the host allocation.
    [KnownBuiltin("RayTracingContextRecord")]
    associatedtype Record;
}

/// Describes a stage context whose stages read and write a ray payload.
///
/// Closest-hit, any-hit, and miss stages use this payload contract. Intersection stages can also
/// access the payload on Metal and CUDA/OptiX, where the target supports it.
/// A miss shader needs no primitive-specific state because traversal found no accepted hit, so
/// `IPayloadContext` is its complete contract and no separate `IMissContext` is needed. It may also
/// reuse an `IHitContext` when it shares that context's payload and record types.
public interface IPayloadContext : IStageContext
{
    /// Describes the mutable ray payload exchanged between a trace call and its hit or miss stage.
    ///
    /// @par Constraints
    /// This associated type has no conformance constraint. An explicit trace payload and the
    /// receiving stage's payload must have the same type. The no-payload trace overload supplies
    /// an internal empty value; post-link lowering must normalize it with the reached stages'
    /// empty payload types. Intersection shaders can access the payload only on CUDA/OptiX
    /// and Metal. Empty structs are valid payload types; the target ABI determines their
    /// physical storage.
    [KnownBuiltin("RayTracingContextPayload")]
    associatedtype Payload;
}

/// Describes the primitive and payload contract shared by every stage in one hit group.
///
/// Conformance to `IPayloadContext` supplies the inherited `AS`, `Record`, and `Payload`
/// requirements. The hit group requires its stage contexts to equal this complete context type.
public interface IHitContext : IPayloadContext
{
    /// Selects the geometry kind and the attributes exposed by the hit-stage inputs.
    ///
    /// @par Constraints
    /// Must conform to the sealed `IIntersectionPrimitive` interface. Select `TrianglePrimitive`,
    /// `CurvePrimitive`, or `BoundingBoxPrimitive<CustomAttributes>`. An intersection shader
    /// additionally requires `ICustomIntersectionPrimitive`; `NoIntersection` instead requires
    /// `IBuiltinIntersectionPrimitive`. Those stage constraints restrict this selection when a
    /// hit group is assembled.
    [KnownBuiltin("RayTracingContextPrimitive")]
    associatedtype Primitive : IIntersectionPrimitive;
}

/// Describes the data and record types used by a callable stage.
///
/// The callable context names its AS type so `RayTracer.callShader` can check it against the schema.
public interface ICallableContext : IStageContext
{
    /// Describes the mutable data supplied by shader code to `RayTracer.callShader`.
    /// The callable stage reads and updates that argument through `input.data`, and the caller
    /// observes those updates when the call returns.
    ///
    /// @par Constraints
    /// This associated type has no conformance constraint. The argument passed to `callShader`
    /// and the receiving callable stage must use the same callable-data type.
    [KnownBuiltin("RayTracingContextCallableData")]
    associatedtype CallableData;
}

} // namespace rt
