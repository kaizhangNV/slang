#pragma once

#include "core/slang-common.h"
#include "core/slang-dictionary.h"
#include "slang-profile.h"

namespace Slang
{

struct IRType;
struct IRInst;
class DiagnosticSink;
namespace PortableRT
{
struct Schema;
struct SchemaStage;
} // namespace PortableRT

static constexpr UInt kMetalRTDefaultHitAttributeCapacity = 32;

// Zero marks a selected provider shared by schemas with different capacities. Diagnose the
// conflict only if a native callback for that provider is one of this compilation's entries.
using MetalRTCallbackCapacities = Dictionary<KeyValuePair<IRType*, Stage>, UInt>;

// Returns zero when the hit group or native callback provider has no capacity annotation.
UInt getDeclaredMetalHitAttributeCapacity(IRType* type);

bool resolveMetalRTHitAttributeCapacity(
    const PortableRT::Schema& schema,
    IRInst* useSite,
    DiagnosticSink* sink,
    UInt& outCapacity);

bool resolveMetalRTStageHitAttributeCapacity(
    const MetalRTCallbackCapacities& callbackCapacities,
    const PortableRT::SchemaStage& stage,
    DiagnosticSink* sink,
    UInt& outCapacity);

/// Encodes the shared native tags inferred for one Metal descriptor. These internal bit values
/// select the native tag names written by the Metal emitter.
enum class MetalRTTag : UInt
{
    Instancing = 1 << 0,
    TriangleData = 1 << 1,
    CurveData = 1 << 2,
    WorldSpaceData = 1 << 3,
    PrimitiveMotion = 1 << 4,
    InstanceMotion = 1 << 5,
    ExtendedLimits = 1 << 6,
};

/// Identifies the inputs in each stage's fixed visible-function signature. Every provider accepts
/// the contract's inputs, including values its implementation does not read.
enum class MetalRTStageRequirement : UInt
{
    None = 0,
    HitAttributes = 1 << 0,
    TriangleBarycentricCoord = 1 << 1,
    TriangleFrontFacing = 1 << 2,
    CurveParameter = 1 << 3,
    Distance = 1 << 4,
    HitKind = 1 << 5,
    WorldSpaceOrigin = 1 << 6,
    WorldSpaceDirection = 1 << 7,
    Record = 1 << 8,
    CallableDispatch = 1 << 9,
    PrimitiveIndex = 1 << 10,
    GeometryIndex = 1 << 11,
    ObjectSpaceRay = 1 << 14,
    ObjectToWorld = 1 << 15,
    WorldToObject = 1 << 16,
    InstanceCount = 1 << 17,
    InstanceIndexAtLevel = 1 << 18,
    InstanceIDAtLevel = 1 << 19,
};

/// Identifies fields of the fixed invocation context shared by a VFT caller and its receiver.
/// Field keys retain these roles through legalization; consumers never infer a role from a
/// generated field name or position. Payload and record fields contain erased addresses.
enum class MetalRTInvocationField : UInt
{
    Data,
    HitAttributes,
    Distance,
    HitKind,
    Barycentrics,
    FrontFacing,
    CurveParameter,
    WorldOrigin,
    WorldDirection,
    PrimitiveIndex,
    GeometryIndex,
    InstanceCount,
    InstanceIndices,
    InstanceIDs,
    ObjectOrigin,
    ObjectDirection,
    ObjectToWorld,
    WorldToObject,
    Record,
    Descriptor,
    Records,
    MinDistance,
    RayTime,
    RayFlags,
    DispatchIndex,
    DispatchDimensions,
    GlobalResources,
};

/// Selects the native geometry annotation or an intersector geometry assumption. Unknown means
/// the schema contains multiple primitive kinds and the intersector must not assume one kind.
enum class MetalRTGeometryKind : UInt
{
    Unknown,
    Triangle,
    Curve,
    BoundingBox,
};

/// Defines the stable argument-buffer IDs of a physical TraceProgramDescriptor. Each field
/// occupies eight bytes; CandidateResources is an inline struct containing one AnyHit VFT.
/// Unused fields stay present, keeping the descriptor size at 48 bytes for every schema.
enum class MetalRTDescriptorResource : UInt
{
    Tables = 0,
    MissVisibleFunctionTable = 1,
    ClosestHitVisibleFunctionTable = 2,
    CallableVisibleFunctionTable = 3,
    Records = 4,
    CandidateResources = 5,
    Count,
};

/// Defines the header words containing byte offsets into the host-built records buffer.
/// Instance contributions belong to the acceleration structure, not this program's records.
enum class MetalRTRecordSection : UInt
{
    Hit = 0,
    Miss = 1,
    Callable = 2,
};

/// Slang's Metal record ABI allows application Record data to require up to 16-byte alignment.
/// A hit record starts with two 32-bit VFT indices (closest-hit and procedural any-hit).
/// A miss or callable record needs one. Placing data immediately after the indices would
/// put it at byte 8 or 4. Pad the header to four words so the data starts at byte 16 of the
/// aligned record and meets every supported Record alignment. The host writes zero to reserved
/// words and 0xffffffff for absent hit providers.
static constexpr UInt kMetalRTRecordHeaderSize = 16;
static constexpr UInt kMetalRTRecordAlignment = 16;

/// Includes the compiler-owned header and rounds the record stride to the shared ABI alignment.
inline UInt64 getMetalRTRecordStride(UInt64 dataSize)
{
    return (kMetalRTRecordHeaderSize + dataSize + kMetalRTRecordAlignment - 1) &
           ~UInt64(kMetalRTRecordAlignment - 1);
}

} // namespace Slang
