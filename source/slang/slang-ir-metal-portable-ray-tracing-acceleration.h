#pragma once

#include "slang-ir-metal-portable-ray-tracing-resources.h"
#include "slang-ir-metal-portable-ray-tracing-target.h"
#include "slang-ir-portable-ray-tracing-schema.h"

namespace Slang
{
class TargetRequest;
class DiagnosticSink;

namespace PortableRT
{
namespace Metal
{

/// Describes the normalized trace-wide topology and motion signature. Optional stage-data tags
/// are added from the primitive/stage contracts; maxLevels is zero for primitive traversal/N=1 and
/// ordinary instancing/N=2.
struct TraversalRequirements
{
    UInt tags = UInt(MetalRTTag::Instancing);
    IRIntegerValue maxLevels = 0;
};

/// Computes the Metal tags and depth limit for both dispatch and independently compiled callbacks.
bool getTraversalRequirements(
    IRType* accelerationStructure,
    TargetRequest* target,
    IRInst* useSite,
    DiagnosticSink* sink,
    TraversalRequirements& result);

/// Keeps the native acceleration structure and its instance-to-record mapping in one binding.
/// Every selected value, including an array element or helper result, transports both together.
struct MetalRTAccelerationStructureResources : MetalRTArgumentBufferResources
{
    IRStructField* nativeASField = nullptr;
    IRStructField* metadataField = nullptr;
};

/// Replaces each portable AS type with a binding for its declared topology and motion mode.
/// The returned wrappers supply the fields for trace lowering and argument-buffer layout.
bool physicalizeAccelerationStructures(
    IRModule* module,
    DiagnosticSink* sink,
    List<MetalRTAccelerationStructureResources>& outResources);

} // namespace Metal
} // namespace PortableRT
} // namespace Slang
