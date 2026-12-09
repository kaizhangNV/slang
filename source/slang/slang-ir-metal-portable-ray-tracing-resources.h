#pragma once

#include "slang-ir-insts.h"
#include "slang-ir-metal-portable-ray-tracing-target.h"

namespace Slang
{

/// Describes a synthesized argument buffer containing Metal resource IDs, GPU pointers, and
/// inline resource structs. Descriptor and acceleration-structure resources share layout creation.
struct MetalRTArgumentBufferResources
{
    IRUniformParameterGroupType* physicalParameterBlockType = nullptr;
    IRStructType* resourcesStruct = nullptr;
};

/// Holds the inline descriptor fields needed by a native candidate callback. All descriptors
/// share this type so a callback can use its pointer without knowing the calling schema.
/// Fields use DescriptorHandle storage, matching Metal argument-buffer element lowering. This
/// also keeps raw pointers to the subobject intact when resource legalization splits logical types.
struct MetalRTCandidateResources
{
    IRStructType* type = nullptr;
    IRStructField* anyHitFunctions = nullptr;
};

/// Describes the Metal argument buffer that represents a TraceProgramDescriptor's shader binding
/// table (SBT). The host binds the function tables and record buffer described by these IR fields.
struct MetalSBTLayout : MetalRTArgumentBufferResources
{
    /// The Slang descriptor type that lowering replaces with physicalParameterBlockType.
    IRTraceProgramDescriptorType* sourceType = nullptr;

    /// Layout of the inline candidateResources field. A procedural intersection callback uses
    /// its anyHitFunctions handle to call the hit record's AnyHit shader.
    MetalRTCandidateResources candidateResources;

    /// Describes one entry in the host's intersection function table (IFT) array.
    struct IFTEntryLayout
    {
        /// The struct type of tables[rayType].
        IRStructType* type = nullptr;
        /// The .table member that holds the IFT handle for traversal.
        IRStructField* handleField = nullptr;
    };
    IFTEntryLayout iftEntry;

    /// The Metal SBT argument buffer has six top-level entries in ABI order.
    /// 0. Tables points to the array of intersection function tables, indexed by ray type.
    /// 1. MissVisibleFunctionTable holds the Miss visible function table (VFT).
    /// 2. ClosestHitVisibleFunctionTable holds the ClosestHit VFT.
    /// 3. CallableVisibleFunctionTable holds the Callable VFT.
    /// 4. Records points to the SBT record bytes.
    /// 5. CandidateResources contains the procedural AnyHit VFT handle.
    /// We keep their IR field declarations in an array so code generation can look up each
    /// field by its MetalRTDescriptorResource role.
    IRStructField* sbtEntries[UInt(MetalRTDescriptorResource::Count)] = {};

    IRStructField* getEntry(MetalRTDescriptorResource role) const { return sbtEntries[UInt(role)]; }
};

/// Creates the common inline candidate-resource type containing the procedural AnyHit VFT.
MetalRTCandidateResources createMetalRTCandidateResources(
    IRModule* module,
    IRFuncType* anyHitSignature);

/// Creates the fixed descriptor's IFT-array pointer, four VFTs, and records pointer. The AnyHit
/// VFT is an inline candidate-resource subobject; the source descriptor type stays unchanged.
MetalSBTLayout createMetalSBTLayout(
    IRModule* module,
    IRTraceProgramDescriptorType* sourceType,
    UInt tagMask,
    IRIntegerValue maxLevels,
    IRFuncType* missSignature,
    IRFuncType* closestHitSignature,
    IRFuncType* callableSignature,
    const MetalRTCandidateResources& candidateResources);

/// Replaces the listed opaque descriptor types and their existing storage layouts in one walk.
/// Concrete type/layout pairs distinguish shared field keys in different generic specializations.
/// Existing bindings and array strides remain authoritative; only the opaque buffer's private
/// contents become visible to target legalization. Source descriptor pointers are invalid
/// afterward.
void applyMetalSBTLayouts(
    IRModule* module,
    const List<MetalSBTLayout>& resources,
    const List<MetalRTArgumentBufferResources>& additionalResources = {});

} // namespace Slang
