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
    /// 0. IFTArray points to an array of IFT handles indexed by ray type.
    /// 1. MissVFT holds the Miss visible function table (VFT) handle.
    /// 2. ClosestHitVFT holds the ClosestHit VFT handle.
    /// 3. CallableVFT holds the Callable VFT handle.
    /// 4. RecordBytes points to the SBT record bytes.
    /// 5. AnyHitResource is an inline struct containing the procedural AnyHit VFT handle.
    /// We keep their IR field declarations in an array so code generation can look up each
    /// field by its MetalSBTEntryName.
    IRStructField* sbtEntries[UInt(MetalSBTEntryName::Count)] = {};

    IRStructField* getEntry(MetalSBTEntryName role) const { return sbtEntries[UInt(role)]; }
};

/// Creates the common inline candidate-resource type containing the procedural AnyHit VFT.
MetalRTCandidateResources createMetalRTCandidateResources(
    IRModule* module,
    IRFuncType* anyHitSignature);

/// Creates the physical SBT with two device pointers and four VFT handles. The AnyHit handle
/// lives in an inline struct so the ray header can point to it across shader stages.
MetalSBTLayout createMetalSBTLayout(
    IRModule* module,
    IRTraceProgramDescriptorType* sourceType,
    UInt tagMask,
    IRIntegerValue maxLevels,
    IRFuncType* missSignature,
    IRFuncType* closestHitSignature,
    IRFuncType* callableSignature,
    const MetalRTCandidateResources& candidateResources);

/// Replaces the source descriptor types and updates the layouts of SBT and AS argument buffers
/// while preserving existing bindings and array strides. The AS types have already been lowered.
/// Each sbtLayout.sourceType pointer is invalid after this call.
void applyArgumentBufferLayouts(
    IRModule* module,
    const List<MetalSBTLayout>& sbtLayouts,
    const List<MetalRTArgumentBufferResources>& accelerationStructureLayouts = {});

} // namespace Slang
