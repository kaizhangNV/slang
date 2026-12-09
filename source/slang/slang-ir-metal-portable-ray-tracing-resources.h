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

    /// Element type of the host's intersection function table (IFT) array, e.g. tables[rayType].
    IRStructType* iftEntryType = nullptr;

    /// The handle field inside that element. A trace loads tables[rayType].table for traversal.
    IRStructField* iftHandleField = nullptr;

    /// Top-level argument-buffer fields indexed by ABI role, e.g. Tables selects the array
    /// pointer and Records selects the pointer to the SBT record bytes.
    IRStructField* fieldsByRole[UInt(MetalRTDescriptorResource::Count)] = {};

    IRStructField* getField(MetalRTDescriptorResource role) const
    {
        return fieldsByRole[UInt(role)];
    }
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
