#pragma once

#include "slang-ir-insts.h"
#include "slang-ir-metal-portable-ray-tracing-target.h"

namespace Slang
{

/// Describes the argument buffer for an SBT or an acceleration structure. Each field stores
/// one GPU address or resource ID in the order the host writes it.
struct MetalRTArgumentBufferResources
{
    IRUniformParameterGroupType* physicalParameterBlockType = nullptr;
    IRStructType* resourcesStruct = nullptr;
};

/// Describes the Metal argument buffer that represents a TraceProgramDescriptor's shader binding
/// table (SBT). The host binds the function tables and record buffer described by these IR fields.
struct MetalSBTLayout : MetalRTArgumentBufferResources
{
    /// The Slang descriptor type that lowering replaces with physicalParameterBlockType.
    IRTraceProgramDescriptorType* sourceType = nullptr;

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
    /// 0. IFTArray holds the buffer of IFT entries indexed by ray type.
    /// 1. MissVFT holds the Miss visible function table (VFT) handle.
    /// 2. ClosestHitVFT holds the ClosestHit VFT handle.
    /// 3. CallableVFT holds the Callable VFT handle.
    /// 4. AnyHitVFT holds the procedural AnyHit VFT handle.
    /// 5. RecordBytes holds the record directory and the records it addresses.
    /// We keep their IR field declarations in an array so code generation can look up each
    /// field by its MetalSBTEntryName.
    IRStructField* sbtEntries[UInt(MetalSBTEntryName::Count)] = {};

    IRStructField* getEntry(MetalSBTEntryName role) const { return sbtEntries[UInt(role)]; }
};

/// The ray header points to the AnyHit handle in the SBT. Both sides can build its type from
/// the fixed AnyHit signature, even when the intersection shader is compiled on its own.
IRDescriptorHandleType* getAnyHitTableHandleType(IRBuilder& builder);

/// Creates the six descriptor handles for the two buffers and four VFTs that the host binds.
MetalSBTLayout createMetalSBTLayout(
    IRModule* module,
    IRTraceProgramDescriptorType* sourceType,
    UInt tagMask,
    IRIntegerValue maxLevels,
    IRFuncType* missSignature,
    IRFuncType* closestHitSignature,
    IRFuncType* callableSignature);

/// Replaces the source descriptor types and updates the layouts of SBT and AS argument buffers
/// while preserving existing bindings and array strides. The AS types have already been lowered.
/// Each sbtLayout.sourceType pointer is invalid after this call.
void applyArgumentBufferLayouts(
    IRModule* module,
    const List<MetalSBTLayout>& sbtLayouts,
    const List<MetalRTArgumentBufferResources>& accelerationStructureLayouts = {});

} // namespace Slang
