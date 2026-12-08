#include "slang-ir-metal-portable-ray-tracing-acceleration.h"

#include "slang-ir-util.h"
#include "slang-rich-diagnostics.h"
#include "slang-target-program.h"

namespace Slang
{
namespace PortableRT
{
namespace Metal
{

// The Metal resource type depends only on instancing and motion. Its wrapper can therefore be
// shared by acceleration structures with different depths when their native tags agree.
static bool getResourceTags(
    IRRaytracingAccelerationStructureType* type,
    IRInst* useSite,
    DiagnosticSink* sink,
    UInt& tags)
{
    auto levels = as<IRIntLit>(type->getMaxLevelCount());
    if (!levels || levels->getValue() < 1 || levels->getValue() > 32)
    {
        sink->diagnose(Diagnostics::InvalidMetalRayTracingMaxLevels{
            .levelCount = levels ? Int(levels->getValue()) : Int(-1),
            .location = useSite->sourceLoc});
        return false;
    }
    tags = levels->getValue() > 1 ? UInt(MetalRTTag::Instancing) : 0;
    switch (getBuiltinRole(type->getMotionType()))
    {
    case KnownBuiltinDeclName::RayTracingNoMotion:
        break;
    case KnownBuiltinDeclName::RayTracingPrimitiveMotion:
        tags |= UInt(MetalRTTag::PrimitiveMotion);
        break;
    case KnownBuiltinDeclName::RayTracingInstanceMotion:
        tags |= UInt(MetalRTTag::InstanceMotion);
        break;
    case KnownBuiltinDeclName::RayTracingPrimitiveAndInstanceMotion:
        tags |= UInt(MetalRTTag::PrimitiveMotion) | UInt(MetalRTTag::InstanceMotion);
        break;
    default:
        SLANG_UNEXPECTED("expected a checked closed ray-motion type");
    }
    if ((tags & UInt(MetalRTTag::InstanceMotion)) && !(tags & UInt(MetalRTTag::Instancing)))
    {
        sink->diagnose(Diagnostics::MetalRayTracingInstanceMotionRequiresInstancing{
            .location = useSite->sourceLoc});
        return false;
    }
    return true;
}

bool getTraversalRequirements(
    IRType* accelerationStructure,
    TargetRequest* target,
    IRInst* useSite,
    DiagnosticSink* sink,
    TraversalRequirements& result)
{
    auto type = cast<IRRaytracingAccelerationStructureType>(accelerationStructure);
    if (!getResourceTags(type, useSite, sink, result.tags))
        return false;

    // The ordinary handle and MultiLevelAccelerationStructure<2> both supply a scalar
    // instance index. Only deeper paths require the Metal 3.1 multilevel intersector.
    auto levels = getIntVal(type->getMaxLevelCount());
    result.maxLevels = levels > 2 ? levels : 0;
    if (result.maxLevels && !target->getTargetCaps().implies(CapabilityAtom::metallib_3_1))
    {
        sink->diagnose(Diagnostics::MetalRayTracingMultilevelRequiresMetallib31{
            .location = useSite->sourceLoc});
        return false;
    }
    if (target->getTargetCaps().implies(CapabilityAtom::metal_raytracing_extended_limits))
        result.tags |= UInt(MetalRTTag::ExtendedLimits);

    // Independently compiled native callbacks and traces must use exactly the same tag list.
    // A triangle AnyHit cannot discover whether its caller also traces curves. Select the data
    // profile from the target and declared acceleration structure:
    // all supported profiles carry triangle data; Metal 3.1 profiles also carry curve data;
    // instanced profiles carry the world-space values required by hit-stage inputs.
    result.tags |= UInt(MetalRTTag::TriangleData);
    if (target->getTargetCaps().implies(CapabilityAtom::metallib_3_1))
        result.tags |= UInt(MetalRTTag::CurveData);
    if (result.tags & UInt(MetalRTTag::Instancing))
        result.tags |= UInt(MetalRTTag::WorldSpaceData);
    return true;
}

static MetalRTAccelerationStructureResources createAccelerationStructureResources(
    IRBuilder& builder,
    UInt tags)
{
    IRInst* tagMask = builder.getIntValue(builder.getIntType(), IRIntegerValue(tags));
    auto nativeType = builder.getType(kIROp_MetalAccelerationStructureType, 1, &tagMask);
    MetalRTAccelerationStructureResources resource;
    resource.resourcesStruct = builder.createStructType();
    builder.addNameHintDecoration(
        resource.resourcesStruct,
        toSlice("PortableRTAccelerationStructureResources"));
    IRInst* operands[] = {resource.resourcesStruct};
    resource.physicalParameterBlockType =
        cast<IRUniformParameterGroupType>(builder.getType(kIROp_ParameterBlockType, 1, operands));
    auto nativeKey = builder.createStructKey();
    builder.addNameHintDecoration(nativeKey, toSlice("accelerationStructure"));
    resource.nativeASField =
        builder.createStructField(resource.resourcesStruct, nativeKey, nativeType);
    auto metadataKey = builder.createStructKey();
    builder.addNameHintDecoration(metadataKey, toSlice("instanceContributionMetadata"));
    resource.metadataField = builder.createStructField(
        resource.resourcesStruct,
        metadataKey,
        builder.getPtrType(builder.getUIntType(), AddressSpace::Global));
    return resource;
}

bool physicalizeAccelerationStructures(
    IRModule* module,
    DiagnosticSink* sink,
    List<MetalRTAccelerationStructureResources>& outResources)
{
    IRBuilder builder(module);
    builder.setInsertInto(module);
    List<IRRaytracingAccelerationStructureType*> sourceTypes;
    for (auto inst : module->getGlobalInsts())
    {
        auto type = as<IRRaytracingAccelerationStructureType>(inst);
        if (type && type->getMotionType())
            sourceTypes.add(type);
    }

    // Each source type specifies its own wrapper, including globals that this entry never traces.
    // Replacing the type also updates arrays, fields, helper signatures and SSA values. For
    // example, selecting scenes[i] now selects both that scene's native AS and its record mapping.
    Dictionary<UInt, IRType*> wrappers;
    for (auto type : sourceTypes)
    {
        UInt tags;
        if (!getResourceTags(type, type, sink, tags))
            return false;
        IRType* wrapper;
        if (!wrappers.tryGetValue(tags, wrapper))
        {
            auto resource = createAccelerationStructureResources(builder, tags);
            wrapper = resource.physicalParameterBlockType;
            wrappers.add(tags, wrapper);
            outResources.add(resource);
        }
        type->replaceUsesWith(wrapper);
    }
    return true;
}

} // namespace Metal
} // namespace PortableRT
} // namespace Slang
