#include "slang-ir-metal-portable-ray-tracing-resources.h"

#include "slang-ir-util.h"
#include "slang-profile.h"

namespace Slang
{

// Each VFT occupies one host-written GPU handle. Keep the stage and signature on the
// table type so dispatch can recover the invocation context when it loads the handle.
static IRType* getVisibleTableHandleType(IRBuilder& builder, IRFuncType* signature, Stage stage)
{
    IRInst* operands[] = {signature, builder.getIntValue(builder.getIntType(), Int(stage))};
    auto table =
        builder.getType(kIROp_MetalVisibleFunctionTable, SLANG_COUNT_OF(operands), operands);
    return builder.getType(kIROp_DescriptorHandleType, table);
}

MetalRTCandidateResources createMetalRTCandidateResources(
    IRModule* module,
    IRFuncType* anyHitSignature)
{
    SLANG_RELEASE_ASSERT(anyHitSignature);
    IRBuilder builder(module);
    builder.setInsertInto(module);
    MetalRTCandidateResources result;
    result.type = builder.createStructType();
    builder.addNameHintDecoration(result.type, toSlice("PortableRTCandidateResources"));
    auto key = builder.createStructKey();
    builder.addNameHintDecoration(key, toSlice("anyHitFunctions"));
    // The callback receives a pointer to this inline field and decodes the handle on use.
    result.anyHitFunctions = builder.createStructField(
        result.type,
        key,
        getVisibleTableHandleType(builder, anyHitSignature, Stage::AnyHit));
    builder.addPhysicalTypeDecoration(result.type);
    return result;
}

MetalSBTLayout createMetalSBTLayout(
    IRModule* module,
    IRTraceProgramDescriptorType* sourceType,
    UInt tagMask,
    IRIntegerValue maxLevels,
    IRFuncType* missSignature,
    IRFuncType* closestHitSignature,
    IRFuncType* callableSignature,
    const MetalRTCandidateResources& candidateResources)
{
    SLANG_RELEASE_ASSERT(sourceType && missSignature && closestHitSignature && callableSignature);
    SLANG_RELEASE_ASSERT(candidateResources.type && candidateResources.anyHitFunctions);
    IRBuilder builder(module);
    builder.setInsertInto(module);
    MetalSBTLayout result;
    result.sourceType = sourceType;
    result.candidateResources = candidateResources;
    result.resourcesStruct = builder.createStructType();
    builder.addNameHintDecoration(result.resourcesStruct, toSlice("PortableRTDescriptorResources"));

    auto addField = [&](MetalSBTEntryName role, IRType* type, const char* name)
    {
        auto key = builder.createStructKey();
        builder.addNameHintDecoration(key, UnownedTerminatedStringSlice(name));
        result.sbtEntries[UInt(role)] =
            builder.createStructField(result.resourcesStruct, key, type);
    };
    IRInst* intersectionOperands[] = {
        builder.getIntValue(builder.getIntType(), tagMask),
        builder.getIntValue(builder.getIntType(), maxLevels),
    };
    result.iftEntry.type = builder.createStructType();
    builder.addNameHintDecoration(result.iftEntry.type, toSlice("PortableRTIFTEntry"));
    auto tableKey = builder.createStructKey();
    builder.addNameHintDecoration(tableKey, toSlice("table"));
    // Each host-written IFT entry stores one GPU resource ID. The device pointer addresses
    // handle storage; lowerTrace decodes the loaded handle before passing the IFT to traversal.
    result.iftEntry.handleField = builder.createStructField(
        result.iftEntry.type,
        tableKey,
        builder.getType(
            kIROp_DescriptorHandleType,
            builder.getType(kIROp_MetalIntersectionFunctionTable, 2, intersectionOperands)));
    builder.addPhysicalTypeDecoration(result.iftEntry.type); // One eight-byte stored handle.
    addField(
        MetalSBTEntryName::IFTArray,
        builder.getPtrType(
            result.iftEntry.type,
            AccessQualifier::Read,
            AddressSpace::Global,
            builder.getDefaultBufferLayoutType()),
        "tables");
    addField(
        MetalSBTEntryName::MissVFT,
        getVisibleTableHandleType(builder, missSignature, Stage::Miss),
        "missFunctions");
    addField(
        MetalSBTEntryName::ClosestHitVFT,
        getVisibleTableHandleType(builder, closestHitSignature, Stage::ClosestHit),
        "closestHitFunctions");
    addField(
        MetalSBTEntryName::CallableVFT,
        getVisibleTableHandleType(builder, callableSignature, Stage::Callable),
        "callableFunctions");
    addField(
        MetalSBTEntryName::RecordBytes,
        builder.getPtrType(
            builder.getUIntType(),
            AccessQualifier::Read,
            AddressSpace::Global,
            builder.getDefaultBufferLayoutType()),
        "records");
    addField(MetalSBTEntryName::AnyHitResource, candidateResources.type, "candidateResources");

    // The SBT already contains the handles and device pointers written by the host.
    // Mark the whole argument buffer physical so buffer lowering keeps its field types.
    // For example, rayData.header.candidateResources points directly at &sbt.candidateResources.
    // Rebuilding that field with a new struct type would invalidate the pointer assignment.
    builder.addPhysicalTypeDecoration(result.resourcesStruct);
    IRInst* parameterBlockOperands[] = {result.resourcesStruct};
    result.physicalParameterBlockType = cast<IRUniformParameterGroupType>(
        builder.getType(kIROp_ParameterBlockType, 1, parameterBlockOperands));
    return result;
}

namespace
{

// Preserves binding offsets, spaces, and variable attributes when only a resource's contents
// change. For example, an opaque descriptor at buffer(4) remains at buffer(4) after synthesis.
IRVarLayout* cloneVarLayout(IRBuilder& builder, IRVarLayout* source, IRTypeLayout* typeLayout)
{
    IRVarLayout::Builder result(&builder, typeLayout);
    result.cloneEverythingButOffsetsFrom(source);
    for (auto offsetAttr : source->getOffsetAttrs())
    {
        auto info = result.findOrAddResourceInfo(offsetAttr->getResourceKind());
        info->offset = offsetAttr->getOffset();
        info->space = offsetAttr->getSpace();
    }
    return result.build();
}

// Lays out generated resource structs using Metal's eight-byte GPU handles and pointers. Consider
// descriptor.candidateResources.anyHitFunctions: the outer field starts at ID 5 and byte 40, while
// its member starts at relative ID 0 and byte 0. Keeping the nested layout preserves that subobject
// when ordinary target legalization processes a pointer to it.
IRTypeLayout* createResourceLayout(IRBuilder& builder, IRType* type)
{
    if (auto structType = as<IRStructType>(type))
    {
        IRStructTypeLayout::Builder structBuilder(&builder);
        UInt fieldIndex = 0;
        for (auto field : structType->getFields())
        {
            auto fieldTypeLayout = createResourceLayout(builder, field->getFieldType());
            IRVarLayout::Builder fieldBuilder(&builder, fieldTypeLayout);
            fieldBuilder.findOrAddResourceInfo(LayoutResourceKind::MetalArgumentBufferElement)
                ->offset = LayoutOffset(fieldIndex);
            fieldBuilder.findOrAddResourceInfo(LayoutResourceKind::Uniform)->offset =
                LayoutOffset(fieldIndex * 8);
            structBuilder.addField(field->getKey(), fieldBuilder.build());
            fieldIndex +=
                fieldTypeLayout->findSizeAttr(LayoutResourceKind::MetalArgumentBufferElement)
                    ->getFiniteSize();
        }
        structBuilder.addResourceUsage(
            LayoutResourceKind::MetalArgumentBufferElement,
            LayoutSize(fieldIndex));
        structBuilder.addResourceUsage(LayoutResourceKind::Uniform, LayoutSize(fieldIndex * 8));
        structBuilder.addAlignment(LayoutResourceKind::Uniform, 8);
        return structBuilder.build();
    }

    SLANG_RELEASE_ASSERT(
        as<IRPtrType>(type) || as<IRDescriptorHandleType>(type) ||
        type->getOp() == kIROp_MetalAccelerationStructureType);
    IRTypeLayout::Builder resourceBuilder(&builder);
    resourceBuilder.addResourceUsage(LayoutResourceKind::MetalArgumentBufferElement, LayoutSize(1));
    resourceBuilder.addResourceUsage(LayoutResourceKind::Uniform, LayoutSize(8));
    resourceBuilder.addAlignment(LayoutResourceKind::Uniform, 8);
    return resourceBuilder.build();
}

// Adds private argument-buffer contents without changing the source binding footprint. Source
// reflection already allocated one parameter-block handle; its binding remains authoritative.
IRTypeLayout* createPhysicalLayout(
    IRBuilder& builder,
    const MetalRTArgumentBufferResources& resources,
    IRTypeLayout* sourceLayout)
{
    auto structLayout =
        cast<IRStructTypeLayout>(createResourceLayout(builder, resources.resourcesStruct));
    IRVarLayout::Builder containerBuilder(&builder, sourceLayout);
    IRVarLayout::Builder elementBuilder(&builder, structLayout);
    IRParameterGroupTypeLayout::Builder groupBuilder(&builder);
    groupBuilder.addResourceUsageFrom(sourceLayout);
    groupBuilder.setContainerVarLayout(containerBuilder.build());
    groupBuilder.setElementVarLayout(elementBuilder.build());
    groupBuilder.setOffsetElementTypeLayout(structLayout);
    return groupBuilder.build();
}

// Finds the wrapper made by collectGlobalUniformParameters. Both that pass and entry-point
// parameter collection mark their synthesized structs, but moveEntryPointUniformParamsToGlobalScope
// also marks the latter globals with EntryPointParamDecoration. At this stage that distinction
// identifies the one wrapper whose layout still describes standalone global resources.
IRStructType* findCollectedGlobalParamsType(IRModule* module)
{
    IRStructType* result = nullptr;
    for (auto inst : module->getGlobalInsts())
    {
        auto parameter = as<IRGlobalParam>(inst);
        if (!parameter || parameter->findDecoration<IREntryPointParamDecoration>())
            continue;
        auto type = parameter->getDataType();
        if (auto group = as<IRUniformParameterGroupType>(type))
            type = group->getElementType();
        auto structType = as<IRStructType>(type);
        if (!structType || !structType->findDecoration<IRSynthesizedParameterGroupDecoration>())
            continue;
        SLANG_RELEASE_ASSERT(!result || result == structType);
        result = structType;
    }
    return result;
}

// Rewrites a concrete type and its layout together. Consider Holder<FirstSchema> and
// Holder<SecondSchema>: both specialized structs may reuse the same source field key, but their
// descriptor fields must retain different physical types. The nominal owner resolves that key.
struct LayoutPhysicalizationContext
{
    IRBuilder builder;
    IRStructType* collectedGlobalParamsType;
    Dictionary<IRType*, const MetalRTArgumentBufferResources*> resourcesByPhysicalType;
    Dictionary<KeyValuePair<IRType*, IRTypeLayout*>, IRTypeLayout*> rewrittenLayouts;

    LayoutPhysicalizationContext(
        IRModule* module,
        const List<MetalRTArgumentBufferResources>& resources)
        : builder(module), collectedGlobalParamsType(findCollectedGlobalParamsType(module))
    {
        for (const auto& resource : resources)
            resourcesByPhysicalType.add(resource.physicalParameterBlockType, &resource);
    }

    IRVarLayout* rewriteVarLayout(IRType* type, IRVarLayout* layout)
    {
        auto typeLayout = rewriteTypeLayout(type, layout->getTypeLayout());
        return typeLayout == layout->getTypeLayout() ? layout
                                                     : cloneVarLayout(builder, layout, typeLayout);
    }

    IRTypeLayout* rewriteTypeLayout(IRType* type, IRTypeLayout* layout)
    {
        SLANG_RELEASE_ASSERT(type && layout);
        KeyValuePair<IRType*, IRTypeLayout*> cacheKey(type, layout);
        if (auto existing = rewrittenLayouts.tryGetValue(cacheKey))
            return *existing;
        IRTypeLayout* result = layout;
        if (auto resources = resourcesByPhysicalType.tryGetValue(type))
        {
            result = createPhysicalLayout(builder, **resources, layout);
        }
        else if (auto structType = as<IRStructType>(type))
        {
            if (auto structLayout = as<IRStructTypeLayout>(layout))
            {
                IRStructTypeLayout::Builder replacement(&builder);
                replacement.addResourceUsageFrom(layout);
                bool changed = false;
                for (auto field : structLayout->getFieldLayoutAttrs())
                {
                    auto oldFieldLayout = field->getLayout();
                    auto key = as<IRStructKey>(field->getFieldKey());
                    auto nominalField = key ? findStructField(structType, key) : nullptr;
                    if (!nominalField && structType == collectedGlobalParamsType)
                    {
                        // Why can a layout entry have no matching field? Consider two globals.
                        //
                        //     uint selectedMiss;
                        //     rt::TraceProgramDescriptor<Schema, 1> descriptor;
                        //
                        // collectGlobalUniformParameters packs only ordinary data into
                        // GlobalParams. The host binds descriptor separately, so we get
                        //
                        //     struct GlobalParams { uint selectedMiss; }
                        //     ConstantBuffer<GlobalParams> globalParams;
                        //     rt::TraceProgramDescriptor<Schema, 1> descriptor;
                        //
                        // The pass attaches the original global layout to globalParams. That
                        // layout still lists descriptor, but GlobalParams has no such field.
                        // This is why nominalField is null. Skip the descriptor entry in both
                        // the element layout and the layout with container offsets applied.
                        // The separate descriptor global keeps its binding and gets its own
                        // layout update. A leftover reference to that global in either layout
                        // could make introduceExplicitGlobalContext treat it as a shader read.
                        SLANG_RELEASE_ASSERT(!oldFieldLayout->getTypeLayout()->findSizeAttr(
                            LayoutResourceKind::Uniform));
                        changed = true;
                        continue;
                    }
                    SLANG_RELEASE_ASSERT(nominalField);
                    auto newFieldLayout =
                        rewriteVarLayout(nominalField->getFieldType(), oldFieldLayout);
                    changed |= oldFieldLayout != newFieldLayout;
                    replacement.addField(field->getFieldKey(), newFieldLayout);
                }
                if (changed)
                    result = replacement.build();
            }
        }
        else if (auto arrayType = as<IRArrayTypeBase>(type))
        {
            auto arrayLayout = as<IRArrayTypeLayout>(layout);
            SLANG_RELEASE_ASSERT(arrayLayout);
            auto elementLayout =
                rewriteTypeLayout(arrayType->getElementType(), arrayLayout->getElementTypeLayout());
            if (elementLayout != arrayLayout->getElementTypeLayout())
            {
                IRArrayTypeLayout::Builder replacement(&builder, elementLayout);
                replacement.addResourceUsageFrom(layout);
                result = replacement.build();
            }
        }
        else if (auto tupleType = as<IRTupleType>(type))
        {
            // Tuple layout is intentionally positional: lowerTypeLayout creates one struct-layout
            // field per value element, excluding the optional trailing tuple-name operand.
            auto structLayout = as<IRStructTypeLayout>(layout);
            SLANG_RELEASE_ASSERT(structLayout);
            IRStructTypeLayout::Builder replacement(&builder);
            replacement.addResourceUsageFrom(layout);
            UInt index = 0;
            bool changed = false;
            for (auto field : structLayout->getFieldLayoutAttrs())
            {
                SLANG_RELEASE_ASSERT(index < tupleType->getOperandCount());
                auto fieldType = cast<IRType>(tupleType->getOperand(index++));
                auto newFieldLayout = rewriteVarLayout(fieldType, field->getLayout());
                changed |= newFieldLayout != field->getLayout();
                replacement.addField(field->getFieldKey(), newFieldLayout);
            }
            if (changed)
                result = replacement.build();
        }
        else if (auto groupType = as<IRUniformParameterGroupType>(type))
        {
            if (auto groupLayout = as<IRParameterGroupTypeLayout>(layout))
            {
                auto newElement = rewriteVarLayout(
                    groupType->getElementType(),
                    groupLayout->getElementVarLayout());
                auto newOffsetElement = rewriteTypeLayout(
                    groupType->getElementType(),
                    groupLayout->getOffsetElementTypeLayout());
                if (newElement != groupLayout->getElementVarLayout() ||
                    newOffsetElement != groupLayout->getOffsetElementTypeLayout())
                {
                    IRParameterGroupTypeLayout::Builder replacement(&builder);
                    replacement.addResourceUsageFrom(layout);
                    replacement.setContainerVarLayout(groupLayout->getContainerVarLayout());
                    replacement.setElementVarLayout(newElement);
                    replacement.setOffsetElementTypeLayout(newOffsetElement);
                    result = replacement.build();
                }
            }
        }
        rewrittenLayouts.add(cacheKey, result);
        return result;
    }
};

// Collects decorations before rewriting because canonical layout rebuilding can deduplicate
// hoistable instructions. Mutating the same instruction list during discovery would skip owners.
void collectVarLayoutDecorations(IRInst* parent, List<IRLayoutDecoration*>& result)
{
    for (auto child : parent->getDecorationsAndChildren())
    {
        if (auto decoration = as<IRLayoutDecoration>(child))
        {
            if (as<IRVarLayout>(decoration->getLayout()))
                result.add(decoration);
        }
        else if (!as<IRDecoration>(child))
            collectVarLayoutDecorations(child, result);
    }
}
} // namespace

/// Replaces TraceProgramDescriptor types with Metal parameter blocks and updates the IR layout
/// of both shader binding table (SBT) and acceleration structure (AS) argument buffers.
///
/// Consider these globals from metal-fixed-descriptor-layout.slang.
///
///     rt::AccelerationStructure scene;
///     rt::TraceProgramDescriptor<Schema, 2> program;
///
/// lowerAccelerateStructures already replaced the type of scene so lowerTrace could load the
/// native AS and its instance contribution metadata together. createMetalSBTLayout built the
/// replacement type for program, but the trace and callShader loops still needed its original
/// type to look up the schema in programDescriptors. After replacing that type here, the
/// two globals look like this in conceptual Slang.
///
///     ParameterBlock<PortableRTAccelerationStructureResources> scene;
///     ParameterBlock<PortableRTDescriptorResources> program;
///
/// Replacing an IR type leaves the variable's layout metadata unchanged. Suppose scene and
/// program were assigned buffer(1) and buffer(2). Both bindings must stay where they are.
/// Inside buffer(1), the native AS is at byte 0 and the metadata pointer is at byte 8. Inside
/// buffer(2), the IFT array pointer is at byte 0 and the SBT records pointer is at byte 32.
///
/// lowerTrace uses field keys, so it does not need these offsets when the AS type changes.
/// Waiting lets rewriteVarLayout update both layouts in one walk, even when a struct contains
/// both scene and program. It preserves the outer bindings and describes the fields inside
/// each argument buffer for later Metal lowering.
void applyArgumentBufferLayouts(
    IRModule* module,
    const List<MetalSBTLayout>& sbtLayouts,
    const List<MetalRTArgumentBufferResources>& accelerationStructureLayouts)
{
    List<MetalRTArgumentBufferResources> argumentBuffers = accelerationStructureLayouts;
    // Ordinary replacement updates and deduplicates all dependent types, including pointers,
    // tuples, helper signatures, and fields. No separate SSA propagation graph is necessary.
    for (const auto& sbtLayout : sbtLayouts)
    {
        sbtLayout.sourceType->replaceUsesWith(sbtLayout.physicalParameterBlockType);
        sbtLayout.sourceType->removeAndDeallocate();
        argumentBuffers.add(sbtLayout);
    }

    List<IRLayoutDecoration*> decorations;
    collectVarLayoutDecorations(module->getModuleInst(), decorations);
    LayoutPhysicalizationContext context(module, argumentBuffers);
    for (auto decoration : decorations)
    {
        auto type = decoration->getParent()->getDataType();
        if (!type)
            continue;
        auto oldLayout = cast<IRVarLayout>(decoration->getLayout());
        auto newLayout = context.rewriteVarLayout(type, oldLayout);
        if (newLayout != oldLayout)
            decoration->setOperand(0, newLayout);
    }
}

} // namespace Slang
