#include "slang-ir-metal-portable-ray-tracing-resources.h"

#include "slang-ir-portable-ray-tracing-schema.h"
#include "slang-ir-util.h"
#include "slang-profile.h"
#include "slang-rich-diagnostics.h"
#include "slang-target-program.h"

namespace Slang
{

// The option is only needed when the stage is compiled without its schema. A value of zero
// here means that the host did not specify the option.
static bool getMetalHitAttributeCapacityOption(
    TargetProgram* target,
    IRInst* useSite,
    DiagnosticSink* sink,
    UInt& bytes)
{
    auto& options = target->getOptionSet();
    bytes = 0;
    if (!options.hasOption(CompilerOptionName::MetalHitAttributeCapacity))
        return true;
    auto value = options.getIntOption(CompilerOptionName::MetalHitAttributeCapacity);
    if (value < int(kMetalRTDefaultHitAttributeCapacity))
    {
        sink->diagnose(Diagnostics::MetalHitAttributeCapacityRange{.location = useSite->sourceLoc});
        return false;
    }
    bytes = UInt(value);
    return true;
}

// A group annotation sets a schema-wide ABI, even when that group's native primitive never
// writes procedural attributes. Keep absence distinct from an explicit value of 32.
bool resolveMetalRTHitAttributeCapacity(
    TargetProgram* target,
    const PortableRT::Schema& schema,
    IRInst* useSite,
    DiagnosticSink* sink,
    UInt& outCapacity)
{
    UInt declared = 0;
    for (Index i = 0; i < schema.hitGroups.getCount(); ++i)
    {
        auto group = schema.hitGroups[i].groupType;
        auto annotation = getResolvedInstForDecorations(group)
                              ->findDecoration<IRMetalHitAttributeCapacityDecoration>();
        UInt bytes = annotation ? UInt(annotation->getBytes()->getValue()) : 0;
        if (i && declared != bytes)
        {
            sink->diagnose(Diagnostics::MetalHitGroupCapacityMismatch{
                .location = group->sourceLoc.isValid() ? group->sourceLoc : useSite->sourceLoc});
            return false;
        }
        declared = bytes;
    }
    outCapacity = declared ? declared : kMetalRTDefaultHitAttributeCapacity;
    if (!as<IRMetalTraceRay>(useSite))
        return true;
    UInt requested;
    if (!getMetalHitAttributeCapacityOption(target, useSite, sink, requested))
        return false;
    if (requested && requested != outCapacity)
    {
        sink->diagnose(Diagnostics::MetalStageCapacityMismatch{.location = useSite->sourceLoc});
        return false;
    }
    return true;
}

// Match the selected provider by its concrete type, since two different providers can use the
// same stage context. One callback may serve several schemas when they agree on its full type.
bool resolveMetalRTStageHitAttributeCapacity(
    TargetProgram* target,
    const MetalRTCallbackCapacities& callbackCapacities,
    const PortableRT::SchemaStage& stage,
    DiagnosticSink* sink,
    UInt& outCapacity)
{
    UInt capacity;
    if (!getMetalHitAttributeCapacityOption(target, stage.invoke, sink, capacity))
        return false;
    auto provider = stage.invoke->findDecoration<IRPortableRTStageProviderDecoration>();
    if (provider)
    {
        KeyValuePair<IRType*, Stage> key{provider->getProviderType(), stage.stage};
        if (auto declared = callbackCapacities.tryGetValue(key))
        {
            if (*declared == 0 || (capacity && capacity != *declared))
            {
                sink->diagnose(
                    Diagnostics::MetalStageCapacityMismatch{.location = stage.invoke->sourceLoc});
                return false;
            }
            capacity = *declared;
        }
    }
    outCapacity = capacity ? capacity : kMetalRTDefaultHitAttributeCapacity;
    return true;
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
    IRInst* operands[] = {
        anyHitSignature,
        builder.getIntValue(builder.getIntType(), Int(Stage::AnyHit)),
    };
    // This host-written field stores a GPU handle, as in Metal argument-buffer lowering.
    // Keeping it a storage value lets callbacks carry a pointer to the subobject without
    // resource legalization splitting that pointer. Decode the handle when loading the table.
    result.anyHitFunctions = builder.createStructField(
        result.type,
        key,
        builder.getType(
            kIROp_DescriptorHandleType,
            builder.getType(kIROp_MetalVisibleFunctionTable, SLANG_COUNT_OF(operands), operands)));
    // Its only field is already Metal's eight-byte handle representation. Preserve this
    // physical type when another struct embeds it and ray data points to that subobject.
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

    auto addField = [&](MetalRTDescriptorResource role, IRType* type, const char* name)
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
        MetalRTDescriptorResource::Tables,
        builder.getPtrType(
            result.iftEntry.type,
            AccessQualifier::Read,
            AddressSpace::Global,
            builder.getDefaultBufferLayoutType()),
        "tables");
    auto addVisibleTable =
        [&](MetalRTDescriptorResource role, IRFuncType* signature, Stage stage, const char* name)
    {
        IRInst* operands[] = {signature, builder.getIntValue(builder.getIntType(), Int(stage))};
        addField(role, builder.getType(kIROp_MetalVisibleFunctionTable, 2, operands), name);
    };
    addVisibleTable(
        MetalRTDescriptorResource::MissVisibleFunctionTable,
        missSignature,
        Stage::Miss,
        "missFunctions");
    addVisibleTable(
        MetalRTDescriptorResource::ClosestHitVisibleFunctionTable,
        closestHitSignature,
        Stage::ClosestHit,
        "closestHitFunctions");
    addVisibleTable(
        MetalRTDescriptorResource::CallableVisibleFunctionTable,
        callableSignature,
        Stage::Callable,
        "callableFunctions");
    addField(
        MetalRTDescriptorResource::Records,
        builder.getPtrType(
            builder.getUIntType(),
            AccessQualifier::Read,
            AddressSpace::Global,
            builder.getDefaultBufferLayoutType()),
        "records");
    addField(
        MetalRTDescriptorResource::CandidateResources,
        candidateResources.type,
        "candidateResources");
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
        type->getOp() == kIROp_MetalAccelerationStructureType ||
        type->getOp() == kIROp_MetalVisibleFunctionTable ||
        type->getOp() == kIROp_MetalIntersectionFunctionTable);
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
                        // Consider these globals:
                        //     uint selectedMiss;
                        //     rt::TraceProgramDescriptor<Schema> descriptor;
                        // Collection puts only selectedMiss in GlobalParams, but keeps both
                        // entries in its layout. The descriptor's own global still owns its
                        // type and binding. Omit that redundant entry from the wrapper's
                        // storage layout; rewriting the standalone global handles it instead.
                        // Apply this to both element layouts so neither retains a runtime
                        // global reference that explicit-global-context conversion could read.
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

void applyMetalSBTLayouts(
    IRModule* module,
    const List<MetalSBTLayout>& resources,
    const List<MetalRTArgumentBufferResources>& additionalResources)
{
    List<MetalRTArgumentBufferResources> argumentBuffers = additionalResources;
    // Ordinary replacement updates and deduplicates all dependent types, including pointers,
    // tuples, helper signatures, and fields. No separate SSA propagation graph is necessary.
    for (const auto& resource : resources)
    {
        resource.sourceType->replaceUsesWith(resource.physicalParameterBlockType);
        resource.sourceType->removeAndDeallocate();
        argumentBuffers.add(resource);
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
