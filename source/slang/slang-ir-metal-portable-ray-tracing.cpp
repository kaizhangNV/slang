#include "slang-ir-metal-portable-ray-tracing.h"

#include "slang-ir-layout.h"
#include "slang-ir-metal-portable-ray-tracing-acceleration.h"
#include "slang-ir-metal-portable-ray-tracing-candidates.h"
#include "slang-ir-metal-portable-ray-tracing-instance-path.h"
#include "slang-ir-metal-portable-ray-tracing-resources.h"
#include "slang-ir-metal-portable-ray-tracing-stages.h"
#include "slang-ir-portable-ray-tracing-schema.h"
#include "slang-ir-portable-ray-tracing-util.h"
#include "slang-ir-util.h"
#include "slang-rich-diagnostics.h"
#include "slang-target-program.h"

namespace Slang
{
namespace
{
using namespace PortableRT;
using namespace PortableRT::Metal;

/// Describes the Metal ray_data type that a trace passes to its intersection callbacks.
/// Shader code sees its declared payload through input.payload. The compiler adds a private
/// header alongside it, for example to tell a callback where to find the ray's hit record.
/// For procedural hits, the header also gives the byte offset of the optional attribute slot.
struct RayDataType
{
    RayDataPrefix prefix;
    IRStructType* type = nullptr;
    IRStructKey* prefixKey = nullptr;
    IRStructKey* attributesKey = nullptr;
};

/// Compiler-side description of one fixed TraceProgramDescriptor specialization. Lowering
/// uses it to generate the Metal argument-buffer type and the code that reads it.
/// The host supplies six eight-byte fields in that buffer: tables, miss/closest-hit/callable
/// VFTs, records, and inline candidateResources. tables[rayType] selects native callbacks. The hit
/// record's first two uints independently select closest-hit and procedural AnyHit VFT slots;
/// neither slot is a schema ordinal. All records retain a 16-byte header before application data.
struct TraceProgramDescriptor : RefObject
{
    // The specialized IR type that Metal lowering must replace. For example, every parameter
    // of type TraceProgramDescriptor<MySchema, 2> must acquire the same argument-buffer type.
    IRTraceProgramDescriptorType* sourceType = nullptr;

    // Declared acceleration-structure type, hit groups, miss shaders, and callable
    // shaders. These describe stages compiled separately from ray generation. For example,
    // the miss list supplies each Record type so lowering can size entries without a shader body.
    Schema schema;

    // We lower the shader's TraceProgramDescriptor to a Metal argument buffer that represents the
    // program's shader binding table (SBT). The buffer holds a pointer to the intersection function
    // table (IFT) entries, visible function table (VFT) handles, and a pointer to the shader record
    // bytes. This field is the compiler's IR description of that buffer and its fields.
    MetalSBTLayout sbtArgumentBuffer;

    // Metal feature bits shared by the intersector and intersection-function table so their
    // types agree. For example, a schema with primitive motion needs primitive_motion on both.
    UInt tags = UInt(MetalRTTag::Instancing);

    // Depth limit to emit on Metal traversal types. MultiLevelAccelerationStructure<3> emits
    // max_levels<3>, allowing two nested instances above the primitive acceleration structure.
    // Zero omits max_levels for ordinary instancing or direct primitive traversal.
    IRIntegerValue maxLevels = 0;

    // Primitive family common to all hit groups. For a triangle-only schema the emitter can call
    // assume_geometry_type(triangle) to specialize traversal. Triangles plus boxes leave Unknown.
    MetalRTGeometryKind geometry = MetalRTGeometryKind::Unknown;

    // Shared IR type and field keys for the header carried with each ray. Trace code and
    // callbacks use the same keys. For example, trace stores the records pointer that an
    // intersection callback later reads to find its hit record.
    const RayDataHeader* header = nullptr;

    // Maps the user payload's IR storage type to the full Metal ray_data type for this schema.
    // Two traces with ColorPayload reuse the same type, but each ray has its own data.
    // Empty payload types share the void key because they need no payload field.
    Dictionary<IRType*, RayDataType> payloadToRayDataMap;

    // Byte step between hit records, large enough for the largest hit entry including its header
    // and padding. With a 48-byte step, hit index 2 starts 96 bytes from the hit-section base.
    IRIntegerValue hitStride = kMetalRTRecordHeaderSize;

    // Byte step for indexing the miss section independently of hit records. If all miss shaders
    // use Record = void, miss index 1 still advances 16 bytes to its own dispatch header.
    IRIntegerValue missStride = kMetalRTRecordHeaderSize;

    // Byte step used by CallShader to find a callable record. With a 32-byte callable stride,
    // CallShader index 3 reads the function-table slot from the header at callableBase + 96.
    IRIntegerValue callableStride = kMetalRTRecordHeaderSize;

    // Generated function that looks up an instance's contribution from its index or instance path.
    // On D3D and Vulkan (SPIR-V), the opaque AS stores this per-instance hit-record offset.
    // The ray-tracing pipeline uses it to select the hit record automatically. On Metal, the
    // generated shader needs the offset to calculate the hit-record index and dispatch the hit
    // shader. We therefore lower the portable AS to a Metal argument buffer that holds the
    // native AS and a pointer to a buffer of instance contributions supplied by the host.
    // With ordinary instancing, if metadata[3] is 5, a hit on instance 3 adds 5 to the index.
    IRFunc* instanceContributionLookupFunc = nullptr;

    // The type used to represent the instance path in the BVH. In a normal two-level BVH,
    // the ray goes through one instance in the TLAS to reach a BLAS, so a single uint holds
    // the instance index. In a BVH with more than two levels (currently supported only on
    // Metal in this API), the ray can go through several instances. We use an array to hold
    // their indices in order, from the outermost instance to the innermost.
    IRType* instancePathType = nullptr;

    // Whether any hit group has an any-hit or intersection shader. For example, a triangle
    // group with an any-hit filter needs intersect() to receive the callback table and ray data.
    bool hasCandidatesHit = false;
};

/// Creates a field once and returns its canonical key for all subsequent loads and stores.
IRStructKey* addField(IRBuilder& builder, IRStructType* type, IRType* fieldType, const char* name)
{
    auto key = builder.createStructKey();
    builder.addNameHintDecoration(key, UnownedTerminatedStringSlice(name));
    builder.createStructField(type, key, fieldType);
    return key;
}

/// Like a ray payload in D3D or SPIR-V, Metal ray_data carries the shader author's Payload.
/// RayDataType describes that payload together with private metadata the compiler passes from
/// the trace to Metal's intersection callback, such as the pointer used to find the hit record.
/// If a procedural hit group reports attributes, a shared slot fits every eligible attribute
/// type's size and alignment. Within one program descriptor, programDescriptor.payloadToRayDataMap
/// caches one RayDataType per payload storage type, so traces using the same Payload reuse it.
RayDataType& getRayDataType(
    IRModule* module,
    TraceProgramDescriptor& programDescriptor,
    IRType* payloadType)
{
    IRBuilder builder(module);
    payloadType = getRayPayloadStorageType(builder, payloadType);
    if (auto found = programDescriptor.payloadToRayDataMap.tryGetValue(payloadType))
        return *found;
    RayDataType result;
    result.prefix = createRayDataPrefix(module, *programDescriptor.header, payloadType);
    builder.setInsertInto(module);
    result.type = builder.createStructType();
    builder.addNameHintDecoration(result.type, toSlice("PortableRTRayDataAllocation"));
    result.prefixKey = addField(builder, result.type, result.prefix.type, "prefix");
    List<IRInst*> attributeTypes;
    for (const auto& group : programDescriptor.schema.hitGroups)
    {
        if (getRayPayloadStorageType(builder, group.payloadType) != payloadType ||
            getBuiltinRole(group.primitiveType) !=
                KnownBuiltinDeclName::RayTracingBoundingBoxPrimitive ||
            isEmptyType(group.attributesType))
            continue;
        if (!attributeTypes.contains(group.attributesType))
            attributeTypes.add(group.attributesType);
    }
    const auto typeCount = UInt(attributeTypes.getCount());
    if (typeCount)
    {
        auto slotType = cast<IRType>(attributeTypes[0]);
        if (typeCount > 1)
            slotType = builder.getType(
                kIROp_MetalHitAttributeStorageType,
                typeCount,
                attributeTypes.getBuffer());
        result.attributesKey = addField(builder, result.type, slotType, "committedAttributes");
    }
    programDescriptor.payloadToRayDataMap.add(payloadType, result);
    return *programDescriptor.payloadToRayDataMap.tryGetValue(payloadType);
}

/// Maps the closed source primitive family to the native geometry annotation. Attributes are
/// deliberately not used for this classification: a custom primitive may use any attribute type.
MetalRTGeometryKind getGeometry(IRType* primitive)
{
    switch (getBuiltinRole(primitive))
    {
    case KnownBuiltinDeclName::RayTracingTrianglePrimitive:
        return MetalRTGeometryKind::Triangle;
    case KnownBuiltinDeclName::RayTracingCurvePrimitive:
        return MetalRTGeometryKind::Curve;
    case KnownBuiltinDeclName::RayTracingBoundingBoxPrimitive:
        return MetalRTGeometryKind::BoundingBox;
    default:
        SLANG_UNEXPECTED("expected a checked portable ray-tracing primitive");
    }
}

/// Computes the host stride using the packed C layout that Metal structured-buffer reflection
/// exposes. Natural IR layout is different: its bool occupies four bytes and its nested structs
/// need not have C tail padding. Generated record pointers use ordinary buffer storage lowering
/// so the emitted packed vectors and MSL scalar types agree with this layout.
bool getRecordStride(
    TargetRequest* target,
    IRType* type,
    IRInst* useSite,
    DiagnosticSink* sink,
    IRIntegerValue& outStride)
{
    if (as<IRVoidType>(type))
    {
        // A void Record has no application bytes. Dispatch still reads the shader indices
        // from the header, so this entry contributes 16 bytes to the section's stride.
        outStride = kMetalRTRecordHeaderSize;
        return true;
    }
    IRSizeAndAlignment layout;
    if (SLANG_FAILED(getSizeAndAlignment(target, IRTypeLayoutRules::getC(), type, &layout)) ||
        layout.size == IRSizeAndAlignment::kIndeterminateSize || layout.size < 0 ||
        getMetalRTRecordStride(UInt64(layout.size)) > UINT32_MAX ||
        layout.alignment > int(kMetalRTRecordAlignment))
    {
        sink->diagnose(Diagnostics::MetalRayTracingRecordLayout{.location = useSite->sourceLoc});
        return false;
    }
    outStride = IRIntegerValue(getMetalRTRecordStride(UInt64(layout.size)));
    return true;
}

/// Prepares the Metal traversal settings, stage arguments, and record strides for one schema.
/// `type` is a TraceProgramDescriptor<Schema> whose associated types have already been resolved
/// by specialization. createDescriptorResources uses the returned TraceProgramDescriptor to build
/// descriptor resource types. lowerTrace and lowerCallable use it to lower their operations.
/// Deriving these choices from the schema lets ray generation and separately compiled stage
/// implementations agree on their arguments, even when an implementation does not use them.
///
/// Consider a schema whose miss list contains two shaders with these Record types:
///
///     struct SmallRecord { uint value; }
///     struct LargeRecord { uint values[5]; }
///
/// Their application data occupies 4 and 20 bytes. With the 16-byte record header and alignment,
/// their individual strides are 32 and 48 bytes. The whole miss section uses the larger stride,
/// 48 bytes, so a runtime miss-record index always advances by the same amount. The hit and
/// callable sections each get their own maximum stride.
///
/// The pass creates the common ray-data header before calling this function. Later lowering uses
/// the returned description to build the descriptor resources and payload storage. Shader invoke
/// bodies are compiled when their entries are selected separately. An unsupported traversal
/// setting or Record layout is diagnosed at useSite and returns nullptr.
RefPtr<TraceProgramDescriptor> createTraceProgramDescriptor(
    IRModule* module,
    TargetRequest* target,
    IRTraceProgramDescriptorType* type,
    const RayDataHeader& header,
    IRInst* useSite,
    DiagnosticSink* sink)
{
    RefPtr<TraceProgramDescriptor> result = new TraceProgramDescriptor();
    auto& programDescriptor = *result;
    programDescriptor.sourceType = type;
    programDescriptor.header = &header;
    // Read the declared acceleration-structure type, each hit group's Payload,
    // Record, Primitive and Attributes, and the ordered miss/callable Record lists. The hit
    // groups also say whether closest-hit, any-hit and intersection shaders are present.
    readSchemaContract(type, programDescriptor.schema);

    // Translate the declared acceleration-structure topology and motion mode into Metal options
    // such as instancing and primitive_motion, plus a native traversal-depth limit. Check that
    // the target supports these choices.
    TraversalRequirements requirements;
    if (!getTraversalRequirements(
            programDescriptor.schema.accelerationStructure,
            target,
            useSite,
            sink,
            requirements))
        return nullptr;
    programDescriptor.tags = requirements.tags;
    programDescriptor.maxLevels = requirements.maxLevels;
    bool firstGeometry = true;
    for (auto& group : programDescriptor.schema.hitGroups)
    {
        // If every hit group uses triangles, emit assume_geometry_type(geometry_type::triangle)
        // before intersect(). This lets Metal specialize traversal for triangles. The bound
        // acceleration structure must satisfy that assumption.
        // If primitive families differ, keep Unknown. With curve_data, the emitter then uses
        // geometry_type::all to include curves. Otherwise it keeps Metal's default.
        auto geometry = getGeometry(group.primitiveType);
        programDescriptor.geometry =
            firstGeometry ? geometry
                          : (programDescriptor.geometry == geometry ? geometry
                                                                    : MetalRTGeometryKind::Unknown);
        firstGeometry = false;
        // Any-hit or intersection requires candidate callbacks during traversal. The Metal
        // emitter uses this flag to pass the intersection-function table and ray data to intersect.
        programDescriptor.hasCandidatesHit |=
            group.anyHit.isPresent || group.intersection.isPresent;
        // A fixed byte stride puts hit record i at hitSectionBase + i * hitStride without
        // summing the sizes of earlier records. Use the largest aligned record size, including
        // the header, so every hit group fits in one slot.
        //
        // In DXR and Vulkan, the application allocates the shader table and passes the hit
        // record stride to DispatchRays or vkCmdTraceRaysKHR. The classic Metal intersection
        // function table used here selects callbacks and has no stride for our hit records.
        // Slang derives that stride from the schema so the host can pack the records and
        // generated Metal code can index them using the same layout.
        IRIntegerValue stride;
        if (!getRecordStride(target, group.recordType, useSite, sink, stride))
            return nullptr;
        programDescriptor.hitStride = Math::Max(programDescriptor.hitStride, stride);
    }
    // Miss and callable records use separate sections, so compute their maximum strides
    // independently. Each stride starts at the header size, including for void data.
    for (const auto& miss : programDescriptor.schema.missShaders)
    {
        IRIntegerValue stride;
        if (!getRecordStride(target, miss.recordType, useSite, sink, stride))
            return nullptr;
        programDescriptor.missStride = Math::Max(programDescriptor.missStride, stride);
    }
    for (const auto& callable : programDescriptor.schema.callableShaders)
    {
        IRIntegerValue stride;
        if (!getRecordStride(target, callable.recordType, useSite, sink, stride))
            return nullptr;
        programDescriptor.callableStride = Math::Max(programDescriptor.callableStride, stride);
    }
    IRBuilder builder(module);
    // The contribution lookup consumes Metal's native traversal input: a path for deeper
    // traversal, or one scalar instance index for ordinary instancing.
    programDescriptor.instancePathType = programDescriptor.maxLevels > 0
                                             ? builder.getType(kIROp_MetalRTInstancePath)
                                             : builder.getUIntType();
    return result;
}

/// Creates fixed stage signatures from the schema contract.
void createDescriptorResources(
    IRModule* module,
    TraceProgramDescriptor& programDescriptor,
    Dictionary<IRType*, IRFunc*>& instanceContributions,
    const MetalRTCandidateResources& candidateResources,
    const InvocationContexts& invocationContexts)
{
    IRBuilder builder(module);
    auto instancePathType = programDescriptor.instancePathType;
    programDescriptor.sbtArgumentBuffer = createMetalSBTLayout(
        module,
        programDescriptor.sourceType,
        programDescriptor.tags,
        programDescriptor.maxLevels,
        getInvocationFunctionSignature(builder, invocationContexts.miss),
        getInvocationFunctionSignature(builder, invocationContexts.closestHit),
        getInvocationFunctionSignature(builder, invocationContexts.callable),
        candidateResources);
    // If the AS has the instancing tag, synthesize the instance contribution lookup function.
    // Metal also supports a one-level BVH called a primitive AS, which has no instances.
    if (programDescriptor.tags & UInt(MetalRTTag::Instancing))
    {
        // Cache one lookup function per instance path type so program descriptors with the
        // same path representation can share it.
        if (!instanceContributions.containsKey(instancePathType))
            instanceContributions.add(
                instancePathType,
                createInstanceContributionLookupFunc(module, instancePathType));
        programDescriptor.instanceContributionLookupFunc =
            instanceContributions.getValue(instancePathType);
    }
}

/// Loads a named resource from the descriptor using the physical field's exact type. The
/// descriptor is still opaque at this point; the following physicalization step replaces that
/// type everywhere, including helper signatures and nested global resources.
IRInst* loadResource(IRBuilder& builder, IRInst* descriptor, IRStructField* field)
{
    auto addressType = builder.getPtrType(field->getFieldType(), AddressSpace::Uniform);
    return builder.emitLoad(builder.emitFieldAddress(addressType, descriptor, field->getKey()));
}

/// Expands the trace boundary, leaving traversal and the post-trace choice explicit for emission.
/// Copies the user payload into this ray's ray_data before traversal and back to the caller
/// after the selected hit or miss shader has run.
void lowerTrace(
    IRModule* module,
    IRMetalTraceRay* trace,
    TraceProgramDescriptor& programDescriptor,
    const MetalRTAccelerationStructureResources& accelerationStructureResources)
{
    auto payloadType = cast<IRPtrTypeBase>(trace->getPayload()->getDataType())->getValueType();
    auto& rayDataType = getRayDataType(module, programDescriptor, payloadType);
    IRBuilder builder(module);
    builder.setInsertBefore(trace);
    auto load = [&](MetalRTDescriptorResource role)
    {
        return loadResource(
            builder,
            trace->getDescriptor(),
            programDescriptor.sbtArgumentBuffer.getEntry(role));
    };
    auto records = load(MetalRTDescriptorResource::Records);
    // The native AS and its metadata are loaded from the same selected argument buffer.
    // For example, choosing between two AS values must also choose between their contribution
    // arrays, even when both traces share one program descriptor and its shader records.
    auto accelerationStructure = loadResource(
        builder,
        trace->getAccelerationStructure(),
        accelerationStructureResources.nativeASField);
    auto instanceContributionMetadata = loadResource(
        builder,
        trace->getAccelerationStructure(),
        accelerationStructureResources.metadataField);
    auto rayData = builder.emitVar(rayDataType.type);
    builder.addNameHintDecoration(rayData, toSlice("rayData"));
    auto prefix = builder.emitFieldAddress(rayData, rayDataType.prefixKey);
    // An accepted procedural hit initializes its attribute slot before ClosestHit can read it.
    builder.emitStore(prefix, builder.emitDefaultConstruct(rayDataType.prefix.type));
    IRInst* payload = nullptr;
    if (rayDataType.prefix.payloadKey)
    {
        payload = builder.emitFieldAddress(prefix, rayDataType.prefix.payloadKey);
        builder.emitStore(payload, builder.emitLoad(trace->getPayload()));
    }
    auto header = builder.emitFieldAddress(prefix, rayDataType.prefix.headerKey);
    const auto& headerType = *programDescriptor.header;
    builder.emitStore(builder.emitFieldAddress(header, headerType.recordsKey), records);
    builder.emitStore(
        builder.emitFieldAddress(header, headerType.instanceContributionMetadataKey),
        instanceContributionMetadata);
    builder.emitStore(
        builder.emitFieldAddress(header, headerType.sbtOffsetKey),
        trace->getSbtOffset());
    builder.emitStore(
        builder.emitFieldAddress(header, headerType.sbtStrideKey),
        trace->getSbtStride());
    builder.emitStore(
        builder.emitFieldAddress(header, headerType.hitRecordStrideKey),
        builder.getIntValue(builder.getUIntType(), programDescriptor.hitStride));
    auto candidateField =
        programDescriptor.sbtArgumentBuffer.getEntry(MetalRTDescriptorResource::CandidateResources);
    auto candidateAddress = builder.emitFieldAddress(
        builder.getPtrType(candidateField->getFieldType(), AddressSpace::Uniform),
        trace->getDescriptor(),
        candidateField->getKey());
    builder.emitStore(
        builder.emitFieldAddress(header, headerType.candidateResourcesKey),
        candidateAddress);
    auto time = trace->getOperandCount() == 13 ? trace->getTime()
                                               : builder.getFloatValue(builder.getFloatType(), 0);
    builder.emitStore(
        builder.emitFieldAddress(header, headerType.minDistanceKey),
        trace->getRayTMin());
    builder.emitStore(
        builder.emitFieldAddress(header, headerType.rayFlagsKey),
        trace->getRayFlags());
    builder.emitStore(builder.emitFieldAddress(header, headerType.rayTimeKey), time);
    auto uint3 = builder.getVectorType(builder.getUIntType(), 3);
    auto index = builder.emitIntrinsicInst(uint3, kIROp_MetalRTGetDispatchRaysIndex, 0, nullptr);
    auto dimensions =
        builder.emitIntrinsicInst(uint3, kIROp_MetalRTGetDispatchRaysDimensions, 0, nullptr);
    builder.emitStore(builder.emitFieldAddress(header, headerType.dispatchRaysIndexKey), index);
    builder.emitStore(
        builder.emitFieldAddress(header, headerType.dispatchRaysDimensionsKey),
        dimensions);
    auto erasedPointer = builder.getPtrType(builder.getVoidType(), AddressSpace::ThreadLocal);
    auto resourcePointer = builder.getPtrType(builder.getUInt8Type(), AddressSpace::ThreadLocal);
    auto customHitKind = builder.emitFieldAddress(header, headerType.customHitKindKey);
    auto attributes = rayDataType.attributesKey
                          ? builder.emitBitCast(
                                erasedPointer,
                                builder.emitFieldAddress(rayData, rayDataType.attributesKey))
                          : builder.getNullPtrValue(erasedPointer);
    auto attributesOffset =
        builder.emitFieldAddress(header, headerType.committedAttributesOffsetKey);
    // The host binds one intersection function table (IFT) per ray type. The trace's SBT
    // offset is its rayType, so a shadow ray with rayType == 1 selects tables[1].
    auto tables = load(MetalRTDescriptorResource::Tables);
    auto tableEntry = builder.emitGetOffsetPtr(tables, trace->getSbtOffset());
    auto tableHandle = builder.emitLoad(builder.emitFieldAddress(
        tableEntry,
        programDescriptor.sbtArgumentBuffer.iftEntry.handleField->getKey()));
    // Each entry stores the IFT's GPU resource ID. Convert the loaded handle to the Metal
    // table that intersect() uses to invoke candidate callbacks for this ray type.
    auto table = builder.emitIntrinsicInst(
        cast<IRDescriptorHandleType>(tableHandle->getDataType())->getResourceType(),
        kIROp_CastDescriptorHandleToResource,
        1,
        &tableHandle);
    auto integer = [&](IRIntegerValue value)
    { return builder.getIntValue(builder.getIntType(), value); };
    IRInst* operands[] = {
        integer(programDescriptor.tags),
        integer(programDescriptor.maxLevels),
        integer(IRIntegerValue(programDescriptor.geometry)),
        builder.getBoolValue(programDescriptor.hasCandidatesHit),
        builder.getBoolValue(programDescriptor.schema.missShaders.getCount() != 0),
        builder.getBoolValue(programDescriptor.schema.hitGroups.getCount() != 0),
        trace->getRayOrigin(),
        trace->getRayDirection(),
        trace->getRayTMin(),
        trace->getRayTMax(),
        time,
        trace->getRayFlags(),
        trace->getInstanceMask(),
        trace->getSbtOffset(),
        trace->getSbtStride(),
        trace->getMissIndex(),
        accelerationStructure,
        table,
        load(MetalRTDescriptorResource::MissVisibleFunctionTable),
        load(MetalRTDescriptorResource::ClosestHitVisibleFunctionTable),
        trace->getDescriptor(),
        records,
        builder.getIntValue(builder.getUIntType(), programDescriptor.hitStride),
        builder.getIntValue(builder.getUIntType(), programDescriptor.missStride),
        rayData,
        builder
            .emitIntrinsicInst(resourcePointer, kIROp_MetalRTGetGlobalResourceContext, 0, nullptr),
        programDescriptor.instanceContributionLookupFunc
            ? static_cast<IRInst*>(programDescriptor.instanceContributionLookupFunc)
            : integer(0),
        instanceContributionMetadata,
        payload ? builder.emitBitCast(erasedPointer, payload)
                : builder.getNullPtrValue(erasedPointer),
        attributes,
        customHitKind,
        index,
        dimensions,
        attributesOffset,
    };
    builder.emitIntrinsicInst(
        builder.getVoidType(),
        kIROp_MetalRTTraceDispatch,
        SLANG_COUNT_OF(operands),
        operands);
    if (payload)
        builder.emitStore(trace->getPayload(), builder.emitLoad(payload));
    trace->removeAndDeallocate();
}

/// Expands callable dispatch using the same host record format as trace dispatch. Empty source
/// data still needs a concrete pointer for Metal's indirect ABI, but has no bits to copy back.
void lowerCallable(
    IRModule* module,
    IRMetalRTCallShader* call,
    TraceProgramDescriptor& programDescriptor)
{
    IRBuilder builder(module);
    builder.setInsertBefore(call);
    auto descriptor = call->getDescriptor();
    auto records = loadResource(
        builder,
        descriptor,
        programDescriptor.sbtArgumentBuffer.getEntry(MetalRTDescriptorResource::Records));
    auto uint3 = builder.getVectorType(builder.getUIntType(), 3);
    auto index = builder.emitIntrinsicInst(uint3, kIROp_MetalRTGetDispatchRaysIndex, 0, nullptr);
    auto dimensions =
        builder.emitIntrinsicInst(uint3, kIROp_MetalRTGetDispatchRaysDimensions, 0, nullptr);
    auto data = call->getData();
    auto dataType = cast<IRPtrTypeBase>(data->getDataType())->getValueType();
    if (isEmptyType(dataType))
    {
        data = builder.emitVar(builder.getUIntType());
        builder.emitStore(data, builder.getIntValue(builder.getUIntType(), 0));
    }
    IRInst* operands[] = {
        call->getCallableIndex(),
        data,
        index,
        dimensions,
        descriptor,
        records,
        builder.getIntValue(builder.getUIntType(), programDescriptor.callableStride),
        descriptor->getDataType(),
        programDescriptor.sbtArgumentBuffer
            .getEntry(MetalRTDescriptorResource::CallableVisibleFunctionTable)
            ->getKey(),
        builder.emitIntrinsicInst(
            builder.getPtrType(builder.getUInt8Type(), AddressSpace::ThreadLocal),
            kIROp_MetalRTGetGlobalResourceContext,
            0,
            nullptr)};
    builder.emitIntrinsicInst(
        builder.getVoidType(),
        kIROp_MetalRTCallDispatch,
        SLANG_COUNT_OF(operands),
        operands);
    call->removeAndDeallocate();
}

/// Collects TraceRay and CallShader instructions after specialization. Each instruction retains
/// its descriptor type, including when a shader uses CallShader without TraceRay.
void collectDispatches(
    IRInst* parent,
    List<IRMetalTraceRay*>& traces,
    List<IRMetalRTCallShader*>& calls)
{
    for (auto child : parent->getChildren())
    {
        if (auto trace = as<IRMetalTraceRay>(child))
            traces.add(trace);
        else if (auto call = as<IRMetalRTCallShader>(child))
            calls.add(call);
        collectDispatches(child, traces, calls);
    }
}

/// Adds a Metal launch builtin only at a kernel boundary. Intermediate ordinary functions receive
/// the value from their caller through the shared invocation-parameter utility; they need not
/// inline.
class LaunchParameter : public PortableRTInvocationParameter
{
public:
    LaunchParameter(IRModule* module, IRType* type, const char* name, const char* semantic)
        : PortableRTInvocationParameter(module, type, name), m_semantic(semantic)
    {
    }

protected:
    IRInst* createParameter(IRFunc* function) override
    {
        auto parameter = PortableRTInvocationParameter::createParameter(function);
        if (auto entry = function->findDecoration<IREntryPointDecoration>())
        {
            SLANG_RELEASE_ASSERT(entry->getProfile().getStage() == Stage::Compute);
            IRBuilder builder(m_module);
            builder.addTargetSystemValueDecoration(
                parameter,
                UnownedTerminatedStringSlice(m_semantic));
        }
        return parameter;
    }

private:
    const char* m_semantic;
};

/// Collects launch queries left after stage-input lowering. Visible functions already obtain
/// these values from ray_data; the remaining queries originate in a trace's caller.
void collectLaunchQueries(IRInst* parent, List<IRInst*>& indices, List<IRInst*>& dimensions)
{
    for (auto child : parent->getChildren())
    {
        if (child->getOp() == kIROp_MetalRTGetDispatchRaysIndex)
            indices.add(child);
        else if (child->getOp() == kIROp_MetalRTGetDispatchRaysDimensions)
            dimensions.add(child);
        collectLaunchQueries(child, indices, dimensions);
    }
}

void lowerLaunchQueries(IRModule* module)
{
    List<IRInst*> indices;
    List<IRInst*> dimensions;
    collectLaunchQueries(module->getModuleInst(), indices, dimensions);
    IRBuilder builder(module);
    auto type = builder.getVectorType(builder.getUIntType(), 3);
    LaunchParameter indexParameter(module, type, "dispatchIndex", "thread_position_in_grid");
    LaunchParameter dimensionsParameter(module, type, "dispatchDimensions", "threads_per_grid");
    for (auto index : indices)
        indexParameter.legalize(index);
    for (auto dimension : dimensions)
        dimensionsParameter.legalize(dimension);
}

/// Reports only live operations that require invocation state. Exported helper libraries can
/// retain these operations for later linking by serializing their modules, but native Metal
/// output needs a selected stage or schema to define the arguments that provide that state.
void diagnoseUnboundOperations(IRInst* parent, DiagnosticSink* sink)
{
    for (auto inst : parent->getChildren())
    {
        auto op = inst->getOp();
        if (isStageInputOperation(op) || op == kIROp_MetalRTIgnoreHit ||
            op == kIROp_MetalRTAcceptHitAndEndSearch || op == kIROp_MetalRTReportHit ||
            op == kIROp_MetalRTCallShader || op == kIROp_MetalTraceRay)
        {
            sink->diagnose(Diagnostics::MetalRayTracingUnboundInvocation{
                .operation = UnownedStringSlice(getIROpInfo(op).name),
                .location = inst->sourceLoc});
        }
        diagnoseUnboundOperations(inst, sink);
    }
}

} // namespace

void diagnoseUnboundMetalPortableRayTracing(IRModule* module, DiagnosticSink* sink)
{
    diagnoseUnboundOperations(module->getModuleInst(), sink);
}

void lowerMetalPortableRayTracing(
    IRModule* module,
    TargetProgram* targetProgram,
    List<IRFunc*>& entryPoints,
    DiagnosticSink* sink,
    bool& requiresResultTypeLowering)
{
    // 1. Build wrappers for the selected stages while their source input types still describe
    // the portable contract. The AS argument-buffer conversion below replaces those types.
    // Do this before collecting dispatches because candidate wrappers can clone shader bodies.
    IRBuilder builder(module);
    auto candidateResources =
        createMetalRTCandidateResources(module, getAnyHitFunctionSignature(builder));
    auto header = createRayDataHeader(module, candidateResources);
    auto invocationContexts = createInvocationContexts(module);
    auto adapters = createMetalStageAdapters(
        module,
        targetProgram,
        entryPoints,
        header,
        candidateResources,
        invocationContexts,
        requiresResultTypeLowering,
        sink);
    if (sink->getErrorCount())
        return;

    // Metal launches ray generation as a compute kernel, even when it does not trace any rays.
    List<IRMetalTraceRay*> traces;
    List<IRMetalRTCallShader*> calls;
    // Collect TraceRay and CallShader instructions.
    collectDispatches(module->getModuleInst(), traces, calls);

    for (auto entry : entryPoints)
    {
        auto decoration = entry->findDecoration<IREntryPointDecoration>();
        if (!decoration || decoration->getProfile().getStage() != Stage::RayGeneration)
            continue;
        decoration->setOperand(
            0,
            builder.getIntValue(builder.getIntType(), Profile(Stage::Compute).raw));
    }

    // 2. Read each schema and prepare its Metal types.
    // Read the acceleration-structure type, plus the lists' concrete types, including
    // Payload, Record, Primitive and Attributes. Compute record strides and stage signatures,
    // then choose Metal acceleration-structure types and create descriptor table types.
    Dictionary<IRTraceProgramDescriptorType*, RefPtr<TraceProgramDescriptor>> programDescriptors;
    Dictionary<IRType*, IRFunc*> instanceContributions;
    auto discover = [&](IRTraceProgramDescriptorType* descriptorType, IRInst* useSite)
    {
        if (!programDescriptors.containsKey(descriptorType))
            programDescriptors.add(
                descriptorType,
                createTraceProgramDescriptor(
                    module,
                    targetProgram->getTargetReq(),
                    descriptorType,
                    header,
                    useSite,
                    sink));
    };
    // A separately compiled provider retains the complete component resource layout, even if
    // it never traces a ray. For example, a Miss shader that only reads `background` still has
    // the same `TraceProgramDescriptor<Schema> descriptor` global as ray generation. Physicalize
    // that declaration from its schema contract too; discovering only dispatch operands would
    // leave an opaque source descriptor inside the provider's shared resource context.
    // Concrete hoistable descriptor types live directly in the module after specialization.
    // Snapshot them before creating the target-local types added by createTraceProgramDescriptor().
    List<IRTraceProgramDescriptorType*> descriptorTypes;
    for (auto inst : module->getGlobalInsts())
        if (auto descriptorType = as<IRTraceProgramDescriptorType>(inst))
            descriptorTypes.add(descriptorType);
    for (auto descriptorType : descriptorTypes)
        discover(descriptorType, descriptorType);
    for (auto trace : traces)
    {
        auto descriptorType =
            cast<IRTraceProgramDescriptorType>(trace->getDescriptor()->getDataType());
        discover(descriptorType, trace);
    }
    for (auto call : calls)
        discover(cast<IRTraceProgramDescriptorType>(call->getDescriptor()->getDataType()), call);
    for (auto& pair : programDescriptors)
        if (!pair.second)
            return;
    List<MetalRTAccelerationStructureResources> accelerationStructureResources;
    if (!lowerAccelerateStructures(module, sink, accelerationStructureResources))
        return;
    Dictionary<IRType*, const MetalRTAccelerationStructureResources*> resourcesByAccelerationType;
    List<MetalRTArgumentBufferResources> accelerationStructureLayouts;
    for (const auto& resource : accelerationStructureResources)
    {
        resourcesByAccelerationType.add(resource.physicalParameterBlockType, &resource);
        accelerationStructureLayouts.add(resource);
    }
    for (auto& pair : programDescriptors)
        createDescriptorResources(
            module,
            *pair.second,
            instanceContributions,
            candidateResources,
            invocationContexts);

    // 3. Replace TraceRay and CallShader with MetalRTTraceDispatch and MetalRTCallDispatch.
    // For TraceRay, prepare per-ray storage and copy Payload in and back out around the call.
    // The new instructions carry tables, record strides and data pointers. The Metal emitter
    // later expands them into traversal and function-table calls.
    for (auto trace : traces)
    {
        auto type = cast<IRTraceProgramDescriptorType>(trace->getDescriptor()->getDataType());
        auto resource =
            resourcesByAccelerationType.getValue(trace->getAccelerationStructure()->getDataType());
        lowerTrace(module, trace, *programDescriptors.tryGetValue(type)->Ptr(), *resource);
    }
    for (auto call : calls)
    {
        auto type = cast<IRTraceProgramDescriptorType>(call->getDescriptor()->getDataType());
        lowerCallable(module, call, *programDescriptors.tryGetValue(type)->Ptr());
    }

    // Native candidate callbacks belong to selected stage exports. A tracing entry only
    // selects the host's IFT; it does not generate schema-owned dispatch functions.
    List<MetalSBTLayout> resources;
    for (auto& pair : programDescriptors)
        resources.add(pair.second->sbtArgumentBuffer);

    // 5. Replace logical stage-input accesses with values supplied by the generated wrappers.
    // For example, input.payload and input.record use wrapper arguments. Obtain launch indices
    // and dimensions from compute-kernel parameters, then replace descriptor types and layouts
    // with their concrete Metal representations. The later introduceExplicitGlobalContext pass
    // supplies the shared global-resource pointers.
    lowerVisibleStageInputs(module, adapters);
    lowerLaunchQueries(module);
    applyMetalSBTLayouts(module, resources, accelerationStructureLayouts);
}

} // namespace Slang
