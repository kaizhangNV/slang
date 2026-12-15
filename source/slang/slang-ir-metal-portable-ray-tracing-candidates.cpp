#include "slang-ir-metal-portable-ray-tracing-candidates.h"

#include "slang-ir-clone.h"
#include "slang-ir-lower-error-handling.h"
#include "slang-ir-metal-portable-ray-tracing-acceleration.h"
#include "slang-ir-metal-portable-ray-tracing-instance-path.h"
#include "slang-ir-portable-ray-tracing-util.h"
#include "slang-ir-util.h"

namespace Slang
{
namespace PortableRT
{
namespace Metal
{
namespace
{

// Zero is the ordinary AnyHit return. The other two values are nonlocal stage exits: IgnoreHit
// exits AnyHit, whereas AcceptHitAndEndSearch also exits its enclosing Intersection invocation.
enum class CandidateExit : UInt
{
    Accept,
    Ignore,
    EndSearch,
};

struct CandidateResult
{
    IRStructType* type = nullptr;
    bool hasDistance = false;
};

/// Describes the generated struct used to pass data from the generated Metal [[intersection]]
/// wrapper to the lowered user-defined AnyHit or Intersection function.
///
/// In our API, a source shader receives a stage-specific input parameter, such as
/// AnyHitInput<Context>. This is an empty struct with properties that provide access to the
/// values for the current invocation. Consider this example:
///     static void invoke(rt::AnyHitInput<Context> input)
///     {
///         float distance = input.distance;
///         // Use distance to decide whether to accept or reject the hit.
///     }
///
/// For triangle AnyHit, Metal provides that distance through a built-in parameter of its
/// native intersection function. The abbreviated wrapper signature is:
///     [[intersection(triangle, triangle_data)]]
///     NativeResult wrapper(float distance [[distance]], ...);
///
/// We generate this wrapper, collect the native parameter values into a thread-local instance
/// of this struct, and pass its address to the lowered user function. Lowering replaces source
/// property accesses with reads through these fields. For example, input.payload refers to
/// state.rayData->payload, so AnyHit writes are visible even when it rejects the candidate.
///
/// For procedural geometry, the Intersection function shares this instance with reportHit and
/// AnyHit. reportHit fills the proposed distance/attributes before invoking AnyHit and saves the
/// accepted result separately, so rejecting a later proposal preserves the earlier accepted hit.
///
/// This C++ struct records the generated IR type and its field keys. The generated layout is
/// fixed so separately compiled Intersection and AnyHit functions can exchange the same data.
struct CandidateStateLayout
{
    IRStructType* type = nullptr;
    RayDataType rayDataType;
    IRStructKey* rayData = nullptr;
    IRStructKey* record = nullptr;

    // Procedural reports accepted by this callback; currentMax starts at Metal's max_distance.
    IRStructKey* accepted = nullptr;
    IRStructKey* currentMax = nullptr;

    // The proposed hit exposed to AnyHit, which may still reject it.
    IRStructKey* distance = nullptr;
    IRStructKey* hitKind = nullptr;
    IRStructKey* attributes = nullptr;

    IRStructKey* minDistance = nullptr;
    IRStructKey* origin = nullptr;
    IRStructKey* direction = nullptr;
    IRStructKey* opaque = nullptr;
    IRStructKey* instanceIndices = nullptr;
    IRStructKey* instanceIDs = nullptr;
    IRStructKey* instanceCount = nullptr;

    // Maps an input getter opcode to the struct field that supplies its value.
    Dictionary<IROp, IRStructKey*> inputs;
};

/// Describes one built-in parameter of the generated Metal `[[intersection]]` function.
/// For `uint geometryID [[geometry_id]]`, `type` is the IR type for `uint`, `semantic` is
/// `"geometry_id"`, and `operation` is `kIROp_MetalRTGetGeometryIndex`, the getter opcode for
/// `input.geometryIndex`. Parameters without a corresponding getter use `kIROp_Invalid`.
struct CandidateParameter
{
    IRType* type;
    const char* semantic;
    IROp operation = kIROp_Invalid;
};

/// Collects the functions reachable through direct calls from the given function.
void collectFunctions(IRFunc* function, HashSet<IRFunc*>& seen, List<IRFunc*>& functions)
{
    if (!seen.add(function))
        return;
    functions.add(function);
    for (auto block : function->getBlocks())
        for (auto inst : block->getOrdinaryInsts())
            if (auto call = as<IRCall>(inst))
                if (auto callee = as<IRFunc>(call->getCallee()))
                    collectFunctions(callee, seen, functions);
}

/// Returns whether this instruction requires cloning its containing function before candidate
/// lowering. The replacement may be a generated reportHit call, a load through the candidate-state
/// pointer, or control flow for IgnoreHit/EndSearch. All of these rewrites happen in the clone.
bool requiresFunctionCloneForCandidateLowering(IROp op)
{
    switch (op)
    {
    case kIROp_MetalRTIgnoreHit:
    case kIROp_MetalRTAcceptHitAndEndSearch:
    case kIROp_MetalRTReportHit:
    case kIROp_MetalRTGetCurrentDistance:
    case kIROp_MetalRTGetHitKind:
    case kIROp_MetalRTGetObjectSpaceRay:
    case kIROp_PortableRTGetHitAttributes:
    case kIROp_MetalRTGetInstanceIndex:
    case kIROp_MetalRTGetInstanceID:
        return true;
    default:
        return false;
    }
}

/// Clones the selected invoke and helpers that later passes will rewrite for this shader.
/// Consider this call graph in IR, where getID contains a MetalRTGetInstanceID instruction:
///     AnyHit::invoke     -> helper -> getID
///     ClosestHit::invoke -> helper -> getID
///
/// Later lowering will replace the intrinsic in getID with state->instanceIDs[level] and add a
/// candidate-state pointer parameter. Rewriting the shared getID would propagate that parameter
/// into both shaders, even though ClosestHit supplies its inputs through a different struct.
///
/// For the selected AnyHit, we therefore clone invoke, helper and getID, and redirect calls in
/// those copies to the copied functions. Cloning helper is necessary even though it contains no
/// intrinsic itself: its copy must call the new getID while ClosestHit keeps using the original.
/// Helpers outside these call paths stay shared.
///
/// We always clone the root. For the remaining reachable functions, we select those containing
/// an instruction identified by requiresFunctionCloneForCandidateLowering, then include their
/// callers until the set stops growing. This function only creates and connects the copies;
/// subsequent passes rewrite their intrinsics. It appends the copies to clones and returns the
/// copied root.
IRFunc* cloneFunctionsForCandidateLowering(IRModule* module, IRFunc* root, List<IRFunc*>& clones)
{
    HashSet<IRFunc*> seen;
    List<IRFunc*> functions;
    collectFunctions(root, seen, functions);
    HashSet<IRFunc*> selected;
    selected.add(root);
    for (auto function : functions)
        for (auto block : function->getBlocks())
            for (auto inst : block->getOrdinaryInsts())
                if (requiresFunctionCloneForCandidateLowering(inst->getOp()))
                    selected.add(function);
    bool changed;
    do
    {
        changed = false;
        for (auto function : functions)
            for (auto block : function->getBlocks())
                for (auto inst : block->getOrdinaryInsts())
                    if (auto call = as<IRCall>(inst))
                        if (selected.contains(as<IRFunc>(call->getCallee())))
                            changed |= selected.add(function);
    } while (changed);

    IRBuilder builder(module);
    builder.setInsertInto(module->getModuleInst());
    IRCloneEnv environment;
    for (auto function : functions)
        if (selected.contains(function))
        {
            auto clone = cloneInstAndOperands(&environment, &builder, function);
            environment.mapOldValToNew.add(function, clone);
        }
    for (auto function : functions)
        if (selected.contains(function))
        {
            auto clone = cast<IRFunc>(lookUp(&environment, function));
            cloneInstDecorationsAndChildren(&environment, module, function, clone);
            removeLinkageDecorations(clone);
            clones.add(clone);
        }
    return cast<IRFunc>(lookUp(&environment, root));
}

IRStructKey* addField(
    IRBuilder& builder,
    IRStructType* type,
    IRType* fieldType,
    const char* name,
    const char* semantic = nullptr)
{
    auto key = builder.createStructKey();
    builder.addNameHintDecoration(key, UnownedTerminatedStringSlice(name));
    if (semantic)
        builder.addTargetSystemValueDecoration(key, UnownedTerminatedStringSlice(semantic));
    builder.createStructField(type, key, fieldType);
    return key;
}

/// Defines the native return contract. Custom attributes stay in ray_data, not in this result.
CandidateResult createResult(IRModule* module, bool procedural)
{
    IRBuilder builder(module);
    builder.setInsertInto(module->getModuleInst());
    CandidateResult result;
    result.type = builder.createStructType();
    result.hasDistance = procedural;
    builder.addNameHintDecoration(result.type, toSlice("PortableRTCandidateResult"));
    addField(builder, result.type, builder.getBoolType(), "accept", "accept_intersection");
    addField(builder, result.type, builder.getBoolType(), "continueSearch", "continue_search");
    if (procedural)
        addField(builder, result.type, builder.getFloatType(), "distance", "distance");
    return result;
}

IRInst* emitResult(
    IRBuilder& builder,
    const CandidateResult& result,
    IRInst* accept,
    IRInst* continueSearch,
    IRInst* distance = nullptr)
{
    List<IRInst*> fields = {accept, continueSearch};
    if (result.hasDistance)
    {
        SLANG_RELEASE_ASSERT(distance);
        fields.add(distance);
    }
    return builder.emitMakeStruct(result.type, fields.getCount(), fields.getBuffer());
}

IRInst* loadField(IRBuilder& builder, IRInst* state, IRStructKey* key)
{
    return builder.emitLoad(builder.emitFieldAddress(state, key));
}

void storeField(IRBuilder& builder, IRInst* state, IRStructKey* key, IRInst* value)
{
    builder.emitStore(builder.emitFieldAddress(state, key), value);
}

/// Defines the IR struct layout shared by native callbacks and stage implementations.
/// This creates the type and field declarations; createNativeCandidateCallback emits the
/// thread-local runtime instance and passes its address through the generated call chain.
CandidateStateLayout createCandidateStateLayout(IRModule* module, const RayDataType& rayDataType)
{
    IRBuilder builder(module);
    builder.setInsertInto(module->getModuleInst());
    CandidateStateLayout state;
    state.type = builder.createStructType();
    builder.addNameHintDecoration(state.type, toSlice("PortableRTCandidateState"));
    auto uintPointer = builder.getPtrType(builder.getUIntType(), AddressSpace::ThreadLocal);
    auto floatType = builder.getFloatType();
    auto uintType = builder.getUIntType();
    auto float3 = builder.getVectorType(floatType, 3);
    auto uint3 = builder.getVectorType(uintType, 3);
    state.rayDataType = rayDataType;
    state.rayData = addField(
        builder,
        state.type,
        builder.getPtrType(rayDataType.type, AddressSpace::MetalRayData),
        "rayData");
    state.record = addField(
        builder,
        state.type,
        builder.getPtrType(builder.getUInt8Type(), AddressSpace::Global),
        "record");
    state.accepted = addField(builder, state.type, builder.getBoolType(), "accepted");
    state.currentMax = addField(builder, state.type, floatType, "currentMax");
    state.distance = addField(builder, state.type, floatType, "candidateDistance");
    state.hitKind = addField(builder, state.type, uintType, "candidateHitKind");
    state.attributes = addField(
        builder,
        state.type,
        builder.getPtrType(
            builder.getVoidType(),
            AccessQualifier::Read,
            AddressSpace::ThreadLocal,
            builder.getDefaultBufferLayoutType()),
        "candidateAttributes");
    state.minDistance = addField(builder, state.type, floatType, "minDistance");
    state.origin = addField(builder, state.type, float3, "objectOrigin");
    state.direction = addField(builder, state.type, float3, "objectDirection");
    state.opaque = addField(builder, state.type, builder.getBoolType(), "opaque");
    state.instanceIndices = addField(builder, state.type, uintPointer, "instanceIndices");
    state.instanceIDs = addField(builder, state.type, uintPointer, "instanceIDs");
    state.instanceCount = addField(builder, state.type, uintType, "instanceCount");
    state.inputs.add(kIROp_MetalRTGetMinDistance, state.minDistance);
    state.inputs.add(kIROp_MetalRTGetInstanceCount, state.instanceCount);
    // Keep one fixed field order. A body's choice of getters cannot change this contract.
    struct Input
    {
        IROp op;
        IRType* type;
        const char* name;
    };
    auto matrix = builder.getMatrixType(
        floatType,
        builder.getIntValue(builder.getIntType(), 4),
        builder.getIntValue(builder.getIntType(), 3),
        builder.getIntValue(builder.getIntType(), kMatrixLayoutMode_RowMajor));
    Input inputs[] = {
        {kIROp_MetalRTGetRayTime, floatType, "rayTime"},
        {kIROp_MetalRTGetRayFlags, uintType, "rayFlags"},
        {kIROp_MetalRTGetDispatchRaysIndex, uint3, "dispatchRaysIndex"},
        {kIROp_MetalRTGetDispatchRaysDimensions, uint3, "dispatchRaysDimensions"},
        {kIROp_PortableRTGetTriangleBarycentricCoord,
         builder.getVectorType(floatType, 2),
         "barycentrics"},
        {kIROp_MetalRTGetTriangleFrontFacing, builder.getBoolType(), "frontFacing"},
        {kIROp_PortableRTGetCurveParameter, floatType, "curveParameter"},
        {kIROp_MetalRTGetWorldSpaceOrigin, float3, "worldOrigin"},
        {kIROp_MetalRTGetWorldSpaceDirection, float3, "worldDirection"},
        {kIROp_MetalRTGetPrimitiveIndex, uintType, "primitiveIndex"},
        {kIROp_MetalRTGetGeometryIndex, uintType, "geometryIndex"},
        {kIROp_MetalRTGetObjectToWorld, matrix, "objectToWorld"},
        {kIROp_MetalRTGetWorldToObject, matrix, "worldToObject"},
    };
    for (auto input : inputs)
        state.inputs.add(input.op, addField(builder, state.type, input.type, input.name));

    // The Metal ReportHit prelude reads this generated struct through a template parameter.
    // Give its fields fixed C++ names, such as currentMax, rather than unique name hints such
    // as currentMax_0. The IR still defines the field types and order in one place above.
    for (auto field : state.type->getFields())
    {
        auto key = field->getKey();
        builder.addExternCppDecoration(key, key->findDecoration<IRNameHintDecoration>()->getName());
    }
    return state;
}

/// Generates the list of built-in parameters for the Metal `[[intersection]]` function.
///
/// Metal supplies these built-ins through annotated input parameters. For example, Metal has
/// no global `GeometryIndex()` intrinsic. To read the geometry index, the intersection function
/// declares a parameter such as `uint geometryID [[geometry_id]]`.
///
/// Our portable hit shaders access these values through properties of their stage input.
/// For example, `input.geometryIndex` lowers to `kIROp_MetalRTGetGeometryIndex` on Metal.
/// We pair `"geometry_id"` with that opcode so `createNativeCandidateCallback` can store the
/// parameter in the `CandidateState` field that the lowered property getter reads.
///
/// Parameters used directly by the wrapper, such as `[[opaque]]`, need no getter opcode.
List<CandidateParameter> getParameters(
    IRBuilder& builder,
    MetalRTGeometryKind geometry,
    UInt tags,
    IRType* instancePathType)
{
    List<CandidateParameter> parameters;
    bool instancing = (tags & UInt(MetalRTTag::Instancing)) != 0;
    bool procedural = geometry == MetalRTGeometryKind::BoundingBox;
    auto floatType = builder.getFloatType();
    auto uintType = builder.getUIntType();
    auto float3 = builder.getVectorType(floatType, 3);
    if (procedural)
    {
        parameters.add({floatType, "min_distance", kIROp_MetalRTGetMinDistance});
        parameters.add({floatType, "max_distance", kIROp_MetalRTGetCurrentDistance});
        parameters.add({builder.getBoolType(), "opaque"});
    }
    else
        parameters.add({floatType, "distance", kIROp_MetalRTGetCurrentDistance});
    if (geometry == MetalRTGeometryKind::Triangle)
    {
        parameters.add(
            {builder.getVectorType(floatType, 2),
             "barycentric_coord",
             kIROp_PortableRTGetTriangleBarycentricCoord});
        parameters.add(
            {builder.getBoolType(), "front_facing", kIROp_MetalRTGetTriangleFrontFacing});
    }
    if (geometry == MetalRTGeometryKind::Curve)
        parameters.add({floatType, "curve_parameter", kIROp_PortableRTGetCurveParameter});
    parameters.add({uintType, "geometry_id", kIROp_MetalRTGetGeometryIndex});
    parameters.add({uintType, "primitive_id", kIROp_MetalRTGetPrimitiveIndex});
    if (instancing)
        parameters.add({instancePathType, "instance_id", kIROp_MetalRTGetInstanceIndex});
    if (instancing)
        parameters.add({instancePathType, "user_instance_id", kIROp_MetalRTGetInstanceID});
    parameters.add(
        {float3, instancing ? "world_space_origin" : "origin", kIROp_MetalRTGetWorldSpaceOrigin});
    parameters.add(
        {float3,
         instancing ? "world_space_direction" : "direction",
         kIROp_MetalRTGetWorldSpaceDirection});
    if (instancing)
    {
        parameters.add({float3, "origin"});
        parameters.add({float3, "direction"});
    }
    auto matrixType = builder.getMatrixType(
        floatType,
        builder.getIntValue(builder.getIntType(), 4),
        builder.getIntValue(builder.getIntType(), 3),
        builder.getIntValue(builder.getIntType(), kMatrixLayoutMode_RowMajor));
    if (instancing)
        parameters.add({matrixType, "object_to_world_transform", kIROp_MetalRTGetObjectToWorld});
    if (instancing)
        parameters.add({matrixType, "world_to_object_transform", kIROp_MetalRTGetWorldToObject});
    return parameters;
}

/// Calls an unchanged static stage with its zero-storage input token. The token is not a payload
/// copy: its intrinsic properties are supplied through invocation parameters in a later step.
void emitStageCall(IRBuilder& builder, IRFunc* invoke)
{
    auto type = invoke->getParamType(0);
    IRInst* input;
    if (auto pointer = as<IRPtrTypeBase>(type))
    {
        input = builder.emitVar(pointer->getValueType());
        builder.emitStore(input, builder.emitDefaultConstruct(pointer->getValueType()));
    }
    else
        input = builder.emitDefaultConstruct(type);
    builder.emitCallInst(invoke->getResultType(), invoke, 1, &input);
}

/// Replaces reads of logical input properties with reads from CandidateState.
/// For example, input.distance in AnyHit becomes state->candidateDistance.
///
/// parameter records which functions can provide the state pointer.
/// It adds a pointer parameter to functions that need it.
/// It updates their callers to pass the pointer.
///
/// Read the field each time the shader reads the property. For example:
///     // In an Intersection shader, assume the initial ray limit is 10.
///     float before = input.objectSpaceRay.TMax; // Reads 10.
///     input.reportHit(5, kind, attributes);     // Assume this hit is accepted.
///     float after = input.objectSpaceRay.TMax;  // Must read 5.
///
/// The accepted hit changes state->currentMax to 5.
/// The second property read must load that new value.
/// Reusing the value read before reportHit would incorrectly give 10.
void lowerMutableInputs(
    IRModule* module,
    const List<IRFunc*>& functions,
    PortableRTInvocationParameter& parameter,
    const CandidateStateLayout& state,
    bool intersection)
{
    List<IRInst*> operations;
    for (auto function : functions)
        for (auto block : function->getBlocks())
            for (auto inst : block->getOrdinaryInsts())
                if (inst->getOp() == kIROp_MetalRTGetCurrentDistance ||
                    inst->getOp() == kIROp_MetalRTGetHitKind ||
                    inst->getOp() == kIROp_MetalRTGetObjectSpaceRay ||
                    inst->getOp() == kIROp_PortableRTGetHitAttributes ||
                    inst->getOp() == kIROp_MetalRTGetInstanceIndex ||
                    inst->getOp() == kIROp_MetalRTGetInstanceID)
                    operations.add(inst);
    for (auto operation : operations)
    {
        IRBuilder builder(module);
        if (operation->getOp() == kIROp_PortableRTGetHitAttributes &&
            isBuiltinHitAttributeView(operation))
        {
            // Built-in attribute aggregates are zero-storage views. Their leaf getters receive
            // native barycentrics/curve data later and need no procedural candidate-state pointer.
            builder.setInsertBefore(operation);
            operation->replaceUsesWith(builder.emitDefaultConstruct(operation->getDataType()));
            operation->removeAndDeallocate();
            continue;
        }
        auto context = parameter.addParameterAndUpdateCallers(getParentFunc(operation));
        builder.setInsertBefore(operation);
        IRInst* value = nullptr;
        switch (operation->getOp())
        {
        case kIROp_MetalRTGetCurrentDistance:
            value = loadField(builder, context, intersection ? state.currentMax : state.distance);
            break;
        case kIROp_MetalRTGetHitKind:
            value = loadField(builder, context, state.hitKind);
            break;
        case kIROp_PortableRTGetHitAttributes:
            if (isEmptyType(operation->getDataType()))
                value = builder.emitDefaultConstruct(operation->getDataType());
            else
            {
                auto address = loadField(builder, context, state.attributes);
                auto typedPointer = builder.getPtrType(
                    operation->getDataType(),
                    cast<IRPtrType>(address->getDataType()));
                value = builder.emitLoad(builder.emitBitCast(typedPointer, address));
            }
            break;
        case kIROp_MetalRTGetInstanceIndex:
        case kIROp_MetalRTGetInstanceID:
            {
                auto key = operation->getOp() == kIROp_MetalRTGetInstanceIndex
                               ? state.instanceIndices
                               : state.instanceIDs;
                auto path = loadField(builder, context, key);
                value = builder.emitLoad(builder.emitGetOffsetPtr(path, operation->getOperand(0)));
                break;
            }
        case kIROp_MetalRTGetObjectSpaceRay:
            {
                IRInst* fields[] = {
                    loadField(builder, context, state.origin),
                    loadField(builder, context, state.minDistance),
                    loadField(builder, context, state.direction),
                    loadField(builder, context, intersection ? state.currentMax : state.distance)};
                value = builder.emitMakeStruct(operation->getDataType(), 4, fields);
                break;
            }
        default:
            SLANG_UNEXPECTED("expected candidate input");
        }
        operation->replaceUsesWith(value);
        operation->removeAndDeallocate();
    }
}

/// Converts only control-dependent candidate functions to Slang's existing throwing IR. This
/// preserves arbitrary helper return types: IgnoreHit in a value-returning helper does not need
/// to invent a value that its caller could accidentally consume. The existing error lowering
/// then turns these edges into ordinary Result calls before invocation threading continues.
bool lowerCandidateExits(
    IRModule* module,
    const List<IRFunc*>& functions,
    const HashSet<IRFunc*>& handlers,
    DiagnosticSink* sink)
{
    HashSet<IRFunc*> throwing;
    for (auto function : functions)
        for (auto block : function->getBlocks())
            for (auto inst : block->getOrdinaryInsts())
                if (inst->getOp() == kIROp_MetalRTIgnoreHit ||
                    inst->getOp() == kIROp_MetalRTAcceptHitAndEndSearch ||
                    inst->getOp() == kIROp_Throw)
                    throwing.add(function);
    bool changed;
    do
    {
        changed = false;
        for (auto function : functions)
            if (!handlers.contains(function))
                for (auto block : function->getBlocks())
                    for (auto inst : block->getOrdinaryInsts())
                        if (auto call = as<IRCall>(inst))
                            if (throwing.contains(as<IRFunc>(call->getCallee())))
                                changed |= throwing.add(function);
    } while (changed);

    IRBuilder builder(module);
    IRInst* errorType = builder.getUIntType();
    auto attribute = builder.getAttr(kIROp_FuncThrowTypeAttr, 1, &errorType);
    for (auto function : throwing)
    {
        List<IRType*> types;
        for (auto parameter : function->getParams())
            types.add(parameter->getDataType());
        function->setFullType(builder.getFuncType(
            types.getCount(),
            types.getBuffer(),
            function->getResultType(),
            attribute));
    }
    List<IRInst*> exits;
    List<IRCall*> calls;
    for (auto function : functions)
        for (auto block : function->getBlocks())
            for (auto inst : block->getOrdinaryInsts())
            {
                if (inst->getOp() == kIROp_MetalRTIgnoreHit ||
                    inst->getOp() == kIROp_MetalRTAcceptHitAndEndSearch)
                    exits.add(inst);
                if (auto call = as<IRCall>(inst))
                    if (throwing.contains(as<IRFunc>(call->getCallee())))
                        calls.add(call);
            }
    // Convert calls first: an early exit may make a later call unreachable, but retaining its
    // continuation keeps every original SSA use valid until the ordinary CFG simplifier runs.
    for (auto call : calls)
    {
        auto function = getParentFunc(call);
        auto success = builder.createBlock();
        success->insertAfter(call->getParent());
        builder.setInsertInto(success);
        auto result = builder.emitParam(call->getDataType());
        call->replaceUsesWith(result);
        for (auto suffix = call->getNextInst(); suffix;)
        {
            auto next = suffix->getNextInst();
            suffix->insertAtEnd(success);
            suffix = next;
        }
        auto failure = builder.createBlock();
        failure->insertAfter(success);
        builder.setInsertInto(failure);
        auto error = builder.emitParam(builder.getUIntType());
        if (handlers.contains(function))
            builder.emitReturn(error);
        else
            builder.emitThrow(error);
        List<IRInst*> arguments;
        for (UInt i = 0; i < call->getArgCount(); ++i)
            arguments.add(call->getArg(i));
        builder.setInsertBefore(call);
        auto replacement = builder.emitTryCallInst(
            call->getDataType(),
            success,
            failure,
            call->getCallee(),
            arguments.getCount(),
            arguments.getBuffer());
        call->transferDecorationsTo(replacement);
        call->removeAndDeallocate();
    }
    for (auto operation : exits)
    {
        auto exit = operation->getOp() == kIROp_MetalRTIgnoreHit ? CandidateExit::Ignore
                                                                 : CandidateExit::EndSearch;
        auto continuation = builder.createBlock();
        continuation->insertAfter(operation->getParent());
        for (auto suffix = operation->getNextInst(); suffix;)
        {
            auto next = suffix->getNextInst();
            suffix->insertAtEnd(continuation);
            suffix = next;
        }
        builder.setInsertBefore(operation);
        builder.emitThrow(builder.getIntValue(builder.getUIntType(), UInt(exit)));
        operation->removeAndDeallocate();
    }
    lowerErrorHandling(module, sink);
    for (auto function : functions)
        sortBlocksInFunc(function);
    return throwing.getCount() != 0;
}

/// Defines our fixed Metal signature for the ordinary Intersection implementation:
///     uint intersectionBody(
///         thread void* candidateState,
///         thread uchar* globalResourceContext,
///         visible_function_table<uint(thread void*, thread uchar*)> anyHitFunctions,
///         uint anyHitIndex);
///
/// The native [[intersection]] wrapper supplies these arguments. It declares the Metal built-in
/// parameters and collects their values into candidateState before calling this function.
/// ReportHit uses the table and record-selected index to call AnyHit with the same state and
/// global resources. The return value encodes CandidateExit; Accept means normal completion,
/// while successful ReportHit calls record accepted hits in the state.
IRFuncType* getIntersectionBodySignature(IRBuilder& builder)
{
    auto anyHit = getAnyHitFunctionSignature(builder);
    IRInst* tableOperands[] = {
        anyHit,
        builder.getIntValue(builder.getIntType(), IRIntegerValue(Stage::AnyHit))};
    IRType* parameters[] = {
        anyHit->getParamType(0),
        anyHit->getParamType(1),
        builder.getType(kIROp_MetalVisibleFunctionTable, 2, tableOperands),
        builder.getUIntType()};
    return builder.getFuncType(SLANG_COUNT_OF(parameters), parameters, builder.getUIntType());
}

/// Generates the reportHit implementation for Metal, which has no native reportHit intrinsic.
/// The hit-decision logic is implemented by _slang_metalReportHit in the Metal prelude. This
/// wrapper calls that function and generates control flow based on its returned decision.
/// Accept and Ignore return true and false, respectively. EndSearch terminates the current
/// Intersection invocation, similar to discard in a fragment shader, so we must propagate
/// that exit along the call chain.
IRFunc* createReportHit(IRModule* module, const CandidateStateLayout& state, IRType* attributesType)
{
    IRBuilder builder(module);
    builder.setInsertInto(module->getModuleInst());
    auto function = builder.createFunc();
    builder.addNameHintDecoration(function, toSlice("portableRTReportHit"));
    auto intersectionSignature = getIntersectionBodySignature(builder);
    IRType* types[] = {
        builder.getPtrType(state.type, AddressSpace::ThreadLocal),
        intersectionSignature->getParamType(1),
        intersectionSignature->getParamType(2),
        builder.getUIntType(),
        builder.getFloatType(),
        builder.getUIntType(),
        attributesType};
    function->setFullType(builder.getFuncType(SLANG_COUNT_OF(types), types, builder.getBoolType()));
    builder.setInsertInto(function);
    builder.emitBlock();
    auto candidateStatePtr = builder.emitParam(types[0]);
    auto globals = builder.emitParam(types[1]);
    auto anyHitTable = builder.emitParam(types[2]);
    auto anyHitIndex = builder.emitParam(types[3]);
    auto distance = builder.emitParam(types[4]);
    auto hitKind = builder.emitParam(types[5]);
    auto attributes = builder.emitParam(types[6]);

    // Pass a typed address so the prelude copies attributes using their emitted Metal type.
    // Empty attributes need no storage; a null void pointer selects the no-copy overload.
    IRInst* attributesPtr;
    if (isEmptyType(attributesType))
    {
        attributesPtr = builder.getNullPtrValue(
            builder.getPtrType(builder.getVoidType(), AddressSpace::ThreadLocal));
    }
    else
    {
        attributesPtr = builder.emitVar(attributesType);
        builder.emitStore(attributesPtr, attributes);
    }
    IRInst* operands[] =
        {candidateStatePtr, globals, anyHitTable, anyHitIndex, distance, hitKind, attributesPtr};
    // Processes a hit reported by source reportHit. The Metal emitter emits a call to
    // _slang_metalReportHit, which checks the distance, runs AnyHit when needed, and commits
    // accepted hits. The helper is defined in kMetalBuiltinPreludeReportHit in
    // slang-emit-metal-prelude.cpp.
    auto decision = builder.emitIntrinsicInst(
        builder.getUIntType(),
        kIROp_MetalRTProcessReportedHit,
        SLANG_COUNT_OF(operands),
        operands);

    // Generate this control flow (pseudocode):
    //     if (decision == EndSearch)
    //         throw EndSearch;
    //     return decision == Accept; // Accept returns true; Ignore (rejection) returns false.
    //
    // Consider an Intersection shader calling this helper (pseudocode):
    //     bool helper(Input input)
    //     {
    //         bool accepted = input.reportHit(...);
    //         doMoreWork(); // Must not run after EndSearch.
    //         return accepted;
    //     }
    //
    // Returning normally from reportHit would let helper execute doMoreWork and then resume
    // Intersection. emitThrow marks the EndSearch path so lowerCandidateExits can propagate it
    // through caller sites, skipping the remaining source code until the generated Intersection
    // implementation returns the exit decision. The payload and accepted hit are already
    // in ray_data when the native callback returns.
    auto terminateBlock = builder.createBlock();
    auto continueBlock = builder.createBlock();
    function->addBlock(terminateBlock);
    function->addBlock(continueBlock);
    builder.emitIfElse(
        builder.emitEql(
            decision,
            builder.getIntValue(builder.getUIntType(), UInt(CandidateExit::EndSearch))),
        terminateBlock,
        continueBlock,
        continueBlock);
    builder.setInsertInto(terminateBlock);
    builder.emitThrow(builder.getIntValue(builder.getUIntType(), UInt(CandidateExit::EndSearch)));
    builder.setInsertInto(continueBlock);
    builder.emitReturn(builder.emitEql(
        decision,
        builder.getIntValue(builder.getUIntType(), UInt(CandidateExit::Accept))));
    return function;
}

/// Builds the mapping from remaining logical Input properties to values supplied by CandidateState.
/// Each entry in adapter.inputReplacements records:
///     key: (getter opcode, getter result type)
///     value: an IR value obtained from the corresponding CandidateState field.
///
/// For example, input.dispatchRaysIndex reads CandidateState.dispatchRaysIndex. This function
/// emits the field load and records {MetalRTGetDispatchRaysIndex, uint3, loadedValue}. Payload
/// access takes the address of the payload in ray_data. Record access loads through state.record.
///
/// This function leaves the getter instructions in place. Later, after all adapters are created
/// and TraceRay/CallShader lowering has introduced any additional reads, lowerVisibleStageInputs
/// forwards these values through the user functions and replaces the getter instructions.
/// Mutable candidate reads, such as the current distance, were already handled by
/// lowerMutableInputs, which emits loads at each read so changes made by ReportHit remain visible.
void collectInputReplacements(
    IRModule* module,
    VisibleAdapter& adapter,
    IRInst* context,
    const CandidateStateLayout& state)
{
    IRBuilder builder(module);
    builder.setInsertAfter(context);
    HashSet<IRFunc*> seen;
    List<IRFunc*> functions;
    collectFunctions(adapter.function, seen, functions);
    HashSet<KeyValuePair<IROp, IRType*>> queries;
    // Nested trace/callable lowering introduces launch queries after this collection. Record
    // their replacement values now, including when the source stage reads neither one.
    for (auto op : {kIROp_MetalRTGetDispatchRaysIndex, kIROp_MetalRTGetDispatchRaysDimensions})
    {
        auto value = loadField(builder, context, state.inputs.getValue(op));
        queries.add({op, value->getDataType()});
        adapter.inputReplacements.add({op, value->getDataType(), value});
    }
    for (auto function : functions)
        for (auto block : function->getBlocks())
            for (auto operation : block->getOrdinaryInsts())
            {
                auto op = operation->getOp();
                auto type = operation->getDataType();
                if (!queries.add({op, type}))
                    continue;
                IRInst* value = nullptr;
                if (op == kIROp_PortableRTGetPayload)
                {
                    if (auto key = state.rayDataType.payloadKey)
                        value = builder.emitFieldAddress(
                            loadField(builder, context, state.rayData),
                            key);
                    else
                        value = recoverStageDataPointer(
                            builder,
                            nullptr,
                            cast<IRPtrTypeBase>(type)->getValueType());
                }
                else if (auto key = state.inputs.tryGetValue(op))
                    value = loadField(builder, context, *key);
                else if (op == kIROp_PortableRTGetRecord)
                {
                    if (isEmptyType(type))
                        value = as<IRVoidType>(type) ? builder.getVoidValue()
                                                     : builder.emitDefaultConstruct(type);
                    else
                        value = builder.emitLoad(builder.emitBitCast(
                            builder.getPtrType(type, AddressSpace::UserPointer),
                            loadField(builder, context, state.record)));
                }
                if (value)
                    adapter.inputReplacements.add({op, type, value});
            }
}

/// Give Intersection and AnyHit the same way to read each instance along the ray's path.
///
/// Metal passes one instance index and one user ID for a TLAS pointing directly to a BLAS.
/// For deeper hierarchies it passes two array views. In both cases the callback copies the
/// values into two local arrays and stores their pointers and the actual count in CandidateState.
/// The arrays stay alive if Intersection calls AnyHit through ReportHit.
///
/// For example, suppose the ray enters instance 3, then instance 7 inside it. If their user
/// IDs are 42 and 99, input.instanceCount is 2, input.getInstanceIndex(1) reads 7 from
/// instanceIndices[1], and input.getInstanceID(1) reads 99 from instanceIDs[1].
void initializeInstancePath(
    IRBuilder& builder,
    IRModule* module,
    IRInst* context,
    const CandidateStateLayout& state,
    IRInst* indices,
    IRInst* ids,
    IRIntegerValue maxLevels)
{
    SLANG_RELEASE_ASSERT(indices && ids);
    auto uintType = builder.getUIntType();
    bool indexed = indices->getDataType()->getOp() == kIROp_MetalRTInstancePath;
    // The last AS level holds primitives, so at most maxLevels - 1 levels hold instances.
    SLANG_RELEASE_ASSERT(!indexed || maxLevels > 1);
    auto capacity = indexed ? maxLevels - 1 : 1;
    auto arrayType = builder.getArrayType(uintType, builder.getIntValue(uintType, capacity));
    auto indexStorage = builder.emitVar(arrayType);
    auto idStorage = builder.emitVar(arrayType);
    auto zero = builder.getIntValue(uintType, 0);
    storeField(
        builder,
        context,
        state.instanceIndices,
        builder.emitElementAddress(indexStorage, zero));
    storeField(builder, context, state.instanceIDs, builder.emitElementAddress(idStorage, zero));
    if (!indexed)
    {
        builder.emitStore(builder.emitElementAddress(indexStorage, zero), indices);
        builder.emitStore(builder.emitElementAddress(idStorage, zero), ids);
        storeField(builder, context, state.instanceCount, builder.getIntValue(uintType, 1));
        return;
    }
    auto countFunction = createInstancePathOperation(module, InstancePathOperation::Count);
    auto elementFunction = createInstancePathOperation(module, InstancePathOperation::Element);
    auto count = builder.emitCallInst(uintType, countFunction, 1, &indices);
    storeField(builder, context, state.instanceCount, count);
    auto function = getParentFunc(context);
    for (IRIntegerValue i = 0; i < capacity; ++i)
    {
        auto element = builder.getIntValue(uintType, i);
        auto copy = builder.createBlock();
        auto next = builder.createBlock();
        function->addBlock(copy);
        function->addBlock(next);
        builder.emitIfElse(builder.emitLess(element, count), copy, next, next);
        builder.setInsertInto(copy);
        IRInst* indexArgs[] = {indices, element};
        IRInst* idArgs[] = {ids, element};
        builder.emitStore(
            builder.emitElementAddress(indexStorage, element),
            builder.emitCallInst(uintType, elementFunction, 2, indexArgs));
        builder.emitStore(
            builder.emitElementAddress(idStorage, element),
            builder.emitCallInst(uintType, elementFunction, 2, idArgs));
        builder.emitBranch(next);
        builder.setInsertInto(next);
    }
}

/// Emit the address of the candidate's hit-group record in the shader binding table (SBT).
///
/// Metal supplies the candidate's geometry index and, for instanced scenes, its instance
/// index or path. The remaining inputs come from the ray data header filled by `lowerTrace`.
///
/// First compute the index within the hit section, in records.
///
///     index = instanceContribution + geometry * geometryStride + offset
///
/// The generated `contribution` function looks up the instance's first record index in the
/// selected AS's metadata. Without instancing, the contribution is zero. The trace supplies
/// the ray type (`offset`) and the number of records to advance per geometry (`geometryStride`).
/// This stride is `rayTypeCount` for PerGeometry and zero for SharedAcrossGeometries.
/// For example, with two records per geometry and an instance contribution of 8, geometry 3
/// and ray type 1 select record 8 + 3 * 2 + 1 = 15.
///
/// Then convert the index to a byte address. The program descriptor supplies the record
/// buffer and the compiler computes one fixed `hitRecordStride` in bytes for all hit groups.
///
///     address = byteBase(records) + records[0] + index * hitRecordStride
IRInst* getSBTRecordAddress(
    IRBuilder& builder,
    IRInst* header,
    const RayDataHeader& headerType,
    IRInst* geometry,
    IRInst* instance,
    IRFunc* contribution)
{
    auto uintType = builder.getUIntType();
    // `records` points to the whole SBT record buffer. The host writes the byte offsets of
    // the hit, miss and callable sections into its first three uints, in that order.
    auto records = loadField(builder, header, headerType.recordsKey);
    auto offset = loadField(builder, header, headerType.sbtOffsetKey);
    auto geometryStride = loadField(builder, header, headerType.sbtStrideKey);
    auto index =
        builder.emitAdd(uintType, offset, builder.emitMul(uintType, geometry, geometryStride));
    if (instance)
    {
        SLANG_RELEASE_ASSERT(contribution);
        auto metadata = loadField(builder, header, headerType.instanceContributionMetadataKey);
        IRInst* arguments[] = {metadata, instance};
        index = builder.emitAdd(
            uintType,
            index,
            builder.emitCallInst(uintType, contribution, 2, arguments));
    }
    auto sectionOffset = builder.emitLoad(builder.emitGetOffsetPtr(
        records,
        builder.getIntValue(uintType, UInt(MetalRTSBTRecordSection::HitGroup))));
    auto byteOffset = builder.emitAdd(
        uintType,
        sectionOffset,
        builder
            .emitMul(uintType, index, loadField(builder, header, headerType.hitRecordStrideKey)));
    auto bytes = builder.emitBitCast(
        builder.getPtrType(builder.getUInt8Type(), AddressSpace::Global),
        records);
    return builder.emitGetOffsetPtr(bytes, byteOffset);
}

} // namespace

/// Defines our fixed Metal signature for generated AnyHit implementations:
///     uint anyHit(thread void* candidateState, thread uchar* globalResourceContext);
///
/// candidateState points to the caller's CandidateState instance in thread storage. Passing it
/// as void* keeps this signature independent of the shader's Payload, Record and Attributes
/// types; the implementation casts it back to the fixed candidate-state layout. The second
/// pointer supplies the global-resource context. The return value encodes CandidateExit:
/// Accept (0), Ignore (1), or EndSearch (2).
/// Procedural AnyHit exports a [[visible]] function with this signature for ReportHit's VFT
/// call. Native triangle/curve wrappers call an ordinary implementation with the same signature.
IRFuncType* getAnyHitFunctionSignature(IRBuilder& builder)
{
    IRType* parameters[] = {
        builder.getPtrType(builder.getVoidType(), AddressSpace::ThreadLocal),
        builder.getPtrType(builder.getUInt8Type(), AddressSpace::ThreadLocal)};
    return builder.getFuncType(SLANG_COUNT_OF(parameters), parameters, builder.getUIntType());
}

/// Creates the implementation function for a selected AnyHit or Intersection shader.
/// Consider this source AnyHit body:
///     static void invoke(rt::AnyHitInput<Context> input)
///     {
///         if (input.distance < 1.0)
///             input.ignoreHit();
///     }
///
/// We copy invoke and the helpers that need candidate lowering, then generate this initial body
/// around the copy (pseudocode; additional resource and AnyHit-selection arguments are omitted):
///     uint implementation(thread void* untypedState, ...)
///     {
///         thread CandidateState* state = (thread CandidateState*)untypedState;
///         invoke_copy(Input{});
///         return Accept;
///     }
///
/// Input{} is the source function's empty logical input, not a copy of the runtime state.
/// Subsequent steps add the required arguments to invoke_copy and its helpers. For this example,
/// input.distance becomes a load of state->candidateDistance, and input.ignoreHit() becomes an
/// exit propagated through the copied functions so implementation returns Ignore instead of
/// reaching return Accept. Other input replacements are recorded for lowerVisibleStageInputs.
/// For Intersection, returning Accept means normal completion; only successful reportHit calls
/// mark a hit accepted in the shared state.
///
/// Procedural AnyHit is exported as [[visible]] so reportHit can call it through the AnyHit VFT.
/// Triangle/curve AnyHit and procedural Intersection remain ordinary functions. Their native
/// [[intersection]] wrappers, generated by createNativeCandidateCallback, call them directly.
static VisibleAdapter createCandidateImplementation(
    IRModule* module,
    const SchemaStage& stage,
    const CandidateStateLayout& state,
    UnownedStringSlice symbolName,
    bool visible,
    bool& requiresResultTypeLowering,
    DiagnosticSink* sink)
{
    SLANG_RELEASE_ASSERT(stage.invoke && stage.input);
    SLANG_RELEASE_ASSERT(stage.stage == Stage::AnyHit || stage.stage == Stage::Intersection);

    // The native callback supplies the state and receives a CandidateExit decision.
    bool intersection = stage.stage == Stage::Intersection;
    IRBuilder builder(module);
    builder.setInsertInto(module->getModuleInst());
    VisibleAdapter result;
    result.function = builder.createFunc();
    auto signature =
        intersection ? getIntersectionBodySignature(builder) : getAnyHitFunctionSignature(builder);
    result.function->setFullType(signature);
    builder.addNameHintDecoration(result.function, symbolName);

    // Export procedural AnyHit as a visible function so reportHit can call it through a VFT.
    if (visible)
    {
        builder.addExportDecoration(result.function, symbolName);
        builder.addExternCppDecoration(result.function, symbolName);
        builder.addKeepAliveDecoration(result.function);
        IRInst* tableOperands[] = {
            signature,
            builder.getIntValue(builder.getIntType(), IRIntegerValue(stage.stage))};
        auto tableType = builder.getType(kIROp_MetalVisibleFunctionTable, 2, tableOperands);
        builder.addDecoration(
            result.function,
            kIROp_MetalVisibleFunctionDecoration,
            tableOperands[1],
            tableType);
    }

    // Receive shared state and global resources. Intersection also receives the descriptor's
    // AnyHit table and the current record's slot, allowing one body to serve several hit groups.
    builder.setInsertInto(result.function);
    builder.emitBlock();
    // The adapter's first parameter is thread void*. The caller passes the address of its
    // CandidateState instance through this fixed signature; the cast below recovers its type.
    auto erasedState = builder.emitParam(signature->getParamType(0));
    builder.addNameHintDecoration(erasedState, toSlice("candidateState"));
    auto globals = builder.emitParam(signature->getParamType(1));
    builder.addNameHintDecoration(globals, toSlice("globalResourceContext"));
    if (visible)
        builder.addDecoration(globals, kIROp_MetalRTGlobalResourceContextDecoration);
    IRInst* anyHitTable = nullptr;
    IRInst* anyHitIndex = nullptr;
    if (intersection)
    {
        anyHitTable = builder.emitParam(signature->getParamType(2));
        builder.addNameHintDecoration(anyHitTable, toSlice("anyHitFunctions"));
        anyHitIndex = builder.emitParam(signature->getParamType(3));
        builder.addNameHintDecoration(anyHitIndex, toSlice("anyHitIndex"));
    }

    // Emit a pointer-conversion instruction from thread void* to thread CandidateState*.
    auto candidateStatePtr =
        builder.emitBitCast(builder.getPtrType(state.type, AddressSpace::ThreadLocal), erasedState);

    // Clone invoke and helpers that need candidate-specific lowering, keeping other helpers
    // shared. Call the clone with an empty logical Input; lowering supplies its property values.
    List<IRFunc*> functions;
    auto invoke = cloneFunctionsForCandidateLowering(module, stage.invoke, functions);
    emitStageCall(builder, invoke);

    // Normal completion accepts an AnyHit candidate. For Intersection, it does not report a hit:
    // the native callback reads state.accepted and state.currentMax set by successful reportHit.
    builder.emitReturn(builder.getIntValue(builder.getUIntType(), UInt(CandidateExit::Accept)));

    // Track the IR value supplying CandidateState* in each function that needs it. bind records
    // {result.function -> candidateStatePtr} in a compiler-side dictionary: this implementation
    // already has the pointer. When lowerMutableInputs reaches a getter in a helper, forwarding
    // adds a pointer parameter to that helper and its callers until it reaches this binding.
    PortableRTInvocationParameter stateParameter(
        module,
        candidateStatePtr->getDataType(),
        "candidateState");
    stateParameter.bind(result.function, candidateStatePtr);
    // Reload mutable properties at each use so, for example, input.objectSpaceRay.TMax reflects
    // an earlier successful reportHit.
    lowerMutableInputs(module, functions, stateParameter, state, intersection);
    if (intersection)
    {
        // Build reportHit for this shader's attribute type. Its AnyHit selection comes from the
        // caller, so the generated helper does not depend on a particular hit group's filter.
        auto report = createReportHit(module, state, stage.input->getAttributesType());
        PortableRTInvocationParameter globalsParameter(
            module,
            globals->getDataType(),
            "globalResources");
        PortableRTInvocationParameter tableParameter(
            module,
            anyHitTable->getDataType(),
            "anyHitFunctions");
        PortableRTInvocationParameter indexParameter(
            module,
            anyHitIndex->getDataType(),
            "anyHitIndex");
        globalsParameter.bind(result.function, globals);
        tableParameter.bind(result.function, anyHitTable);
        indexParameter.bind(result.function, anyHitIndex);

        // Replace source reportHit operations with helper calls, adding the required state,
        // resources and AnyHit selection to enclosing functions and their callers as needed.
        List<IRInst*> reports;
        for (auto function : functions)
            for (auto block : function->getBlocks())
                for (auto operation : block->getOrdinaryInsts())
                    if (operation->getOp() == kIROp_MetalRTReportHit)
                        reports.add(operation);
        for (auto operation : reports)
        {
            auto function = getParentFunc(operation);
            IRInst* arguments[] = {
                stateParameter.addParameterAndUpdateCallers(function),
                globalsParameter.addParameterAndUpdateCallers(function),
                tableParameter.addParameterAndUpdateCallers(function),
                indexParameter.addParameterAndUpdateCallers(function),
                operation->getOperand(0),
                operation->getOperand(1),
                operation->getOperand(2)};
            builder.setInsertBefore(operation);
            operation->replaceUsesWith(builder.emitCallInst(
                builder.getBoolType(),
                report,
                SLANG_COUNT_OF(arguments),
                arguments));
            operation->removeAndDeallocate();
        }

        // reportHit can end the search, so include it when lowering nonlocal exits below.
        functions.add(report);
    }

    // Propagate IgnoreHit/EndSearch through helper calls and handle them at this implementation.
    // Return the exit decision to the caller without executing source statements after the exit.
    functions.add(result.function);
    HashSet<IRFunc*> handlers;
    handlers.add(result.function);
    requiresResultTypeLowering |= lowerCandidateExits(module, functions, handlers, sink);

    // Save payload pointers, Record values and fixed built-ins for lowerVisibleStageInputs.
    // That pass forwards them after trace/callShader lowering has introduced any additional reads.
    collectInputReplacements(module, result, candidateStatePtr, state);
    return result;
}

/// Generates the [[intersection]] wrapper that Metal calls during ray traversal.
/// Metal requires built-in inputs to be declared as parameters of this function, such as
/// float distance [[distance]] for a triangle AnyHit callback. The wrapper collects these inputs
/// and data from ray_data into a thread-local struct, then passes its address to the function
/// generated by createCandidateImplementation. That function runs the user's shader logic. The
/// wrapper returns the hit result in the format Metal requires.
/// Consider the generated wrapper in pseudocode:
///     NativeResult callback(nativeInputs..., rayData)
///     {
///         state = prepareInvocation(nativeInputs, rayData);
///         decision = implementation(&state, ...);
///         return makeNativeResult(state, decision);
///     }
static void createNativeCandidateCallback(
    IRModule* module,
    const SchemaStage& stage,
    IRFunc* implementation,
    const CandidateStateLayout& state,
    const RayDataHeader& header,
    InstanceContributionLookupCache& instanceContributionLookups,
    const MetalRTCandidateResources& candidateResources,
    const TraversalRequirements& requirements,
    MetalRTGeometryKind geometry,
    UnownedStringSlice symbolName)
{
    IRBuilder builder(module);
    const auto& rayDataType = state.rayDataType;
    bool procedural = geometry == MetalRTGeometryKind::BoundingBox;
    auto nativeResult = createResult(module, procedural);
    auto instancePathType = requirements.maxLevels > 0 ? builder.getType(kIROp_MetalRTInstancePath)
                                                       : builder.getUIntType();
    auto parameters = getParameters(builder, geometry, requirements.tags, instancePathType);
    IRFunc* contribution = nullptr;
    if (requirements.tags & UInt(MetalRTTag::Instancing))
        contribution = instanceContributionLookups.getOrCreate(module, instancePathType);
    builder.setInsertInto(module);
    auto function = builder.createFunc();
    builder.addNameHintDecoration(function, symbolName);
    builder.addExportDecoration(function, symbolName);
    builder.addExternCppDecoration(function, symbolName);
    builder.addKeepAliveDecoration(function);
    IRInst* decoration[] = {
        builder.getIntValue(builder.getIntType(), UInt(geometry)),
        builder.getIntValue(builder.getIntType(), requirements.tags),
        builder.getIntValue(builder.getIntType(), requirements.maxLevels)};
    builder.addDecoration(function, kIROp_MetalIntersectionFunctionDecoration, decoration, 3);
    List<IRType*> types;
    for (auto parameter : parameters)
        types.add(parameter.type);
    types.add(builder.getPtrType(rayDataType.type, AddressSpace::MetalRayData));
    function->setFullType(builder.getFuncType(types, nativeResult.type));
    builder.setInsertInto(function);
    builder.emitBlock();
    Dictionary<String, IRInst*> semantics;
    Dictionary<IROp, IRInst*> values;
    for (auto parameter : parameters)
    {
        auto value = builder.emitParam(parameter.type);
        builder.addNameHintDecoration(value, UnownedTerminatedStringSlice(parameter.semantic));
        builder.addTargetSystemValueDecoration(
            value,
            UnownedTerminatedStringSlice(parameter.semantic));
        semantics.add(String(parameter.semantic), value);
        if (parameter.operation != kIROp_Invalid)
            values.add(parameter.operation, value);
    }
    auto rayData = builder.emitParam(types.getLast());
    builder.addNameHintDecoration(rayData, toSlice("rayData"));
    builder.addTargetSystemValueDecoration(rayData, toSlice("payload"));
    auto rayHeader = builder.emitFieldAddress(rayData, rayDataType.headerKey);
    if (procedural)
        requireHitAttributeCapacity(builder, stage.input->getAttributesType());
    // Allocate the runtime state shared by this callback, its stage body and nested AnyHit calls.
    auto context = builder.emitVar(state.type);
    builder.emitStore(context, builder.emitDefaultConstruct(state.type));
    storeField(builder, context, state.rayData, rayData);
    auto instance = values.tryGetValue(kIROp_MetalRTGetInstanceIndex);
    // Combine this candidate's geometry and instance with the trace's ray type to find its
    // SBT record. The procedural path reads the AnyHit VFT index from the record header.
    // Skip that header when storing the address of the shader's input.record bytes.
    auto record = getSBTRecordAddress(
        builder,
        rayHeader,
        header,
        values.getValue(kIROp_MetalRTGetGeometryIndex),
        instance ? *instance : nullptr,
        contribution);
    storeField(
        builder,
        context,
        state.record,
        builder.emitGetOffsetPtr(
            record,
            builder.getIntValue(builder.getUIntType(), kMetalRTRecordHeaderSize)));

    struct HeaderInput
    {
        IRStructKey* key;
        IROp op;
    };
    HeaderInput headerInputs[] = {
        {header.minDistanceKey, kIROp_MetalRTGetMinDistance},
        {header.rayTimeKey, kIROp_MetalRTGetRayTime},
        {header.rayFlagsKey, kIROp_MetalRTGetRayFlags},
        {header.dispatchRaysIndexKey, kIROp_MetalRTGetDispatchRaysIndex},
        {header.dispatchRaysDimensionsKey, kIROp_MetalRTGetDispatchRaysDimensions}};
    for (auto input : headerInputs)
        if (!values.containsKey(input.op))
            values.add(input.op, loadField(builder, rayHeader, input.key));
    for (auto input : state.inputs)
        if (auto value = values.tryGetValue(input.first))
            storeField(builder, context, input.second, *value);
    auto distance = values.getValue(kIROp_MetalRTGetCurrentDistance);
    storeField(builder, context, state.currentMax, distance);
    storeField(builder, context, state.distance, distance);
    storeField(builder, context, state.origin, semantics.getValue(String("origin")));
    storeField(builder, context, state.direction, semantics.getValue(String("direction")));
    if (auto opaque = semantics.tryGetValue(String("opaque")))
        storeField(builder, context, state.opaque, *opaque);
    if (auto front = values.tryGetValue(kIROp_MetalRTGetTriangleFrontFacing))
    {
        IRInst* fields[] = {
            *front,
            builder.getIntValue(builder.getUIntType(), 254),
            builder.getIntValue(builder.getUIntType(), 255)};
        storeField(
            builder,
            context,
            state.hitKind,
            builder.emitIntrinsicInst(builder.getUIntType(), kIROp_Select, 3, fields));
    }
    if (instance)
        initializeInstancePath(
            builder,
            module,
            context,
            state,
            *instance,
            values.getValue(kIROp_MetalRTGetInstanceID),
            requirements.maxLevels);
    else
    {
        auto floatType = builder.getFloatType();
        auto zero = builder.getFloatValue(floatType, 0);
        auto one = builder.getFloatValue(floatType, 1);
        IRInst* elements[] = {one, zero, zero, zero, one, zero, zero, zero, one, zero, zero, zero};
        auto matrixType =
            cast<IRPtrTypeBase>(
                builder
                    .emitFieldAddress(context, state.inputs.getValue(kIROp_MetalRTGetObjectToWorld))
                    ->getDataType())
                ->getValueType();
        auto identity = builder.emitMakeMatrix(matrixType, 12, elements);
        storeField(
            builder,
            context,
            state.inputs.getValue(kIROp_MetalRTGetObjectToWorld),
            identity);
        storeField(
            builder,
            context,
            state.inputs.getValue(kIROp_MetalRTGetWorldToObject),
            identity);
    }
    auto signature = getAnyHitFunctionSignature(builder);
    auto globals = builder.emitIntrinsicInst(
        signature->getParamType(1),
        kIROp_MetalRTGetGlobalResourceContext,
        0,
        nullptr);
    List<IRInst*> arguments;
    arguments.add(builder.emitBitCast(signature->getParamType(0), context));
    arguments.add(globals);
    if (procedural)
    {
        auto resources = loadField(builder, rayHeader, header.candidateResourcesKey);
        auto anyHitHandle =
            loadField(builder, resources, candidateResources.anyHitFunctions->getKey());
        arguments.add(builder.emitIntrinsicInst(
            cast<IRDescriptorHandleType>(anyHitHandle->getDataType())->getResourceType(),
            kIROp_CastDescriptorHandleToResource,
            1,
            &anyHitHandle));
        auto recordWords = builder.emitBitCast(
            builder.getPtrType(builder.getUIntType(), AddressSpace::Global),
            record);
        arguments.add(builder.emitLoad(
            builder.emitGetOffsetPtr(recordWords, builder.getIntValue(builder.getUIntType(), 1))));
    }
    auto decision = builder.emitCallInst(builder.getUIntType(), implementation, arguments);
    auto continueSearch = builder.emitNeq(
        decision,
        builder.getIntValue(builder.getUIntType(), UInt(CandidateExit::EndSearch)));
    if (procedural)
        builder.emitReturn(emitResult(
            builder,
            nativeResult,
            loadField(builder, context, state.accepted),
            continueSearch,
            loadField(builder, context, state.currentMax)));
    else
        builder.emitReturn(emitResult(
            builder,
            nativeResult,
            builder.emitNeq(
                decision,
                builder.getIntValue(builder.getUIntType(), UInt(CandidateExit::Ignore))),
            continueSearch));
}

/// Legalizes one selected `AnyHit` or `Intersection` shader into a form Metal can execute.
///
/// Metal does not have separate `AnyHit` and `Intersection` shader stages. Instead, it calls a
/// function marked `[[intersection]]` when traversal encounters a potential hit. We generate code
/// around this function to implement the behavior of our API's `AnyHit` and `Intersection` shaders.
///
/// For triangles and curves, Metal computes the intersection itself. Our API disallows a user
/// `Intersection` shader for these built-in primitives, but allows `AnyHit` to accept or reject the
/// hit. We therefore map that `AnyHit` shader to a Metal `[[intersection]]` function.
///
/// For procedural geometry, the user supplies an `Intersection` shader, which we map to a Metal
/// `[[intersection]]` function. The user may also supply `AnyHit`. In the DXR/SPIR-V model,
/// `ReportHit` can invoke `AnyHit` to decide whether to accept a hit reported by `Intersection`.
/// Metal has no equivalent intrinsic, so we generate the `reportHit` logic ourselves, including the
/// call to `AnyHit` through a visible-function table (`VFT`).
///
/// The host binds the generated functions according to these rules. `IFT` means Metal's
/// intersection-function table:
///
/// @verbatim
/// User's shader              Function the host binds       Who invokes it?
/// Triangle/curve `AnyHit`     `[[intersection]]` wrapper    Metal traversal via `IFT`
/// Procedural `Intersection`  `[[intersection]]` wrapper    Metal traversal via `IFT`
/// Procedural `AnyHit`         `[[visible]]` implementation  `reportHit` through `AnyHit` `VFT`
/// @endverbatim
///
/// In the implementation below, `createCandidateImplementation` lowers the user's shader body.
/// `createNativeCandidateCallback` creates the `[[intersection]]` wrapper that calls that body.
/// We separate these functions because our API's `AnyHitInput<Context>` and
/// `IntersectionInput<Context>` are logical inputs: they expose properties without storing the
/// corresponding built-in values. Metal provides those values through specially annotated
/// parameters of `[[intersection]]`. For example, a triangle `AnyHit` shader reads
/// `input.distance`, while Metal supplies it like this (abbreviated signature):
/// ```metal
/// [[intersection(triangle, triangle_data)]]
/// NativeResult wrapper(float distance [[distance]], ...);
/// ```
/// These annotated parameters are Metal's way of supplying built-ins to the shader.
/// The wrapper collects their values into a struct and passes its address to the implementation,
/// where property accesses read the corresponding fields. Other properties, such as `payload` and
/// `Record`, use data from `ray_data` and the `SBT` record buffer.
///
/// For the cases that need a native wrapper, we lower the implementation first, then generate the
/// wrapper that supplies its inputs.
///
/// `createCandidateImplementation` has one additional job for procedural `AnyHit`: mark the
/// generated function `[[visible]]` so the host can bind it in the `VFT`. This case needs no
/// `[[intersection]]` wrapper, because the generated `reportHit` code calls it and supplies its
/// inputs.
VisibleAdapter createSelectedCandidateAdapter(
    IRModule* module,
    TargetRequest* target,
    const SchemaStage& stage,
    RayDataTypeCache& rayDataTypeCache,
    InstanceContributionLookupCache& instanceContributionLookups,
    const MetalRTCandidateResources& candidateResources,
    UnownedStringSlice symbolName,
    bool& requiresResultTypeLowering,
    DiagnosticSink* sink)
{
    auto primitive = getBuiltinRole(stage.input->getPrimitiveType());
    bool procedural = primitive == KnownBuiltinDeclName::RayTracingBoundingBoxPrimitive;
    auto rayDataType = rayDataTypeCache.getOrCreate(module, stage.input->getPayloadType());
    auto state = createCandidateStateLayout(module, rayDataType);
    // Procedural AnyHit is called through a VFT when Intersection reports a hit.
    // Intersection and triangle/curve AnyHit become native IFT callbacks.
    if (procedural && stage.stage == Stage::AnyHit)
        return createCandidateImplementation(
            module,
            stage,
            state,
            symbolName,
            true,
            requiresResultTypeLowering,
            sink);

    TraversalRequirements requirements;
    if (!getTraversalRequirements(
            stage.input->getAccelerationStructureType(),
            target,
            stage.invoke,
            sink,
            requirements))
        return {};
    MetalRTGeometryKind geometry;
    switch (primitive)
    {
    case KnownBuiltinDeclName::RayTracingTrianglePrimitive:
        geometry = MetalRTGeometryKind::Triangle;
        break;
    case KnownBuiltinDeclName::RayTracingCurvePrimitive:
        geometry = MetalRTGeometryKind::Curve;
        break;
    case KnownBuiltinDeclName::RayTracingBoundingBoxPrimitive:
        geometry = MetalRTGeometryKind::BoundingBox;
        break;
    default:
        SLANG_UNEXPECTED("expected a checked portable ray-tracing primitive");
    }
    auto result = createCandidateImplementation(
        module,
        stage,
        state,
        toSlice("portableRTCandidateImplementation"),
        false,
        requiresResultTypeLowering,
        sink);
    createNativeCandidateCallback(
        module,
        stage,
        result.function,
        state,
        rayDataTypeCache.header,
        instanceContributionLookups,
        candidateResources,
        requirements,
        geometry,
        symbolName);
    return result;
}

} // namespace Metal
} // namespace PortableRT
} // namespace Slang
