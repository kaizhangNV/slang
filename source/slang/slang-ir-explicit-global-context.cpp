// slang-ir-explicit-global-context.cpp
#include "slang-ir-explicit-global-context.h"

#include "slang-ir-call-graph.h"
#include "slang-ir-clone.h"
#include "slang-ir-insts.h"
#include "slang-ir-metal-portable-ray-tracing-context.h"
#include "slang-ir-metal-portable-ray-tracing-target.h"
#include "slang-ir-util.h"
#include "slang-rich-diagnostics.h"
#include "slang-target.h"

namespace Slang
{

// The job of this pass is take global-scope declarations
// that are actually scoped to a single shader thread or
// thread-group, and wrap them up in an explicit "context"
// type that gets passed between functions.

enum class GlobalObjectKind : UInt
{
    None = 0,
    GlobalVar = 1 << 0,
    GlobalParam = 1 << 1,
    All = 0xFFFFFFFF,
};

enum class HoistGlobalVarOptions : UInt
{
    PlainGlobal = 0,
    SharedGlobal = 1 << 0,
    RaytracingGlobal = 1 << 1,
    All = 0xFFFFFFFF,
};

struct IntroduceExplicitGlobalContextPass
{

    // TODO: (#4742) Discontinuity of AddressSpace values between targets
    // (SpvStorageClassFunction vs. AddressSpace::ThreadLocal) needs
    // to be addressed. This means `addressSpaceOfLocals` may be refactored out.

    /// Target specific options to manage `IntroduceExplicitGlobalContextPass`
    class ExplicitContextPolicy
    {
    public:
        ExplicitContextPolicy(CodeGenTarget inTarget)
            : target(inTarget)
        {
            switch (target)
            {
            case CodeGenTarget::SPIRV:
            case CodeGenTarget::SPIRVAssembly:
                hoistableGlobalObjectKind = GlobalObjectKind::GlobalVar;
                requiresFuncTypeCorrectionPass = true;
                addressSpaceOfLocals = AddressSpace::Function;
                hoistGlobalVarOptions = HoistGlobalVarOptions::PlainGlobal;
                break;
            case CodeGenTarget::CUDASource:
            case CodeGenTarget::CUDAHeader:
                hoistableGlobalObjectKind = GlobalObjectKind::GlobalVar;

                // One important exception is that CUDA *does* support
                // global variables with the `__shared__` qualifer, with
                // semantics that exactly match HLSL/Slang `groupshared`.
                //
                // We thus need to skip processing of global variables
                // that were marked `groupshared`. In our current IR,
                // this is represented as a variable with the `@GroupShared`
                // rate on its type.
                //
                hoistGlobalVarOptions = HoistGlobalVarOptions(
                    0 | (UInt)HoistGlobalVarOptions::PlainGlobal |
                    (UInt)HoistGlobalVarOptions::RaytracingGlobal);
                break;
            }
        }

        bool canHoistType(GlobalObjectKind hoistable)
        {
            return (UInt)hoistableGlobalObjectKind & (UInt)hoistable;
        }

        bool canHoistGlobalVar(IRInst* inst)
        {
            if (!((UInt)hoistGlobalVarOptions & (UInt)HoistGlobalVarOptions::SharedGlobal) &&
                as<IRGroupSharedRate>(inst->getRate()))
                return false;

            if (!((UInt)hoistGlobalVarOptions & (UInt)HoistGlobalVarOptions::RaytracingGlobal))
            {
                for (auto decoration : inst->getDecorations())
                {
                    switch (decoration->getOp())
                    {
                    case kIROp_VulkanRayPayloadDecoration:
                    case kIROp_VulkanRayPayloadInDecoration:
                    case kIROp_VulkanCallablePayloadDecoration:
                    case kIROp_VulkanCallablePayloadInDecoration:
                    case kIROp_VulkanHitObjectAttributesDecoration:
                    case kIROp_VulkanHitAttributesDecoration:
                        return false;
                    default:
                        continue;
                    };
                }
            }

            // Do not move specialization constants to context.
            switch (target)
            {
            case CodeGenTarget::Metal:
            case CodeGenTarget::MetalLib:
            case CodeGenTarget::MetalLibAssembly:
                {
                    auto varLayout = findVarLayout(inst);
                    if (varLayout &&
                        varLayout->findOffsetAttr(LayoutResourceKind::SpecializationConstant))
                        return false;
                }
            }
            return true;
        }

        bool requiresFuncTypeCorrection() { return requiresFuncTypeCorrectionPass; }

        AddressSpace getAddressSpaceOfLocal() { return addressSpaceOfLocals; }

    private:
        HoistGlobalVarOptions hoistGlobalVarOptions = HoistGlobalVarOptions::All;
        GlobalObjectKind hoistableGlobalObjectKind = GlobalObjectKind::All;
        bool requiresFuncTypeCorrectionPass = false;
        AddressSpace addressSpaceOfLocals = AddressSpace::ThreadLocal;
        CodeGenTarget target;
    };

    IntroduceExplicitGlobalContextPass(IRModule* module, CodeGenTarget target, DiagnosticSink* sink)
        : m_module(module), m_target(target), m_sink(sink), m_options(target)
    {
    }

    IRModule* m_module = nullptr;
    CodeGenTarget m_target = CodeGenTarget::Unknown;
    DiagnosticSink* m_sink = nullptr;

    IRStructType* m_contextStructType = nullptr;
    IRPtrType* m_contextStructPtrType = nullptr;

    // RayGeneration and Miss can be compiled separately. They must agree on the fields
    // of MetalSharedGlobalResources even if only Miss reads background[0]. Each binding
    // marked by preserveMetalRTGlobalResources gets a field. Each shader invocation keeps
    // its own mutable globals, such as scratch, in its private KernelContext.
    //
    //     struct MetalSharedGlobalResources { Buffer background; };
    //     struct KernelContext
    //     {
    //         MetalSharedGlobalResources* sharedGlobalResources;
    //         uint scratch;
    //     };

    // The IR struct type for MetalSharedGlobalResources.
    IRStructType* sharedGlobalResourceStructType = nullptr;

    // The sharedGlobalResources field is a thread pointer to MetalSharedGlobalResources.
    IRPtrType* sharedGlobalResourceStructPtr = nullptr;

    // Use this key to load KernelContext::sharedGlobalResources.
    IRStructKey* sharedGlobalResourceStructKey = nullptr;

    struct GlobalParamInfo
    {
        // Original global param inst.
        IRGlobalParam* globalParam = nullptr;

        // New entry point param that is created by this pass.
        IRParam* entryPointParam = nullptr;

        // Orignating entry point obtained from entry point param decoration, if it exists.
        IRFunc* originatingEntryPoint = nullptr;
    };

    List<GlobalParamInfo> m_globalParams;
    List<IRGlobalVar*> m_globalVars;
    List<IRFunc*> m_entryPoints;

    // IR functions for the native callbacks Metal invokes through an intersection function
    // table (IFT). Each callback builds its resource context from Metal buffer arguments.
    List<IRFunc*> m_metalIFT;

    // IR functions for shaders invoked through a visible function table (VFT), such as Miss.
    // Their fixed signatures already provide a way to receive the caller's resource pointer.
    List<IRFunc*> m_metalVFT;

    // The subset of m_globalParams marked by preserveMetalRTGlobalResources. These become
    // the fields of MetalSharedGlobalResources in the same order for every shader.
    List<GlobalParamInfo> m_sharedGlobalParams;

    // Look up a buffer's IRGlobalParam* to find the IFT callbacks that reference it,
    // directly or through helpers. For example, if only callback A reads the materials
    // buffer through loadMaterials(), the entry for materials is {A}. This tells us
    // which callback needs a buffer parameter for materials.
    // buildEntryPointReferenceGraph also records functions, so its key type is IRInst*.
    Dictionary<IRInst*, HashSet<IRFunc*>> m_mapSharedGlobalParamToIFT;

    // Record the IR instructions generated for calls to trace() and callShader().
    // We fill their globalContext operands so Miss, ClosestHit and Callable can read
    // the caller's resource bindings.
    List<IRInst*> m_metalDispatchInsts;

    // Temporary MetalRTGetGlobalResourceContext instructions. We replace each result with
    // the resource pointer for the enclosing function, then remove the instruction.
    List<IRInst*> m_resourceContextRequests;

    ExplicitContextPolicy m_options;

    AddressSpace getAddressSpaceOfLocal() { return m_options.getAddressSpaceOfLocal(); }

    bool canHoistType(GlobalObjectKind hoistable) { return m_options.canHoistType(hoistable); }

    bool canHoistGlobalVar(IRInst* inst) { return m_options.canHoistGlobalVar(inst); }

    void processModule()
    {
        IRBuilder builder(m_module);

        // The transformation we will perform will need to affect
        // global variables, global shader parameters, and entry-point
        // function (at the very least), and we start with an explicit
        // pass to collect these entities into explicit lists to simplify
        // looping over them later.
        //
        for (auto inst : m_module->getGlobalInsts())
        {
            switch (inst->getOp())
            {
            case kIROp_GlobalVar:
                {
                    if (!canHoistType(GlobalObjectKind::GlobalVar))
                        continue;
                    // A "global variable" in HLSL (and thus Slang) is actually
                    // a weird kind of thread-local variable, and so it cannot
                    // actually be lowered to a global variable on targets where
                    // globals behave like, well, globals.
                    //
                    auto globalVar = cast<IRGlobalVar>(inst);

                    // Actual globals don't need to be moved to the context
                    if (as<IRActualGlobalRate>(globalVar->getRate()))
                    {
                        continue;
                    }

                    if (!canHoistGlobalVar(globalVar))
                        continue;

                    m_globalVars.add(globalVar);
                }
                break;

            case kIROp_GlobalParam:
                {
                    if (!canHoistType(GlobalObjectKind::GlobalParam))
                        continue;
                    // Global parameters are another HLSL/Slang concept
                    // that doesn't have a parallel in languages like C/C++.
                    //
                    auto globalParam = cast<IRGlobalParam>(inst);

                    if (!canHoistGlobalVar(globalParam))
                        continue;

                    // One detail we need to be careful about is that as a result
                    // of legalizing the varying parameters of compute kernels to
                    // CPU or CUDA, we can end up with global parameters for varying
                    // parameters on CUDA (e.g., to represent `threadIdx`. We thus
                    // skip any global-scope parameters that are varying instead of
                    // uniform.
                    //
                    if (isCUDATarget(m_target) || isCPUTarget(m_target))
                    {
                        auto layoutDecor = globalParam->findDecoration<IRLayoutDecoration>();
                        SLANG_ASSERT(layoutDecor);
                        auto layout = as<IRVarLayout>(layoutDecor->getLayout());
                        SLANG_ASSERT(layout);
                        if (isVaryingParameter(layout))
                            continue;
                    }

                    // Because of upstream passes, we expect there to be only a
                    // single global uniform parameter (at most).
                    //
                    // Note: If we ever changed out mind about the representation
                    // and wanted to support multiple global parameters, we could
                    // easily generalize this code to work with a list.

                    // For CUDA output, we want to leave the global uniform
                    // parameter where it is, because it will translate to
                    // a global `__constant__` variable.
                    if (m_target == CodeGenTarget::CUDASource ||
                        m_target == CodeGenTarget::CUDAHeader)
                        continue;

                    GlobalParamInfo globalParamInfo;
                    globalParamInfo.globalParam = globalParam;

                    // Entry point param decorations are not required anymore after this pass and
                    // must be removed for entry point param emit. Remoeving it here prevents the
                    // decoration from being cloned when creating struct keys and entry point
                    // parameters.
                    if (const auto entryPointParamDecoration =
                            globalParam->findDecoration<IREntryPointParamDecoration>())
                    {
                        globalParamInfo.originatingEntryPoint =
                            entryPointParamDecoration->getEntryPoint();
                        entryPointParamDecoration->removeAndDeallocate();
                    }

                    m_globalParams.add(globalParamInfo);

                    // Only global parameters in the shared Metal ray-tracing layout carry
                    // IRMetalRTSharedGlobalResourceDecoration. For example, even if only Miss
                    // reads background, RayGeneration must include it at the same offset.
                    if (globalParam->findDecoration<IRMetalRTSharedGlobalResourceDecoration>())
                        m_sharedGlobalParams.add(globalParamInfo);
                }
                break;

            case kIROp_Func:
                {
                    // Scan ordinary helper functions as well as shader entry points.
                    // A helper may call trace() without directly accessing any global resources.
                    // However, the generated dispatch must forward the shared resource context
                    // to the selected ClosestHit or Miss shader, which may access global resources.
                    auto func = cast<IRFunc>(inst);
                    if (func->findDecoration<IRMetalIntersectionFunctionDecoration>())
                        m_metalIFT.add(func);
                    if (func->findDecoration<IRMetalVisibleFunctionDecoration>())
                        m_metalVFT.add(func);
                    if (isMetalTarget(m_target))
                        collectMetalTableDispatches(func);
                    // Each shader or CUDA launch creates per-invocation global storage. Ordinary
                    // clones instead receive their caller's context through the direct call.
                    if (!isShaderOrCudaKernelEntryPoint(func))
                        continue;

                    m_entryPoints.add(func);
                }
                break;
            }
        }

        // Metal requires global resources used by a native intersection callback to be
        // passed as explicit parameters. Before replacing global references with context
        // field accesses, record which callbacks reference each global resource, including
        // references made by helpers they call directly.
        //
        // For example, suppose Intersection reads buffer A and invokes a separately
        // compiled AnyHit shader that reads buffer B. We can discover the reference to
        // A, but the indirect call through the VFT hides the reference to B.
        //
        // To support such indirect calls, createContextForEntryPoint later supplies all
        // shared resources that Metal allows as callback parameters whenever the callback
        // requests a shared resource context.
        if (m_metalIFT.getCount())
            buildEntryPointReferenceGraph(m_mapSharedGlobalParamToIFT, m_metalIFT.getArrayView());

        orderSharedGlobalParameters();
        diagnoseCandidateResourceAccesses();
        diagnoseProviderGroupSharedAccesses();

        // If there are no global-scope entities that require processing,
        // then we can completely skip the work of this pass for CUDA/Metal.
        //
        // Note: We cannot skip the rest of the pass for CPU, because
        // it is responsible for introducing the explicit entry-point
        // parameter that is used for passing in the global param(s).
        //
        if (!isCPUTarget(m_target))
        {
            if (m_globalParams.getCount() == 0 && m_globalVars.getCount() == 0)
            {
                replaceResourceContextRequestsWithNull();
                return;
            }
        }

        // KernelContext holds the private variables for this invocation. Ordinary helpers
        // receive a pointer to it so their writes are visible to their caller.
        m_contextStructType = builder.createStructType();
        if (m_target == CodeGenTarget::CPPHeader)
        {
            builder.addExternCppDecoration(
                m_contextStructType,
                UnownedTerminatedStringSlice("KernelContext"));
        }
        builder.addNameHintDecoration(
            m_contextStructType,
            UnownedTerminatedStringSlice("KernelContext"));

        // The context will usually be passed around by pointer,
        // so we get and cache that pointer type up front.
        //
        m_contextStructPtrType = builder.getPtrType(m_contextStructType, getAddressSpaceOfLocal());


        // A Metal function table call passes sharedGlobalResources alongside the stage inputs.
        // Put the shared bindings in MetalSharedGlobalResources so the caller can pass that
        // pointer without exposing its private globals.
        if (m_sharedGlobalParams.getCount())
        {
            sharedGlobalResourceStructType = builder.createStructType();
            builder.addNameHintDecoration(
                sharedGlobalResourceStructType,
                toSlice("MetalSharedGlobalResources"));
            sharedGlobalResourceStructPtr =
                builder.getPtrType(sharedGlobalResourceStructType, AddressSpace::ThreadLocal);
            sharedGlobalResourceStructKey = builder.createStructKey();
            builder.addNameHintDecoration(
                sharedGlobalResourceStructKey,
                toSlice("sharedGlobalResources"));
            builder.createStructField(
                m_contextStructType,
                sharedGlobalResourceStructKey,
                sharedGlobalResourceStructPtr);

            for (auto globalParam : m_sharedGlobalParams)
                createContextStructField(
                    globalParam.globalParam,
                    GlobalObjectKind::GlobalParam,
                    globalParam.globalParam->getFullType(),
                    true);
        }

        // Create the remaining fields in each invocation's private KernelContext.
        for (auto globalParam : m_globalParams)
        {
            // Shared global parameters already have fields in MetalSharedGlobalResources.
            // KernelContext accesses them through its sharedGlobalResources pointer, so we
            // don't need to create individual fields for them again.
            if (isSharedGlobalParameter(globalParam.globalParam))
                continue;

            createContextStructField(
                globalParam.globalParam,
                GlobalObjectKind::GlobalParam,
                globalParam.globalParam->getFullType());
        }
        for (auto globalVar : m_globalVars)
        {
            // A `IRGlobalVar` represents a pointer to where the variable is stored,
            // so we need to create a field of the pointed-to type to represent it.
            //
            createContextStructField(
                globalVar,
                GlobalObjectKind::GlobalVar,
                getGlobalVarPtrType(globalVar));
        }

        // Once all the fields have been created, we can process the entry points.
        //
        // Each entry point will create a local `KernelContext` variable and
        // initialize it based on the parameters passed to the entry point.
        //
        // The local variable introduced here will be registered as the representation
        // of the context to be used in the body of the entry point.
        //
        for (auto entryPoint : m_entryPoints)
        {
            createContextForEntryPoint(entryPoint);
        }

        // Give each shader invocation through a VFT its own KernelContext for private globals.
        // For example, RayGeneration passes Miss a MissInvocationContext containing the
        // payload and record addresses as well as the sharedGlobalResources pointer. Miss stores
        // that pointer in its own KernelContext so both shaders can read the same background
        // buffer while each has its own scratch variable.
        for (auto function : m_metalVFT)
            createContextForVisibleFunction(function);

        // Native candidates may call a separately compiled procedural AnyHit provider. Fill
        // every bindable field in the shared component layout so its indirect reads have the
        // same resource context. Callbacks without indirect calls bind only what they read.
        for (auto function : m_metalIFT)
            createContextForEntryPoint(function, true);

        // Now that we've prepared all the entry points, we can make another
        // pass over the global parameters/variables and start to replace
        // their use sites with references to the fields of the context.
        //
        // Wherever a global parameter/variable is being referenced in a function,
        // we will need to find or create a context value for that function
        // to use. The context value for entry points has already been established
        // above, but other functions will have an explicit context parameter
        // added on demand.
        //
        for (auto globalParam : m_globalParams)
        {
            replaceUsesOfGlobalParam(globalParam.globalParam);
        }
        for (auto globalVar : m_globalVars)
        {
            replaceUsesOfGlobalVar(globalVar);
        }

        // All entry points now have contexts. Fill each dispatch at its own call site so
        // even a helper that only traces receives a KernelContext from its caller.
        for (auto dispatch : m_metalDispatchInsts)
        {
            builder.setInsertBefore(dispatch);
            auto resources = getResourceContextForInst(builder, dispatch);
            setDispatchResourceContext(dispatch, resources);
        }

        // A native callback passes the pointer as an ordinary call argument. Replace those
        // uses too, then remove all requests, including ones detached by the loop above.
        for (auto request : m_resourceContextRequests)
        {
            builder.setInsertBefore(request);
            request->replaceUsesWith(getResourceContextForInst(builder, request));
            request->removeAndDeallocate();
        }

        // These declarations have become entry arguments or fields; keeping the old globals
        // alive now would emit duplicate, unbound resource declarations in Metal.
        for (auto parameter : m_sharedGlobalParams)
            if (auto keepAlive = parameter.globalParam->findDecoration<IRKeepAliveDecoration>())
                keepAlive->removeAndDeallocate();

        // SPIRV requires a correct IR func-type to emit properly
        if (m_options.requiresFuncTypeCorrection())
        {
            for (auto pairOfFuncs : m_mapFuncToContextPtr)
            {
                if (pairOfFuncs.second->getOp() == kIROp_Var)
                    continue;
                fixUpFuncType(pairOfFuncs.first);
            }
        }
    }

    // As noted above, we will maintain mappings to record
    // the key for the context field created for a global
    // variable parameter, and to record the context pointer
    // value to use for a function.
    //
    struct ContextFieldInfo
    {
        IRStructKey* key = nullptr;

        // Is this field a pointer to the actual value?
        // For groupshared variables, this will be true.
        bool needDereference = false;
        // A shared field lives in context->sharedGlobalResources. Other keys index context itself.
        bool isSharedResource = false;
    };
    Dictionary<IRInst*, ContextFieldInfo> m_mapInstToContextFieldInfo;
    Dictionary<IRFunc*, IRInst*> m_mapFuncToContextPtr;

    bool isReferencedByMetalIntersection(IRGlobalParam* resource, IRFunc* callback)
    {
        auto callbacks = m_mapSharedGlobalParamToIFT.tryGetValue(resource);
        return callbacks && callbacks->contains(callback);
    }

    // Collect the instructions that need the shared bindings. We cannot supply the pointer
    // until processModule has built MetalSharedGlobalResources and set up each function's context.
    //
    // For example, lowerTrace generates the following IR, shown in pseudocode.
    //
    //     p = MetalRTGetGlobalResourceContext()
    //     MetalRTTraceDispatch(..., globalContext = p, ...)
    //
    // Record the dispatch itself so we can set its globalContext operand even when the
    // original placeholder is gone. lowerCallable uses the same pattern for a Callable shader.
    //
    // createNativeCandidateCallback also emits a request, but passes p directly to the
    // generated implementation, e.g. intersectionImpl(state, p, anyHitTable, anyHitIndex).
    // There is no trace or callable dispatch at that call site. The request tells us which
    // callback needs bindings and where to substitute the pointer in the call.
    void collectMetalTableDispatches(IRFunc* function)
    {
        for (auto block : function->getBlocks())
        {
            for (auto operation : block->getChildren())
            {
                if (as<IRMetalRTTraceDispatch>(operation) || as<IRMetalRTCallDispatch>(operation))
                    m_metalDispatchInsts.add(operation);
                else if (operation->getOp() == kIROp_MetalRTGetGlobalResourceContext)
                    m_resourceContextRequests.add(operation);
            }
        }
    }

    bool isSharedGlobalParameter(IRInst* parameter)
    {
        return parameter->findDecoration<IRMetalRTSharedGlobalResourceDecoration>() != nullptr;
    }

    // A binding index is local to a resource kind and space.
    struct ResourceBinding
    {
        LayoutResourceKind kind;
        UInt space;
        UInt index;
    };

    ResourceBinding getResourceBinding(IRGlobalParam* parameter)
    {
        auto layout = findVarLayout(parameter);
        SLANG_RELEASE_ASSERT(layout);
        for (auto offset : layout->getOffsetAttrs())
        {
            switch (offset->getResourceKind())
            {
            case LayoutResourceKind::MetalBuffer:
            case LayoutResourceKind::MetalTexture:
            case LayoutResourceKind::SamplerState:
                return {offset->getResourceKind(), offset->getSpace(), offset->getOffset()};
            default:
                break;
            }
        }
        SLANG_UNEXPECTED("a shared Metal resource must have its ProgramLayout binding");
    }

    // Separately compiled RayGeneration and Miss shaders can discover globals in different
    // orders. They share a pointer to MetalSharedGlobalResources, so both must place each
    // field at the same offset.
    //
    // Sort first by the index that preserveMetalRTGlobalResources assigned to each original
    // parameter in IRMetalRTSharedGlobalResourceDecoration. Resource legalization can split
    // one parameter into several bindings that all inherit that index. Break ties by resource
    // kind, then binding space, then binding index.
    //
    // For example, a constant buffer containing a float and a TraceProgramDescriptor splits
    // into a constant buffer for the float and an SBT argument buffer. If both are in the
    // same space, buffer(2) comes before buffer(5) in both shaders.
    void orderSharedGlobalParameters()
    {
        m_sharedGlobalParams.sort(
            [&](const GlobalParamInfo& left, const GlobalParamInfo& right)
            {
                auto leftIndex = getIntVal(
                    left.globalParam->findDecoration<IRMetalRTSharedGlobalResourceDecoration>()
                        ->getOperand(0));
                auto rightIndex = getIntVal(
                    right.globalParam->findDecoration<IRMetalRTSharedGlobalResourceDecoration>()
                        ->getOperand(0));
                if (leftIndex != rightIndex)
                    return leftIndex < rightIndex;
                auto a = getResourceBinding(left.globalParam);
                auto b = getResourceBinding(right.globalParam);
                if (a.kind != b.kind)
                    return UInt(a.kind) < UInt(b.kind);
                if (a.space != b.space)
                    return a.space < b.space;
                return a.index < b.index;
            });
    }

    // AnyHit and Intersection providers execute under the intersection driver's resource
    // restrictions. Checking their actual reads diagnoses an unsupported texture without
    // rejecting an unrelated ray-generation texture declared in the same component.
    void diagnoseCandidateResourceAccesses()
    {
        List<IRFunc*> providers = m_metalIFT;
        for (auto function : m_metalVFT)
        {
            auto visible = function->findDecoration<IRMetalVisibleFunctionDecoration>();
            auto stage = Stage(visible->getStageKind()->getValue());
            if (stage == Stage::AnyHit || stage == Stage::Intersection)
                providers.add(function);
        }
        if (!providers.getCount())
            return;
        Dictionary<IRInst*, HashSet<IRFunc*>> references;
        buildEntryPointReferenceGraph(references, providers.getArrayView());
        for (auto parameter : m_sharedGlobalParams)
        {
            auto readers = references.tryGetValue(parameter.globalParam);
            if (readers && readers->getCount() &&
                !isMetalPortableRayTracingBindableResource(parameter.globalParam))
            {
                SLANG_RELEASE_ASSERT(m_sink);
                m_sink->diagnose(Diagnostics::MetalRayTracingCandidateResourceKind{
                    .location = parameter.globalParam->sourceLoc});
            }
        }
    }

    // A selected ray shader begins an invocation without a threadgroup launch. Consider a
    // Miss provider calling a helper that writes a groupshared array: its private context
    // cannot supply the threadgroup allocation that a compute entry creates. Diagnose the
    // actual provider access here, before representing that global as a context pointer.
    // Other compute entries in the component may still use the same declaration.
    void diagnoseProviderGroupSharedAccesses()
    {
        List<IRFunc*> providers = m_metalVFT;
        providers.addRange(m_metalIFT);
        if (!providers.getCount())
            return;
        Dictionary<IRInst*, HashSet<IRFunc*>> references;
        buildEntryPointReferenceGraph(references, providers.getArrayView());
        for (auto globalVar : m_globalVars)
        {
            if (!as<IRGroupSharedRate>(globalVar->getRate()))
                continue;
            auto readers = references.tryGetValue(globalVar);
            if (!readers || !readers->getCount())
                continue;
            SLANG_RELEASE_ASSERT(m_sink);
            m_sink->diagnose(Diagnostics::UnsupportedTargetIntrinsic{
                .operation = "groupshared storage in a portable ray-tracing stage",
                .location = globalVar->sourceLoc});
        }
    }

    // Load privateContext->sharedGlobalResources. The caller needs the address of the shared
    // bindings, so passing the address of the pointer field would add one indirection.
    IRInst* getSharedResourceContextPtr(IRBuilder& builder, IRInst* privateContext)
    {
        auto pointer = builder.emitFieldAddress(
            builder.getPtrType(sharedGlobalResourceStructPtr),
            privateContext,
            sharedGlobalResourceStructKey);
        return builder.emitLoad(sharedGlobalResourceStructPtr, pointer);
    }

    // Find the KernelContext of the function containing inst. For a direct helper call
    // this can add a KernelContext* parameter and pass it through the callers. The VFT
    // signature was fixed before the resource struct existed, so it carries the shared
    // pointer as thread uchar*. The receiving shader casts it back to the concrete type.
    IRInst* getResourceContextForInst(IRBuilder& builder, IRInst* inst)
    {
        auto erasedType = builder.getPtrType(builder.getUInt8Type(), AddressSpace::ThreadLocal);
        if (!sharedGlobalResourceStructType)
            return builder.emitDefaultConstruct(erasedType);
        auto privateContext = findOrCreateContextPtrForInst(inst);
        // Recursive direct-call propagation can change the builder's insertion neighborhood.
        builder.setInsertBefore(inst);
        auto resources = getSharedResourceContextPtr(builder, privateContext);
        return builder.emitBitCast(erasedType, resources);
    }

    // The globalContext operands are at zero-based indices 25 and 9 in slang-ir-insts.lua.
    // Metal emission copies this pointer into the invocation context for the selected
    // ClosestHit or Miss shader after traversal, or for the Callable shader on callShader.
    void setDispatchResourceContext(IRInst* dispatch, IRInst* resources)
    {
        if (auto trace = as<IRMetalRTTraceDispatch>(dispatch))
        {
            trace->setOperand(25, resources);
        }
        else
        {
            auto call = cast<IRMetalRTCallDispatch>(dispatch);
            call->setOperand(9, resources);
        }
    }

    // With no globals we skip context creation, but the fixed signatures still have a
    // resource pointer. Supply null for both dispatches and ordinary callback arguments.
    void replaceResourceContextRequestsWithNull()
    {
        IRBuilder builder(m_module);
        auto pointerType = builder.getPtrType(builder.getUInt8Type(), AddressSpace::ThreadLocal);
        for (auto dispatch : m_metalDispatchInsts)
        {
            builder.setInsertBefore(dispatch);
            setDispatchResourceContext(dispatch, builder.emitDefaultConstruct(pointerType));
        }
        for (auto request : m_resourceContextRequests)
        {
            builder.setInsertBefore(request);
            request->replaceUsesWith(builder.emitDefaultConstruct(request->getDataType()));
            request->removeAndDeallocate();
        }
    }

    // Reconstruct the callee's KernelContext without changing its VFT signature. For example,
    // Miss copies invocation->sharedGlobalResources into its own KernelContext. It can read
    // RayGeneration's background buffer while writes to scratch stay local to Miss.
    // The initializer pass already inserted its private initializers.
    void createContextForVisibleFunction(IRFunc* function)
    {
        IRBuilder builder(m_module);
        builder.setInsertBefore(function->getFirstBlock()->getFirstOrdinaryInst());
        IRInst* resourcePointer = nullptr;
        for (auto parameter : function->getParams())
        {
            // Candidate AnyHit receives the resource pointer directly. Post-traversal and
            // callable stages receive it as a field of their fixed invocation context.
            if (parameter->findDecoration<IRMetalRTGlobalResourceContextDecoration>())
            {
                resourcePointer = parameter;
                break;
            }
            auto pointerType = as<IRPtrTypeBase>(parameter->getDataType());
            auto contextType =
                pointerType ? as<IRStructType>(pointerType->getValueType()) : nullptr;
            if (!contextType)
                continue;
            for (auto field : contextType->getFields())
            {
                auto role = field->getKey()->findDecoration<IRMetalRTInvocationFieldDecoration>();
                if (role && getIntVal(role->getRole()) ==
                                IRIntegerValue(MetalRTInvocationField::SharedGlobalResources))
                {
                    resourcePointer = builder.emitLoad(builder.emitFieldAddress(
                        builder.getPtrType(field->getFieldType(), AddressSpace::ThreadLocal),
                        parameter,
                        field->getKey()));
                    break;
                }
            }
        }
        SLANG_RELEASE_ASSERT(resourcePointer);

        auto privateContext = builder.emitVar(m_contextStructType);
        addKernelContextNameHint(privateContext);
        m_mapFuncToContextPtr.add(function, privateContext);
        if (sharedGlobalResourceStructType)
        {
            auto resources = builder.emitBitCast(sharedGlobalResourceStructPtr, resourcePointer);
            auto field = builder.emitFieldAddress(
                builder.getPtrType(sharedGlobalResourceStructPtr),
                privateContext,
                sharedGlobalResourceStructKey);
            builder.emitStore(field, resources);
        }
    }

    void createContextStructField(
        IRInst* originalInst,
        GlobalObjectKind kind,
        IRType* type,
        bool isSharedResource = false)
    {
        // Creating a field in the context struct to represent
        // `originalInst` is straightforward.

        IRBuilder builder(m_module);
        builder.setInsertBefore(m_contextStructType);

        IRType* fieldDataType = type;
        bool needDereference = false;
        if (kind == GlobalObjectKind::GlobalVar)
        {
            auto ptrType = as<IRPtrTypeBase>(type);
            if (ptrType->getAddressSpace() == AddressSpace::GroupShared)
            {
                fieldDataType = ptrType;
                needDereference = true;
            }
            else
            {
                fieldDataType = as<IRPtrTypeBase>(type)->getValueType();
            }
        }

        // We create a "key" for the new field, and then a field
        // of the appropraite type.
        //
        auto key = builder.createStructKey();
        builder.createStructField(
            isSharedResource ? sharedGlobalResourceStructType : m_contextStructType,
            key,
            fieldDataType);

        key->sourceLoc = originalInst->sourceLoc;

        // Clone all original decorations to the new struct key.
        IRCloneEnv cloneEnv;
        cloneInstDecorationsAndChildren(&cloneEnv, m_module, originalInst, key);
        if (m_target == CodeGenTarget::CPPHeader)
        {
            builder.addExternCppDecoration(
                key,
                originalInst->findDecoration<IRNameHintDecoration>()->getName());
        }

        // We end by making note of the key that was created
        // for the instruction, so that we can use the key
        // to access the field later.
        //
        m_mapInstToContextFieldInfo.add(
            originalInst,
            ContextFieldInfo{key, needDereference, isSharedResource});
    }

    void createContextForEntryPoint(IRFunc* entryPointFunc, bool isMetalIntersection = false)
    {
        // We can only introduce the explicit context into
        // entry points that have definitions.
        //
        auto firstBlock = entryPointFunc->getFirstBlock();
        if (!firstBlock)
            return;

        IRBuilder builder(m_module);

        // The code we introduce will all be added to the start
        // of the first block of the function.
        //
        auto firstOrdinary = firstBlock->getFirstOrdinaryInst();
        builder.setInsertBefore(firstOrdinary);

        // If there was a global-scope uniform parameter before,
        // then we need to introduce an explicit parameter onto
        // each entry-point function to represent it.
        //

        List<GlobalParamInfo> entryPointParamsToAdd;
        for (auto globalParam : m_globalParams)
        {
            // Suppose Intersection reads buffer 3 and invokes a separately compiled AnyHit
            // that reads buffer 7. Only buffer 3 appears in the direct reference graph. A
            // resource request in this callback means we must also supply every shared
            // binding that Metal accepts as a callback argument, including buffer 7.
            // Without a request we only need the bindings the callback actually references.
            if (isMetalIntersection)
            {
                bool requestedResources = false;
                for (auto request : m_resourceContextRequests)
                    requestedResources |= request->getParent()->getParent() == entryPointFunc;
                if (requestedResources && isSharedGlobalParameter(globalParam.globalParam))
                {
                    if (!isMetalPortableRayTracingBindableResource(globalParam.globalParam))
                        continue;
                }
                else if (!isReferencedByMetalIntersection(globalParam.globalParam, entryPointFunc))
                    continue;
            }
            // A parameter introduced for one kernel belongs only to that entry point.
            else if (
                globalParam.originatingEntryPoint &&
                globalParam.originatingEntryPoint != entryPointFunc)
            {
                continue;
            }

            globalParam.entryPointParam =
                builder.createParam(globalParam.globalParam->getFullType());
            IRCloneEnv cloneEnv;
            cloneInstDecorationsAndChildren(
                &cloneEnv,
                m_module,
                globalParam.globalParam,
                globalParam.entryPointParam);
            if (isMetalIntersection)
                globalParam.entryPointParam->sourceLoc = globalParam.globalParam->sourceLoc;
            entryPointParamsToAdd.add(globalParam);

            // The new parameter will be the last one in the
            // parameter list of the entry point.
            //
            globalParam.entryPointParam->insertBefore(firstOrdinary);
        }

        if (isCPUTarget(m_target) && m_globalParams.getCount() == 0)
        {
            // The nature of our current ABI for entry points on CPU
            // means that we need an explicit parameter to be *declared*
            // for the global uniforms, even if it is never used.
            //
            auto placeholderParam = builder.createParam(builder.getRawPointerType());
            placeholderParam->insertBefore(firstOrdinary);
        }

        // The `KernelContext` to use inside the entry point
        // will be a local variable declared in the first block.
        //
        auto contextVarPtr = builder.emitVar(m_contextStructType);
        addKernelContextNameHint(contextVarPtr);
        m_mapFuncToContextPtr.add(entryPointFunc, contextVarPtr);

        // Kernels and native callbacks receive their own Metal arguments. Allocate the
        // resource struct here and save its address before filling it from those arguments.
        IRInst* resourceContext = nullptr;
        if (sharedGlobalResourceStructType)
        {
            resourceContext = builder.emitVar(sharedGlobalResourceStructType);
            builder.addNameHintDecoration(resourceContext, toSlice("sharedGlobalResources"));
            auto resourceField = builder.emitFieldAddress(
                builder.getPtrType(sharedGlobalResourceStructPtr),
                contextVarPtr,
                sharedGlobalResourceStructKey);
            builder.emitStore(resourceField, resourceContext);
        }

        // If there is a global-scope uniform parameter, then
        // we need to use our new explicit entry point parameter
        // to inialize the corresponding field of the `KernelContext`
        // before moving on with execution of the kernel body.
        //
        for (auto entryPointParam : entryPointParamsToAdd)
        {
            auto fieldInfo = m_mapInstToContextFieldInfo[entryPointParam.globalParam];
            auto fieldType = entryPointParam.globalParam->getFullType();
            auto fieldPtrType = builder.getPtrType(fieldType);

            // We compute the addrress of the field and store the
            // value of the parameter into it.
            //
            auto fieldPtr = builder.emitFieldAddress(
                fieldPtrType,
                fieldInfo.isSharedResource ? resourceContext : contextVarPtr,
                fieldInfo.key);
            builder.emitStore(fieldPtr, entryPointParam.entryPointParam);
        }

        // Note: at this point the `KernelContext` has additional
        // fields for global variables that do not seem to have
        // been initialized.
        //
        // Instead of making this pass take responsibility for initializing
        // global variables, it is instead expected that clients will
        // run the pass in `slang-ir-explicit-global-init` first,
        // in order to move all initialization of globals into the
        // entry point functions.
        //
        // To support groupshared variables on Metal,we need to allocate the
        // memory by defining a local variable in the entry point, and pass
        // the address of that variable to the context.
        //
        for (auto globalVar : m_globalVars)
        {
            auto fieldInfo = m_mapInstToContextFieldInfo[globalVar];
            if (fieldInfo.needDereference)
            {
                auto var = builder.emitVar(
                    globalVar->getDataType()->getValueType(),
                    AddressSpace::GroupShared);
                if (auto nameDecor = globalVar->findDecoration<IRNameHintDecoration>())
                {
                    builder.addNameHintDecoration(var, nameDecor->getName());
                }
                auto ptrPtrType =
                    builder.getPtrType(getGlobalVarPtrType(globalVar), getAddressSpaceOfLocal());
                auto fieldPtr = builder.emitFieldAddress(ptrPtrType, contextVarPtr, fieldInfo.key);
                builder.emitStore(fieldPtr, var);
            }
        }

        // Update entry point function type after potentially adding parameters.
        fixUpFuncType(entryPointFunc);
    }

    void replaceUsesOfGlobalParam(IRGlobalParam* globalParam)
    {
        IRBuilder builder(m_module);

        // A global shader parameter was mapped to a field
        // in the context structure, so we find the appropriate key.
        //
        auto fieldInfo = m_mapInstToContextFieldInfo[globalParam];

        auto valType = globalParam->getFullType();
        auto ptrType = builder.getPtrType(valType);

        // We then iterate over the uses of the parameter,
        // being careful to defend against the use/def information
        // being changed while we walk it.
        //
        IRUse* nextUse = nullptr;
        for (IRUse* use = globalParam->firstUse; use; use = nextUse)
        {
            nextUse = use->nextUse;

            // Consider this example:
            //
            //     AppendStructuredBuffer<int> output;
            //
            // Earlier passes split `output` into `output.elements` and `output.counter`, then
            // produce IR like this:
            //
            //     [CounterBuffer(%outputCounter)]
            //     %outputElements = global_param
            //     %outputCounter = global_param
            //
            // `CounterBuffer` identifies the counter associated with the elements parameter; it
            // does not read the counter's runtime value. This pass moves both parameters into a
            // structure:
            //
            //     %outputElementsKey = key
            //     %outputCounterKey = key
            //     struct KernelContext
            //     {
            //         field(%outputElementsKey, ...)
            //         field(%outputCounterKey, ...)
            //     }
            //
            // Therefore the decoration must become `CounterBuffer(%outputCounterKey)`. When this
            // loop processes `%outputCounter`, `fieldInfo.key` is `%outputCounterKey`, so replace
            // the decoration operand directly. Ordinary uses inside functions are instead
            // replaced with loads from the corresponding field below.
            auto user = use->getUser();
            if (as<IRDecoration>(user))
            {
                use->set(fieldInfo.key);
                continue;
            }

            // At each use site, we need to look up the context
            // pointer that is appropriate for that use.
            //
            auto contextParam = findOrCreateContextPtrForInst(user);
            builder.setInsertBefore(user);

            // For example, Miss reads background[0] through
            // context->sharedGlobalResources->background[0]. Private fields need only context.
            auto storage = fieldInfo.isSharedResource
                               ? getSharedResourceContextPtr(builder, contextParam)
                               : contextParam;
            auto ptr = builder.emitFieldAddress(ptrType, storage, fieldInfo.key);
            auto val = builder.emitLoad(valType, ptr);
            use->set(val);
        }
    }

    IRType* getGlobalVarPtrType(IRGlobalVar* globalVar)
    {
        IRBuilder builder(globalVar);
        if (as<IRGroupSharedRate>(globalVar->getRate()))
        {
            return builder.getPtrType(
                globalVar->getDataType()->getValueType(),
                AddressSpace::GroupShared);
        }
        return builder.getPtrType(
            globalVar->getDataType()->getValueType(),
            getAddressSpaceOfLocal());
    }

    void replaceUsesOfGlobalVar(IRGlobalVar* globalVar)
    {
        IRBuilder builder(m_module);

        // A global variable was mapped to a field
        // in the context structure, so we find the appropriate key.
        //
        auto fieldInfo = m_mapInstToContextFieldInfo[globalVar];

        auto ptrType = getGlobalVarPtrType(globalVar);
        if (fieldInfo.needDereference)
            ptrType = builder.getPtrType(ptrType, getAddressSpaceOfLocal());

        // We then iterate over the uses of the variable,
        // being careful to defend against the use/def information
        // being changed while we walk it.
        //
        IRUse* nextUse = nullptr;
        for (IRUse* use = globalVar->firstUse; use; use = nextUse)
        {
            nextUse = use->nextUse;
            auto user = use->getUser();

            // Ensure the use site checked actually requires a replacement
            if (as<IRDecoration>(user))
                continue;

            // At each use site, we need to look up the context
            // pointer that is appropriate for that use.
            //
            auto contextParam = findOrCreateContextPtrForInst(user);
            builder.setInsertBefore(user);

            // The address of the variable can be produced by
            // taking the address of the corresponding field
            // in the context struct.
            //
            auto ptr = builder.emitFieldAddress(ptrType, contextParam, fieldInfo.key);
            if (fieldInfo.needDereference)
                ptr = builder.emitLoad(ptr);
            use->set(ptr);
        }

        // We've replaced all uses of the global var so we should remove it.
        // We leave decorations on the global var above, so if we do not remove it
        // here, the global var will not be processed for elimination in
        // eliminateDeadCode.
        globalVar->removeAndDeallocate();
    }

    IRInst* findOrCreateContextPtrForInst(IRInst* inst)
    {
        // When looking up the context pointer to use for
        // an instruction, we need to find the enclosing
        // function and use whatever context pointer it uses.
        //
        for (IRInst* i = inst; i; i = i->getParent())
        {
            if (auto func = as<IRFunc>(i))
            {
                return findOrCreateContextPtrForFunc(func);
            }
        }

        // If a non-constant global entity is being referenced by
        // something that is *not* nested under an IR function, then
        // we are in trouble.
        //
        SLANG_UNEXPECTED("no outer func at use site for global");
        UNREACHABLE_RETURN(nullptr);
    }

    IRInst* findOrCreateContextPtrForFunc(IRFunc* func)
    {
        // At this point we are being asked to either find or
        // produce a context pointer for use inside `func`.
        //
        // If we already created such a pointer (perhaps because
        // `func` is an entry point), then we are home free.
        //
        if (auto found = m_mapFuncToContextPtr.tryGetValue(func))
        {
            return *found;
        }

        // Otherwise, we are going to need to introduce an
        // explicit parameter to `func` to represent the
        // context.
        //
        IRBuilder builder(m_module);

        // We can safely assume that `func` has a body, because
        // otherwise we wouldn't be getting a request for the
        // context pointer value to use in its body.
        //
        auto firstBlock = func->getFirstBlock();
        SLANG_ASSERT(firstBlock);

        // We create a new parameter at the end of the parameter
        // list for `func`, with a type of `KernelContext*`.
        //
        IRParam* contextParam = builder.createParam(m_contextStructPtrType);
        addKernelContextNameHint(contextParam);
        contextParam->insertBefore(firstBlock->getFirstOrdinaryInst());

        // Update the type of the function to reflect this new parameter.
        fixUpFuncType(func);

        // The new parameter can be registered as the context value
        // to be used for `func` right away.
        //
        // Note: we register the value *before* modifying locations
        // that call `func` to protect against a possible infinite-recursion
        // situation if `func` is recursive along some path.
        //
        m_mapFuncToContextPtr.add(func, contextParam);

        // Any code that calls `func` now needs to be updated to pass
        // the context parameter.
        //
        // TODO: There is an issue here if `func` might be called
        // dynamically, through something like a witness table.
        //
        // We collect all the uses first which are in calls.
        // NOTE! That we collect all calls and then process (and don't iterate
        // using the linked list), because when a replacement is made the func usage
        // linked list will no longer hold all of the use sites.
        List<IRCall*> callUses;
        for (auto use = func->firstUse; use; use = use->nextUse)
        {
            // We will only fix up calls to `func`, and ignore
            // other operations that might refer to it.
            //
            // TODO: We need to allow things like decorations that might
            // refer to `func`, but this logic is also going to
            // ignore things like witness tables that refer to `func`,
            // or operations that pass `func` as a function pointer
            // to a higher-order function.
            //
            auto call = as<IRCall>(use->getUser());
            if (call)
            {
                callUses.add(call);
            }
        }

        // Fix up all of the call uses
        for (auto call : callUses)
        {
            // We are going to construct a new call to `func`
            // that has all of the arguments of the original call...
            //
            UInt originalArgCount = call->getArgCount();
            List<IRInst*> args;
            for (UInt aa = 0; aa < originalArgCount; ++aa)
            {
                args.add(call->getArg(aa));
            }

            // ... plus an additional argument representing
            // the context pointer at the call site (note that
            // this step leads to a potential for recursion in this pass;
            // the maximum depth of the recursion is bounded by the
            // maximum length of a cycle-free path through the call
            // graph of the program).
            //
            args.add(findOrCreateContextPtrForInst(call));

            // The new call will be emitted right before the old one,
            // then used to replace it.
            //
            builder.setInsertBefore(call);
            auto newCall = builder.emitCallInst(call->getFullType(), call->getCallee(), args);
            call->replaceUsesWith(newCall);
            call->removeAndDeallocate();
        }

        return contextParam;
    }

    // Mark private invocation storage and direct-call context parameters at their producer.
    // The shared resource pointer crossing a Metal VFT boundary has its own distinct marker.
    void addKernelContextNameHint(IRInst* inst)
    {
        IRBuilder builder(m_module);
        builder.addNameHintDecoration(inst, UnownedTerminatedStringSlice("kernelContext"));
        builder.addDecoration(inst, kIROp_ExplicitGlobalContextDecoration);
    }
};

/// Give direct calls access to their caller's globals through a KernelContext pointer.
/// Metal ray-tracing shaders invoked through function tables receive sharedGlobalResources
/// alongside their stage inputs and keep their own private globals.
void introduceExplicitGlobalContext(IRModule* module, CodeGenTarget target, DiagnosticSink* sink)
{
    IntroduceExplicitGlobalContextPass pass(module, target, sink);
    pass.processModule();
}

} // namespace Slang
