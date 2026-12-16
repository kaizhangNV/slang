#include "slang-ir-portable-ray-tracing-resources.h"

#include "slang-ir-insts.h"
#include "slang-ir-util.h"
#include "slang-ir.h"
#include "slang-rich-diagnostics.h"
#include "slang-target.h"

namespace Slang
{
namespace
{
// A helper can forward a descriptor without inspecting it. For example, in f(program, x)
// we also check every use of f's parameter, so an operation that reads it inside f still
// fails validation. We cannot make that guarantee for a call without a visible body.
bool onlyForwardsDescriptor(IRInst* user)
{
    switch (user->getOp())
    {
    case kIROp_Call:
        {
            auto callee = as<IRFunc>(cast<IRCall>(user)->getCallee());
            return callee && callee->getFirstBlock();
        }
    case kIROp_Store:
        // A struct constructor assigns its fields through a local variable. A store
        // through an unknown pointer could be visible outside the function.
        return as<IRVar>(getRootAddr(cast<IRStore>(user)->getPtr())) != nullptr;
    case kIROp_Return:
    case kIROp_MakeStruct:
    case kIROp_MakeArray:
    case kIROp_MakeArrayFromElement:
    case kIROp_MakeTuple:
    case kIROp_UpdateElement:
    case kIROp_Select:
    case kIROp_UnconditionalBranch:
    case kIROp_Loop:
    case kIROp_DebugValue:
        return true;
    default:
        return false;
    }
}

// Check the whole module before changing it. A type can occur in a field or signature
// without any instruction reading a descriptor value.
IRInst* collectDescriptors(
    IRInst* inst,
    bool isMetal,
    List<IRTraceProgramDescriptorType*>& descriptors,
    List<IRInst*>& values)
{
    if (auto descriptor = as<IRTraceProgramDescriptorType>(inst))
    {
        if (isMetal && descriptor->hasUses())
            return descriptor->firstUse->getUser();
        descriptors.add(descriptor);
    }
    else if (as<IRTraceProgramDescriptorType>(inst->getDataType()))
    {
        for (auto use = inst->firstUse; use; use = use->nextUse)
        {
            if (!onlyForwardsDescriptor(use->getUser()))
                return use->getUser();
        }
        values.add(inst);
    }
    for (auto child : inst->getChildren())
    {
        if (auto consumer = collectDescriptors(child, isMetal, descriptors, values))
            return consumer;
    }
    return nullptr;
}
} // namespace

SlangResult cleanupTraceProgramDescriptorType(
    IRModule* module,
    CodeGenTarget target,
    DiagnosticSink* sink)
{
    // On Metal, applyArgumentBufferLayouts must already have replaced every live descriptor
    // with its SBT argument buffer. Erasing a leftover descriptor would lose a host binding.
    //
    // On DXR, Vulkan and OptiX the host supplies the SBT at dispatch. The native trace and
    // callable instructions have no descriptor operand. A live struct can still name the type.
    // For example, readScale uses only the second field in native-descriptor-erasure.slang.
    //
    //     struct Parameters { rt::TraceProgramDescriptor<Schema, 1> program; float scale; }
    //     float readScale(Parameters value) { return value.scale; }
    //
    List<IRTraceProgramDescriptorType*> descriptors;
    List<IRInst*> values;
    if (auto consumer =
            collectDescriptors(module->getModuleInst(), isMetalTarget(target), descriptors, values))
    {
        sink->diagnose(Diagnostics::UnloweredTraceProgramDescriptor{
            .operation = UnownedStringSlice(getIROpInfo(consumer->getOp()).name),
            .location = consumer->sourceLoc});
        return SLANG_FAIL;
    }

    // Replace the value, keeping the instruction that produced it. For example, if
    // getProgram() writes to a buffer and returns program, it must still run and return
    // void. Likewise, use a void argument for f(programs[i], x) until cleanUpVoidType
    // removes it together with f's matching parameter. That pass also removes the void
    // field from Parameters, leaving scale at offset zero as reflection reports.
    IRBuilder builder(module);
    for (auto value : values)
    {
        // For Parameters{program, scale}, remove the local assignment to program before
        // its field disappears. Keep the assignment to scale and both initializers.
        traverseUsers<IRStore>(value, [](IRStore* store) { store->removeAndDeallocate(); });
        value->replaceUsesWith(builder.getVoidValue());
    }
    for (auto descriptor : descriptors)
    {
        descriptor->replaceUsesWith(builder.getVoidType());
        descriptor->removeAndDeallocate();
    }
    return SLANG_OK;
}
} // namespace Slang
