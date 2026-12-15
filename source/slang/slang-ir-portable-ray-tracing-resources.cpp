#include "slang-ir-portable-ray-tracing-resources.h"

#include "slang-ir-insts.h"
#include "slang-ir.h"

namespace Slang
{
namespace
{
void collectDescriptorTypes(IRInst* parent, List<IRTraceProgramDescriptorType*>& result)
{
    if (auto descriptor = as<IRTraceProgramDescriptorType>(parent))
        result.add(descriptor);
    for (auto child : parent->getChildren())
        collectDescriptorTypes(child, result);
}
} // namespace

void eraseNativeRayTracingDescriptors(IRModule* module)
{
    // On DXR, Vulkan and OptiX, the host supplies the shader binding table (SBT) at dispatch.
    // Once the compiler has read the schema, the shader needs no storage or binding for
    // TraceProgramDescriptor. Consider this example from native-descriptor-erasure.slang.
    //
    //     struct Parameters
    //     {
    //         rt::TraceProgramDescriptor<Schema, 1> program;
    //         float scale;
    //     }
    //     ConstantBuffer<Parameters> parameters;
    //     [noinline] float readScale(Parameters value) { return value.scale; }
    //
    // There is no trace call to rewrite here, yet the descriptor is still part of Parameters.
    // Replacing every use of the descriptor type with void makes program a void field in the
    // IR. When cleanUpVoidType removes that field, the buffer and readScale both see the
    // same layout, with scale at byte offset zero as reflection reports.
    //
    //     struct Parameters { float scale; }
    //
    // Collect the types before rewriting them. replaceUsesWith can merge duplicate IR
    // instructions and remove the next instruction we were about to visit.
    List<IRTraceProgramDescriptorType*> descriptors;
    collectDescriptorTypes(module->getModuleInst(), descriptors);
    IRBuilder builder(module);
    for (auto descriptor : descriptors)
    {
        descriptor->replaceUsesWith(builder.getVoidType());
        descriptor->removeAndDeallocate();
    }
}
} // namespace Slang
