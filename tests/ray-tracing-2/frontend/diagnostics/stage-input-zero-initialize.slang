//DIAGNOSTIC_TEST:SIMPLE(diag=CHECK): -experimental-feature -zero-initialize -no-codegen

import slang.raytracing.portable;

struct Context : rt::IPayloadContext
{
    typealias AS = rt::AccelerationStructure;
    typealias Payload = uint;
    typealias Record = uint;
}

[require(portable_miss)]
void useView(in rt::MissInput<Context> input)
{
    // Compiler-inserted initialization must also respect the private constructor.
    rt::MissInput<Context> uninitialized;
//CHECK: declaration not accessible
//CHECK: 'MissInput.init' is not accessible from the current context.

    let local = input;
    local.payload = local.record;
}
