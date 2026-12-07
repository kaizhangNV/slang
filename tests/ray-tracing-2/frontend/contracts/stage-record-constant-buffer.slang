//TEST:SIMPLE: -experimental-feature -no-codegen -entry GenericMiss<Material> -stage miss
//TEST:SIMPLE: -experimental-feature -no-codegen -entry GenericMiss<void> -stage miss
//DIAGNOSTIC_TEST:SIMPLE(filecheck=INVALID): -experimental-feature -no-codegen -target dxil -DBAD_RECORD
//DIAGNOSTIC_TEST:SIMPLE(filecheck=INVALID): -experimental-feature -no-codegen -target spirv -DBAD_RECORD
//DIAGNOSTIC_TEST:SIMPLE(filecheck=INVALID): -experimental-feature -no-codegen -target metal -DBAD_RECORD
//DIAGNOSTIC_TEST:SIMPLE(filecheck=INVALID): -experimental-feature -no-codegen -target cuda -DBAD_RECORD
//DIAGNOSTIC_TEST:SIMPLE(filecheck=INVALID): -experimental-feature -no-codegen -target hlsl -DTEST_CONTEXT_SPECIALIZATION
//DIAGNOSTIC_TEST:SIMPLE(filecheck=INVALID): -experimental-feature -no-codegen -entry GenericMiss<MaterialBuffer> -stage miss -target hlsl
//DIAGNOSTIC_TEST:SIMPLE(filecheck=INVALID): -experimental-feature -no-codegen -DBAD_INPUT

import slang.raytracing.portable;

struct TraceContext : rt::ITraceContext
{
    typealias AccelerationStructure = rt::AccelerationStructure;
    typealias Motion = rt::NoMotion;
}

struct Material { uint value; }
typealias MaterialBuffer = ConstantBuffer<Material>;

#if defined(TEST_CONTEXT_SPECIALIZATION)
// This use precedes the definition of the context that supplies Record.
struct BadMiss : rt::IMissShader
{
    typealias Context = TypedContext<MaterialBuffer>;
    static void invoke(rt::MissInput<Context> input) { input.payload = 1; }
}
#endif

struct TypedContext<T> : rt::IPayloadContext
{
    typealias TraceContext = ::TraceContext;
    typealias Payload = uint;
    typealias Record = T;
}

struct GenericMiss<T> : rt::IMissShader
{
    typealias Context = TypedContext<T>;
    static void invoke(rt::MissInput<Context> input) { input.payload = 1; }
}

struct Unrelated
{
    typealias Record = MaterialBuffer;
}

#if defined(BAD_INPUT)
void helper(rt::MissInput<TypedContext<MaterialBuffer>> input) { input.payload = 1; }
#endif

#if defined(BAD_RECORD)
struct BadContext : rt::IStageContext
{
    typealias TraceContext = ::TraceContext;
    typealias Record = MaterialBuffer;
}
#endif

// INVALID: portable ray-tracing Record cannot be a ConstantBuffer
