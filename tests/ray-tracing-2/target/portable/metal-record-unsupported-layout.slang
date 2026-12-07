//DIAGNOSTIC_TEST:SIMPLE(filecheck=CHECK): -experimental-feature -entry RayGeneration -stage raygeneration -target metal -profile metallib_2_4
//DIAGNOSTIC_TEST:SIMPLE(filecheck=CHECK): -experimental-feature -no-codegen

import slang.raytracing.portable;

struct TraceContext : rt::ITraceContext
{
    typealias AccelerationStructure = rt::AccelerationStructure;
    typealias Motion = rt::NoMotion;
}
struct Material { uint value; }
struct MissContext<T> : rt::IPayloadContext
{
    typealias TraceContext = ::TraceContext;
    typealias Payload = uint;
    // The schema supplies the concrete record type when it specializes Miss<T>.
    typealias Record = T;
}
struct Miss<T> : rt::IMissShader
{
    typealias Context = MissContext<T>;
    static void invoke(rt::MissInput<Context> input) { input.payload = 1; }
}
struct Schema : rt::ITraceProgramSchema
{
    typealias TraceContext = ::TraceContext;
    typealias HitGroups = rt::EmptyHitGroupList;
    typealias MissShaders = rt::MissShaderList<Miss<ConstantBuffer<Material>>>;
    typealias CallableShaders = rt::EmptyCallableShaderList;
}
rt::AccelerationStructure scene;
rt::TraceProgramDescriptor<Schema, 1> program;
RWStructuredBuffer<uint> output;
[shader("raygeneration")]
void RayGeneration()
{
    rt::RayTraversalDesc ray = {};
    ray.ray.Direction = float3(0, 0, 1);
    ray.ray.TMax = 100;
    ray.instanceMask = 255;
    uint payload = 0;
    rt::RayTracer<Schema> tracer;
    tracer.trace(ray, scene, program, payload);
    output[0] = payload;
}

// CHECK: portable ray-tracing Record cannot be a ConstantBuffer
