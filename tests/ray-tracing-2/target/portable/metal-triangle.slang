//TEST:SIMPLE(filecheck=METAL): -experimental-feature -entry RayGeneration -stage raygeneration -target metal -profile metallib_2_4
//TEST:SIMPLE(filecheck=METAL): -experimental-feature -entry RayGeneration -stage raygeneration -target metal -profile metallib_2_4 -D VIA_INTERFACE=1
//TEST:SIMPLE(filecheck=HIT): -experimental-feature -entry ClosestHit -stage closesthit -target metal -profile metallib_2_4 -validate-ir
//TEST:SIMPLE(filecheck=MISS): -experimental-feature -entry Miss -stage miss -target metal -profile metallib_2_4 -validate-ir

import slang.raytracing.portable;

struct HitContext : rt::IHitContext
{
    typealias AS = rt::AccelerationStructure;
    typealias Payload = float4;
    typealias Record = void;
    typealias Primitive = rt::TrianglePrimitive;
}

struct ClosestHit : rt::IClosestHitShader
{
    typealias Context = HitContext;

    // HIT: void ClosestHit_update{{.*}}(float4 thread*
    [noinline]
    static void update(in rt::ClosestHitInput<Context> input)
    {
        let copy = input;
        input.payload = float4(copy.attributes.barycentricCoord, copy.distance, 1.0);
        // HIT: float4({{.*}}rt_ClosestHitInput_distance_get
    }

    static void invoke(in rt::ClosestHitInput<Context> input)
    {
        // The aggregate attribute view has no stored barycentrics. Its property reads the
        // current invocation, including through a noinline ordinary helper and an input copy.
        update(input);
    }
    // HIT: visible]] void ClosestHit_closesthit(ClosestHitInvocationContext_{{[0-9]+}} thread* [[CONTEXT:invocation_[0-9]+]])
    // HIT: ClosestHit_invoke{{.*}}((float4 thread*)((ulong)([[CONTEXT]]->payload_{{[0-9]+}})), [[CONTEXT]]->barycentricCoord_{{[0-9]+}}, [[CONTEXT]]->distance_
    // HIT-NOT: visible]]
}

struct Miss : rt::IMissShader
{
    typealias Context = HitContext;

    static void invoke(in rt::MissInput<Context> input)
    {
        input.payload = float4(-1.0);
        // MISS: float4(-1.0f)
    }
    // MISS: visible]] void Miss_miss(MissInvocationContext_{{[0-9]+}} thread* [[CONTEXT:invocation_[0-9]+]])
    // MISS: Miss_invoke{{.*}}((float4 thread*)((ulong)([[CONTEXT]]->payload_
    // MISS-NOT: visible]]
}

struct HitGroup : rt::IHitGroup
{
    typealias Context = HitContext;
    typealias ClosestHit = ::ClosestHit;
    typealias AnyHit = rt::NoAnyHit<Context>;
    typealias Intersection = rt::NoIntersection<Context>;
}

struct Schema : rt::ITraceProgramSchema
{
    typealias AS = rt::AccelerationStructure;
    typealias HitGroups = rt::HitGroupList<HitGroup>;
    typealias MissShaders = rt::MissShaderList<Miss>;
    typealias CallableShaders = rt::EmptyCallableShaderList;
}

rt::AccelerationStructure scene;

// Ray generation binds the stage tables. Each separately compiled stage exports its own entry.
rt::TraceProgramDescriptor<Schema, 1> program;
// METAL-NOT: visible]]
// METAL-DAG: metal::visible_function_table<

RWStructuredBuffer<float4> output;
uniform uint rayFlags;

interface ITracer { float4 trace(); }

struct Tracer : ITracer
{
    float4 trace()
    {
        rt::RayTraversalDesc desc = {};
        desc.ray.Origin = float3(0.25, 0.25, 0.0);
        desc.ray.Direction = float3(0.0, 0.0, 1.0);
        desc.ray.TMax = 10.0;
        desc.rayFlags = rayFlags;
        // METAL-DAG: _slang_intersector.force_opacity(

        desc.instanceMask = 255;
        float4 payload = float4(17.0);

        rt::RayTracer<Schema> tracer;
        tracer.trace(desc, scene, program, payload);
        // METAL-DAG: metal::raytracing::intersector<metal::raytracing::instancing, metal::raytracing::triangle_data, metal::raytracing::world_space_data>
        // METAL-DAG: _slang_result.triangle_barycentric_coord
        return payload;
    }
}

float4 viaInterface<T>(T tracer) where T : ITracer
{
    return tracer.trace();
}

// METAL-DAG: kernel]]
// METAL-NOT: visible]]
// METAL-NOT: intersection(
[shader("raygeneration")]
void RayGeneration()
{
#if defined(VIA_INTERFACE)
    output[0] = viaInterface(Tracer());
#else
    output[0] = Tracer().trace();
#endif
}
