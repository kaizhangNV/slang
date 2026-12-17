//TEST:SIMPLE(filecheck=INSTANCE): -experimental-feature -entry RayGeneration -stage raygeneration -target metal -profile metallib_2_4 -validate-ir
//TEST:SIMPLE(filecheck=COMBINED): -experimental-feature -entry RayGeneration -stage raygeneration -target metal -profile metallib_2_4 -DCOMBINED_MOTION=1 -validate-ir
//TEST:SIMPLE(filecheck=INSTANCE_PROVIDER): -experimental-feature -entry AnyHit -target metal -profile metallib_2_4 -validate-ir
//TEST:SIMPLE(filecheck=COMBINED_PROVIDER): -experimental-feature -entry AnyHit -target metal -profile metallib_2_4 -DCOMBINED_MOTION=1 -validate-ir

import slang.raytracing.portable;

#ifndef COMBINED_MOTION
#define COMBINED_MOTION 0
#endif

#if COMBINED_MOTION
typealias SceneAS = rt::AccelerationStructure<rt::PrimitiveAndInstanceMotion>;
#else
typealias SceneAS = rt::AccelerationStructure<rt::InstanceMotion>;
#endif

struct HitContext : rt::IHitContext
{
    typealias AS = SceneAS;
    typealias Payload = float;
    typealias Record = void;
    typealias Primitive = rt::TrianglePrimitive;
}

struct ClosestHit : rt::IClosestHitShader
{
    typealias Context = HitContext;
    static void invoke(in rt::ClosestHitInput<Context> input)
    {
        input.payload += input.time;
    }
}

// AnyHit compiles separately. Its triangle callback must use the same motion tags as
// the intersection function table that RayGeneration passes to Metal.
struct AnyHit : rt::IAnyHitShader
{
    typealias Context = HitContext;
    // INSTANCE_PROVIDER-DAG: intersection(triangle, metal::raytracing::instancing, metal::raytracing::triangle_data, metal::raytracing::world_space_data, metal::raytracing::instance_motion)
    // INSTANCE_PROVIDER-DAG: AnyHit_anyhit(
    // INSTANCE_PROVIDER-DAG: ray_data
    // COMBINED_PROVIDER-DAG: intersection(triangle, metal::raytracing::instancing, metal::raytracing::triangle_data, metal::raytracing::world_space_data, metal::raytracing::primitive_motion, metal::raytracing::instance_motion)
    // COMBINED_PROVIDER-DAG: AnyHit_anyhit(
    // COMBINED_PROVIDER-DAG: ray_data

    static void invoke(in rt::AnyHitInput<Context> input)
    {
        // Metal reads input.time from the ray data header, so no time query should remain.
        // INSTANCE_PROVIDER-NOT: metalRTGetRayTime
        // COMBINED_PROVIDER-NOT: metalRTGetRayTime
        if (input.time < 0.25)
            input.ignoreHit();
        input.payload += input.time;
    }
}

struct Miss : rt::IMissShader
{
    typealias Context = HitContext;
    static void invoke(in rt::MissInput<Context> input)
    {
        input.payload = -input.time;
    }
}

struct HitGroup : rt::IHitGroup
{
    typealias Context = HitContext;
    typealias ClosestHit = ::ClosestHit;
    typealias AnyHit = ::AnyHit;
    typealias Intersection = rt::NoIntersection<Context>;
}

struct Schema : rt::ITraceProgramSchema
{
    typealias AS = SceneAS;
    typealias HitGroups = rt::HitGroupList<HitGroup>;
    typealias MissShaders = rt::MissShaderList<Miss>;
    typealias CallableShaders = rt::EmptyCallableShaderList;
}

struct Parameters
{
    // Both modes allow instances to move. Only the combined mode also lets primitives move.
    // INSTANCE-DAG: acceleration_structure<metal::raytracing::instancing, metal::raytracing::instance_motion>
    // COMBINED-DAG: acceleration_structure<metal::raytracing::instancing, metal::raytracing::primitive_motion, metal::raytracing::instance_motion>
    SceneAS scene;
    float time;
}

ParameterBlock<Parameters> parameters;

// The schema selects the motion tags for the intersection function table in the SBT.
// INSTANCE-DAG: intersection_function_table<metal::raytracing::instancing, metal::raytracing::triangle_data, metal::raytracing::world_space_data, metal::raytracing::instance_motion>
// COMBINED-DAG: intersection_function_table<metal::raytracing::instancing, metal::raytracing::triangle_data, metal::raytracing::world_space_data, metal::raytracing::primitive_motion, metal::raytracing::instance_motion>
rt::TraceProgramDescriptor<Schema, 1> program;

RWStructuredBuffer<float> output;

// Pass the scene through a helper so its motion tags must survive a parameter and a return value.
[noinline]
SceneAS forwardScene(SceneAS scene)
{
    return scene;
}

[shader("raygeneration")]
void RayGeneration()
{
    rt::RayTraversalDesc ray = {};
    ray.ray.Direction = float3(0, 0, 1);
    ray.ray.TMax = 10;
    ray.instanceMask = 255;

    // The host supplies the sample time for this ray in both motion modes.
    // INSTANCE-DAG: float time_
    // COMBINED-DAG: float time_
    ray.time = parameters.time;

    float payload = 0;
    rt::RayTracer<Schema> tracer;

    // The intersector needs the same motion tags as the table and its AnyHit callback.
    // INSTANCE-DAG: intersector<metal::raytracing::instancing, metal::raytracing::triangle_data, metal::raytracing::world_space_data, metal::raytracing::instance_motion>
    // COMBINED-DAG: intersector<metal::raytracing::instancing, metal::raytracing::triangle_data, metal::raytracing::world_space_data, metal::raytracing::primitive_motion, metal::raytracing::instance_motion>
    // In both modes, intersect() takes the sample time between the instance mask and the table.
    // INSTANCE-DAG: instanceMask_{{[0-9]+}}, {{.*}}time_{{[0-9]+}}, {{.*}}table_
    // COMBINED-DAG: instanceMask_{{[0-9]+}}, {{.*}}time_{{[0-9]+}}, {{.*}}table_
    // INSTANCE-NOT: metalRTGetRayTime
    // COMBINED-NOT: metalRTGetRayTime
    tracer.trace(ray, forwardScene(parameters.scene), program, payload);
    output[0] = payload;
}
