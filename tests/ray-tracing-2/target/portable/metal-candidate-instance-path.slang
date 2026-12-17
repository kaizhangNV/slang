//TEST:SIMPLE(filecheck=PRIMITIVE): -experimental-feature -entry AnyHit -stage anyhit -target metal -capability metallib_3_1 -D LEVELS=1 -validate-ir
//TEST:SIMPLE(filecheck=PROVIDER): -experimental-feature -entry AnyHit -stage anyhit -target metal -capability metallib_3_1 -D LEVELS=3 -validate-ir
//TEST:SIMPLE(filecheck=MULTI): -experimental-feature -entry RayGeneration -stage raygeneration -target metal -capability metallib_3_1 -D LEVELS=3 -validate-ir
//TEST:SIMPLE(filecheck=COMBINED): -experimental-feature -entry RayGeneration -stage raygeneration -entry AnyHit -stage anyhit -whole-program -target metal -capability metallib_3_1 -D LEVELS=3 -validate-ir

import slang.raytracing.portable;

#ifndef LEVELS
#define LEVELS 3
#endif

struct HitContext : rt::IHitContext
{
    typealias AS = rt::MultiLevelAccelerationStructure<LEVELS>;
    typealias Payload = uint;
    typealias Record = void;

    // Both runs generate a triangle callback. With LEVELS=1 the ray goes straight to
    // the primitive AS, so the callback has no instancing tag.
    // PRIMITIVE: intersection(triangle, metal::raytracing::triangle_data, metal::raytracing::curve_data)
    // PROVIDER-DAG: intersection(triangle,
    typealias Primitive = rt::TrianglePrimitive;
}

[noinline]
uint readPath(in rt::AnyHitInput<HitContext> input)
{
    // A primitive AS has an empty path. With LEVELS=3, the callback copies Metal's
    // instance indices and application-defined IDs into separate arrays for readPath.
    // PRIMITIVE-NOT: instance_id
    // PRIMITIVE-NOT: user_instance_id
    // PROVIDER-DAG: instance_id
    // PROVIDER-DAG: user_instance_id
    // PROVIDER-DAG: instanceIndices
    // PROVIDER-DAG: instanceIDs
    uint value = input.instanceCount;
    for (uint level = 0; level < input.instanceCount; ++level)
        value += input.getInstanceIndex(level) + input.getInstanceID(level);

    // Without instances, object and world space coincide. The compiler supplies identity
    // matrices. With instancing, Metal passes both transforms to the callback.
    // PRIMITIVE-NOT: object_to_world_transform
    // PRIMITIVE-NOT: world_to_object_transform
    // PROVIDER-DAG: object_to_world_transform
    // PROVIDER-DAG: world_to_object_transform
    return value + uint(input.objectToWorld[0][0] + input.worldToObject[2][2]);
}

struct AnyHit : rt::IAnyHitShader
{
    typealias Context = HitContext;
    // Even when compiled separately, AnyHit needs the instance path to find its SBT record.
    // PROVIDER-DAG: portableRTInstanceContribution
    // In a combined program, AnyHit gets the scene's metadata from the ray header.
    // COMBINED-DAG: = portableRTInstanceContribution_{{[0-9]+}}({{.*}}instanceContributionMetadata_

    static void invoke(in rt::AnyHitInput<Context> input)
    {
        // PROVIDER-DAG: readPath
        input.payload += readPath(input);
    }
}

struct HitGroup : rt::IHitGroup
{
    typealias Context = HitContext;
    typealias ClosestHit = rt::NoClosestHit<Context>;
    typealias AnyHit = ::AnyHit;
    typealias Intersection = rt::NoIntersection<Context>;
}

struct Schema : rt::ITraceProgramSchema
{
    // Three AS levels allow up to two instances before the ray reaches the primitive AS.
    // MULTI-DAG: max_levels<3>
    typealias AS = rt::MultiLevelAccelerationStructure<LEVELS>;
    typealias HitGroups = rt::HitGroupList<HitGroup>;
    typealias MissShaders = rt::EmptyMissShaderList;
    typealias CallableShaders = rt::EmptyCallableShaderList;
}

rt::MultiLevelAccelerationStructure<LEVELS> scene;
rt::TraceProgramDescriptor<Schema, 1> program;
RWStructuredBuffer<uint> output;

[shader("raygeneration")]
void RayGeneration()
{
    rt::RayTraversalDesc ray = {};
    ray.ray.Direction = float3(0, 0, 1);
    ray.ray.TMax = 10;
    ray.instanceMask = 255;
    uint payload = 0;
    rt::RayTracer<Schema> tracer;

    // For the committed hit, walk the instance indices starting at word zero of the
    // selected scene's metadata. The SBT record buffer has its own, separate offsets.
    // MULTI-DAG: metal::array_ref<uint>
    // MULTI-DAG: uint nodeOrContribution{{[^=]*}} = 0U;
    // MULTI-DAG: *(instanceContributionMetadata{{.*}} + (nodeOrContribution{{.*}} +

    // RayGeneration uses the committed hit's full instance path to find its SBT record.
    // COMBINED-DAG: uint [[LOOKUP:portableRTInstanceContribution_[0-9]+]]({{.*}}metal::array_ref<uint>
    // COMBINED-DAG: _slang_hit_record_index = [[LOOKUP]](
    tracer.trace(ray, scene, program, payload);
    output[0] = payload;
}
