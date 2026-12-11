//TEST:SIMPLE(filecheck=METAL): -experimental-feature -entry Hit<1> -stage intersection -entry Hit<2> -stage intersection -entry RayGeneration -target metal -profile metallib_2_4 -whole-program -validate-ir
//DIAGNOSTIC_TEST:SIMPLE(filecheck=SHARED): -experimental-feature -entry Hit<1> -stage intersection -entry RayGeneration -target metal -profile metallib_2_4 -whole-program -validate-ir -DSHARE_PROVIDER

import slang.raytracing.portable;

struct HitContext : rt::IHitContext
{
    typealias AS = rt::AccelerationStructure;
    typealias Payload = uint;
    typealias Record = void;
    typealias Primitive = rt::BoundingBoxPrimitive<uint>;
}

// Both specializations have the same Context. The provider selected by each group determines
// which full ray-data type its native callback receives.
struct Hit<let kind : int> : rt::IIntersectionShader
{
    typealias Context = HitContext;
    static void invoke(rt::IntersectionInput<Context> input)
    {
        input.reportHit(1.0, kind, uint(kind));
    }
}

[__MetalHitAttributeCapacity(64)]
struct SmallGroup : rt::IHitGroup
{
    typealias Context = HitContext;
    typealias ClosestHit = rt::NoClosestHit<Context>;
    typealias AnyHit = rt::NoAnyHit<Context>;
    typealias Intersection = Hit<1>;
}

[__MetalHitAttributeCapacity(96)]
struct LargeGroup : rt::IHitGroup
{
    typealias Context = HitContext;
    typealias ClosestHit = rt::NoClosestHit<Context>;
    typealias AnyHit = rt::NoAnyHit<Context>;
#ifdef SHARE_PROVIDER
    // A single selected native callback cannot receive two different full Metal payload types.
    typealias Intersection = Hit<1>;
    // SHARED: Metal hit attribute capacity does not match the schema
#else
    typealias Intersection = Hit<2>;
#endif
}

struct Schema<G : rt::IHitGroup> : rt::ITraceProgramSchema
{
    typealias AS = rt::AccelerationStructure;
    typealias HitGroups = rt::HitGroupList<G>;
    typealias MissShaders = rt::EmptyMissShaderList;
    typealias CallableShaders = rt::EmptyCallableShaderList;
}

rt::AccelerationStructure scene;
rt::TraceProgramDescriptor<Schema<SmallGroup>, 1> smallProgram;
rt::TraceProgramDescriptor<Schema<LargeGroup>, 1> largeProgram;
RWStructuredBuffer<uint> output;

[shader("raygeneration")]
void RayGeneration()
{
    rt::RayTraversalDesc ray = {};
    ray.ray.Direction = float3(0, 0, 1);
    ray.ray.TMax = 10;
    ray.instanceMask = 255;
    uint payload = 0;
    rt::RayTracer<Schema<SmallGroup>>().trace(ray, scene, smallProgram, payload);
    rt::RayTracer<Schema<LargeGroup>>().trace(ray, scene, largeProgram, payload);
    output[0] = payload;
}

// METAL: struct [[SMALL:PortableRTRayData_[0-9]+]]
// METAL: array<uchar, 64U> committedAttributes_
// METAL: struct [[LARGE:PortableRTRayData_[0-9]+]]
// METAL: array<uchar, 96U> committedAttributes_
// METAL-DAG: Hit{{[^ (]*}}1_intersection({{.*}}ray_data [[SMALL]]&
// METAL-DAG: Hit{{[^ (]*}}2_intersection({{.*}}ray_data [[LARGE]]&
