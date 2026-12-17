//TEST:SIMPLE(filecheck=HLSL): -experimental-feature -entry RayGeneration -target hlsl -validate-ir
//TEST:SIMPLE(filecheck=SPIRV): -experimental-feature -entry RayGeneration -target spirv-assembly -emit-spirv-directly -validate-ir
//TEST:SIMPLE(filecheck=CUDA): -experimental-feature -entry RayGeneration -target cuda -validate-ir
//TEST:SIMPLE(filecheck=METAL): -experimental-feature -entry RayGeneration -target metal -profile metallib_2_4 -validate-ir

import slang.raytracing.portable;

struct HitContext : rt::IHitContext
{
    typealias AS = rt::AccelerationStructure;
    typealias Payload = uint;
    typealias Record = void;
    typealias Primitive = rt::TrianglePrimitive;
}

struct AnyHit : rt::IAnyHitShader
{
    typealias Context = HitContext;
    static void invoke(rt::AnyHitInput<Context> input) { input.payload += 3; }
}

struct ClosestHit : rt::IClosestHitShader
{
    typealias Context = HitContext;
    static void invoke(rt::ClosestHitInput<Context> input) { input.payload += 5; }
}

struct HitGroup : rt::IHitGroup
{
    typealias Context = HitContext;
    typealias AnyHit = ::AnyHit;
    typealias ClosestHit = ::ClosestHit;
    typealias Intersection = rt::NoIntersection<Context>;
}

struct Schema : rt::ITraceProgramSchema
{
    typealias AS = rt::AccelerationStructure;
    typealias HitGroups = rt::HitGroupList<HitGroup>;
    typealias MissShaders = rt::EmptyMissShaderList;
    typealias CallableShaders = rt::EmptyCallableShaderList;
}

rt::AccelerationStructure scene;

// The host fills the same six SBT fields even when the schema omits Miss, Callable and
// procedural hit groups. The four VFTs sit between the IFT array and the record buffer.
// METAL-NOT: candidate_triangle
// METAL: struct [[ENTRY:PortableRTIFTEntry_[A-Za-z0-9_]+]]
// METAL: metal::raytracing::intersection_function_table<{{.*}}> [[TABLE:table_[0-9]+]];
// METAL: struct [[PROGRAM:PortableRTDescriptorResources_[A-Za-z0-9_]+]]
// METAL-NEXT: {
// METAL-NEXT: [[ENTRY]] device* [[TABLES:tables_[0-9]+]];
// METAL-NEXT: metal::visible_function_table<{{.*}}> missFunctions_{{[0-9]+}};
// METAL-NEXT: metal::visible_function_table<{{.*}}> [[CLOSEST:closestHitFunctions_[0-9]+]];
// METAL-NEXT: metal::visible_function_table<{{.*}}> callableFunctions_{{[0-9]+}};
// METAL-NEXT: [[VFT:metal::visible_function_table<uint\(void thread\*, uchar thread\*\)>]] [[ANY_HIT:anyHitFunctions_[0-9]+]];
// METAL-NEXT: uint device* records_{{[0-9]+}};
// METAL-NEXT: };
rt::TraceProgramDescriptor<Schema, 2> program;

RWStructuredBuffer<uint> output;
uniform uint rayType;

[shader("raygeneration")]
void RayGeneration()
{
    rt::RayTraversalDesc ray = {};
    ray.ray.Direction = float3(0, 0, 1);
    ray.ray.TMax = 10;
    ray.instanceMask = 255;
    ray.rayType = rayType;
    uint payload = 0;
    rt::RayTracer<Schema> tracer;

    // Pass the address of this SBT's AnyHit handle to the separately compiled callback.
    // METAL: struct PortableRTRayDataHeader_{{[0-9]+}}
    // METAL: [[VFT]] constant* [[ANY_HIT_PTR:anyHitTablePtr_[0-9]+]];
    // METAL-NOT: candidate_triangle
    // METAL-NOT: intersectionShaders
    // METAL: [[PROGRAM]] constant* [[SBT:program_[0-9]+]] {{\[\[}}buffer(
    // METAL: ->[[ANY_HIT_PTR]] = &[[SBT]]->[[ANY_HIT]];

    // The ray type selects an IFT before traversal. After traversal, the hit record
    // supplies a host-assigned ClosestHit slot. Only the absent provider skips dispatch.
    // METAL: [[TABLES]][{{.*}}rayType_{{[0-9]+}}].[[TABLE]]
    // METAL: _slang_result.geometry_id * 2U +
    // METAL: if (_slang_hit_function_index != 0xffffffffU){{$}}
    // METAL: [[CLOSEST]])[_slang_hit_function_index](
    // METAL-NOT: candidate_triangle
    // METAL-NOT: intersectionShaders

    // Native targets use the same runtime ray selector and fixed geometry multiplier.
    // HLSL: TraceRay({{[^,]+}}, {{[^,]+}}, {{[^,]+}}, {{[^,]+}}, 2U,
    // SPIRV: OpTraceRayKHR
    // CUDA: optixTrace({{[^,]+}}, {{[^,]+}}, {{[^,]+}}, {{[^,]+}}, 2U,
    tracer.trace(ray, scene, program, payload);
    output[0] = payload;
}
