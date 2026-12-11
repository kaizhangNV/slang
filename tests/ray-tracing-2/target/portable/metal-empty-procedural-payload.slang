//TEST:SIMPLE(filecheck=METAL): -experimental-feature -entry RayGeneration -stage raygeneration -target metal -profile metallib_2_4 -validate-ir
//TEST:SIMPLE(filecheck=ANYHIT): -experimental-feature -entry AnyHit<EmptyPayloadA> -stage anyhit -target metal -profile metallib_2_4 -validate-ir
//TEST:SIMPLE(filecheck=INTERSECTION): -experimental-feature -entry Intersection<void> -stage intersection -target metal -profile metallib_2_4 -validate-ir
//TEST:SIMPLE(filecheck=OVERRIDE): -experimental-feature -entry RayGeneration -stage raygeneration -target metal -profile metallib_2_4 -validate-ir -DTEST_GROUP_OVERRIDE

import slang.raytracing.portable;

struct EmptyPayloadA {}
struct EmptyPayloadB {}

struct Attributes
{
    uint value;
}

struct HitContext<PayloadType> : rt::IHitContext
{
    typealias AS = rt::AccelerationStructure;
    typealias Payload = PayloadType;
    typealias Record = void;
    typealias Primitive = rt::BoundingBoxPrimitive<Attributes>;
}

RWStructuredBuffer<uint> observed;

struct Intersection<PayloadType> : rt::IIntersectionShader
{
    typealias Context = HitContext<PayloadType>;

    static void invoke(in rt::IntersectionInput<Context> input)
    {
        input.reportHit(2.0, 7, Attributes(123));
    }
}

struct ClosestHit<PayloadType> : rt::IClosestHitShader
{
    typealias Context = HitContext<PayloadType>;

    static void invoke(in rt::ClosestHitInput<Context> input)
    {
        // Empty payload values remain ordinary source values. Keeping the nominal read/write
        // legal must not create a different physical ray_data layout for each empty type.
        let payload = input.payload;
        input.payload = payload;
        observed[0] = input.attributes.value + input.hitKind;
    }
}

struct AnyHit<PayloadType> : rt::IAnyHitShader
{
    typealias Context = HitContext<PayloadType>;

    static void invoke(in rt::AnyHitInput<Context> input)
    {
        let payload = input.payload;
        input.payload = payload;
        if (input.attributes.value != 123)
            input.ignoreHit();
    }
}

#ifdef TEST_GROUP_OVERRIDE
// Each specialization of this generic group contributes the same capacity to the schema.
[__MetalHitAttributeCapacity(64)]
// OVERRIDE: array<uchar, 64U> committedAttributes_
#endif
struct Group<PayloadType> : rt::IHitGroup
{
    typealias Context = HitContext<PayloadType>;
    typealias ClosestHit = ::ClosestHit<PayloadType>;
    typealias AnyHit = ::AnyHit<PayloadType>;
    typealias Intersection = ::Intersection<PayloadType>;
}

struct Schema : rt::ITraceProgramSchema
{
    typealias AS = rt::AccelerationStructure;
    typealias HitGroups = rt::HitGroupList<Group<void>, Group<EmptyPayloadA>, Group<EmptyPayloadB>>;
    typealias MissShaders = rt::EmptyMissShaderList;
    typealias CallableShaders = rt::EmptyCallableShaderList;
}

rt::AccelerationStructure scene;
rt::TraceProgramDescriptor<Schema, 3> program;

[shader("raygeneration")]
void RayGeneration()
{
    rt::RayTraversalDesc ray = {};
    ray.ray.Direction = float3(0, 0, 1);
    ray.ray.TMax = 10;
    ray.instanceMask = 255;
    rt::RayTracer<Schema> tracer;

    // The payload-less overload supplies the library's own empty type. Every selected group
    // still needs the same custom-attribute storage as the explicitly empty payload traces.
    tracer.trace(ray, scene, program);
    ray.rayType = 1;
    EmptyPayloadA payloadA = {};
    tracer.trace(ray, scene, program, payloadA);
    ray.rayType = 2;
    EmptyPayloadB payloadB = {};
    tracer.trace(ray, scene, program, payloadB);
}

// Empty payloads need just the header and the same 32-byte attribute slot at both entries.
// METAL: struct PortableRTRayData_{{[0-9]+}}
// METAL-NEXT: {
// METAL-NEXT: PortableRTRayDataHeader_{{[0-9]+}} header_
// METAL-NEXT: array<uchar, 32U> committedAttributes_
// METAL-NEXT: };
// METAL-NOT: struct PortableRTRayData_

// ANYHIT: visible]]
// ANYHIT-NOT: metalRTIgnoreHit
// INTERSECTION: struct [[RAY_DATA:PortableRTRayData_[0-9]+]]
// INTERSECTION-NEXT: {
// INTERSECTION-NEXT: PortableRTRayDataHeader_{{[0-9]+}} header_
// INTERSECTION-NEXT: array<uchar, 32U> committedAttributes_
// INTERSECTION-NEXT: };
// INTERSECTION: intersection(bounding_box,
// INTERSECTION-SAME: ray_data [[RAY_DATA]]&
// INTERSECTION-NOT: metalRTReportHit
