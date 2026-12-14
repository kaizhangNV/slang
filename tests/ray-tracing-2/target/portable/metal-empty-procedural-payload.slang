//TEST:SIMPLE(filecheck=METAL): -experimental-feature -entry RayGeneration -stage raygeneration -target metal -profile metallib_2_4 -validate-ir
//TEST:SIMPLE(filecheck=ANYHIT): -experimental-feature -entry AnyHit<EmptyPayloadA> -stage anyhit -target metal -profile metallib_2_4 -validate-ir
//TEST:SIMPLE(filecheck=INTERSECTION): -experimental-feature -entry Intersection<void> -stage intersection -target metal -profile metallib_2_4 -validate-ir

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

    // INTERSECTION: struct [[RAY_DATA:PortableRTRayData_[0-9]+]]
    // INTERSECTION-NEXT: {
    // INTERSECTION-NEXT: PortableRTRayDataHeader_{{[0-9]+}} header;
    // INTERSECTION-NEXT: array<uchar, 32U> committedAttributes;
    // INTERSECTION-NEXT: };
    // INTERSECTION: intersection(bounding_box,
    // INTERSECTION-SAME: ray_data [[RAY_DATA]]&
    // INTERSECTION-NOT: metalRTReportHit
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

    // ANYHIT: visible]]
    // ANYHIT-NOT: metalRTIgnoreHit
    static void invoke(in rt::AnyHitInput<Context> input)
    {
        let payload = input.payload;
        input.payload = payload;
        if (input.attributes.value != 123)
            input.ignoreHit();
    }
}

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

    // The library's empty payload, EmptyPayloadA and EmptyPayloadB all share one Metal
    // layout containing just the header and the 32-byte attribute slot.
    // METAL: struct PortableRTRayData_{{[0-9]+}}
    // METAL-NEXT: {
    // METAL-NEXT: PortableRTRayDataHeader_{{[0-9]+}} header;
    // METAL-NEXT: array<uchar, 32U> committedAttributes;
    // METAL-NEXT: };
    // METAL-NOT: struct PortableRTRayData_
    tracer.trace(ray, scene, program);
    ray.rayType = 1;
    EmptyPayloadA payloadA = {};
    tracer.trace(ray, scene, program, payloadA);
    ray.rayType = 2;
    EmptyPayloadB payloadB = {};
    tracer.trace(ray, scene, program, payloadB);
}
