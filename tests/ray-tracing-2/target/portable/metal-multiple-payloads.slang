//TEST:SIMPLE(filecheck=METAL): -experimental-feature -entry RayGeneration -stage raygeneration -target metal -profile metallib_2_4 -validate-ir
//TEST:SIMPLE(filecheck=RADIANCE): -experimental-feature -entry RadianceClosestHit -stage closesthit -target metal -profile metallib_2_4 -validate-ir
//TEST:SIMPLE(filecheck=SHADOW): -experimental-feature -entry ShadowClosestHit -stage closesthit -target metal -profile metallib_2_4 -validate-ir

import slang.raytracing.portable;

struct RadiancePayload
{
    float3 color;
    uint count;
}

struct ShadowPayload
{
    uint visible;
}

struct RadianceAttributes
{
    float3 normal;
}

// This group shares RadiancePayload. Its attributes are larger but less aligned than float3.
struct WideAttributes
{
    uint words[5];
}

struct ShadowAttributes
{
    uint flags;
}

struct HitContext<PayloadType, AttributeType> : rt::IHitContext
{
    typealias AS = rt::AccelerationStructure;
    typealias Payload = PayloadType;
    typealias Record = void;
    typealias Primitive = rt::BoundingBoxPrimitive<AttributeType>;
}

typealias RadianceContext = HitContext<RadiancePayload, RadianceAttributes>;
typealias ShadowContext = HitContext<ShadowPayload, ShadowAttributes>;

struct RadianceIntersection : rt::IIntersectionShader
{
    typealias Context = RadianceContext;
    static void invoke(in rt::IntersectionInput<Context> input)
    {
        input.reportHit(2.0, 7, RadianceAttributes(float3(0, 0, 1)));
    }
}

struct ShadowIntersection : rt::IIntersectionShader
{
    typealias Context = ShadowContext;
    static void invoke(in rt::IntersectionInput<Context> input)
    {
        input.reportHit(3.0, 9, ShadowAttributes(123));
    }
}

struct RadianceClosestHit : rt::IClosestHitShader
{
    typealias Context = RadianceContext;
    static void invoke(in rt::ClosestHitInput<Context> input)
    {
        input.payload.color += input.attributes.normal;
        input.payload.count += input.hitKind;
    }
}

struct ShadowClosestHit : rt::IClosestHitShader
{
    typealias Context = ShadowContext;
    static void invoke(in rt::ClosestHitInput<Context> input)
    {
        input.payload.visible = input.attributes.flags;
    }
}

struct RadianceGroup : rt::IHitGroup
{
    typealias Context = RadianceContext;
    typealias ClosestHit = RadianceClosestHit;
    typealias AnyHit = rt::NoAnyHit<Context>;
    typealias Intersection = RadianceIntersection;
}

struct ShadowGroup : rt::IHitGroup
{
    typealias Context = ShadowContext;
    typealias ClosestHit = ShadowClosestHit;
    typealias AnyHit = rt::NoAnyHit<Context>;
    typealias Intersection = ShadowIntersection;
}

struct WideIntersection : rt::IIntersectionShader
{
    typealias Context = HitContext<RadiancePayload, WideAttributes>;
    static void invoke(rt::IntersectionInput<Context> input)
    {
        WideAttributes attributes = {};
        input.reportHit(4.0, 10, attributes);
    }
}

struct WideGroup : rt::IHitGroup
{
    typealias Context = WideIntersection.Context;
    typealias ClosestHit = rt::NoClosestHit<Context>;
    typealias AnyHit = rt::NoAnyHit<Context>;
    typealias Intersection = WideIntersection;
}

struct Schema : rt::ITraceProgramSchema
{
    typealias AS = rt::AccelerationStructure;
    typealias HitGroups = rt::HitGroupList<RadianceGroup, ShadowGroup, WideGroup>;
    typealias MissShaders = rt::EmptyMissShaderList;
    typealias CallableShaders = rt::EmptyCallableShaderList;
}

rt::AccelerationStructure scene;
rt::TraceProgramDescriptor<Schema, 2> program;
RWStructuredBuffer<float4> output;

[shader("raygeneration")]
void RayGeneration()
{
    rt::RayTraversalDesc ray = {};
    ray.ray.Direction = float3(0, 0, 1);
    ray.ray.TMax = 10;
    ray.instanceMask = 255;
    rt::RayTracer<Schema> tracer;

    // Both calls use one descriptor and one physical SBT. The host records select the matching
    // groups; payload and procedural attribute storage must remain distinct for the two calls.
    RadiancePayload radiance = {};
    tracer.trace(ray, scene, program, radiance);
    ray.rayType = 1;
    ShadowPayload shadow = {};
    tracer.trace(ray, scene, program, shadow);
    output[0] = float4(radiance.color, radiance.count);
    output[1] = float4(shadow.visible);
}

// METAL: struct alignas(Attributes...) _SlangMetalHitAttributeStorage
// METAL: { sizeof(Attributes)... };
// METAL: uchar bytes[maxSize()];
// METAL-NOT: visible]]
// METAL-DAG: RadiancePayload{{.*}} payload_
// METAL-DAG: ShadowPayload{{.*}} payload_
// Radiance needs 20 bytes for WideAttributes and 16-byte alignment for float3. Shadow needs four bytes.
// METAL-DAG: _SlangMetalHitAttributeStorage<RadianceAttributes_{{[0-9]+}}, WideAttributes_{{[0-9]+}}> committedAttributes_
// METAL-DAG: ShadowAttributes_{{[0-9]+}} committedAttributes_
// METAL-NOT: intersection(bounding_box,
// METAL-NOT: visible]]
// METAL-NOT: metalTraceRay

// RADIANCE: ->color{{.*}} = {{.*}}->color{{.*}} + {{.*}}->normal
// RADIANCE: ->count{{.*}}rt_ClosestHitInput_hitKind_get
// RADIANCE: visible]] void RadianceClosestHit_closesthit(ClosestHitInvocationContext_{{[0-9]+}} thread* [[CONTEXT:invocation_[0-9]+]])
// RADIANCE: (RadiancePayload{{.*}} thread*){{.*}}[[CONTEXT]]->payload_
// RADIANCE: __builtin_memcpy(&{{_S[0-9]+}}, [[CONTEXT]]->attributes_{{[0-9]+}}, sizeof(RadianceAttributes_{{[0-9]+}}));
// RADIANCE: RadianceClosestHit_invoke{{.*}}hitKind
// RADIANCE-NOT: PortableRTRayData

// SHADOW: ->visible{{.*}} = {{.*}}->flags
// SHADOW: visible]] void ShadowClosestHit_closesthit(ClosestHitInvocationContext_{{[0-9]+}} thread* [[CONTEXT:invocation_[0-9]+]])
// SHADOW: (ShadowPayload{{.*}} thread*){{.*}}[[CONTEXT]]->payload_
// SHADOW: __builtin_memcpy(&{{_S[0-9]+}}, [[CONTEXT]]->attributes_{{[0-9]+}}, sizeof(ShadowAttributes_{{[0-9]+}}));
// SHADOW-NOT: PortableRTRayData
