//TEST:SIMPLE(filecheck=METAL): -experimental-feature -entry RayGeneration -stage raygeneration -target metal -profile metallib_2_4 -validate-ir
//TEST:SIMPLE(filecheck=TRIANGLE): -DSTANDALONE -experimental-feature -entry TriangleAnyHit -stage anyhit -target metal -profile metallib_2_4 -validate-ir
//TEST:SIMPLE(filecheck=BOX): -DSTANDALONE -experimental-feature -entry Intersection -stage intersection -target metal -profile metallib_2_4 -validate-ir
//TEST:SIMPLE(filecheck=OVERRIDE): -experimental-feature -entry RayGeneration -target metal -profile metallib_2_4 -validate-ir -DTRIANGLE_CAPACITY=64 -DBOX_CAPACITY=64 -DATTRIBUTE_WORDS=16
//TEST:SIMPLE(filecheck=NATIVE_OVERRIDE): -experimental-feature -entry TriangleAnyHit -stage anyhit -target metal -profile metallib_2_4 -validate-ir -DSTANDALONE -DTRIANGLE_PROVIDER_CAPACITY=64
//TEST:SIMPLE(filecheck=NATIVE_OVERRIDE): -experimental-feature -entry Intersection -stage intersection -target metal -profile metallib_2_4 -validate-ir -DSTANDALONE -DBOX_PROVIDER_CAPACITY=64 -DATTRIBUTE_WORDS=16
//TEST:SIMPLE(filecheck=BOUNDS): -experimental-feature -entry RayGeneration -target metal -profile metallib_2_4 -DATTRIBUTE_WORDS=9
//TEST:SIMPLE(filecheck=BOUNDS): -experimental-feature -entry Intersection -stage intersection -target metal -profile metallib_2_4 -DSTANDALONE -DATTRIBUTE_WORDS=9
//DIAGNOSTIC_TEST:SIMPLE(filecheck=INCONSISTENT): -experimental-feature -entry RayGeneration -target metal -profile metallib_2_4 -DBOX_CAPACITY=64
//DIAGNOSTIC_TEST:SIMPLE(filecheck=INCONSISTENT): -experimental-feature -entry RayGeneration -target metal -profile metallib_2_4 -DTRIANGLE_CAPACITY=32
//DIAGNOSTIC_TEST:SIMPLE(filecheck=INCONSISTENT): -experimental-feature -entry RayGeneration -target metal -profile metallib_2_4 -DTRIANGLE_CAPACITY=64 -DBOX_CAPACITY=128
//DIAGNOSTIC_TEST:SIMPLE(filecheck=PROVIDER_MISMATCH): -experimental-feature -entry RayGeneration -target metal -profile metallib_2_4 -DTRIANGLE_CAPACITY=64 -DBOX_CAPACITY=64 -DTRIANGLE_PROVIDER_CAPACITY=96
//DIAGNOSTIC_TEST:SIMPLE(filecheck=PROVIDER_MISMATCH): -experimental-feature -entry RayGeneration -target metal -profile metallib_2_4 -DBOX_PROVIDER_CAPACITY=64
//TEST:SIMPLE(filecheck=COMBINED): -experimental-feature -entry RayGeneration -stage raygeneration -entry TriangleAnyHit -stage anyhit -entry Intersection -stage intersection -target metal -profile metallib_2_4 -whole-program -validate-ir -DTRIANGLE_CAPACITY=64 -DBOX_CAPACITY=64

import slang.raytracing.portable;

#ifndef ATTRIBUTE_WORDS
#define ATTRIBUTE_WORDS 8
#endif

// The default attribute exactly fills the 32-byte slot. Overrides can accommodate more words.
struct Attributes { uint values[ATTRIBUTE_WORDS]; }
// With nine words this type is 36 bytes. Metal must reject it in either compilation.
// BOUNDS: static_assert(sizeof(Attributes_{{[0-9]+}}) <= 32,

struct HitContext<P : rt::IIntersectionPrimitive> : rt::IHitContext
{
    typealias AS = rt::AccelerationStructure;
    typealias Payload = uint;
    typealias Record = void;
    typealias Primitive = P;
}

typealias TriangleContext = HitContext<rt::TrianglePrimitive>;
typealias BoxContext = HitContext<rt::BoundingBoxPrimitive<Attributes>>;

// An independently compiled native callback can declare its own inline capacity.
// NATIVE_OVERRIDE: struct [[DATA:PortableRTRayData_[0-9]+]]
// NATIVE_OVERRIDE: array<uchar, 64U> committedAttributes_
// NATIVE_OVERRIDE: intersection({{triangle|bounding_box}},
// NATIVE_OVERRIDE-SAME: ray_data [[DATA]]&
#ifdef TRIANGLE_PROVIDER_CAPACITY
[__MetalHitAttributeCapacity(TRIANGLE_PROVIDER_CAPACITY)]
#endif
struct TriangleAnyHit : rt::IAnyHitShader
{
    typealias Context = TriangleContext;
    // TRIANGLE: struct [[RAY_DATA:PortableRTRayData_[0-9]+]]
    // TRIANGLE-NEXT: {
    // TRIANGLE-NEXT: PortableRTRayDataHeader_{{[0-9]+}} header_
    // TRIANGLE-NEXT: uint payload_
    // TRIANGLE-NEXT: array<uchar, 32U> committedAttributes_
    // TRIANGLE-NEXT: };
    // TRIANGLE: intersection(triangle, metal::raytracing::instancing, metal::raytracing::triangle_data, metal::raytracing::world_space_data)
    // TRIANGLE-SAME: ray_data [[RAY_DATA]]&

    static void invoke(in rt::AnyHitInput<Context> input)
    {
        input.payload += 1;
    }
}

struct BoxAnyHit : rt::IAnyHitShader
{
    typealias Context = BoxContext;
    static void invoke(in rt::AnyHitInput<Context> input)
    {
        input.payload += input.hitKind;
    }
}

#ifdef BOX_PROVIDER_CAPACITY
[__MetalHitAttributeCapacity(BOX_PROVIDER_CAPACITY)]
#endif
struct Intersection : rt::IIntersectionShader
{
    typealias Context = BoxContext;
    // BOX: struct [[RAY_DATA:PortableRTRayData_[0-9]+]]
    // BOX-NEXT: {
    // BOX-NEXT: PortableRTRayDataHeader_{{[0-9]+}} header_
    // BOX-NEXT: uint payload_
    // BOX-NEXT: array<uchar, 32U> committedAttributes_
    // BOX-NEXT: };
    // BOX: intersection(bounding_box, metal::raytracing::instancing, metal::raytracing::triangle_data, metal::raytracing::world_space_data)
    // BOX-SAME: ray_data [[RAY_DATA]]&

    static void invoke(in rt::IntersectionInput<Context> input)
    {
        Attributes attributes = {};
        attributes.values[ATTRIBUTE_WORDS - 1] = 3;
        input.reportHit(1.0, 7, attributes);
    }
}

#ifndef STANDALONE
#ifdef TRIANGLE_CAPACITY
[__MetalHitAttributeCapacity(TRIANGLE_CAPACITY)]
// OVERRIDE: array<uchar, 64U> committedAttributes_
#endif
struct TriangleGroup : rt::IHitGroup
{
    typealias Context = TriangleContext;
    typealias ClosestHit = rt::NoClosestHit<Context>;
    typealias AnyHit = TriangleAnyHit;
    typealias Intersection = rt::NoIntersection<Context>;
}

#ifdef BOX_CAPACITY
[__MetalHitAttributeCapacity(BOX_CAPACITY)]
#endif
struct BoxGroup : rt::IHitGroup
{
    typealias Context = BoxContext;
    typealias ClosestHit = rt::NoClosestHit<Context>;
    typealias AnyHit = BoxAnyHit;
    typealias Intersection = ::Intersection;
}

struct Schema : rt::ITraceProgramSchema
{
    typealias AS = rt::AccelerationStructure;
    typealias HitGroups = rt::HitGroupList<TriangleGroup, BoxGroup>;
    // Both groups must explicitly agree, even when the group without a declaration comes first.
    // INCONSISTENT: every hit group in a Metal ray-tracing schema must declare the same
    // RayGen also checks each native provider against the capacity of this schema.
    // PROVIDER_MISMATCH: error[E38118]: Metal hit attribute capacity does not match the schema
    typealias MissShaders = rt::EmptyMissShaderList;
    typealias CallableShaders = rt::EmptyCallableShaderList;
}

rt::AccelerationStructure scene;
rt::TraceProgramDescriptor<Schema, 1> program;
RWStructuredBuffer<uint> output;

// Separately compiled triangle and procedural callbacks use the same native tag profile as
// traversal, even though their source bodies access different candidate properties.
[shader("raygeneration")]
void RayGeneration()
{
    rt::RayTraversalDesc ray = {};
    ray.ray.Direction = float3(0, 0, 1);
    ray.ray.TMax = 10;
    ray.instanceMask = 255;
    uint payload = 0;
    rt::RayTracer<Schema> tracer;
    // RayGen passes the same full layout to the triangle and procedural callbacks.
    // METAL-DAG: intersection_function_table<metal::raytracing::instancing, metal::raytracing::triangle_data, metal::raytracing::world_space_data>
    // METAL: struct [[RAY_DATA:PortableRTRayData_[0-9]+]]
    // METAL-NEXT: {
    // METAL-NEXT: PortableRTRayDataHeader_{{[0-9]+}} header_
    // METAL-NEXT: uint payload_
    // METAL-NEXT: array<uchar, 32U> committedAttributes_
    // METAL-NEXT: };
    // With all three entries present, infer the capacity from the schema.
    // COMBINED: struct [[SHARED:PortableRTRayData_[0-9]+]]
    // COMBINED: array<uchar, 64U> committedAttributes_
    // COMBINED-DAG: thread [[SHARED]] rayData_
    // COMBINED-DAG: TriangleAnyHit_anyhit({{.*}}ray_data [[SHARED]]&
    // COMBINED-DAG: Intersection_intersection({{.*}}ray_data [[SHARED]]&
    // COMBINED-NOT: struct PortableRTRayData_
    tracer.trace(ray, scene, program, payload);
    output[0] = payload;
}

#endif // STANDALONE

// METAL: thread [[RAY_DATA]] rayData_
// METAL-NOT: {{\[\[intersection\(}}
// METAL-NOT: metalRTGetHitKind
