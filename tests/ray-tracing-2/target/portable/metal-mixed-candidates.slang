//TEST:SIMPLE(filecheck=METAL): -experimental-feature -entry RayGeneration -stage raygeneration -target metal -profile metallib_2_4 -validate-ir
//TEST:SIMPLE(filecheck=TRIANGLE): -DSTANDALONE -experimental-feature -entry TriangleAnyHit -stage anyhit -target metal -profile metallib_2_4 -validate-ir
//TEST:SIMPLE(filecheck=BOX): -DSTANDALONE -experimental-feature -entry Intersection -stage intersection -target metal -profile metallib_2_4 -validate-ir
//TEST:SIMPLE(filecheck=BOUNDS): -experimental-feature -entry RayGeneration -target metal -profile metallib_2_4 -DATTRIBUTE_WORDS=9
//TEST:SIMPLE(filecheck=BOUNDS): -experimental-feature -entry Intersection -stage intersection -target metal -profile metallib_2_4 -DSTANDALONE -DATTRIBUTE_WORDS=9
//TEST:SIMPLE(filecheck=COMBINED): -experimental-feature -entry RayGeneration -stage raygeneration -entry TriangleAnyHit -stage anyhit -entry Intersection -stage intersection -target metal -profile metallib_2_4 -whole-program -validate-ir

import slang.raytracing.portable;

#ifndef ATTRIBUTE_WORDS
#define ATTRIBUTE_WORDS 8
#endif

// Eight words fill the 32-byte slot. A ninth word must fail the Metal size check in
// both RayGeneration and the separately compiled intersection shader.
struct Attributes { uint values[ATTRIBUTE_WORDS]; }
// BOUNDS: struct [[ATTRS:Attributes_[0-9]+]]
// BOUNDS: array<uint, int(9)> values_
// BOUNDS: static_assert(sizeof([[ATTRS]]) <= 32, "Metal procedural hit attributes exceed the 32-byte limit");

struct HitContext<P : rt::IIntersectionPrimitive> : rt::IHitContext
{
    typealias AS = rt::AccelerationStructure;
    typealias Payload = uint;
    typealias Record = void;
    typealias Primitive = P;
}

typealias TriangleContext = HitContext<rt::TrianglePrimitive>;
typealias BoxContext = HitContext<rt::BoundingBoxPrimitive<Attributes>>;

// The triangle callback needs the same slot even though only the box callback writes it.
struct TriangleAnyHit : rt::IAnyHitShader
{
    typealias Context = TriangleContext;
    // TRIANGLE: struct [[RAY_DATA:PortableRTRayData_[0-9]+]]
    // TRIANGLE-NEXT: {
    // TRIANGLE-NEXT: PortableRTRayDataHeader_{{[0-9]+}} header;
    // TRIANGLE-NEXT: uint payload_
    // TRIANGLE-NEXT: array<uchar, 32U> committedAttributes;
    // TRIANGLE-NEXT: };
    // TRIANGLE: intersection(triangle, metal::raytracing::instancing, metal::raytracing::triangle_data, metal::raytracing::world_space_data)
    // TRIANGLE-SAME: ray_data [[RAY_DATA]]& [[RAY:rayData_[0-9]+]]
    // The wrapper never copies the user payload into or out of thread storage.
    // TRIANGLE-NOT: ->payload_
    // TRIANGLE: ->rayData = &[[RAY]];
    // TRIANGLE-NOT: ->payload_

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

struct Intersection : rt::IIntersectionShader
{
    typealias Context = BoxContext;
    // BOX: struct [[RAY_DATA:PortableRTRayData_[0-9]+]]
    // BOX-NEXT: {
    // BOX-NEXT: PortableRTRayDataHeader_{{[0-9]+}} header;
    // BOX-NEXT: uint payload_
    // BOX-NEXT: array<uchar, 32U> committedAttributes;
    // BOX-NEXT: };
    // BOX: intersection(bounding_box, metal::raytracing::instancing, metal::raytracing::triangle_data, metal::raytracing::world_space_data)
    // BOX-SAME: ray_data [[RAY_DATA]]&
    // BOX: static_assert(sizeof(Attributes_{{[0-9]+}}) <= 32,

    static void invoke(in rt::IntersectionInput<Context> input)
    {
        Attributes attributes = {};
        attributes.values[ATTRIBUTE_WORDS - 1] = 3;
        input.reportHit(1.0, 7, attributes);
    }
}

#ifndef STANDALONE
struct TriangleGroup : rt::IHitGroup
{
    typealias Context = TriangleContext;
    typealias ClosestHit = rt::NoClosestHit<Context>;
    typealias AnyHit = TriangleAnyHit;
    typealias Intersection = rt::NoIntersection<Context>;
}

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
    // METAL: intersection_function_table<metal::raytracing::instancing, metal::raytracing::triangle_data, metal::raytracing::world_space_data>
    // METAL: array<uint, int(8)> values_
    // METAL: struct [[RAY_DATA:PortableRTRayData_[0-9]+]]
    // METAL-NEXT: {
    // METAL-NEXT: PortableRTRayDataHeader_{{[0-9]+}} header;
    // METAL-NEXT: uint payload_
    // METAL-NEXT: array<uchar, 32U> committedAttributes;
    // METAL-NEXT: };
    // METAL: static_assert(sizeof(Attributes_{{[0-9]+}}) <= 32,
    // METAL: thread [[RAY_DATA]] rayData_
    // RayGeneration and both callbacks share the ray data type. The callbacks use the
    // metadata in its header and can share a specialized lookup for the scalar index.
    // COMBINED: struct [[SHARED:PortableRTRayData_[0-9]+]]
    // COMBINED: array<uchar, 32U> committedAttributes;
    // COMBINED-DAG: uint [[LOOKUP:portableRTInstanceContribution_[0-9]+]](uint device*
    // COMBINED-DAG: thread [[SHARED]] rayData_
    // COMBINED-DAG: _slang_hit_record_index = [[LOOKUP]](
    // COMBINED-DAG: TriangleAnyHit_anyhit({{.*}}ray_data [[SHARED]]&
    // COMBINED-DAG: = [[CALLBACK_LOOKUP:portableRTInstanceContribution_[0-9]+]]({{.*}}instanceContributionMetadata_
    // COMBINED-DAG: Intersection_intersection({{.*}}ray_data [[SHARED]]&
    // COMBINED-DAG: = [[CALLBACK_LOOKUP]]({{.*}}instanceContributionMetadata_
    // COMBINED-NOT: struct PortableRTRayData_
    tracer.trace(ray, scene, program, payload);
    output[0] = payload;
}

#endif // STANDALONE

// METAL-NOT: {{\[\[intersection\(}}
// METAL-NOT: metalRTGetHitKind
