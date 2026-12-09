//TEST:SIMPLE(filecheck=INDEPENDENT): -experimental-feature -entry RayGeneration -target metal -profile metallib_2_4 -validate-ir
//DIAGNOSTIC_TEST:SIMPLE(filecheck=MISMATCH): -experimental-feature -entry RayGeneration -target metal -profile metallib_2_4 -no-codegen -DTEST_MISMATCH=1

import slang.raytracing.portable;

struct Schema<M : rt::IRayMotion> : rt::ITraceProgramSchema
{
    typealias AS = rt::AccelerationStructure<M>;
    typealias HitGroups = rt::EmptyHitGroupList;
    typealias MissShaders = rt::EmptyMissShaderList;
    typealias CallableShaders = rt::EmptyCallableShaderList;
}

rt::AccelerationStructure staticScene;
// INDEPENDENT-DAG: acceleration_structure<metal::raytracing::instancing>
// INDEPENDENT-DAG: PortableRTAccelerationStructureResources{{[A-Za-z0-9_]*}} constant* staticScene{{[_0-9]*}} {{\[\[}}buffer(

rt::AccelerationStructure<rt::PrimitiveMotion> movingScene;
// INDEPENDENT-DAG: acceleration_structure<metal::raytracing::instancing, metal::raytracing::primitive_motion>
// INDEPENDENT-DAG: PortableRTAccelerationStructureResources{{[A-Za-z0-9_]*}} constant* movingScene{{[_0-9]*}} {{\[\[}}buffer(

rt::TraceProgramDescriptor<Schema<rt::NoMotion>, 1> staticProgram;
rt::TraceProgramDescriptor<Schema<rt::PrimitiveMotion>, 1> movingProgram;
RWStructuredBuffer<uint> output;

[shader("raygeneration")]
void RayGeneration()
{
    rt::RayTraversalDesc ray = {};
    ray.ray.Direction = float3(0, 0, 1);
    ray.ray.TMax = 10;
    ray.instanceMask = 255;
    uint payload = 17;
    rt::RayTracer<Schema<rt::NoMotion>> staticTracer;
    staticTracer.trace(ray, staticScene, staticProgram, payload);
    rt::RayTracer<Schema<rt::PrimitiveMotion>> movingTracer;
#ifdef TEST_MISMATCH
    // The static AS cannot supply the motion type required by the tracer.
    movingTracer.trace(ray, staticScene, movingProgram, payload);
    // MISMATCH: error[E30019]
    // MISMATCH: metal-acceleration-structure-conflict.slang:[[# @LINE-2]]:
    // MISMATCH: expected an expression of type 'rt.AccelerationStructure<rt.PrimitiveMotion>', got 'rt.AccelerationStructure<rt.NoMotion>'
#else
    // Sampling at zero still calls the motion-enabled intersect overload.
    ray.time = 0.0;
    // INDEPENDENT: (&ray_{{[0-9]+}})->time_{{[0-9]+}} = 0.0f;
    movingTracer.trace(ray, movingScene, movingProgram, payload);
    // INDEPENDENT: primitive_motion> _slang_result = _slang_intersector.intersect(
    // INDEPENDENT: .instanceMask_{{[0-9]+}}, {{.*}}.time_{{[0-9]+}});

    ray.time = 0.5;
    // INDEPENDENT: (&ray_{{[0-9]+}})->time_{{[0-9]+}} = 0.5f;
    movingTracer.trace(ray, movingScene, movingProgram, payload);
    // INDEPENDENT: primitive_motion> _slang_result = _slang_intersector.intersect(
    // INDEPENDENT: .instanceMask_{{[0-9]+}}, {{.*}}.time_{{[0-9]+}});
#endif
    output[0] = payload;
}
