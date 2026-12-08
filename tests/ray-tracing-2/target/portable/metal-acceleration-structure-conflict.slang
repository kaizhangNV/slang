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
rt::AccelerationStructure<rt::PrimitiveMotion> movingScene;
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
#else
    ray.time = 0.0;
    movingTracer.trace(ray, movingScene, movingProgram, payload);
    ray.time = 0.5;
    movingTracer.trace(ray, movingScene, movingProgram, payload);
#endif
    output[0] = payload;
}

// INDEPENDENT-DAG: acceleration_structure<metal::raytracing::instancing>
// INDEPENDENT-DAG: acceleration_structure<metal::raytracing::instancing, metal::raytracing::primitive_motion>
// Each scene binds its native AS and instance metadata together through an argument buffer.
// INDEPENDENT-DAG: PortableRTAccelerationStructureResources{{[A-Za-z0-9_]*}} constant* staticScene{{[_0-9]*}} {{\[\[}}buffer(
// INDEPENDENT-DAG: PortableRTAccelerationStructureResources{{[A-Za-z0-9_]*}} constant* movingScene{{[_0-9]*}} {{\[\[}}buffer(
// Both samples must use the motion-enabled intersect overload, including the sample at time zero.
// INDEPENDENT: time_{{[0-9]+}} = 0.0f;
// INDEPENDENT: primitive_motion> _slang_result = _slang_intersector.intersect(
// INDEPENDENT: .instanceMask_{{[0-9]+}}, {{.*}}.time_{{[0-9]+}});
// INDEPENDENT: time_{{[0-9]+}} = 0.5f;
// INDEPENDENT: primitive_motion> _slang_result = _slang_intersector.intersect(
// INDEPENDENT: .instanceMask_{{[0-9]+}}, {{.*}}.time_{{[0-9]+}});
// MISMATCH: error[E30019]
// MISMATCH: expected an expression of type 'rt.AccelerationStructure<rt.PrimitiveMotion>', got 'rt.AccelerationStructure<rt.NoMotion>'
