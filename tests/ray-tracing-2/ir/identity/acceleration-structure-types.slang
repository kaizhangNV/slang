//TEST:SIMPLE(filecheck=CHECK): -experimental-feature -entry main -target metal -profile metallib_2_4 -validate-ir -dump-ir-after specializeModule

import slang.raytracing.portable;

rt::AccelerationStructure ordinaryScene;
rt::MultiLevelAccelerationStructure<2> explicitScene;
rt::AccelerationStructure<rt::InstanceMotion> motionScene;
RaytracingAccelerationStructure nativeScene;
RWStructuredBuffer<rt::AccelerationStructure> ordinarySaved;
RWStructuredBuffer<rt::MultiLevelAccelerationStructure<2>> explicitSaved;
RWStructuredBuffer<rt::AccelerationStructure<rt::InstanceMotion>> motionSaved;
RWStructuredBuffer<uint> queryOutput;

// The ordinary and explicit two-level NoMotion types share one IR representation. Storing an
// untraced moving scene preserves its motion operand. The native query retains its legacy type.
[shader("compute")]
[numthreads(1, 1, 1)]
void main()
{
    ordinarySaved[0] = ordinaryScene;
    explicitSaved[0] = explicitScene;
    motionSaved[0] = motionScene;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
    RayDesc ray = {};
    ray.Direction = float3(0, 0, 1);
    ray.TMax = 10;
    query.TraceRayInline(nativeScene, RAY_FLAG_NONE, 255, ray);
    while (query.Proceed()) {}
    queryOutput[0] = query.CommittedInstanceIndex();
}

// CHECK: ### AFTER specializeModule:
// CHECK-DAG: let %ordinaryScene : RaytracingAccelerationStructure(2 : Int, %rtx5FNoMotion) = global_param
// CHECK-DAG: let %explicitScene : RaytracingAccelerationStructure(2 : Int, %rtx5FNoMotion) = global_param
// CHECK-DAG: let %motionScene : RaytracingAccelerationStructure(2 : Int, %rtx5FInstanceMotion) = global_param
// CHECK-DAG: let %nativeScene : RaytracingAccelerationStructure(65535 : Int) = global_param
