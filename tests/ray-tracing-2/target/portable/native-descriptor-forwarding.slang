//TEST:SIMPLE(filecheck=HLSL): -experimental-feature -entry main -target hlsl -validate-ir
//TEST:SIMPLE(filecheck=SPIRV): -experimental-feature -entry main -target spirv-assembly -emit-spirv-directly -validate-ir
//TEST:SIMPLE(filecheck=CUDA): -experimental-feature -entry main -target cuda -validate-ir

import slang.raytracing.portable;

struct Schema : rt::ITraceProgramSchema
{
    typealias AS = rt::AccelerationStructure;
    typealias HitGroups = rt::EmptyHitGroupList;
    typealias MissShaders = rt::EmptyMissShaderList;
    typealias CallableShaders = rt::EmptyCallableShaderList;
}

typedef rt::TraceProgramDescriptor<Schema, 1> Program;
Program program;
Program programs[2];
RWStructuredBuffer<uint> output;

// The descriptor has no storage on native targets. Keep the write and return void.
// HLSL: void [[GET:getProgram_[0-9]+]]()
// CUDA: void [[GET:getProgram_[0-9]+]]()
// SPIRV-DAG: %getProgram = OpFunction %void
[noinline]
Program getProgram()
{
    // HLSL: = 17U;
    // HLSL-NEXT: return;
    // CUDA: = 17U;
    // CUDA-NEXT: return;
    // SPIRV-DAG: OpStore {{%[^ ]+}} %uint_17
    output[1] = 17;
    return program;
}

struct Holder
{
    Program program;
    uint scalar;
}

[noinline]
uint readScalar(Holder value)
{
    return value.scalar;
}

// Removing the descriptor must leave the same signature at both calls.
// HLSL: uint [[KEEP:keep_[0-9]+]](uint {{[A-Za-z0-9_]+}})
// CUDA: uint [[KEEP:keep_[0-9]+]](uint {{[A-Za-z0-9_]+}})
[noinline]
uint keep(Program p, uint value)
{
    // The constructor's local store to program disappears along with the field.
    // The scalar still reaches readScalar.
    Holder holder = {p, value};
    // HLSL: readScalar_{{[0-9]+}}(
    // CUDA: readScalar_{{[0-9]+}}(
    // SPIRV-DAG: OpFunctionCall %uint %readScalar
    return readScalar(holder) + 1;
}

[shader("raygeneration")]
void main()
{
    // Evaluate getProgram even though keep only receives the integer.
    // HLSL: [[GET]]();
    // HLSL: [[KEEP]](19U);
    // CUDA: [[GET]]();
    // CUDA: [[KEEP]](19U);
    // SPIRV-DAG: OpFunctionCall %void %getProgram
    // SPIRV-DAG: OpFunctionCall %uint %keep %uint_19
    output[0] = keep(getProgram(), 19);

    // A dynamically indexed descriptor disappears together with its parameter.
    // HLSL: [[KEEP]](23U);
    // CUDA: [[KEEP]](23U);
    // SPIRV-DAG: OpFunctionCall %uint %keep %uint_23
    output[2] = keep(programs[output[3]], 23);
}
