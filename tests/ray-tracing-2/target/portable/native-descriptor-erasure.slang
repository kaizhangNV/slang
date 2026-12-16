//TEST:SIMPLE(filecheck=HLSL): -experimental-feature -entry main -target hlsl
//TEST:SIMPLE(filecheck=SPIRV): -experimental-feature -entry main -target spirv-assembly -emit-spirv-directly
//TEST:SIMPLE(filecheck=METAL): -experimental-feature -entry main -target metal -profile metallib_2_4 -validate-ir
//TEST:SIMPLE(filecheck=COMPUTE): -experimental-feature -entry readOnly -target metal -profile metallib_2_4 -validate-ir
//TEST:SIMPLE(filecheck=CUDA): -experimental-feature -entry main -target cuda -validate-ir
//TEST:SIMPLE(filecheck=PTX): -experimental-feature -entry main -target ptx -validate-ir -Xnvrtc -I"./external/optix-dev/include/"

import slang.raytracing.portable;

struct Schema : rt::ITraceProgramSchema
{
    typealias AS = rt::AccelerationStructure;
    typealias HitGroups = rt::EmptyHitGroupList;
    typealias MissShaders = rt::EmptyMissShaderList;
    typealias CallableShaders = rt::EmptyCallableShaderList;
}

// Native targets erase program so scale begins at byte zero.
// HLSL: struct Parameters
// HLSL-NEXT: {
// HLSL-NEXT: float scale
// HLSL-NEXT: };
// SPIRV: OpEntryPoint RayGenerationKHR
// SPIRV: OpMemberDecorate {{.*}} 0 Offset 0
// CUDA: struct [[PARAMS:Parameters_[0-9]+]]
// CUDA-NEXT: {
// CUDA-NEXT: float [[SCALE:scale_[0-9]+]];
// CUDA-NEXT: };

// Metal binds the SBT separately. The constant buffer still contains just scale.
// METAL: struct [[PARAMS:Parameters_[0-9]+]]
// METAL-NEXT: {
// METAL-NEXT: float [[SCALE:scale_[0-9]+]];
// METAL-NEXT: };
// METAL: struct [[RESOURCES:PortableRTDescriptorResources_[A-Za-z0-9_]+]]
// METAL: PortableRTIFTEntry_{{[A-Za-z0-9_]+}} device* tables_
// METAL: visible_function_table
struct Parameters
{
    rt::TraceProgramDescriptor<Schema, 1> program;
    float scale;
}

ConstantBuffer<Parameters> parameters;
RWStructuredBuffer<float> output;

// The helper takes only the ordinary data in Parameters, even on Metal.
// METAL: float [[READ:readScale_[0-9]+]](const [[PARAMS]] constant* [[VALUE:[A-Za-z0-9_]+]])
// METAL: return [[VALUE]]->[[SCALE]];
// CUDA: float [[READ:readScale_[0-9]+]]([[PARAMS]] * [[VALUE:[A-Za-z0-9_]+]])
// CUDA: return [[VALUE]]->[[SCALE]];
[noinline]
float readScale(Parameters value)
{
    return value.scale;
}

// HLSL: void main()
// METAL: kernel]] void main_{{[0-9]+}}(
// METAL-SAME: [[PARAMS]] constant* [[BOUND_PARAMS:parameters_[0-9]+]]
// METAL-SAME: [[RESOURCES]] constant* parameters_program_
// CUDA: __raygen__main_{{[0-9]+}}()
// PTX: .visible .entry __raygen__main_{{[0-9]+}}()
[shader("raygeneration")]
void main()
{
    // METAL: [[READ]]([[BOUND_PARAMS]]);
    // CUDA: [[READ]](
    // PTX: call.uni
    // PTX: readScale_
    // PTX: st.global.f32
    output[0] = readScale(parameters);
}

// A compute entry has no ray-generation adapter or trace call to trigger SBT lowering.
// The program field still needs its own binding alongside the scalar buffer.
// COMPUTE: kernel]] void readOnly(
// COMPUTE-SAME: Parameters_{{[0-9]+}} constant* parameters_{{[0-9]+}} {{\[\[}}buffer(0)
// COMPUTE-SAME: PortableRTDescriptorResources_{{[A-Za-z0-9_]+}} constant* parameters_program_{{[0-9]+}} {{\[\[}}buffer(1)
[shader("compute")]
[numthreads(1, 1, 1)]
void readOnly()
{
    output[0] = parameters.scale;
}
