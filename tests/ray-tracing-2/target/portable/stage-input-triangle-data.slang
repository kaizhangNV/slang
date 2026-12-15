//TEST:SIMPLE(filecheck=HLSLCH): -experimental-feature -entry ClosestHit -stage closesthit -target hlsl
//TEST:SIMPLE(filecheck=HLSLAH): -experimental-feature -entry AnyHit -stage anyhit -target hlsl
//TEST:SIMPLE(filecheck=SPIRVCH): -experimental-feature -entry ClosestHit -stage closesthit -target spirv-assembly -emit-spirv-directly
//TEST:SIMPLE(filecheck=SPIRVAH): -experimental-feature -entry AnyHit -stage anyhit -target spirv-assembly -emit-spirv-directly
//TEST:SIMPLE(filecheck=DXIL): -experimental-feature -entry ClosestHit -stage closesthit -target dxil-asm -profile lib_6_6 -validate-ir
//TEST:SIMPLE(filecheck=METALCH): -experimental-feature -entry ClosestHit -stage closesthit -target metal -profile metallib_2_4 -validate-ir
//TEST:SIMPLE(filecheck=METALAH): -experimental-feature -entry AnyHit -stage anyhit -target metal -profile metallib_2_4 -validate-ir
//TEST:SIMPLE(filecheck=CUDACH): -experimental-feature -entry ClosestHit -stage closesthit -target cuda -validate-ir
//TEST:SIMPLE(filecheck=PTXCH): -experimental-feature -entry ClosestHit -stage closesthit -target ptx -validate-ir -Xnvrtc -I"./external/optix-dev/include/"
//TEST:SIMPLE(filecheck=CUDAAH): -experimental-feature -entry AnyHit -stage anyhit -target cuda -validate-ir
//TEST:SIMPLE(filecheck=PTXAH): -experimental-feature -entry AnyHit -stage anyhit -target ptx -validate-ir -Xnvrtc -I"./external/optix-dev/include/"

import slang.raytracing.portable;

struct Payload
{
    float value;
}

struct HitContext : rt::IHitContext
{
    typealias AS = rt::AccelerationStructure;
    typealias Payload = ::Payload;
    typealias Primitive = rt::TrianglePrimitive;
    typealias Record = void;
}

struct ClosestHit : rt::IClosestHitShader
{
    typealias Context = HitContext;

    // ClosestHit receives the payload and the committed triangle's attributes.
    // HLSLCH-DAG: [shader("closesthit")]void ClosestHit_closesthit(inout {{.*}} : SV_RayPayload, {{.*}} : SV_IntersectionAttributes)
    // SPIRVCH: OpEntryPoint ClosestHitKHR
    // DXIL: define void @
    // CUDA emits the frontFacing getter before the OptiX entry point.
    // CUDACH: optixGetHitKind()
    // CUDACH: __closesthit__ClosestHit_closesthit()
    // PTXCH: .visible .entry __closesthit__ClosestHit_closesthit()
    // METALCH: visible]] void ClosestHit_closesthit(ClosestHitInvocationContext_{{[0-9]+}} thread* [[CONTEXT:invocation_[0-9]+]])
    static void invoke(in rt::ClosestHitInput<Context> input)
    {
        // Copying TriangleData preserves access to the hit's built-ins. OptiX reads
        // both barycentric coordinates in CUDA, but only x (attribute 0) is used here.
        let triangle = input.attributes;
        // SPIRVCH-DAG: OpVariable {{.*}} HitAttributeKHR
        // CUDACH: optixGetAttribute_0()
        // CUDACH: optixGetAttribute_1()
        // PTXCH: _optix_get_attribute_0

        // HLSL and OptiX derive frontFacing from the hit kind.
        input.payload.value = triangle.barycentricCoord.x + (triangle.frontFacing ? 1.0 : 0.0);
        // HLSLCH-DAG: HitKind()
        // SPIRVCH-DAG: OpVariable {{.*}} IncomingRayPayloadKHR
        // CUDACH: optixSetPayload_0(
        // PTXCH: _optix_get_hit_kind
        // PTXCH: _optix_set_payload

        // Metal passes both built-ins to invoke from the same ClosestHit invocation context.
        // METALCH: ClosestHit_invoke_{{[0-9]+}}({{.*}}, [[CONTEXT]]->barycentricCoord_{{[0-9]+}}, [[CONTEXT]]->frontFacing_{{[0-9]+}});
    }
}

struct AnyHit : rt::IAnyHitShader
{
    typealias Context = HitContext;

    // AnyHit runs for the candidate triangle before the hit is committed.
    // HLSLAH-DAG: [shader("anyhit")]void AnyHit_anyhit(inout {{.*}} : SV_RayPayload, {{.*}} : SV_IntersectionAttributes)
    // SPIRVAH: OpEntryPoint AnyHitKHR
    // CUDAAH: optixGetHitKind()
    // CUDAAH: __anyhit__AnyHit_anyhit()
    // PTXAH: .visible .entry __anyhit__AnyHit_anyhit()
    // METALAH: uint [[IMPLEMENTATION:portableRTCandidateImplementation_[0-9]+]](void thread* candidateState_
    static void invoke(in rt::AnyHitInput<Context> input)
    {
        // Use y (OptiX attribute 1) so the two stages exercise different components.
        let triangle = input.attributes;
        // SPIRVAH-DAG: OpVariable {{.*}} HitAttributeKHR
        // CUDAAH: optixGetAttribute_0()
        // CUDAAH: optixGetAttribute_1()
        // PTXAH: _optix_get_attribute_1

        input.payload.value = triangle.barycentricCoord.y + (triangle.frontFacing ? 2.0 : 0.0);
        // HLSLAH-DAG: HitKind()
        // SPIRVAH-DAG: OpVariable {{.*}} IncomingRayPayloadKHR
        // CUDAAH: optixSetPayload_0(
        // PTXAH: _optix_get_hit_kind
        // PTXAH: _optix_set_payload

        // Metal reads both built-ins from the candidate state and writes the payload in ray data.
        // METALAH: AnyHit_invoke_{{[0-9]+}}(&[[STATE:[A-Za-z0-9_]+]]->rayData->payload_{{[0-9]+}}, [[STATE]]->barycentrics, [[STATE]]->frontFacing);
    }

    // The triangle callback fills those fields from its parameters before calling AnyHit.
    // METALAH: intersection(triangle,{{.*}} AnyHit_anyhit(
    // METALAH-SAME: float2 [[BARY:barycentric_coord_[0-9]+]]
    // METALAH-SAME: bool [[FRONT:front_facing_[0-9]+]]
    // METALAH: ->barycentrics = [[BARY]];
    // METALAH: ->frontFacing = [[FRONT]];
    // METALAH: [[IMPLEMENTATION]](
}
