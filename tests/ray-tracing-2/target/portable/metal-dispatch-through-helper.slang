//TEST:SIMPLE(filecheck=HIT): -experimental-feature -entry ClosestHit -stage closesthit -target metal -profile metallib_2_4 -validate-ir
//TEST:SIMPLE(filecheck=MISS): -experimental-feature -entry Miss -stage miss -target metal -profile metallib_2_4 -validate-ir

import slang.raytracing.portable;

// Both helpers take only a payload in Slang. Metal must pass the launch index and dimensions
// as extra arguments so the helper can dispatch the next stage. Keep each call out of line
// to check which values cross the function boundary.
struct StageContext : rt::IHitContext, rt::ICallableContext
{
    typealias AS = rt::AccelerationStructure;
    typealias Payload = uint;
    typealias Record = void;
    typealias Primitive = rt::TrianglePrimitive;
    typealias CallableData = uint;
}

// The two helpers dispatch to independent targets. Only the callers are compiled here.
struct MissTarget : rt::IMissShader
{
    typealias Context = StageContext;
    static void invoke(in rt::MissInput<Context> input) {}
}

struct CallableTarget : rt::ICallableShader
{
    typealias Context = StageContext;
    static void invoke(in rt::CallableInput<Context> input) {}
}

struct Schema : rt::ITraceProgramSchema
{
    typealias AS = rt::AccelerationStructure;
    typealias HitGroups = rt::EmptyHitGroupList;
    typealias MissShaders = rt::MissShaderList<MissTarget>;
    typealias CallableShaders = rt::CallableShaderList<CallableTarget>;
}

rt::TraceProgramDescriptor<Schema, 1> program;
rt::AccelerationStructure scene;

// HIT: void traceHelper{{[_0-9]*}}(uint thread*{{[^,]*}},
// HIT-SAME: uint3 [[HELPER_INDEX:[A-Za-z0-9_]+]], uint3 [[HELPER_DIMS:[A-Za-z0-9_]+]],
[noinline]
void traceHelper(inout uint value)
{
    rt::RayTraversalDesc ray = {};
    ray.ray.Direction = float3(0, 1, 0);
    ray.ray.TMax = 10;
    ray.instanceMask = 255;
    rt::RayTracer<Schema> tracer;
    tracer.trace(ray, scene, program, value);
    // HIT: _slang_invocation.dispatchRaysIndex_{{[0-9]+}} = [[HELPER_INDEX]];
    // HIT: _slang_invocation.dispatchRaysDimensions_{{[0-9]+}} = [[HELPER_DIMS]];
    // HIT: [_slang_miss_function_index](&_slang_invocation);
}

struct ClosestHit : rt::IClosestHitShader
{
    typealias Context = StageContext;

    // HIT: void ClosestHit_invoke{{[_0-9]*}}(uint3 [[INVOKE_INDEX:[A-Za-z0-9_]+]], uint3 [[INVOKE_DIMS:[A-Za-z0-9_]+]], uint thread*
    static void invoke(in rt::ClosestHitInput<Context> input)
    {
        traceHelper(input.payload);
        // HIT: traceHelper{{[_0-9]*}}({{.*}}, [[INVOKE_INDEX]], [[INVOKE_DIMS]],
    }
    // HIT: visible]] void ClosestHit_closesthit(ClosestHitInvocationContext_{{[0-9]+}} thread* [[CTX:invocation_[0-9]+]])
    // HIT: ClosestHit_invoke{{[_0-9]*}}([[CTX]]->dispatchRaysIndex_{{[0-9]+}}, [[CTX]]->dispatchRaysDimensions_{{[0-9]+}},
    // HIT-NOT: metalRTGetDispatchRays
}

// MISS: void callHelper{{[_0-9]*}}(uint thread*{{[^,]*}},
// MISS-SAME: uint3 [[HELPER_INDEX:[A-Za-z0-9_]+]], uint3 [[HELPER_DIMS:[A-Za-z0-9_]+]],
[noinline]
void callHelper(inout uint value)
{
    rt::RayTracer<Schema> tracer;
    tracer.callShader<StageContext>(0, program, value);
    // MISS: _slang_invocation.dispatchRaysIndex_{{[0-9]+}} = [[HELPER_INDEX]];
    // MISS: _slang_invocation.dispatchRaysDimensions_{{[0-9]+}} = [[HELPER_DIMS]];
    // MISS: [_slang_callable_function_index](&_slang_invocation);
}

struct Miss : rt::IMissShader
{
    typealias Context = StageContext;

    // MISS: void Miss_invoke{{[_0-9]*}}(uint3 [[INVOKE_INDEX:[A-Za-z0-9_]+]], uint3 [[INVOKE_DIMS:[A-Za-z0-9_]+]], uint thread*
    static void invoke(in rt::MissInput<Context> input)
    {
        callHelper(input.payload);
        // MISS: callHelper{{[_0-9]*}}({{.*}}, [[INVOKE_INDEX]], [[INVOKE_DIMS]],
    }
    // MISS: visible]] void Miss_miss(MissInvocationContext_{{[0-9]+}} thread* [[CTX:invocation_[0-9]+]])
    // MISS: Miss_invoke{{[_0-9]*}}([[CTX]]->dispatchRaysIndex_{{[0-9]+}}, [[CTX]]->dispatchRaysDimensions_{{[0-9]+}},
    // MISS-NOT: metalRTGetDispatchRays
}
