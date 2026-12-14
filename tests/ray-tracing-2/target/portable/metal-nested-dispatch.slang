//TEST:SIMPLE(filecheck=METAL): -experimental-feature -entry RayGeneration -stage raygeneration -target metal -profile metallib_2_4 -validate-ir
//TEST:SIMPLE(filecheck=HIT): -experimental-feature -entry ClosestHit -stage closesthit -target metal -profile metallib_2_4 -validate-ir
//TEST:SIMPLE(filecheck=MISS): -experimental-feature -entry Miss -stage miss -target metal -profile metallib_2_4 -validate-ir
//TEST:SIMPLE(filecheck=CALLABLE): -experimental-feature -entry Callable -stage callable -target metal -profile metallib_2_4 -validate-ir

import slang.raytracing.portable;

// RayGeneration traces to ClosestHit, which traces a second ray. Its Miss calls Callable.
// Only Callable reads the launch index and dimensions. Compile each stage separately to
// check that every dispatch forwards both values through its invocation context.
struct CallableContext : rt::ICallableContext
{
    typealias AS = rt::AccelerationStructure;
    typealias CallableData = uint;
    typealias Record = void;
}

struct Callable : rt::ICallableShader
{
    typealias Context = CallableContext;

    // CALLABLE: void Callable_invoke{{[_0-9]*}}(uint3 [[INDEX:[A-Za-z0-9_]+]], uint3 [[DIMS:[A-Za-z0-9_]+]],
    static void invoke(in rt::CallableInput<Context> input)
    {
        input.data += input.dispatchRaysIndex.x + input.dispatchRaysDimensions.x;
        // CALLABLE: rt_CallableInput_dispatchRaysIndex_get{{[_0-9]*}}([[INDEX]]).x
        // CALLABLE-SAME: rt_CallableInput_dispatchRaysDimensions_get{{[_0-9]*}}([[DIMS]]).x
    }
    // CALLABLE: visible]] void Callable_callable(CallableInvocationContext_{{[0-9]+}} thread* [[CTX:invocation_[0-9]+]])
    // CALLABLE: Callable_invoke{{[_0-9]*}}([[CTX]]->dispatchRaysIndex_{{[0-9]+}}, [[CTX]]->dispatchRaysDimensions_{{[0-9]+}},
    // CALLABLE-NOT: metalRTGetDispatchRays
}

struct CallableSchema : rt::ITraceProgramSchema
{
    typealias AS = rt::AccelerationStructure;
    typealias HitGroups = rt::EmptyHitGroupList;
    typealias MissShaders = rt::EmptyMissShaderList;
    typealias CallableShaders = rt::CallableShaderList<Callable>;
}

rt::TraceProgramDescriptor<CallableSchema, 1> callableProgram;

struct MissContext : rt::IPayloadContext
{
    typealias AS = rt::AccelerationStructure;
    typealias Payload = uint;
    typealias Record = void;
}

struct Miss : rt::IMissShader
{
    typealias Context = MissContext;

    // MISS: void Miss_invoke{{[_0-9]*}}(uint3 [[INDEX:[A-Za-z0-9_]+]], uint3 [[DIMS:[A-Za-z0-9_]+]], uint thread*
    static void invoke(in rt::MissInput<Context> input)
    {
        rt::RayTracer<CallableSchema> tracer;
        tracer.callShader<CallableContext>(0, callableProgram, input.payload);
        // MISS: _slang_invocation.dispatchRaysIndex_{{[0-9]+}} = [[INDEX]];
        // MISS: _slang_invocation.dispatchRaysDimensions_{{[0-9]+}} = [[DIMS]];
        // MISS: [_slang_callable_function_index](&_slang_invocation);
    }
    // MISS: visible]] void Miss_miss(MissInvocationContext_{{[0-9]+}} thread* [[CTX:invocation_[0-9]+]])
    // MISS: Miss_invoke{{[_0-9]*}}([[CTX]]->dispatchRaysIndex_{{[0-9]+}}, [[CTX]]->dispatchRaysDimensions_{{[0-9]+}},
    // MISS-NOT: metalRTGetDispatchRays
}

struct InnerSchema : rt::ITraceProgramSchema
{
    typealias AS = rt::AccelerationStructure;
    typealias HitGroups = rt::EmptyHitGroupList;
    typealias MissShaders = rt::MissShaderList<Miss>;
    typealias CallableShaders = rt::EmptyCallableShaderList;
}

rt::TraceProgramDescriptor<InnerSchema, 1> innerProgram;
rt::AccelerationStructure scene;

struct HitContext : rt::IHitContext
{
    typealias AS = rt::AccelerationStructure;
    typealias Payload = uint;
    typealias Record = void;
    typealias Primitive = rt::TrianglePrimitive;
}

struct ClosestHit : rt::IClosestHitShader
{
    typealias Context = HitContext;

    // HIT: void ClosestHit_invoke{{[_0-9]*}}(uint3 [[INDEX:[A-Za-z0-9_]+]], uint3 [[DIMS:[A-Za-z0-9_]+]], uint thread*
    static void invoke(in rt::ClosestHitInput<Context> input)
    {
        rt::RayTraversalDesc ray = {};
        ray.ray.Direction = float3(0, 1, 0);
        ray.ray.TMax = 10;
        ray.instanceMask = 255;
        rt::RayTracer<InnerSchema> tracer;
        tracer.trace(ray, scene, innerProgram, input.payload);
        // HIT: _slang_invocation.dispatchRaysIndex_{{[0-9]+}} = [[INDEX]];
        // HIT: _slang_invocation.dispatchRaysDimensions_{{[0-9]+}} = [[DIMS]];
        // HIT: [_slang_miss_function_index](&_slang_invocation);
    }
    // HIT: visible]] void ClosestHit_closesthit(ClosestHitInvocationContext_{{[0-9]+}} thread* [[CTX:invocation_[0-9]+]])
    // HIT: ClosestHit_invoke{{[_0-9]*}}([[CTX]]->dispatchRaysIndex_{{[0-9]+}}, [[CTX]]->dispatchRaysDimensions_{{[0-9]+}},
    // HIT-NOT: metalRTGetDispatchRays
}

struct HitGroup : rt::IHitGroup
{
    typealias Context = HitContext;
    typealias ClosestHit = ::ClosestHit;
    typealias AnyHit = rt::NoAnyHit<Context>;
    typealias Intersection = rt::NoIntersection<Context>;
}

struct OuterSchema : rt::ITraceProgramSchema
{
    typealias AS = rt::AccelerationStructure;
    typealias HitGroups = rt::HitGroupList<HitGroup>;
    typealias MissShaders = rt::EmptyMissShaderList;
    typealias CallableShaders = rt::EmptyCallableShaderList;
}

rt::TraceProgramDescriptor<OuterSchema, 1> outerProgram;
RWStructuredBuffer<uint> output;

// Ray generation dispatches through the table. The other stages compile separately.
// METAL-NOT: visible]]
// METAL-NOT: {{(ClosestHit|Miss|Callable)_invoke}}
// METAL: kernel]] void RayGeneration(uint3 [[INDEX:dispatchIndex_[0-9]+]] {{\[\[}}thread_position_in_grid
// METAL-SAME: uint3 [[DIMS:dispatchDimensions_[0-9]+]] {{\[\[}}threads_per_grid
[shader("raygeneration")]
void RayGeneration()
{
    rt::RayTraversalDesc ray = {};
    ray.ray.Direction = float3(0, 0, 1);
    ray.ray.TMax = 10;
    ray.instanceMask = 255;
    uint payload = 1;
    rt::RayTracer<OuterSchema> tracer;
    tracer.trace(ray, scene, outerProgram, payload);
    // METAL: _slang_invocation.dispatchRaysIndex_{{[0-9]+}} = [[INDEX]];
    // METAL: _slang_invocation.dispatchRaysDimensions_{{[0-9]+}} = [[DIMS]];
    // METAL: [_slang_hit_function_index](&_slang_invocation);
    // METAL-NOT: visible]]
    // METAL-NOT: {{(ClosestHit|Miss|Callable)_invoke}}
    output[0] = payload;
}
