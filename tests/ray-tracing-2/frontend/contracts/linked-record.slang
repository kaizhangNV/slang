//TEST:COMPILE: -experimental-feature tests/ray-tracing-2/frontend/contracts/linked-record.slang -o tests/ray-tracing-2/frontend/contracts/linked-record.slang-module
//TEST:COMPILE: tests/ray-tracing-2/frontend/contracts/linked-record-provider.slang -o tests/ray-tracing-2/frontend/contracts/linked-record-plain.slang-module
//TEST:COMPILE: -DBUFFER_RECORD tests/ray-tracing-2/frontend/contracts/linked-record-provider.slang -o tests/ray-tracing-2/frontend/contracts/linked-record-buffer.slang-module
//TEST:SIMPLE_EX(filecheck=PLAIN): -experimental-feature tests/ray-tracing-2/frontend/contracts/linked-record.slang-module -entry Miss -stage miss -r tests/ray-tracing-2/frontend/contracts/linked-record-plain.slang-module -target hlsl -validate-ir
//DIAGNOSTIC_TEST:SIMPLE_EX(filecheck=BUFFER): -experimental-feature tests/ray-tracing-2/frontend/contracts/linked-record.slang-module -entry Miss -stage miss -r tests/ray-tracing-2/frontend/contracts/linked-record-buffer.slang-module -target hlsl

import slang.raytracing.portable;

// Both links use this same stage module. Only the provider knows the record's definition.
extern struct LinkedRecord;

struct TraceContext : rt::ITraceContext
{
    typealias AccelerationStructure = rt::AccelerationStructure;
    typealias Motion = rt::NoMotion;
}

struct MissContext : rt::IPayloadContext
{
    typealias TraceContext = ::TraceContext;
    typealias Payload = uint;
    typealias Record = LinkedRecord;
}

struct Miss : rt::IMissShader
{
    typealias Context = MissContext;
    static void invoke(rt::MissInput<Context> input) { input.payload = 1; }
}

// PLAIN: result code = 0
// PLAIN: [shader("miss")]void Miss_miss(
// BUFFER: portable ray-tracing Record cannot be a ConstantBuffer
