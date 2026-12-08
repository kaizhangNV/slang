//DIAGNOSTIC_TEST:SIMPLE(diag=CHECK): -experimental-feature -no-codegen

import slang.raytracing.portable;

[raypayload]
struct InvalidPayload
{
    float missingAccess;
//CHECK:  ^^^^^^^^^^^^^ ray payload field missing access qualifiers
//CHECK:  ^^^^^^^^^^^^^ field 'missingAccess' in ray payload struct must have either 'read' OR 'write' access qualifiers
}

struct PayloadContext : rt::IPayloadContext
{
    typealias AS = rt::AccelerationStructure;
    typealias Payload = InvalidPayload;
    typealias Record = void;
}
