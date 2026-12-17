//DIAGNOSTIC_TEST:SIMPLE(diag=CHECK): -experimental-feature -no-codegen

import slang.raytracing.portable;

struct Payload
{
    uint value;
}

struct HitContext : rt::IHitContext
{
    typealias AS = rt::AccelerationStructure;
    typealias Payload = ::Payload;
    typealias Primitive = rt::TrianglePrimitive;
    typealias Record = void;
}

// Triangle intersection is supplied by the target. Adding a source intersection stage would
// compete with that built-in primitive contract and must therefore fail at conformance checking.
struct InvalidTriangleIntersection : rt::IIntersectionShader
//CHECK:                                 ^^^^^^^^^^^^^^^^^^^ type argument doesn't conform to interface
//CHECK:                                 ^^^^^^^^^^^^^^^^^^^ type argument 'InvalidTriangleIntersection' does not conform to the required interface 'rt.IIntersectionShader'
{
    typealias Context = HitContext;

    static void invoke(rt::IntersectionInput<HitContext> input) {}
}
