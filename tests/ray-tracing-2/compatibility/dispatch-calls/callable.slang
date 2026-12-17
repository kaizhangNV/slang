//TEST:SIMPLE: -experimental-feature -entry StructuralClosestHit -stage closesthit -no-codegen

// A structural stage can call a helper that uses the native CallShader function.
// The helper is an ordinary function; it does not declare a native callable shader.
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

struct StructuralClosestHit : rt::IClosestHitShader
{
    typealias Context = HitContext;
    static void invoke(rt::ClosestHitInput<HitContext> input)
    {
        dispatchCallable(input.payload);
    }
}

void dispatchCallable(inout Payload payload)
{
    CallShader(0, payload);
}
