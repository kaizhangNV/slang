//TEST:SIMPLE(filecheck=METAL): -experimental-feature -entry UIntIntersection -stage intersection -entry BoolIntersection -stage intersection -target metal -profile metallib_2_4 -whole-program -validate-ir

import slang.raytracing.portable;

struct UIntAttributes { uint bits; }
struct BoolAttributes { bool flag; }

struct HitContext<A> : rt::IHitContext
{
    typealias AS = rt::AccelerationStructure;
    typealias Payload = uint;
    typealias Record = void;
    typealias Primitive = rt::BoundingBoxPrimitive<A>;
}

struct UIntIntersection : rt::IIntersectionShader
{
    typealias Context = HitContext<UIntAttributes>;
    static void invoke(rt::IntersectionInput<Context> input)
    {
        input.reportHit(2.0, 0, UIntAttributes(0x12345678));
    }
}

struct BoolIntersection : rt::IIntersectionShader
{
    typealias Context = HitContext<BoolAttributes>;
    static void invoke(rt::IntersectionInput<Context> input)
    {
        input.reportHit(1.0, 0, BoolAttributes(true));
    }
}

// If UIntIntersection commits 0x12345678 and AnyHit ignores a later BoolIntersection hit,
// ClosestHit must still see 0x12345678. AnyHit borrows the reported attributes for its call.
// Only an accepted report writes the attribute bytes into the shared ray slot.
// METAL: __builtin_memcpy(destination, attributes, sizeof(Attributes));
// METAL: inline uint _slang_metalReportHit(
// METAL: if (anyHitIndex != 0xffffffffu && !state->opaque)
// METAL: state->candidateAttributes = attributes;
// METAL: decision = anyHitFunctions[anyHitIndex](
// METAL-NOT: _slang_commitHitAttributes(
// METAL: if (decision == ignore)
// METAL-NEXT: return ignore;
// METAL: _slang_commitHitAttributes(state->committedAttributes, attributes);

// Each callback gives ReportHit the slot address. ReportHit completes the write itself.
// METAL: intersection(bounding_box,{{.*}} UIntIntersection_intersection(
// METAL: ->committedAttributes = (uchar ray_data*){{.*}}(&rayData_{{[0-9]+}}){{.*}}->committedAttributesOffset_{{[0-9]+}};
// METAL-NOT: __builtin_memcpy
// METAL: return
// METAL: intersection(bounding_box,{{.*}} BoolIntersection_intersection(
// METAL: ->committedAttributes = (uchar ray_data*){{.*}}(&rayData_{{[0-9]+}}){{.*}}->committedAttributesOffset_{{[0-9]+}};
// METAL-NOT: __builtin_memcpy
// METAL: return
