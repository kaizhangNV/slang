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
// METAL: _slang_commitHitAttributes(&state->rayData->committedAttributes[0], attributes);
// METAL-NEXT: state->rayData->header.customHitKind = hitKind;

// Both callbacks pass the entire ray data by address, even with different attribute types.
// METAL: [[RAY:PortableRTRayData_[0-9]+]] ray_data* rayData;
// METAL: intersection(bounding_box,{{.*}} UIntIntersection_intersection(
// METAL-SAME: ray_data [[RAY]]& [[FIRST:rayData_[0-9]+]]
// METAL: ->rayData = &[[FIRST]];
// METAL-NOT: __builtin_memcpy
// METAL: return
// METAL: intersection(bounding_box,{{.*}} BoolIntersection_intersection(
// METAL-SAME: ray_data [[RAY]]& [[SECOND:rayData_[0-9]+]]
// METAL: ->rayData = &[[SECOND]];
// METAL-NOT: __builtin_memcpy
// METAL: return
