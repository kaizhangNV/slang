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

// Both callbacks use the same slot. If UIntIntersection commits 0x12345678 and a later
// BoolIntersection candidate is rejected, the bool callback must leave those uint bytes intact.
// ReportHit initializes the local on acceptance, so neither callback needs to zero it first.
// METAL: intersection(bounding_box,{{.*}} UIntIntersection_intersection(
// METAL: uchar ray_data* [[UINT_ADDRESS:_S[0-9]+]] = {{.*}}->committedAttributesOffset_{{[0-9]+}};
// METAL-NOT: ->bits_{{[0-9]+}} =
// METAL: ->committedAttributes = (void thread*)((ulong)(&[[UINT_LOCAL:_S[0-9]+]]));
// METAL-NOT: __builtin_memcpy([[UINT_ADDRESS]]
// METAL: *&rayData_{{[0-9]+}} =
// METAL-NOT: __builtin_memcpy([[UINT_ADDRESS]]
// METAL: if(({{.*}})->accepted)
// METAL-NEXT: {
// METAL: __builtin_memcpy([[UINT_ADDRESS]], &[[UINT_LOCAL]], sizeof(UIntAttributes_{{[0-9]+}}));
// METAL: }
// METAL-NOT: __builtin_memcpy([[UINT_ADDRESS]]
// METAL: return
// METAL: intersection(bounding_box,{{.*}} BoolIntersection_intersection(
// METAL: uchar ray_data* [[BOOL_ADDRESS:_S[0-9]+]] = {{.*}}->committedAttributesOffset_{{[0-9]+}};
// METAL-NOT: ->flag_{{[0-9]+}} =
// METAL: ->committedAttributes = (void thread*)((ulong)(&[[BOOL_LOCAL:_S[0-9]+]]));
// METAL-NOT: __builtin_memcpy([[BOOL_ADDRESS]]
// METAL: *&rayData_{{[0-9]+}} =
// METAL-NOT: __builtin_memcpy([[BOOL_ADDRESS]]
// METAL: if(({{.*}})->accepted)
// METAL-NEXT: {
// METAL: __builtin_memcpy([[BOOL_ADDRESS]], &[[BOOL_LOCAL]], sizeof(BoolAttributes_{{[0-9]+}}));
// METAL: }
// METAL-NOT: __builtin_memcpy([[BOOL_ADDRESS]]
// METAL: return
