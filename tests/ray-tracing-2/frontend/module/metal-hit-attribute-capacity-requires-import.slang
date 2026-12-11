//DIAGNOSTIC_TEST:SIMPLE(diag=CHECK): -experimental-feature -no-codegen -warnings-as-errors 31000

// This file deliberately omits the portable RT import.
[__MetalHitAttributeCapacity(64)]
/*CHECK:
 ^^^^^^^^^^^^^^^^^^^^^^^^^^^ unknown attribute
 ^^^^^^^^^^^^^^^^^^^^^^^^^^^ unknown attribute '__MetalHitAttributeCapacity'
*/
struct UnrelatedType {}
