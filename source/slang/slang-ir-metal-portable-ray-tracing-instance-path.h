#pragma once

#include "slang-ir.h"

namespace Slang
{
namespace PortableRT
{
namespace Metal
{

enum class InstancePathOperation
{
    Count,
    Element,
    Empty,
};

/// Creates an intrinsic helper for the canonical Metal array-view type. Consumers may retain
/// the helper locally; this is the single mapping from path operations to their native spelling.
IRFunc* createInstancePathOperation(IRModule* module, InstancePathOperation operation);

/// Generates a function that reads the hit-record contribution from the selected AS's metadata.
/// A scalar instance index selects a flat array entry. A multilevel path walks the metadata trie.
IRFunc* createInstanceContributionLookupFunc(IRModule* module, IRType* instancePathType);

} // namespace Metal
} // namespace PortableRT
} // namespace Slang
