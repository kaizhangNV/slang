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

/// Traces and native callbacks in one module share a lookup function for each instance path
/// type. The selected AS supplies its metadata at runtime, so different scenes can reuse the
/// same function. A scalar index selects a flat array entry. A multilevel path walks the trie.
struct InstanceContributionLookupCache
{
    IRFunc* getOrCreate(IRModule* module, IRType* instancePathType);

private:
    Dictionary<IRType*, IRFunc*> m_lookupFuncs;
};

} // namespace Metal
} // namespace PortableRT
} // namespace Slang
