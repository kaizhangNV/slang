#pragma once

#include "slang.h"

namespace Slang
{
class DiagnosticSink;
struct IRModule;
enum class CodeGenTarget;

/// Verify that Metal has replaced every live TraceProgramDescriptor with its SBT argument
/// buffer. On native SBT targets, erase the descriptor only after checking its remaining uses.
SlangResult cleanupTraceProgramDescriptorType(
    IRModule* module,
    CodeGenTarget target,
    DiagnosticSink* sink);
} // namespace Slang
