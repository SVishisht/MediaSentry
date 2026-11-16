#include "mediasentry/core/error.hpp"

namespace mediasentry {

int exit_code_for(ErrorCategory category) noexcept {
  switch (category) {
    case ErrorCategory::Usage: return kExitUsage;
    case ErrorCategory::Input: return kExitInput;
    case ErrorCategory::Model: return kExitModel;
    case ErrorCategory::Output: return kExitOutput;
    case ErrorCategory::Interrupted: return kExitInterrupted;
    case ErrorCategory::Internal: break;
  }
  return kExitInternal;
}

const char* category_name(ErrorCategory category) noexcept {
  switch (category) {
    case ErrorCategory::Usage: return "usage";
    case ErrorCategory::Input: return "input";
    case ErrorCategory::Model: return "model";
    case ErrorCategory::Output: return "output";
    case ErrorCategory::Interrupted: return "interrupted";
    case ErrorCategory::Internal: break;
  }
  return "internal";
}

}  // namespace mediasentry
