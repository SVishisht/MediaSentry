// Error model: one exception type carrying a category that maps to a documented exit code.
// Library code throws mediasentry::Error; the CLI catches it at the boundary (apps/mediasentry).
#pragma once

#include <stdexcept>
#include <string>

namespace mediasentry {

enum class ErrorCategory {
  Usage,        // bad command line or config             -> exit 2
  Input,        // unreadable / invalid / unsupported media -> exit 3
  Model,        // malformed or incompatible model file   -> exit 4
  Output,       // cannot write report / output file      -> exit 5
  Internal,     // unexpected internal failure            -> exit 1
  Interrupted,  // cancelled by SIGINT                    -> exit 130
};

class Error : public std::runtime_error {
 public:
  Error(ErrorCategory category, const std::string& message)
      : std::runtime_error(message), category_(category) {}
  ErrorCategory category() const noexcept { return category_; }

 private:
  ErrorCategory category_;
};

// Documented process exit code for an error category.
int exit_code_for(ErrorCategory category) noexcept;
// Short lowercase name ("usage", "input", ...), used as a prefix on stderr.
const char* category_name(ErrorCategory category) noexcept;

constexpr int kExitSuccess = 0;
constexpr int kExitInternal = 1;
constexpr int kExitUsage = 2;
constexpr int kExitInput = 3;
constexpr int kExitModel = 4;
constexpr int kExitOutput = 5;
constexpr int kExitInterrupted = 130;

}  // namespace mediasentry
