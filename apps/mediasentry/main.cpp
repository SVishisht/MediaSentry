// MediaSentry CLI entry point (skeleton; subcommands are added later).
#include <cstdio>
#include <string>

#include "mediasentry/core/error.hpp"
#include "mediasentry/core/version.hpp"

int main(int argc, char** argv) {
  using namespace mediasentry;
  if (argc >= 2 && std::string(argv[1]) == "version") {
    std::printf("%s %s (commit %s)\n", kToolName, kToolVersion, git_commit().c_str());
    return kExitSuccess;
  }
  std::fprintf(stderr, "usage: mediasentry version\n");
  return kExitUsage;
}
