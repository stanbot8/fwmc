#ifndef FWMC_TEST_HARNESS_H_
#define FWMC_TEST_HARNESS_H_

// Shared test infrastructure for FWMC unit tests.
// Each test file includes this header, defines TEST() functions,
// and calls RUN_TESTS() from main().

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <limits>
#include <string>
#include <vector>
#ifdef _WIN32
#include <direct.h>
#endif

#include "diagnostics/log.h"

namespace fwmc {}
using namespace fwmc;
using namespace mechabrain;

// CHECK: like assert() but never compiled out.  Throws so the harness
// can catch and report which test failed.
#define CHECK(expr) \
  do { if (!(expr)) throw std::runtime_error( \
    std::string(__FILE__) + ":" + std::to_string(__LINE__) + \
    ": CHECK failed: " #expr); } while(0)

struct TestEntry { const char* name; void (*fn)(); };
inline std::vector<TestEntry>& GetTests() {
  static std::vector<TestEntry> tests;
  return tests;
}

#define TEST(name) \
  static void test_##name(); \
  struct Register_##name { \
    Register_##name() { GetTests().push_back({#name, test_##name}); } \
  } reg_##name; \
  static void test_##name()

// Helper: write binary data to a temp file and return the path
inline std::string WriteTempFile(const char* name, const void* data, size_t size) {
  std::string path = std::string("test_tmp_") + name;
  FILE* f = fopen(path.c_str(), "wb");
  CHECK(f);
  fwrite(data, 1, size, f);
  fclose(f);
  return path;
}

inline int RunAllTests() {
  // Suppress log output during tests
#ifdef _WIN32
  SetLogSink(fopen("NUL", "w"));
#else
  SetLogSink(fopen("/dev/null", "w"));
#endif

  int passed = 0, failed = 0;
  for (auto& t : GetTests()) {
    const auto start = std::chrono::steady_clock::now();
    try {
      t.fn();
      printf("  PASS  %s  (%.0f ms)\n", t.name,
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
      passed++;
    } catch (const std::exception& e) {
      printf("  FAIL  %s  (%s)\n", t.name, e.what());
      failed++;
    } catch (...) {
      printf("  FAIL  %s  (unknown exception)\n", t.name);
      failed++;
    }
  }
  printf("\n%d passed, %d failed\n", passed, failed);
  return failed > 0 ? 1 : 0;
}

#endif  // FWMC_TEST_HARNESS_H_
