// Compile against the selected fastp source and keep references to its
// formatter symbols in the linked executable. No Read object is constructed.
#include <cstddef>
#include <string>
#include <type_traits>

#ifndef FASTP_READ_SOURCE
#error "Pass an explicitly bound read.cpp via FASTP_READ_SOURCE"
#endif
#if !defined(FASTP_APPEND_PATCHED) || (FASTP_APPEND_PATCHED != 0 && FASTP_APPEND_PATCHED != 1)
#error "Pass 0 for original or 1 for patched"
#endif
#include FASTP_READ_SOURCE

using Format = std::string (Read::*)();
static_assert(std::is_same<decltype(&Read::toString), Format>::value,
              "Unexpected Read::toString signature");
static Format volatile format_method = &Read::toString;

#if FASTP_APPEND_PATCHED
using Append = void (Read::*)(std::string*);
using Size = std::size_t;
using Length = Size (*)(Size, Size, Size, Size, Size);
static_assert(std::is_same<decltype(&Read::appendToString), Append>::value,
              "Unexpected Read::appendToString signature");
static_assert(std::is_same<decltype(&readAppendLength), Length>::value,
              "Unexpected readAppendLength signature");
static Append volatile append_method = &Read::appendToString;
static Length volatile length_function = &readAppendLength;
#endif

int main() {
    if (format_method == nullptr) return 1;
#if FASTP_APPEND_PATCHED
    if (append_method == nullptr || length_function == nullptr) return 1;
#endif
    return 0;
}
