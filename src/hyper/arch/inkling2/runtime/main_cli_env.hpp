// src/hyper/arch/inkling2/runtime/main_cli_env.hpp - the host parser's environment-flag helper.
//
// A few engine knobs are read once from the environment when their unit loads.  A command-line flag
// for one of those is the same knob written in a different place: the parser checks the value and puts
// it in the variable the unit already reads, before the engine is created.  This file is main.cpp's
// own support code; it carries no arch knowledge, only a count and a name.
#pragma once

#include <cerrno>
#include <cstdlib>
#include <string>

namespace strata::hostcli {

/// One flag's value as a count: decimal digits only, 0 or more.  The unit owns its own clamp, so no
/// upper bound is chosen here.  Returns false and fills `why` when the text is empty, negative or not
/// a number; the caller prints it with the flag and the value.
inline bool parse_count(const char* text, std::string* why) {
    if (text == nullptr || *text == '\0') {
        if (why) *why = "the value is empty, a count 0 or more is needed";
        return false;
    }
    if (*text == '-') {
        if (why) *why = "the value is negative, a count 0 or more is needed";
        return false;
    }
    for (const char* p = text; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            if (why) *why = "not a number, a count 0 or more is needed";
            return false;
        }
    }
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0') {
        if (why) *why = "not a number, a count 0 or more is needed";
        return false;
    }
    return true;
}

/// Put a flag's count in `key`, the way the shell would, and say whether it parsed.  Returns 0 on
/// success and 2 on a refused value or a refused environment write, the parser's usage-error code.
/// `error` receives the full sentence on failure so the caller (and a test) can name the flag.
inline int apply_count_env(const char* flag, const char* text, const char* key, std::string* error) {
    std::string why;
    if (!parse_count(text, &why)) {
        if (error) *error = std::string(flag) + " " + (text ? text : "") + ": " + why;
        return 2;
    }
#if defined(_WIN32)
    const int rc = _putenv_s(key, text);
#else
    const int rc = setenv(key, text, 1);
#endif
    if (rc != 0) {
        if (error) *error = std::string(flag) + ": the environment refused " + key;
        return 2;
    }
    return 0;
}

/// Put a flag's text in `key`, the way the shell would, after checking it is one of `allowed` (a null-terminated
/// list).  Returns 0 on success and 2 on a refused value, the parser's usage-error code.
inline int apply_text_env(const char* flag, const char* text, const char* key, const char* const* allowed,
                          std::string* error) {
    const std::string v = text != nullptr ? text : "";
    bool ok = false;
    std::string names;
    for (int i = 0; allowed != nullptr && allowed[i] != nullptr; ++i) {
        if (v == allowed[i]) ok = true;
        if (!names.empty()) names += ", ";
        names += allowed[i];
    }
    if (!ok) {
        if (error) *error = std::string(flag) + " " + v + ": one of " + names + " is needed";
        return 2;
    }
#if defined(_WIN32)
    const int rc = _putenv_s(key, v.c_str());
#else
    const int rc = setenv(key, v.c_str(), 1);
#endif
    if (rc != 0) {
        if (error) *error = std::string(flag) + ": the environment refused " + key;
        return 2;
    }
    return 0;
}

}  // namespace strata::hostcli
