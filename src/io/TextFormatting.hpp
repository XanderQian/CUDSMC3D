#pragma once

#if __has_include(<format>)
#include <format>
namespace dsmc::fmt {
using std::format;
}
#else
// GCC 12 libstdc++ lacks <format>. Only sequential fields and the two
// zero-padded step widths used by the writers are needed here.
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace dsmc::fmt {
template <class... Args> std::string format(std::string_view pattern, const Args&... args) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    auto field = [&](const auto& value) {
        const auto pos = pattern.find('{');
        if (pos == pattern.npos) throw std::invalid_argument("missing format field");
        out << pattern.substr(0, pos);
        pattern.remove_prefix(pos);
        if (pattern.starts_with("{}")) {
            pattern.remove_prefix(2);
        } else if (pattern.starts_with("{:06d}") || pattern.starts_with("{:07d}")) {
            out << std::setfill('0') << std::setw(pattern[3] - '0');
            pattern.remove_prefix(6);
        } else {
            throw std::invalid_argument("unsupported format field");
        }
        out << value;
    };
    (field(args), ...);
    if (pattern.find('{') != pattern.npos) throw std::invalid_argument("missing format argument");
    out << pattern;
    return out.str();
}
} // namespace dsmc::fmt
#endif
