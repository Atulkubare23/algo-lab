// Load daily OHLCV bars from CSV so the backtester runs on real data.
//
// Expected header (case-insensitive, any column order, extra columns ignored):
//   Date,Open,High,Low,Close[,Adj Close][,Volume]
// If "Adj Close" is present, O/H/L are scaled by AdjClose/Close so splits and
// dividends do not show up as fake gaps. Rows must be in ascending date order.
#pragma once
#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "algo/sim/processes.hpp"

namespace algo::bt {

inline std::vector<sim::Bar> load_csv(const std::string& path, std::vector<std::string>* dates = nullptr) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::string line;
    std::getline(f, line);
    auto lower = [](std::string s) {
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
        s.erase(std::remove_if(s.begin(), s.end(), [](unsigned char c) { return c == '\r' || c == '"'; }), s.end());
        return s;
    };
    std::vector<std::string> cols;
    {
        std::stringstream ss(line);
        std::string c;
        while (std::getline(ss, c, ',')) cols.push_back(lower(c));
    }
    auto idx = [&](const std::string& n) {
        auto it = std::find(cols.begin(), cols.end(), n);
        return it == cols.end() ? -1 : static_cast<int>(it - cols.begin());
    };
    const int iD = idx("date"), iO = idx("open"), iH = idx("high"), iL = idx("low"), iC = idx("close"),
              iA = idx("adj close"), iV = idx("volume");
    if (iO < 0 || iH < 0 || iL < 0 || iC < 0) throw std::runtime_error("csv needs Open,High,Low,Close columns");
    std::vector<sim::Bar> out;
    std::int64_t t = 0;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::vector<std::string> v;
        std::stringstream ss(line);
        std::string c;
        while (std::getline(ss, c, ',')) v.push_back(c);
        auto num = [&](int i) { return i >= 0 && i < static_cast<int>(v.size()) ? std::stod(v[i]) : 0.0; };
        try {
            sim::Bar b;
            b.t = t++;
            b.open = num(iO); b.high = num(iH); b.low = num(iL); b.close = num(iC);
            b.volume = iV >= 0 ? num(iV) : 0.0;
            if (iA >= 0 && b.close > 0) {
                const double k = num(iA) / b.close;
                b.open *= k; b.high *= k; b.low *= k; b.close *= k;
            }
            if (b.close <= 0) continue;  // skip null rows
            out.push_back(b);
            if (dates && iD >= 0) dates->push_back(v[iD]);
        } catch (const std::exception&) {
            continue;  // "null" or malformed rows
        }
    }
    return out;
}

}  // namespace algo::bt
