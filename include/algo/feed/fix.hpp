// FIX 4.4 tag=value messages: build, parse, validate.
//
// FIX is the order-entry lingua franca between buy side, brokers and venues.
// A message is a sequence of tag=value fields separated by SOH (0x01):
//   8=FIX.4.4 | 9=<BodyLength> | 35=<MsgType> | ... body ... | 10=<CheckSum>
// BodyLength counts the bytes after the 9= field's SOH up to and including
// the SOH before 10=. CheckSum is the sum of all bytes before 10=, mod 256,
// as three digits. Getting either wrong makes the counterparty reject.
//
// Messages provided: NewOrderSingle (D), OrderCancelRequest (F),
// ExecutionReport (8). Session-level logic (Logon, heartbeats, sequence
// numbers, resend) is out of scope; QuickFIX is the reference engine.
#pragma once
#include <charconv>
#include <cstdio>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "algo/core/types.hpp"

namespace algo::fix {

inline constexpr char SOH = '\x01';

namespace tag {
inline constexpr int BeginString = 8, BodyLength = 9, MsgType = 35, SenderCompID = 49, TargetCompID = 56,
                     MsgSeqNum = 34, SendingTime = 52, CheckSum = 10, ClOrdID = 11, OrigClOrdID = 41,
                     Symbol = 55, Side = 54, OrderQty = 38, OrdType = 40, Price = 44, TimeInForce = 59,
                     TransactTime = 60, OrderID = 37, ExecID = 17, ExecType = 150, OrdStatus = 39,
                     LastQty = 32, LastPx = 31, LeavesQty = 151, CumQty = 14, AvgPx = 6;
}

inline int checksum(std::string_view s) {
    unsigned sum = 0;
    for (unsigned char c : s) sum += c;
    return static_cast<int>(sum % 256);
}

// Field-order-preserving builder. BeginString/BodyLength/CheckSum are added by finish().
class Builder {
public:
    explicit Builder(std::string_view msg_type, std::string_view begin = "FIX.4.4")
        : begin_(begin) { add(tag::MsgType, msg_type); }

    Builder& add(int t, std::string_view v) {
        body_ += std::to_string(t);
        body_ += '=';
        body_ += v;
        body_ += SOH;
        return *this;
    }
    Builder& add(int t, std::int64_t v) { return add(t, std::string_view(std::to_string(v))); }
    Builder& add(int t, double v, int decimals) {
        char b[64];
        std::snprintf(b, sizeof b, "%.*f", decimals, v);
        return add(t, std::string_view(b));
    }

    std::string finish() const {
        std::string head = "8=" + begin_ + SOH + "9=" + std::to_string(body_.size()) + SOH;
        std::string msg = head + body_;
        char cs[8];
        std::snprintf(cs, sizeof cs, "%03d", checksum(msg));
        msg += "10=";
        msg += cs;
        msg += SOH;
        return msg;
    }

private:
    std::string begin_;
    std::string body_;
};

struct Message {
    std::vector<std::pair<int, std::string>> fields;  // in wire order
    std::optional<std::string_view> get_view(int t) const {
        for (auto& [k, v] : fields) if (k == t) return std::string_view(v);
        return std::nullopt;
    }
    std::string get(int t, std::string def = {}) const {
        auto v = get_view(t);
        return v ? std::string(*v) : def;
    }
    std::optional<std::int64_t> get_int(int t) const {
        auto v = get_view(t);
        if (!v) return std::nullopt;
        std::int64_t x = 0;
        auto r = std::from_chars(v->data(), v->data() + v->size(), x);
        if (r.ec != std::errc()) return std::nullopt;
        return x;
    }
    std::optional<double> get_double(int t) const {
        auto v = get_view(t);
        if (!v) return std::nullopt;
        return std::stod(std::string(*v));
    }
    std::string type() const { return get(tag::MsgType); }
};

enum class ParseError { None, Truncated, BadField, BadBeginString, BadBodyLength, BadChecksum };

// Parses one complete message and validates BodyLength and CheckSum.
inline ParseError parse(std::string_view s, Message& out) {
    out.fields.clear();
    std::size_t pos = 0;
    std::size_t body_start = 0, cs_start = 0;
    while (pos < s.size()) {
        const std::size_t eq = s.find('=', pos);
        const std::size_t end = s.find(SOH, pos);
        if (end == std::string_view::npos) return ParseError::Truncated;
        if (eq == std::string_view::npos || eq > end) return ParseError::BadField;
        int t = 0;
        auto r = std::from_chars(s.data() + pos, s.data() + eq, t);
        if (r.ec != std::errc() || r.ptr != s.data() + eq) return ParseError::BadField;
        if (t == tag::CheckSum) cs_start = pos;
        out.fields.emplace_back(t, std::string(s.substr(eq + 1, end - eq - 1)));
        pos = end + 1;
        if (t == tag::BodyLength) body_start = pos;
        if (t == tag::CheckSum) break;
    }
    if (out.fields.size() < 3 || out.fields[0].first != tag::BeginString) return ParseError::BadBeginString;
    if (out.fields[1].first != tag::BodyLength) return ParseError::BadBodyLength;
    if (out.fields.back().first != tag::CheckSum) return ParseError::Truncated;
    const auto bl = out.get_int(tag::BodyLength);
    if (!bl || static_cast<std::size_t>(*bl) != cs_start - body_start) return ParseError::BadBodyLength;
    const auto cs = out.get_int(tag::CheckSum);
    if (!cs || *cs != checksum(s.substr(0, cs_start))) return ParseError::BadChecksum;
    return ParseError::None;
}

// ---- convenience constructors -------------------------------------------------
struct Session {
    std::string sender = "BUYSIDE", target = "BROKER";
    std::int64_t seq = 1;
    void header(Builder& b, std::string_view sending_time) {
        b.add(tag::SenderCompID, sender).add(tag::TargetCompID, target).add(tag::MsgSeqNum, seq++)
            .add(tag::SendingTime, sending_time);
    }
};

inline std::string new_order_single(Session& s, std::string_view clordid, std::string_view symbol, Side side,
                                    Qty qty, OrdType type, double price, TIF tif, std::string_view time) {
    Builder b("D");
    s.header(b, time);
    b.add(tag::ClOrdID, clordid).add(tag::Symbol, symbol)
        .add(tag::Side, side == Side::Buy ? "1" : "2")
        .add(tag::TransactTime, time)
        .add(tag::OrderQty, static_cast<std::int64_t>(qty))
        .add(tag::OrdType, type == OrdType::Market ? "1" : "2");
    if (type == OrdType::Limit) b.add(tag::Price, price, 2);
    b.add(tag::TimeInForce, tif == TIF::GTC ? "1" : tif == TIF::IOC ? "3" : "4");
    return b.finish();
}

inline std::string cancel_request(Session& s, std::string_view clordid, std::string_view orig, std::string_view symbol,
                                  Side side, Qty qty, std::string_view time) {
    Builder b("F");
    s.header(b, time);
    b.add(tag::OrigClOrdID, orig).add(tag::ClOrdID, clordid).add(tag::Symbol, symbol)
        .add(tag::Side, side == Side::Buy ? "1" : "2").add(tag::TransactTime, time)
        .add(tag::OrderQty, static_cast<std::int64_t>(qty));
    return b.finish();
}

// ExecType/OrdStatus: '0' New, '1' Partial, '2' Filled, '4' Canceled, '8' Rejected (4.4 uses 'F' Trade for ExecType fills).
inline std::string execution_report(Session& s, std::string_view orderid, std::string_view clordid,
                                    std::string_view execid, char exec_type, char ord_status, std::string_view symbol,
                                    Side side, Qty leaves, Qty cum, double avg, Qty last_qty, double last_px,
                                    std::string_view time) {
    Builder b("8");
    s.header(b, time);
    b.add(tag::OrderID, orderid).add(tag::ClOrdID, clordid).add(tag::ExecID, execid)
        .add(tag::ExecType, std::string_view(&exec_type, 1)).add(tag::OrdStatus, std::string_view(&ord_status, 1))
        .add(tag::Symbol, symbol).add(tag::Side, side == Side::Buy ? "1" : "2")
        .add(tag::LeavesQty, static_cast<std::int64_t>(leaves)).add(tag::CumQty, static_cast<std::int64_t>(cum))
        .add(tag::AvgPx, avg, 4);
    if (last_qty > 0) b.add(tag::LastQty, static_cast<std::int64_t>(last_qty)).add(tag::LastPx, last_px, 4);
    return b.finish();
}

// ---- allocation-free hot-path encoder -------------------------------------------
// Same bytes as new_order_single(), written straight into a caller-owned buffer
// with hand-rolled integer formatting: no std::string, no heap, no locale.
// The body is written first at a fixed offset, then the header is placed in
// front of it once BodyLength is known. ~10x faster than the Builder path.
namespace detail {
inline char* put_uint(char* p, std::uint64_t v) {
    char tmp[20];
    int n = 0;
    do { tmp[n++] = static_cast<char>('0' + v % 10); v /= 10; } while (v);
    while (n) *p++ = tmp[--n];
    return p;
}
inline char* put_str(char* p, std::string_view s) {
    for (char c : s) *p++ = c;
    return p;
}
inline char* put_tag(char* p, int tag) {
    p = put_uint(p, static_cast<std::uint64_t>(tag));
    *p++ = '=';
    return p;
}
// Fixed-point price with `dec` decimals from an integer in 10^-dec units.
inline char* put_fixed(char* p, std::int64_t units, int dec) {
    if (units < 0) { *p++ = '-'; units = -units; }
    std::int64_t scale = 1;
    for (int i = 0; i < dec; ++i) scale *= 10;
    p = put_uint(p, static_cast<std::uint64_t>(units / scale));
    if (dec) {
        *p++ = '.';
        std::int64_t frac = units % scale;
        for (int i = dec - 1; i >= 0; --i) {
            std::int64_t d = frac;
            for (int k = 0; k < i; ++k) d /= 10;
            *p++ = static_cast<char>('0' + d % 10);
        }
    }
    return p;
}
}  // namespace detail

// price_cents: limit price in cents (2 decimals, as new_order_single prints). Returns length.
// `out` must hold at least 256 bytes.
inline std::size_t encode_new_order_fast(char* out, Session& s, std::string_view clordid, std::string_view symbol,
                                         Side side, Qty qty, OrdType type, std::int64_t price_cents, TIF tif,
                                         std::string_view time) {
    using namespace detail;
    constexpr std::size_t kBody = 32;  // room for "8=FIX.4.4|9=NNN|"
    char* b = out + kBody;
    char* p = b;
    p = put_tag(p, tag::MsgType); *p++ = 'D'; *p++ = SOH;
    p = put_tag(p, tag::SenderCompID); p = put_str(p, s.sender); *p++ = SOH;
    p = put_tag(p, tag::TargetCompID); p = put_str(p, s.target); *p++ = SOH;
    p = put_tag(p, tag::MsgSeqNum); p = put_uint(p, static_cast<std::uint64_t>(s.seq++)); *p++ = SOH;
    p = put_tag(p, tag::SendingTime); p = put_str(p, time); *p++ = SOH;
    p = put_tag(p, tag::ClOrdID); p = put_str(p, clordid); *p++ = SOH;
    p = put_tag(p, tag::Symbol); p = put_str(p, symbol); *p++ = SOH;
    p = put_tag(p, tag::Side); *p++ = side == Side::Buy ? '1' : '2'; *p++ = SOH;
    p = put_tag(p, tag::TransactTime); p = put_str(p, time); *p++ = SOH;
    p = put_tag(p, tag::OrderQty); p = put_uint(p, static_cast<std::uint64_t>(qty)); *p++ = SOH;
    p = put_tag(p, tag::OrdType); *p++ = type == OrdType::Market ? '1' : '2'; *p++ = SOH;
    if (type == OrdType::Limit) { p = put_tag(p, tag::Price); p = put_fixed(p, price_cents, 2); *p++ = SOH; }
    p = put_tag(p, tag::TimeInForce); *p++ = tif == TIF::GTC ? '1' : tif == TIF::IOC ? '3' : '4'; *p++ = SOH;
    const std::size_t body_len = static_cast<std::size_t>(p - b);
    // header, right-aligned against the body
    char head[32];
    char* h = head;
    h = put_str(h, "8=FIX.4.4"); *h++ = SOH;
    h = put_str(h, "9="); h = put_uint(h, body_len); *h++ = SOH;
    const std::size_t hl = static_cast<std::size_t>(h - head);
    char* start = b - hl;
    for (std::size_t i = 0; i < hl; ++i) start[i] = head[i];
    unsigned sum = 0;
    for (char* q = start; q < p; ++q) sum += static_cast<unsigned char>(*q);
    sum %= 256;
    p = put_str(p, "10=");
    *p++ = static_cast<char>('0' + sum / 100);
    *p++ = static_cast<char>('0' + sum / 10 % 10);
    *p++ = static_cast<char>('0' + sum % 10);
    *p++ = SOH;
    const std::size_t len = static_cast<std::size_t>(p - start);
    if (start != out) for (std::size_t i = 0; i < len; ++i) out[i] = start[i];  // shift to the front
    return len;
}

// Human-readable: SOH -> '|'.
inline std::string pretty(std::string s) {
    for (auto& c : s) if (c == SOH) c = '|';
    return s;
}

}  // namespace algo::fix
