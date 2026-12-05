// Nasdaq TotalView-ITCH 5.0: binary market-data encoder, decoder and book builder.
//
// ITCH is the order-by-order (L3) feed: every add, execution, cancel, delete
// and replace on the venue is a fixed-length, big-endian binary message, so a
// client can rebuild the full book. Layouts follow the Nasdaq TotalView-ITCH
// 5.0 specification. Every message starts with the same 11-byte header:
//   0  Message Type    1  char
//   1  Stock Locate    2  uint16
//   3  Tracking Number 2  uint16
//   5  Timestamp       6  uint48, nanoseconds since midnight
// Prices are uint32 with 4 implied decimals (Price(4)).
//
// Implemented messages (type, length):
//   S System Event 12        R Stock Directory 39
//   A Add Order 36           F Add Order w/ MPID 40
//   E Order Executed 31      C Order Executed w/ Price 36
//   X Order Cancel 23        D Order Delete 19
//   U Order Replace 35       P Trade (non-cross) 44
// Other types are skipped by length. Files from Nasdaq's archive frame each
// message with a 2-byte big-endian length prefix; so does this encoder.
#pragma once
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "algo/book/order_book.hpp"

namespace algo::itch {

// ---------------------------------------------------------------- byte order
inline std::uint16_t rd16(const std::uint8_t* p) { return std::uint16_t((p[0] << 8) | p[1]); }
inline std::uint32_t rd32(const std::uint8_t* p) {
    return (std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) | (std::uint32_t(p[2]) << 8) | p[3];
}
inline std::uint64_t rd48(const std::uint8_t* p) {
    std::uint64_t v = 0;
    for (int i = 0; i < 6; ++i) v = (v << 8) | p[i];
    return v;
}
inline std::uint64_t rd64(const std::uint8_t* p) {
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v = (v << 8) | p[i];
    return v;
}
inline void wr16(std::uint8_t* p, std::uint16_t v) { p[0] = v >> 8; p[1] = v & 0xFF; }
inline void wr32(std::uint8_t* p, std::uint32_t v) {
    for (int i = 3; i >= 0; --i) { p[i] = v & 0xFF; v >>= 8; }
}
inline void wr48(std::uint8_t* p, std::uint64_t v) {
    for (int i = 5; i >= 0; --i) { p[i] = v & 0xFF; v >>= 8; }
}
inline void wr64(std::uint8_t* p, std::uint64_t v) {
    for (int i = 7; i >= 0; --i) { p[i] = v & 0xFF; v >>= 8; }
}

inline std::size_t message_length(char type) {
    switch (type) {
        case 'S': return 12; case 'R': return 39; case 'H': return 25; case 'Y': return 20;
        case 'L': return 26; case 'V': return 35; case 'W': return 12; case 'K': return 28;
        case 'J': return 35; case 'h': return 21; case 'A': return 36; case 'F': return 40;
        case 'E': return 31; case 'C': return 36; case 'X': return 23; case 'D': return 19;
        case 'U': return 35; case 'P': return 44; case 'Q': return 40; case 'B': return 19;
        case 'I': return 50; case 'N': return 20; case 'O': return 48;
        default: return 0;
    }
}

// --------------------------------------------------------------- messages
struct Header {
    char type;
    std::uint16_t locate;
    std::uint16_t tracking;
    std::uint64_t ts;  // ns since midnight
};
struct SystemEvent { Header h; char code; };  // O,S,Q,M,E,C
struct StockDirectory { Header h; std::string stock; char market_category; std::uint32_t round_lot; };
struct AddOrder { Header h; std::uint64_t ref; char side; std::uint32_t shares; std::string stock; std::uint32_t price; std::string mpid; };
struct OrderExecuted { Header h; std::uint64_t ref; std::uint32_t shares; std::uint64_t match; bool with_price; char printable; std::uint32_t price; };
struct OrderCancel { Header h; std::uint64_t ref; std::uint32_t shares; };
struct OrderDelete { Header h; std::uint64_t ref; };
struct OrderReplace { Header h; std::uint64_t old_ref, new_ref; std::uint32_t shares, price; };
struct TradeMsg { Header h; std::uint64_t ref; char side; std::uint32_t shares; std::string stock; std::uint32_t price; std::uint64_t match; };

inline std::string pad8(std::string_view s) {
    std::string r(s.substr(0, 8));
    r.resize(8, ' ');
    return r;
}
inline std::string trim(std::string_view s) {
    auto e = s.find_last_not_of(' ');
    return std::string(s.substr(0, e == std::string_view::npos ? 0 : e + 1));
}

// ---------------------------------------------------------------- encoder
// Writes length-prefixed messages into a byte buffer.
class Encoder {
public:
    std::vector<std::uint8_t> buf;
    std::uint16_t tracking = 0;

    void system_event(std::uint64_t ts, char code) {
        auto p = start('S', 0, ts);
        p[11] = static_cast<std::uint8_t>(code);
    }
    void stock_directory(std::uint64_t ts, std::uint16_t locate, std::string_view stock, std::uint32_t lot = 100) {
        auto p = start('R', locate, ts);
        std::memcpy(p + 11, pad8(stock).data(), 8);
        p[19] = 'Q';           // market category: Nasdaq Global Select
        p[20] = 'N';           // financial status: normal
        wr32(p + 21, lot);     // round lot size
        p[25] = 'Y';           // round lots only
        p[26] = 'C';           // issue classification
        p[27] = 'Z'; p[28] = ' ';  // issue sub-type
        p[29] = 'P';           // authenticity: production
        p[30] = 'N';           // short sale threshold
        p[31] = ' ';           // IPO flag
        p[32] = '1';           // LULD tier
        wr32(p + 33, 0);       // ETP leverage
        p[37] = 'N';           // ETP flag
        p[38] = 'N';           // inverse
    }
    void add_order(std::uint64_t ts, std::uint16_t locate, std::uint64_t ref, Side side, std::uint32_t shares,
                   std::string_view stock, std::uint32_t price4) {
        auto p = start('A', locate, ts);
        wr64(p + 11, ref);
        p[19] = side == Side::Buy ? 'B' : 'S';
        wr32(p + 20, shares);
        std::memcpy(p + 24, pad8(stock).data(), 8);
        wr32(p + 32, price4);
    }
    void add_order_mpid(std::uint64_t ts, std::uint16_t locate, std::uint64_t ref, Side side, std::uint32_t shares,
                        std::string_view stock, std::uint32_t price4, std::string_view mpid) {
        auto p = start('F', locate, ts);
        wr64(p + 11, ref);
        p[19] = side == Side::Buy ? 'B' : 'S';
        wr32(p + 20, shares);
        std::memcpy(p + 24, pad8(stock).data(), 8);
        wr32(p + 32, price4);
        std::string m(mpid.substr(0, 4));
        m.resize(4, ' ');
        std::memcpy(p + 36, m.data(), 4);
    }
    void executed(std::uint64_t ts, std::uint16_t locate, std::uint64_t ref, std::uint32_t shares, std::uint64_t match) {
        auto p = start('E', locate, ts);
        wr64(p + 11, ref);
        wr32(p + 19, shares);
        wr64(p + 23, match);
    }
    void executed_with_price(std::uint64_t ts, std::uint16_t locate, std::uint64_t ref, std::uint32_t shares,
                             std::uint64_t match, char printable, std::uint32_t price4) {
        auto p = start('C', locate, ts);
        wr64(p + 11, ref);
        wr32(p + 19, shares);
        wr64(p + 23, match);
        p[31] = static_cast<std::uint8_t>(printable);
        wr32(p + 32, price4);
    }
    void cancel(std::uint64_t ts, std::uint16_t locate, std::uint64_t ref, std::uint32_t shares) {
        auto p = start('X', locate, ts);
        wr64(p + 11, ref);
        wr32(p + 19, shares);
    }
    void del(std::uint64_t ts, std::uint16_t locate, std::uint64_t ref) {
        auto p = start('D', locate, ts);
        wr64(p + 11, ref);
    }
    void replace(std::uint64_t ts, std::uint16_t locate, std::uint64_t old_ref, std::uint64_t new_ref,
                 std::uint32_t shares, std::uint32_t price4) {
        auto p = start('U', locate, ts);
        wr64(p + 11, old_ref);
        wr64(p + 19, new_ref);
        wr32(p + 27, shares);
        wr32(p + 31, price4);
    }
    void trade(std::uint64_t ts, std::uint16_t locate, std::uint64_t ref, Side side, std::uint32_t shares,
               std::string_view stock, std::uint32_t price4, std::uint64_t match) {
        auto p = start('P', locate, ts);
        wr64(p + 11, ref);
        p[19] = side == Side::Buy ? 'B' : 'S';
        wr32(p + 20, shares);
        std::memcpy(p + 24, pad8(stock).data(), 8);
        wr32(p + 32, price4);
        wr64(p + 36, match);
    }

private:
    std::uint8_t* start(char type, std::uint16_t locate, std::uint64_t ts) {
        const std::size_t n = message_length(type);
        const std::size_t off = buf.size();
        buf.resize(off + 2 + n, 0);
        std::uint8_t* f = buf.data() + off;
        wr16(f, static_cast<std::uint16_t>(n));
        std::uint8_t* p = f + 2;
        p[0] = static_cast<std::uint8_t>(type);
        wr16(p + 1, locate);
        wr16(p + 3, tracking++);
        wr48(p + 5, ts);
        return p;
    }
};

// ---------------------------------------------------------------- decoder
// Handler interface: override what you need. Zero virtual calls would be
// faster (CRTP); virtual keeps the example simple and costs ~1 ns/message.
struct Handler {
    virtual ~Handler() = default;
    virtual void on_system_event(const SystemEvent&) {}
    virtual void on_stock_directory(const StockDirectory&) {}
    virtual void on_add(const AddOrder&) {}
    virtual void on_executed(const OrderExecuted&) {}
    virtual void on_cancel(const OrderCancel&) {}
    virtual void on_delete(const OrderDelete&) {}
    virtual void on_replace(const OrderReplace&) {}
    virtual void on_trade(const TradeMsg&) {}
    virtual void on_other(char /*type*/) {}
};

inline Header header(const std::uint8_t* p) { return {char(p[0]), rd16(p + 1), rd16(p + 3), rd48(p + 5)}; }

// Decodes one message body (no length prefix). Returns false if malformed.
inline bool decode_one(const std::uint8_t* p, std::size_t n, Handler& h) {
    if (n == 0) return false;
    const char t = char(p[0]);
    const std::size_t need = message_length(t);
    if (need == 0 || n < need) {
        if (need == 0) { h.on_other(t); return true; }
        return false;
    }
    const Header hd = header(p);
    switch (t) {
        case 'S': h.on_system_event({hd, char(p[11])}); break;
        case 'R': h.on_stock_directory({hd, trim({reinterpret_cast<const char*>(p + 11), 8}), char(p[19]), rd32(p + 21)}); break;
        case 'A':
        case 'F': {
            AddOrder a{hd, rd64(p + 11), char(p[19]), rd32(p + 20), trim({reinterpret_cast<const char*>(p + 24), 8}),
                       rd32(p + 32), {}};
            if (t == 'F') a.mpid = trim({reinterpret_cast<const char*>(p + 36), 4});
            h.on_add(a);
            break;
        }
        case 'E': h.on_executed({hd, rd64(p + 11), rd32(p + 19), rd64(p + 23), false, 'Y', 0}); break;
        case 'C': h.on_executed({hd, rd64(p + 11), rd32(p + 19), rd64(p + 23), true, char(p[31]), rd32(p + 32)}); break;
        case 'X': h.on_cancel({hd, rd64(p + 11), rd32(p + 19)}); break;
        case 'D': h.on_delete({hd, rd64(p + 11)}); break;
        case 'U': h.on_replace({hd, rd64(p + 11), rd64(p + 19), rd32(p + 27), rd32(p + 31)}); break;
        case 'P': h.on_trade({hd, rd64(p + 11), char(p[19]), rd32(p + 20), trim({reinterpret_cast<const char*>(p + 24), 8}), rd32(p + 32), rd64(p + 36)}); break;
        default: h.on_other(t); break;
    }
    return true;
}

// Decodes a buffer of length-prefixed messages. Returns messages decoded.
inline std::size_t decode_stream(const std::uint8_t* data, std::size_t n, Handler& h) {
    std::size_t off = 0, count = 0;
    while (off + 2 <= n) {
        const std::size_t len = rd16(data + off);
        if (off + 2 + len > n) break;
        if (!decode_one(data + off + 2, len, h)) break;
        off += 2 + len;
        ++count;
    }
    return count;
}

// ------------------------------------------------------------ book builder
// Rebuilds one L3 OrderBook per stock locate from the feed. Prices are kept
// in ITCH Price(4) units (1 tick = $0.0001); divide by 100 for cent ticks.
class BookBuilder : public Handler {
public:
    std::unordered_map<std::uint16_t, OrderBook> books;
    std::unordered_map<std::uint16_t, std::string> symbols;
    std::uint64_t adds = 0, execs = 0, cancels = 0, deletes = 0, replaces = 0, trades = 0;
    std::uint64_t executed_shares = 0;
    std::uint64_t last_ts = 0;

    OrderBook& book(std::uint16_t locate) {
        auto it = books.find(locate);
        if (it == books.end()) it = books.emplace(std::piecewise_construct, std::forward_as_tuple(locate),
                                                  std::forward_as_tuple(1 << 16)).first;
        return it->second;
    }

    void on_stock_directory(const StockDirectory& m) override { symbols[m.h.locate] = m.stock; }
    void on_add(const AddOrder& m) override {
        ++adds;
        last_ts = m.h.ts;
        book(m.h.locate).add_passive(m.ref, m.side == 'B' ? Side::Buy : Side::Sell, m.price, m.shares,
                                     static_cast<Timestamp>(m.h.ts));
        loc_[m.ref] = m.h.locate;
    }
    void on_executed(const OrderExecuted& m) override {
        ++execs;
        last_ts = m.h.ts;
        executed_shares += m.shares;
        if (auto l = locate_of(m.ref)) book(*l).execute(m.ref, m.shares);
    }
    void on_cancel(const OrderCancel& m) override {
        ++cancels;
        if (auto l = locate_of(m.ref)) book(*l).reduce(m.ref, m.shares);
    }
    void on_delete(const OrderDelete& m) override {
        ++deletes;
        if (auto l = locate_of(m.ref)) { book(*l).remove(m.ref); loc_.erase(m.ref); }
    }
    void on_replace(const OrderReplace& m) override {
        ++replaces;
        if (auto l = locate_of(m.old_ref)) {
            book(*l).replace(m.old_ref, m.new_ref, m.price, m.shares, static_cast<Timestamp>(m.h.ts));
            loc_.erase(m.old_ref);
            loc_[m.new_ref] = *l;
        }
    }
    void on_trade(const TradeMsg&) override { ++trades; }  // hidden-order prints: no book effect

private:
    std::optional<std::uint16_t> locate_of(std::uint64_t ref) const {
        auto it = loc_.find(ref);
        if (it == loc_.end()) return std::nullopt;
        return it->second;
    }
    std::unordered_map<std::uint64_t, std::uint16_t> loc_;
};

}  // namespace algo::itch
