// Command processing: pushbuffers, macros, and the engines that move data around.
#include "gpu.h"
#include "render.h"
#include "system.h"
#include <algorithm>
#include <cmath>
#include <utility>

namespace gpu {
void RendererDelete::operator()(Renderer* r) const { delete r; }

Channel::Channel(System& s) : sys(s), renderer_(new Renderer(s)) {
    for (auto& a : attr_const) { std::memset(a, 0, sizeof a); a[3] = 0x3f800000; }
    for (u32 i = 0; i < 16; i++) {
        r3d[0x286 + i * 8] = 0x6420;               // identity viewport swizzle
        r3d[0x303 + i * 4] = 0x3f800000;           // depth range 0..1
    }
    r3d[0x56e] = 1;                                // sRGB conversion for sRGB targets
    r3d[0x4b5] = 0x1d01;                           // smooth shading
    r3d[0x373] = 3;
    r3d[0x546] = r3d[0x4ec] = r3d[0x4ed] = 0x3f800000;   // point size, line widths
    class_[0] = 0xb197; class_[1] = 0xb1c0; class_[2] = 0xa140; class_[3] = 0x902d; class_[4] = 0xb0b5;
}

void Channel::submit(u64 entry) {
    u64 va = entry & 0xfffffffffcull;
    u32 words = u32(entry >> 42) & 0x1fffff;
    if (!words || !as) return;
    std::vector<u32> buf(words);       // copied, because commands may overwrite their own memory
    as->read(va, buf.data(), u64(words) * 4);
    for (u32 w : buf) word(w);
    run_held_draw();
}
void Channel::finish() { if (as) renderer_->finish(*this); }
void Channel::hold_draw(bool indexed, u32 first, u32 count) {
    u32 prim = r3d[0x586] & 0xffff;
    auto& h = held_;
    if (h.on && h.indexed == indexed && h.prim == prim && h.first == first && h.count == count && instance == h.start + h.n) { h.n++; return; }
    run_held_draw();
    if (condition()) h = {true, indexed, prim, first, count, instance, 1};
}
void Channel::run_held_draw() {
    if (!held_.on) return;
    auto h = held_;
    held_.on = false;
    u32 now = std::exchange(instance, h.start);
    renderer_->draw(*this, h.prim, h.first, h.count, h.indexed, nullptr, h.n);
    instance = now;
}

void Channel::word(u32 w) {
    if (!cmd_left_) {
        u32 mode = w >> 29;
        cmd_method_ = w & 0x1fff;
        cmd_sub_ = w >> 13 & 7;
        cmd_mode_ = mode;
        cmd_first_ = true;
        if (mode == 4) method(cmd_sub_, cmd_method_, w >> 16 & 0x1fff, true);
        else if (mode == 1 || mode == 3 || mode == 5) cmd_left_ = w >> 16 & 0x1fff;
        else if (mode == 0 || mode == 2) {      // legacy encoding
            cmd_left_ = w >> 18 & 0x7ff;
            cmd_method_ = w >> 2 & 0x7ff;
            cmd_mode_ = mode ? 3 : 1;
        }
        return;
    }
    cmd_left_--;
    method(cmd_sub_, cmd_method_, w, !cmd_left_);
    if (cmd_mode_ == 1 || (cmd_mode_ == 5 && cmd_first_)) cmd_method_++;
    cmd_first_ = false;
}

void Channel::method(u32 sub, u32 m, u32 v, bool last) {
    if (m < 0x40 || class_[sub] != 0xb197) run_held_draw();
    if (m < 0x40) {        // host methods, valid on every subchannel
        u32* h = regs_[1];
        h[m] = v;
        if (m == 0) class_[sub] = v & 0xffff;
        else if (m == 7) {
            u32 op = v & 0x1f;
            u64 a = u64(h[4] & 0xff) << 32 | h[5];
            if (op == 2) write_semaphore(a, h[6], v >> 24 & 1);
        } else if (m == 0x1d && (v & 1)) {
            u32 id = v >> 8 & 0xff;
            if (id < 192) sys.syncpts[id]++;
        }
        return;
    }
    switch (class_[sub]) {
    case 0xb197:
        if (m >= 0xe00) {
            if (macro_ < 0) macro_ = int((m - 0xe00) / 2);
            macro_params_.push_back(v);
            if (last) {
                auto params = std::move(macro_params_);
                macro_params_.clear();
                int idx = macro_;
                macro_ = -1;
                run_macro(u32(idx), params);
            }
            return;
        }
        method3d(m, v);
        return;
    case 0xb1c0: {
        u32* r = regs_[0];
        if (m >= 0x1000) return;
        r[m] = v;
        if (m >= 0x60 && m <= 0x6d) inline_data(r, m, v);
        else if (m == 0xaf && (v & 2)) renderer_->compute(*this, r, u64(r[0xad]) << 8);
        else if (m == 0x6c3) semaphore(r);
        return;
    }
    case 0xa140:
        if (m >= 0x1000) return;
        regs_[1][m] = v;
        if (m >= 0x60 && m <= 0x6d) inline_data(regs_[1], m, v);
        return;
    case 0x902d:
        if (m >= 0x1000) return;
        regs_[2][m] = v;
        if (m == 0x237) blit_2d();
        return;
    case 0xb0b5:
        if (m >= 0x1000) return;
        regs_[3][m] = v;
        if (m == 0xc0) copy_engine();
        return;
    }
}

void Channel::method3d(u32 m, u32 v) {
    if (m >= 0x1000) return;
    if (m == 0x49) { r3d[m] = v; return; }
    switch (r3d[0x49]) {
    case 0: case 1: shadow_[m] = v; break;
    case 3: v = shadow_[m]; break;
    }
    if (held_.on) {
        // Between two instances only the same draw is set up again.
        bool same = m == 0x585 || m == 0x35e || m == 0x5f8 || (m == 0x586 && (v >> 26 & 1) && (v & 0xffff) == held_.prim) ||
                    (m == (held_.indexed ? 0x5f7 : 0x35d) && v == held_.first);
        if (!same) run_held_draw();
    }
    r3d[m] = v;
    if (m >= 0x8e4 && m < 0x8f4) {         // constant buffer data
        u64 a = u64(r3d[0x8e1] & 0xff) << 32 | r3d[0x8e2];
        if (r3d[0x8e3] < 0x10000) { a += r3d[0x8e3] & 0xfffc; renderer_->access(*this, a, 4, true); as->write32(a, v); }
        r3d[0x8e3] += 4;
        return;
    }
    if (m >= 0x900 && m < 0x928 && (m & 7) == 4) {
        auto& b = cb[(m - 0x900) / 8][std::min(v >> 4 & 31, 17u)];
        b = {u64(r3d[0x8e1] & 0xff) << 32 | r3d[0x8e2], std::min(r3d[0x8e0] & 0x1ffff, 0x10000u), bool(v & 1)};
        return;
    }
    if (m >= 0x60 && m <= 0x6d) { inline_data(r3d, m, v); return; }
    if (m >= 0x454 && m < 0x458) {         // current value of a constant vertex attribute
        attr_const[r3d[0x453] & 31][m - 0x454] = v;
        return;
    }
    switch (m) {
    case 0x45: mme_.code_ptr = v; break;
    case 0x46: mme_.code[mme_.code_ptr++ & 0xfff] = v; break;
    case 0x47: mme_.start_ptr = v; break;
    case 0x48: mme_.start[mme_.start_ptr++ & 0xff] = v; break;
    case 0xb2: if ((v >> 20 & 1) && (v & 0xfff) < 192) sys.syncpts[v & 0xfff]++; break;
    case 0x453: { u32* a = attr_const[v & 31]; a[0] = a[1] = a[2] = 0; a[3] = 0x3f800000; break; }
    case 0x674: if (condition()) renderer_->clear(*this, v); break;
    case 0x8c4: r3d[0xd00] = shadow_[0xd00] = 1; break;       // register write request: acknowledge
    case 0x6c3: semaphore(r3d); break;
    case 0x54c: renderer_->counts(); if (v == 1) samples_passed = 0; else if (v == 0x12) prims_generated = 0; else if (v == 0x10 || v == 0xb) prims_captured = 0; break;
    case 0x48f: if (r3d[0x4c6] && condition()) renderer_->draw(*this, r3d[0x586] & 0xffff, 0, (v - r3d[0x4e9]) / r3d[0x4c6], false); break;     // draw what transform feedback wrote
    case 0x586:
        if (v >> 26 & 1) instance++;
        else if (!(v >> 27 & 1)) instance = 0;
        pushed_indices_.clear();
        break;
    case 0x585:
        if (!pushed_indices_.empty()) {
            if (condition()) renderer_->draw(*this, r3d[0x586] & 0xffff, 0, u32(pushed_indices_.size()), true, &pushed_indices_);
            pushed_indices_.clear();
        }
        break;
    case 0x35e: hold_draw(false, r3d[0x35d], v); break;
    case 0x5f8: hold_draw(true, r3d[0x5f7], v); break;
    case 0x57a: pushed_indices_.push_back(v); break;
    case 0x57b: inline_left_ = v & 0x3fffffff; break;
    case 0x57c: for (int i = 0; i < 2 && inline_left_; i++, inline_left_--) pushed_indices_.push_back(v >> (16 * i) & 0xffff); break;
    case 0x4c0: inline_left_ = v & 0x3fffffff; break;
    case 0x4c1: for (int i = 0; i < 4 && inline_left_; i++, inline_left_--) pushed_indices_.push_back(v >> (8 * i) & 0xff); break;
    }
}

/// Conditional rendering.
bool Channel::condition() {
    u32 mode = r3d[0x556];
    if (mode == 1 || mode > 4) return true;
    if (mode == 0) return r3d[0x554] == 0 && r3d[0x555] == 0;     // "never", unless simply never configured
    renderer_->access(*this, addr3d(0x554), 24, false);
    u32 q[6];
    as->read(addr3d(0x554), q, sizeof q);
    if (mode == 2) return q[0] || q[1];
    bool equal = q[0] == q[4] && q[1] == q[5];
    return mode == 3 ? equal : !equal;
}

void Channel::run_macro(u32 idx, const std::vector<u32>& params) {
    u32 r[8] = {0, params.empty() ? 0 : params[0]};
    size_t next = 1;
    u32 pc = mme_.start[idx & 0xff], maddr = 0, minc = 0;
    bool carry = false;
    int delay = -1;            // pending branch or exit, taken after the following instruction
    u32 target = 0;
    bool exiting = false;
    auto fetch = [&] { return next < params.size() ? params[next++] : 0; };
    auto set_addr = [&](u32 v) { maddr = v & 0xfff; minc = v >> 12 & 0x3f; };
    auto send = [&](u32 v) { method3d(maddr, v); maddr = (maddr + minc) & 0xfff; };
    for (u32 steps = 0; steps < 10000000; steps++) {
        u32 w = mme_.code[pc & 0xfff];
        u32 at = pc++;
        u32 op = w & 7, a = r[w >> 11 & 7], b = r[w >> 14 & 7];
        s32 imm = s32(w) >> 14;
        bool branched = false;
        if (op == 7) {
            bool taken = (w >> 4 & 1) ? a != 0 : a == 0;
            if (taken) {
                target = at + u32(imm);
                if (w >> 5 & 1) { pc = target; continue; }
                branched = true;
            }
        } else {
            u32 res = 0;
            u32 sb = w >> 17 & 31, size = w >> 22 & 31, db = w >> 27, mask = (1u << size) - 1;
            switch (op) {
            case 0: {
                u64 t;
                switch (w >> 17 & 31) {
                case 0: t = u64(a) + b; carry = t >> 32; res = u32(t); break;
                case 1: t = u64(a) + b + carry; carry = t >> 32; res = u32(t); break;
                case 2: t = u64(a) - b; carry = t < 0x100000000ull; res = u32(t); break;
                case 3: t = u64(a) - b - !carry; carry = t < 0x100000000ull; res = u32(t); break;
                case 8: res = a ^ b; break;
                case 9: res = a | b; break;
                case 10: res = a & b; break;
                case 11: res = a & ~b; break;
                case 12: res = ~(a & b); break;
                }
                break;
            }
            case 1: res = a + u32(imm); break;
            case 2: res = (a & ~(mask << db)) | ((b >> sb) & mask) << db; break;
            case 3: res = ((b >> (a & 31)) & mask) << db; break;
            case 4: res = ((b >> sb) & mask) << (a & 31); break;
            case 5: res = r3d[(a + u32(imm)) & 0xfff]; break;
            }
            u32 dst = w >> 8 & 7;
            auto put = [&](u32 v) { if (dst) r[dst] = v; };
            switch (w >> 4 & 7) {
            case 0: put(fetch()); break;
            case 1: put(res); break;
            case 2: put(res); set_addr(res); break;
            case 3: put(fetch()); send(res); break;
            case 4: put(res); send(res); break;
            case 5: put(fetch()); set_addr(res); break;
            case 6: put(res); set_addr(res); send(fetch()); break;
            case 7: put(res); set_addr(res); send(res >> 12 & 0x3f); break;
            }
        }
        bool slot = delay == 0;
        if (slot) {
            if (exiting) return;
            pc = target;
            delay = -1;
        }
        if (branched) delay = 0;
        if ((w >> 7 & 1) && !branched && !slot) { exiting = true; delay = 0; }     // ignored in the delay slot of a taken branch
    }
    sys.log_once("graphics macro did not finish");
}

/// Size of a block linear surface; `w` in bytes.
static u64 surface_bytes(u32 w, u32 h, u32 d, u32 bh, u32 bd) {
    u64 rows = 8ull << bh, slices = 1ull << bd;
    return (u64(w) + 63) / 64 * 64 * ((h + rows - 1) / rows * rows) * ((d + slices - 1) / slices * slices);
}

// ---- Semaphores and queries ----
void Channel::write_semaphore(u64 addr, u64 payload, bool one_word) {
    renderer_->access(*this, addr, one_word ? 4 : 16, true);
    if (one_word) { as->write32(addr, u32(payload)); return; }
    u64 v[2] = {payload, u64(u128(sys.kernel.now_ns()) * 384 / 625)};
    as->write(addr, v, sizeof v);
}
void Channel::semaphore(u32* r) {
    u32 v = r[0x6c3], op = v & 3;
    u64 addr = u64(r[0x6c0] & 0xff) << 32 | r[0x6c1];
    if (op == 0) write_semaphore(addr, r[0x6c2], v >> 28 & 1);
    else if (op == 2) {
        u32 sel = v >> 23 & 31;
        if (sel == 0x02 || sel == 0x15) renderer_->counts();
        u64 value = 0;
        switch (sel) {
        case 0: value = r[0x6c2]; break;
        case 0x02: value = u64(u32(samples_passed)) << 32 | r[0x6c2]; break;                       // 32-bit counts follow the sequence number
        case 0x1a: value = u64(r3d[0xe4 + (v >> 5 & 3) * 8]) << 32 | r[0x6c2]; break;              // end of the captured data
        case 0x15: value = samples_passed; break;
        case 0x12: value = prims_generated; break;
        case 0x0b: value = prims_captured; break;
        }
        write_semaphore(addr, value, v >> 28 & 1);
    }
}

// ---- Inline data upload ----
void Channel::inline_data(u32* r, u32 m, u32 v) {
    if (m == 0x6c) { inline_buf_.clear(); return; }
    if (m != 0x6d) return;
    u64 line = r[0x60], lines = std::max(r[0x61], 1u), total = line * lines;
    if (!total || total > 64 << 20) return;
    inline_buf_.insert(inline_buf_.end(), reinterpret_cast<u8*>(&v), reinterpret_cast<u8*>(&v) + 4);
    if (inline_buf_.size() < ((r[0x6c] & 1) || lines == 1 ? total : total)) return;
    u64 dst = u64(r[0x62] & 0xff) << 32 | r[0x63];
    if (r[0x6c] & 1) {
        renderer_->access(*this, dst, (lines - 1) * r[0x64] + line, true);
        for (u64 y = 0; y < lines; y++) as->write(dst + y * r[0x64], &inline_buf_[y * line], line);
    } else {
        u32 bh = r[0x65] >> 4 & 7, bd = r[0x65] >> 8 & 7, gobs = (r[0x66] + 63) / 64;
        renderer_->access(*this, dst, surface_bytes(r[0x66], r[0x67], std::max(r[0x68], 1u), bh, bd), true);
        for (u64 y = 0; y < lines; y++)
            for (u64 x = 0; x < line; x++)
                as->write(dst + gob_offset(u32(x) + r[0x6a], u32(y) + r[0x6b], r[0x69], gobs, r[0x67], bh, bd), &inline_buf_[y * line + x], 1);
    }
    inline_buf_.clear();
    r[0x60] = 0;
}

// ---- Copy engine ----
void Channel::copy_engine() {
    u32* r = regs_[3];
    u32 f = r[0xc0];
    if (f & 3) {
        u64 src = u64(r[0x100] & 0xff) << 32 | r[0x101], dst = u64(r[0x102] & 0xff) << 32 | r[0x103];
        u32 len = r[0x106], lines = (f >> 9 & 1) ? r[0x107] : 1;
        bool src_pitch = f >> 7 & 1, dst_pitch = f >> 8 & 1, remap = f >> 10 & 1;
        u32 comp = 1, ns = 1, nd = 1, map = r[0x1c2];
        if (remap) { comp = (map >> 16 & 3) + 1; ns = (map >> 20 & 3) + 1; nd = (map >> 24 & 3) + 1; }
        u32 sb = comp * ns, db = comp * nd;
        if (u64(len) * lines * std::max(sb, db) > 1u << 30) { sys.log_once("oversized graphics copy ignored"); return; }
        std::vector<u8> in(size_t(len) * sb), out(size_t(len) * db);
        auto row = [&](u32 base, u64 mem, bool pitch, u32 stride, u32 y, u8* p, size_t n, u32 elem, bool write) {
            if (pitch) {
                u64 a = mem + s64(s32(stride)) * y;
                write ? as->write(a, p, n) : as->read(a, p, n);
                return;
            }
            u32 bs = r[base], w = r[base + 1] * elem, h = r[base + 2], layer = r[base + 4], origin = r[base + 5];
            u32 bh = bs >> 4 & 7, bd = bs >> 8 & 7, gobs = (w + 63) / 64;
            u32 x0 = (origin & 0xffff) * elem, yy = y + (origin >> 16);
            for (size_t x = 0; x < n;) {        // 16-byte runs are contiguous inside a block
                size_t c = std::min<size_t>(n - x, 16 - ((x0 + x) & 15));
                u64 a = mem + gob_offset(u32(x0 + x), yy, layer, gobs, h, bh, bd);
                write ? as->write(a, p + x, c) : as->read(a, p + x, c);
                x += c;
            }
        };
        auto covers = [&](u32 base, u64 mem, bool pitch, u32 stride, u32 elem, bool write) {
            if (!pitch) renderer_->access(*this, mem, surface_bytes(r[base + 1] * elem, r[base + 2], std::max(r[base + 3], r[base + 4] + 1), r[base] >> 4 & 7, r[base] >> 8 & 7), write);
            else if (s32(stride) >= 0) renderer_->access(*this, mem, u64(stride) * (lines - 1) + u64(len) * elem, write);
            else renderer_->sync();
        };
        if (lines && len) { covers(0x1ca, src, src_pitch, r[0x104], remap ? sb : 1, false); covers(0x1c3, dst, dst_pitch, r[0x105], remap ? db : 1, true); }
        for (u32 y = 0; y < lines; y++) {
            row(0x1ca, src, src_pitch, r[0x104], y, in.data(), in.size(), remap ? sb : 1, false);
            if (!remap) { row(0x1c3, dst, dst_pitch, r[0x105], y, in.data(), in.size(), 1, true); continue; }
            bool partial = false;
            for (u32 d = 0; d < nd; d++) partial |= (map >> (4 * d) & 7) == 6;
            if (partial) row(0x1c3, dst, dst_pitch, r[0x105], y, out.data(), out.size(), db, false);
            for (u32 x = 0; x < len; x++)
                for (u32 d = 0; d < nd; d++) {
                    u32 s = map >> (4 * d) & 7;
                    u8* o = &out[(size_t(x) * nd + d) * comp];
                    if (s < 4) { if (s < ns) std::memcpy(o, &in[(size_t(x) * ns + s) * comp], comp); else std::memset(o, 0, comp); }
                    else if (s < 6) std::memcpy(o, &r[0x1c0 + s - 4], comp);
                }
            row(0x1c3, dst, dst_pitch, r[0x105], y, out.data(), out.size(), db, true);
        }
    }
    u32 sem = f >> 3 & 3;
    if (sem) write_semaphore(u64(r[0x90] & 0xff) << 32 | r[0x91], r[0x92], sem == 1);
}

// ---- 2D engine ----
void Channel::blit_2d() {
    const u32* r = regs_[2];
    struct Surf { u64 addr; u32 fmt, w, h; Layout l; u8* span; ColorFormat cf; };
    auto surface = [&](u32 b, bool dst) {
        Surf s;
        s.fmt = r[b] & 0xff;
        s.cf = color_format(s.fmt);
        s.w = std::min(r[b + 6], 0x4000u); s.h = std::min(r[b + 7], 0x4000u);
        s.addr = u64(r[b + 8] & 0xff) << 32 | r[b + 9];
        u32 bpp = std::max<u32>(s.cf.bpp, 1);
        s.l = r[b + 1] & 1 ? Layout::pitch(s.w, s.h, bpp, r[b + 5])
                           : Layout::block_linear(s.w, s.h, bpp, r[b + 2] >> 4 & 7, r[b + 2] >> 8 & 7);
        if (dst && !(r[b + 1] & 1)) s.addr += s.l.z(r[b + 4]);
        s.span = as->span(s.addr, s.l.size);
        return s;
    };
    Surf d = surface(0x80, true), s = surface(0x8c, false);
    if (!d.cf.bpp || !s.cf.bpp) { sys.log_once("unsupported 2D format 0x" + hex(d.fmt) + " / 0x" + hex(s.fmt)); return; }
    s32 dx0 = s32(r[0x22c]), dy0 = s32(r[0x22d]), dw = s32(r[0x22e]), dh = s32(r[0x22f]);
    if (dw <= 0 || dh <= 0 || dw > 0x4000 || dh > 0x4000) return;
    s64 du = s64(u64(r[0x231]) << 32 | r[0x230]), dv = s64(u64(r[0x233]) << 32 | r[0x232]);
    s64 u0 = s64(u64(r[0x235]) << 32 | r[0x234]), v0 = s64(u64(r[0x237]) << 32 | r[0x236]);
    bool linear = r[0x223] >> 4 & 1, corner = r[0x223] & 1;
    u32 op = r[0xab];
    bool raw = s.fmt == d.fmt && op == 3 && !linear;
    raw |= s.fmt == d.fmt && op == 3 && du == 1ll << 32 && dv == 1ll << 32;
    if (linear && !corner) { u0 += 1ll << 31; v0 += 1ll << 31; }
    bool blend = op == 2 || op == 6, premult = op == 5 || op == 6;
    float beta[4], beta1 = float(r[0xa9] >> 23 & 0xff) / 255;
    for (int i = 0; i < 4; i++) beta[i] = float(r[0xaa] >> (8 * i) & 255) / 255;
    renderer_->access(*this, s.addr, s.l.size, false);
    renderer_->access(*this, d.addr, d.l.size, true);
    parallel_for((dh + 31) / 32, [&](int chunk, int) {
        u8 tmp[16];
        auto src_at = [&](s32 x, s32 y) -> const u8* {
            x = std::clamp(x, 0, s32(s.w) - 1); y = std::clamp(y, 0, s32(s.h) - 1);
            u64 o = u64(s.l.x[size_t(x)]) + s.l.y[size_t(y)];
            if (s.span) return s.span + o;
            as->read(s.addr + o, tmp, s.cf.bpp);
            return tmp;
        };
        for (s32 j = chunk * 32; j < std::min(dh, chunk * 32 + 32); j++) {
            s32 y = dy0 + j;
            if (y < 0 || y >= s32(d.h)) continue;
            s64 v = v0 + dv * j;
            for (s32 i = 0; i < dw; i++) {
                s32 x = dx0 + i;
                if (x < 0 || x >= s32(d.w)) continue;
                s64 u = u0 + du * i;
                u64 o = u64(d.l.x[size_t(x)]) + d.l.y[size_t(y)];
                u8 px[16];
                if (raw) std::memcpy(px, src_at(s32(u >> 32), s32(v >> 32)), s.cf.bpp);
                else {
                    float c[4];
                    if (linear && !s.cf.integer) {
                        s64 uu = u - (1ll << 31), vv = v - (1ll << 31);
                        s32 x0 = s32(uu >> 32), y0 = s32(vv >> 32);
                        float fx = float(u32(uu)) * 0x1p-32f, fy = float(u32(vv)) * 0x1p-32f, t[4][4];
                        for (int k = 0; k < 4; k++) unpack_color(s.fmt, src_at(x0 + (k & 1), y0 + (k >> 1)), t[k]);
                        for (int k = 0; k < 4; k++)
                            c[k] = (t[0][k] * (1 - fx) + t[1][k] * fx) * (1 - fy) + (t[2][k] * (1 - fx) + t[3][k] * fx) * fy;
                    } else unpack_color(s.fmt, src_at(s32(u >> 32), s32(v >> 32)), c);
                    if (op == 0 && c[3] == 0) continue;
                    if (premult) for (int k = 0; k < 4; k++) c[k] *= beta[k];
                    if (blend) {
                        float a = op == 2 ? c[3] * beta1 : c[3], old[4];
                        if (d.span) std::memcpy(px, d.span + o, d.cf.bpp); else as->read(d.addr + o, px, d.cf.bpp);
                        unpack_color(d.fmt, px, old);
                        for (int k = 0; k < 4; k++) c[k] = old[k] * (1 - a) + (op == 2 ? c[k] * a : c[k]);
                    }
                    pack_color(d.fmt, c, px);
                }
                if (d.span) std::memcpy(d.span + o, px, d.cf.bpp); else as->write(d.addr + o, px, d.cf.bpp);
            }
        }
    });
}
} // namespace gpu
