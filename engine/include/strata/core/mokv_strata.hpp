#pragma once
// include/strata/core/mokv_strata.hpp — Native Split-KV MoKV for Strata's QSA (Full-Attention) Layers.
//
// In hybrid Linear+Full-Attention models such as Qwen3.8-Flash-Next (36 GDN + 12 QSA layers),
// MoKV operates strictly on the 12 QSA (25%) full-attention layers, leaving the 36 GDN layers
// and the prompt prefix [0..L1-1] completely untouched.
//
// Binary format (.mokv_strata, magic "YRMKVST1"):
//   Header (fixed 32 bytes):
//     char     magic[8]      = "YRMKVST1"
//     uint32_t n_qsa_layers  (e.g. 12)
//     uint32_t n_head_kv     (e.g. 2)
//     uint32_t head_dim      (e.g. 256)
//     uint32_t n_rot         (e.g. 64)
//     uint32_t n_tokens      (number of stored KV tokens, stripped of prefix)
//     uint32_t reserved      (0)
//   Payload:
//     For each layer l in [0 .. n_qsa_layers-1]:
//       uint16_t K_rel[n_tokens * n_head_kv * head_dim]   (FP16, NeoX-rotated to relative pos 0..n_tokens-1)
//       uint16_t V    [n_tokens * n_head_kv * head_dim]   (FP16)

#include "strata/core/geometry.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/rope.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace strata::core {

namespace mokv_detail {

inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            f = sign | ((uint32_t) (e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline uint16_t fp32_to_fp16(float x) {
    uint32_t f = 0;
    std::memcpy(&f, &x, sizeof(f));
    const uint32_t sign = (f >> 16) & 0x8000u;
    const int exp = (int) ((f >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = f & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        const uint32_t m = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t) (sign | ((m + 0x00001000u) >> 13));
    }
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | ((mant + 0x00001000u) >> 13));
}

struct MokvStrataHeader {
    char     magic[8];
    uint32_t n_qsa_layers;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t n_rot;
    uint32_t n_tokens;
    uint32_t reserved;
};

static_assert(sizeof(MokvStrataHeader) == 32, "MokvStrataHeader must be 32 bytes");

}  // namespace mokv_detail

/// Save QSA layers' KV cells [skip_prefix .. upto-1] into a .mokv_strata file,
/// de-rotating keys by R(-skip_prefix) so stored keys live at relative positions [0 .. M-1].
inline bool mokv_save_qsa(
    const SessionState& ss,
    const ModelGeometry& g,
    int64_t skip_prefix,
    int64_t upto,
    const std::string& path,
    std::string& err
) {
    if (skip_prefix < 0 || upto <= skip_prefix) {
        err = "mokv_save_qsa: invalid token range";
        return false;
    }
    const int64_t n_tok = upto - skip_prefix;
    const int64_t n_layers = ss.qsa_alloc;
    const int64_t n_kv = g.n_head_kv;
    const int64_t hd = g.head_dim;
    const int64_t n_rot = g.n_rot;
    const int64_t half = n_rot / 2;
    const int64_t page_size = 4;  // qsa_real_shapes().page_size

    if (n_layers <= 0) {
        err = "mokv_save_qsa: session has no QSA layers";
        return false;
    }
    const QsaState& st0 = ss.qsa_states[ss.qsa_primary()];
    if (st0.kv_int8 || st0.kv_q4 || st0.kv_hybrid || st0.kv_mode != 0) {
        err = "mokv_save_qsa: currently requires FP16 resident KV (--kv fp16)";
        return false;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = "mokv_save_qsa: cudaDeviceSynchronize failed";
        return false;
    }

    // Fetch cos/sin at skip_prefix for inverse rotation R(-skip_prefix): (cos, -sin)
    std::vector<float> cos_s((size_t) half, 1.0f), sin_s((size_t) half, 0.0f);
    if (skip_prefix > 0) {
        if (cudaMemcpy(cos_s.data(), st0.cos_tab + skip_prefix * half, (size_t) half * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(sin_s.data(), st0.sin_tab + skip_prefix * half, (size_t) half * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "mokv_save_qsa: failed to read RoPE table";
            return false;
        }
    }

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        err = "mokv_save_qsa: cannot open output file " + path;
        return false;
    }
    mokv_detail::MokvStrataHeader hdr{};
    std::memcpy(hdr.magic, "YRMKVST1", 8);
    hdr.n_qsa_layers = (uint32_t) n_layers;
    hdr.n_head_kv    = (uint32_t) n_kv;
    hdr.head_dim     = (uint32_t) hd;
    hdr.n_rot        = (uint32_t) n_rot;
    hdr.n_tokens     = (uint32_t) n_tok;
    hdr.reserved     = 0;
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

    const int64_t n_pages_needed = (upto + page_size - 1) / page_size;
    const size_t pool_elems = (size_t) n_pages_needed * (size_t) n_kv * (size_t) page_size * (size_t) hd;
    std::vector<uint16_t> h_kpool(pool_elems), h_vpool(pool_elems);
    std::vector<uint16_t> out_k((size_t) n_tok * (size_t) n_kv * (size_t) hd);
    std::vector<uint16_t> out_v((size_t) n_tok * (size_t) n_kv * (size_t) hd);

    for (int64_t j = 0; j < n_layers; ++j) {
        const QsaState& st = ss.qsa_states[ss.qsa_ord0 + j];
        if (cudaMemcpy(h_kpool.data(), st.k_pool, pool_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h_vpool.data(), st.v_pool, pool_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "mokv_save_qsa: D2H copy failed";
            return false;
        }
        for (int64_t r = 0; r < n_tok; ++r) {
            const int64_t t = skip_prefix + r;
            const int64_t page = t / page_size;
            const int64_t slot = t % page_size;
            for (int64_t h = 0; h < n_kv; ++h) {
                const size_t src_off = (size_t) (((page * n_kv + h) * page_size + slot) * hd);
                const size_t dst_off = (size_t) ((r * n_kv + h) * hd);
                std::memcpy(&out_v[dst_off], &h_vpool[src_off], (size_t) hd * sizeof(uint16_t));
                if (skip_prefix == 0) {
                    std::memcpy(&out_k[dst_off], &h_kpool[src_off], (size_t) hd * sizeof(uint16_t));
                } else {
                    for (int64_t i = 0; i < half; ++i) {
                        float a = mokv_detail::fp16_to_fp32(h_kpool[src_off + (size_t) i]);
                        float b = mokv_detail::fp16_to_fp32(h_kpool[src_off + (size_t) (i + half)]);
                        float oa = 0.0f, ob = 0.0f;
                        // Inverse NeoX rotation by -skip_prefix => (cos, -sin)
                        strata::kernels::rope_neox_pair(a, b, cos_s[(size_t) i], -sin_s[(size_t) i], oa, ob);
                        out_k[dst_off + (size_t) i] = mokv_detail::fp32_to_fp16(oa);
                        out_k[dst_off + (size_t) (i + half)] = mokv_detail::fp32_to_fp16(ob);
                    }
                    if (hd > n_rot) {
                        std::memcpy(&out_k[dst_off + (size_t) n_rot], &h_kpool[src_off + (size_t) n_rot],
                                    (size_t) (hd - n_rot) * sizeof(uint16_t));
                    }
                }
            }
        }
        ofs.write(reinterpret_cast<const char*>(out_k.data()), (std::streamsize) (out_k.size() * sizeof(uint16_t)));
        ofs.write(reinterpret_cast<const char*>(out_v.data()), (std::streamsize) (out_v.size() * sizeof(uint16_t)));
    }
    if (!ofs.good()) {
        err = "mokv_save_qsa: write failed";
        return false;
    }
    return true;
}

/// Mount a .mokv_strata expert into all QSA layers of `ss` starting at cell position `mount_pos`,
/// applying exact orthogonal NeoX RoPE shift R(+mount_pos) to every stored key.
inline bool mokv_mount_qsa(
    SessionState& ss,
    const ModelGeometry& g,
    int64_t mount_pos,
    const std::string& path,
    int64_t& out_tokens,
    std::string& err
) {
    out_tokens = 0;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err = "mokv_mount_qsa: cannot open " + path;
        return false;
    }
    mokv_detail::MokvStrataHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || std::memcmp(hdr.magic, "YRMKVST1", 8) != 0) {
        err = "mokv_mount_qsa: invalid magic in " + path;
        return false;
    }
    if ((int64_t) hdr.n_qsa_layers != ss.qsa_alloc || (int64_t) hdr.n_head_kv != g.n_head_kv ||
        (int64_t) hdr.head_dim != g.head_dim || (int64_t) hdr.n_rot != g.n_rot) {
        err = "mokv_mount_qsa: geometry mismatch with loaded model";
        return false;
    }
    const int64_t n_tok = (int64_t) hdr.n_tokens;
    const int64_t n_layers = ss.qsa_alloc;
    const int64_t n_kv = g.n_head_kv;
    const int64_t hd = g.head_dim;
    const int64_t n_rot = g.n_rot;
    const int64_t half = n_rot / 2;
    const int64_t page_size = 4;

    if (mount_pos + n_tok >= ss.max_cells) {
        err = "mokv_mount_qsa: mount exceeds max_cells";
        return false;
    }
    const QsaState& st0 = ss.qsa_states[ss.qsa_primary()];
    if (st0.kv_int8 || st0.kv_q4 || st0.kv_hybrid || st0.kv_mode != 0) {
        err = "mokv_mount_qsa: currently requires FP16 resident KV (--kv fp16)";
        return false;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = "mokv_mount_qsa: cudaDeviceSynchronize failed";
        return false;
    }

    // Fetch cos/sin at mount_pos for forward NeoX shift R(+mount_pos)
    std::vector<float> cos_m((size_t) half, 1.0f), sin_m((size_t) half, 0.0f);
    if (mount_pos > 0) {
        if (cudaMemcpy(cos_m.data(), st0.cos_tab + mount_pos * half, (size_t) half * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(sin_m.data(), st0.sin_tab + mount_pos * half, (size_t) half * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "mokv_mount_qsa: failed to read RoPE table";
            return false;
        }
    }

    const int64_t page_lo = mount_pos / page_size;
    const int64_t page_hi = (mount_pos + n_tok - 1) / page_size;
    const int64_t span_pages = page_hi - page_lo + 1;
    const size_t base_elem = (size_t) page_lo * (size_t) n_kv * (size_t) page_size * (size_t) hd;
    const size_t span_elems = (size_t) span_pages * (size_t) n_kv * (size_t) page_size * (size_t) hd;

    std::vector<uint16_t> in_k((size_t) n_tok * (size_t) n_kv * (size_t) hd);
    std::vector<uint16_t> in_v((size_t) n_tok * (size_t) n_kv * (size_t) hd);
    std::vector<uint16_t> h_kspan(span_elems), h_vspan(span_elems);

    for (int64_t j = 0; j < n_layers; ++j) {
        QsaState& st = ss.qsa_states[ss.qsa_ord0 + j];
        ifs.read(reinterpret_cast<char*>(in_k.data()), (std::streamsize) (in_k.size() * sizeof(uint16_t)));
        ifs.read(reinterpret_cast<char*>(in_v.data()), (std::streamsize) (in_v.size() * sizeof(uint16_t)));
        if (!ifs) {
            err = "mokv_mount_qsa: truncated payload in " + path;
            return false;
        }
        // Read-modify-write only the touched page span so [0..mount_pos-1] stays 100% untouched
        if (cudaMemcpy(h_kspan.data(), st.k_pool + base_elem, span_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h_vspan.data(), st.v_pool + base_elem, span_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "mokv_mount_qsa: D2H span read failed";
            return false;
        }
        for (int64_t r = 0; r < n_tok; ++r) {
            const int64_t t = mount_pos + r;
            const int64_t rel_page = (t / page_size) - page_lo;
            const int64_t slot = t % page_size;
            for (int64_t h = 0; h < n_kv; ++h) {
                const size_t src_off = (size_t) ((r * n_kv + h) * hd);
                const size_t dst_off = (size_t) (((rel_page * n_kv + h) * page_size + slot) * hd);
                std::memcpy(&h_vspan[dst_off], &in_v[src_off], (size_t) hd * sizeof(uint16_t));
                if (mount_pos == 0) {
                    std::memcpy(&h_kspan[dst_off], &in_k[src_off], (size_t) hd * sizeof(uint16_t));
                } else {
                    for (int64_t i = 0; i < half; ++i) {
                        float a = mokv_detail::fp16_to_fp32(in_k[src_off + (size_t) i]);
                        float b = mokv_detail::fp16_to_fp32(in_k[src_off + (size_t) (i + half)]);
                        float oa = 0.0f, ob = 0.0f;
                        strata::kernels::rope_neox_pair(a, b, cos_m[(size_t) i], sin_m[(size_t) i], oa, ob);
                        h_kspan[dst_off + (size_t) i] = mokv_detail::fp32_to_fp16(oa);
                        h_kspan[dst_off + (size_t) (i + half)] = mokv_detail::fp32_to_fp16(ob);
                    }
                    if (hd > n_rot) {
                        std::memcpy(&h_kspan[dst_off + (size_t) n_rot], &in_k[src_off + (size_t) n_rot],
                                    (size_t) (hd - n_rot) * sizeof(uint16_t));
                    }
                }
            }
        }
        if (cudaMemcpy(st.k_pool + base_elem, h_kspan.data(), span_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(st.v_pool + base_elem, h_vspan.data(), span_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "mokv_mount_qsa: H2D span write failed";
            return false;
        }
    }
    out_tokens = n_tok;
    return true;
}

}  // namespace strata::core
