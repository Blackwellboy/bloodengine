"""CPU-only TP tests. Run python3 spark_shards.py with CUDA headers installed."""
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader


def model(tmp, h=512, width=512, inter=12, kv=2, formats=None, experts=0, norm=0, signs=False, down=(8, 32)):
    formats = formats or ["jt", "nv", "mx", "ct4", "ctnv", "mx8", "mx8u32", "ao8", "aoi", "cti"]
    cfg = dict(model_type="llama", vocab_size=137, hidden_size=h, intermediate_size=inter,
               num_hidden_layers=len(formats), num_attention_heads=4, head_dim=width // 4,
               num_key_value_heads=kv, tie_word_embeddings=True,
               num_experts=experts, num_experts_per_tok=2)
    (tmp / "config.json").write_text(json.dumps(cfg))
    header, data = {}, bytearray()

    def put(key, shape, dtype="F32", values=None):
        start = len(data)
        n = 1
        for d in shape:
            n *= d
        if values is not None:
            data.extend(struct.pack("<" + "i" * n, *values))
        elif dtype == "F32":
            data.extend((struct.pack("<127f", *range(1, 128)) * (n // 127 + 1))[:n*4])
        else:
            size = n * dict(U32=4, F16=2).get(dtype, 1)
            data.extend((bytes(range(1, 124)) * (size // 123 + 1))[:size])
        header[key] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(data)])

    def quant(p, n, k, fmt):
        if fmt.startswith("jt"):
            rate = int(fmt[2:] or "3")
            put(p+".jt_packed", [n, k*rate//64+2], "U32")
            put(p+".jt_scale", [n])
            put(p+".jt_su", [k])
            put(p+".jt_cs", [k])
            put(p+".jt_ocol", [3], "I32", [0, k//2-1, k-1])
            put(p+".jt_wout", [n, 3], "F16")
        elif fmt in ("nv", "mx", "ct4", "ctnv"):
            nv = fmt in ("nv", "ctnv")
            ct = fmt.startswith("ct")
            put(p+(".weight_packed" if ct else ".weight"), [n, k//2], "U8")
            put(p+(".weight_scale" if ct else ".scales"), [n, k//(16 if nv else 32)],
                "F8_E4M3" if nv else "U8")
            if nv and ct:
                put(p+".weight_global_scale", [1])
        elif fmt.startswith("mx8"):
            packed = fmt == "mx8u32"
            put(p+".weight", [n, k//4 if packed else k], "U32" if packed else "F8_E4M3")
            put(p+".scales", [n, k//32], "U8")
        elif fmt == "b8":
            put(p+".weight", [n, k], "F8_E4M3")
            put(p+".weight_scale", [(n+127)//128, (k+127)//128])
        elif fmt == "cti":
            put(p+".weight", [n, k], "I8")
            put(p+".weight_scale", [n, 1])
        elif fmt == "affine":
            put(p+".weight", [n, k//4], "U32")
            put(p+".scales", [n, k//32])
            put(p+".biases", [n, k//32])
        else:
            put(p+"._weight_qdata", [n, k], "I8" if fmt == "aoi" else "F8_E4M3")
            put(p+"._weight_scale", [n, 1])
            if fmt == "aoi":
                put(p+"._weight_zero_point", [n], "I8")

        if signs:
            put(p+".signs", [k])

    put("model.embed_tokens.weight", [137, h])
    put("model.norm.weight", [h])
    for i, fmt in enumerate(formats):
        p = f"model.layers.{i}."
        put(p+"input_layernorm.weight", [h])
        put(p+"post_attention_layernorm.weight", [h])
        for name, n in (("q", width), ("k", kv*width//4), ("v", kv*width//4)):
            put(p+"self_attn."+name+"_proj.weight", [n, h])
        if norm:
            put(p+"self_attn.q_norm.weight", [norm])
        quant(p+"self_attn.o_proj", h, width, fmt)
        put(p+"self_attn.o_proj.bias", [h])
        if experts:
            put(p+"mlp.gate.weight", [experts, h])
            for name in ("gate", "up", "down"):
                n, k = (h, inter) if name == "down" else (inter, h)
                if fmt in ("cti", "aoi"):
                    for ex in range(experts):
                        quant(f"{p}mlp.experts.{ex}.{name}_proj", n, k, fmt)
                    continue
                q = p+"mlp.switch_mlp."+name+"_proj."
                word, group = down if name == "down" else (8, 32)
                put(q+"weight", [experts, n, k//word], "U32")
                put(q+"scales", [experts, n, k//group])
                put(q+"biases", [experts, n, k//group])
            continue
        if h == 512:
            quant(p+"mlp.gate_proj", inter, h, fmt)
        else:
            put(p+"mlp.gate_proj.weight", [inter, h])
        put(p+"mlp.up_proj.weight", [inter, h])
        put(p+"mlp.down_proj.weight", [h, inter])
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    (tmp / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + data)


# Compare codes and corresponding scale/bias for every element, including
# overlapping 12-bit JANGT states. A local group size may differ for INT8.
CHECK = r"""
static uint32_t code(const BeMatrix& w, size_t r, uint32_t c) {
    if (w.kind == MAT_FP4_MICRO)
        return (static_cast<const uint8_t*>(w.d_w)[(r*w.K+c)/2] >> (4*(c%2))) & 15;
    if (w.kind != MAT_JANGT) return static_cast<const uint8_t*>(w.d_w)[r*w.K+c];
    const uint32_t t = c/2, bit = t*w.bits - (w.bits%2)*(t%2);
    uint64_t pair;
    memcpy(&pair, static_cast<const uint32_t*>(w.d_w) + r*w.wpr + bit/32, 8);
    return (pair >> (bit%32)) & 4095;
}
static bool same(const BeMatrix& a, const BeMatrix& b, uint32_t ws, uint32_t rank, bool rows) {
    if (a.kind != b.kind || (a.kind != MAT_BLOCK_FP8 && a.bits != b.bits) || a.global_mult != b.global_mult ||
        a.N != b.N*(rows ? ws : 1) || a.K != b.K*(rows ? 1 : ws)) return false;
    uint32_t r0 = rows ? rank*b.N : 0, c0 = rows ? 0 : rank*b.K;
    if (a.d_bias && ((b.d_bias != nullptr) != (rows || rank == 0))) return false;
    if ((a.d_signs != nullptr) != (b.d_signs != nullptr) ||
        (a.d_signs && memcmp(a.d_signs+c0, b.d_signs, b.K*sizeof(float)))) return false;
    for (uint32_t r=0; r<b.N; ++r) {
        double ref = 0, local = 0;
        if (b.d_bias && a.d_bias[r+r0] != b.d_bias[r]) return false;
        if (b.kind == MAT_JANGT) {
            if (a.gs != b.gs || memcmp(static_cast<const uint16_t*>(a.d_b)+(r+r0)*a.gs,
                                       static_cast<const uint16_t*>(b.d_b)+r*b.gs, a.gs*2)) return false;
            for (uint32_t o=0; o<a.gs; ++o) {
                uint32_t col = a.d_jt_ocol[o] - c0;
                if (b.d_jt_ocol[o] != (col < b.K ? int32_t(col) : -1)) return false;
            }
        }
        for (uint32_t c=0; c<b.K; ++c) {
            if (code(a,r+r0,c+c0) != code(b,r,c)) return false;
            if (b.kind == MAT_BLOCK_FP8) {
                // One scale for every bits x gs block. A split may use smaller blocks.
                auto scale = [](const BeMatrix& w, uint32_t row, uint32_t col) {
                    return static_cast<float*>(w.d_s)[size_t(row/w.bits)*((w.K+w.gs-1)/w.gs) + col/w.gs];
                };
                if (scale(a,r+r0,c+c0) != scale(b,r,c)) return false;
            } else if (b.kind == MAT_JANGT) {
                if (static_cast<float*>(a.d_s)[r+r0] != static_cast<float*>(b.d_s)[r]) return false;
                if (a.d_signs[c+c0] != b.d_signs[c] || a.d_jt_cs[c+c0] != b.d_jt_cs[c]) return false;
            } else {
                size_t i = ((r+r0)*a.K+c+c0)/a.gs, j = (r*b.K+c)/b.gs;
                if (b.kind == MAT_JANG_AFFINE) {
                    // Exact FP64 dot product for the integer fixtures, including zero points.
                    auto dequant = [](const BeMatrix& w, size_t row, uint32_t col, size_t group) {
                        double sc = __bfloat162float(static_cast<__nv_bfloat16*>(w.d_s)[group]);
                        double bias = __bfloat162float(static_cast<__nv_bfloat16*>(w.d_b)[group]);
                        return code(w,row,col)*sc + bias;
                    };
                    double x = int((c+c0)%13) - 6;
                    ref += x * dequant(a,r+r0,c+c0,i);
                    local += x * dequant(b,r,c,j);
                    if (static_cast<uint16_t*>(a.d_s)[i] != static_cast<uint16_t*>(b.d_s)[j] ||
                        static_cast<uint16_t*>(a.d_b)[i] != static_cast<uint16_t*>(b.d_b)[j]) return false;
                } else if (static_cast<uint8_t*>(a.d_s)[i] != static_cast<uint8_t*>(b.d_s)[j]) return false;
            }
        }
        if (ref != local) return false;
    }
    return true;
}
"""

INSPECT = r"""
    bool ok = true;
    for (uint32_t ws : {2u,4u}) for (uint32_t rank=0; rank<ws; ++rank) {
        opts.tp_world_size = ws;
        opts.tp_rank = rank;
        opts.max_seq_len = 137;
        be_engine* local = nullptr;
        int status = be_engine_load(&opts, &local, nullptr);
        assert(status == BE_OK && local);
        if (!local->roce || comm.world_size != ws || comm.rank != rank) ok = false;
        for (size_t i=0; i<e->layers.size(); ++i) {
            const auto &a=e->layers[i], &b=local->layers[i];
            if (a.is_moe && a.moe_bits == 8) {
                // A whole 128x128 expert packs one group per row. The local
                // down projection uses smaller groups than gate and up.
                if (b.d_moe_gate_q) assert(b.moe_inter_loc % b.moe_gs == 0);
                assert(!b.d_moe_gate_q && b.exp_gate.size() == e->info.num_experts);
                for (size_t ex=0; ex<b.exp_gate.size(); ++ex) {
                    auto whole = [&](uint32_t* q, uint16_t* s, uint16_t* z) {
                        BeMatrix w;
                        w.kind = MAT_JANG_AFFINE;
                        w.N = w.K = w.gs = 128; w.bits = 8;
                        w.d_w = q+ex*128*32; w.d_s = s+ex*128; w.d_b = z+ex*128;
                        return w;
                    };
                    assert(same(whole(a.d_moe_gate_q,a.d_moe_gate_s,a.d_moe_gate_b),b.exp_gate[ex],ws,rank,true));
                    assert(same(whole(a.d_moe_up_q,a.d_moe_up_s,a.d_moe_up_b),b.exp_up[ex],ws,rank,true));
                    assert(same(whole(a.d_moe_down_q,a.d_moe_down_s,a.d_moe_down_b),b.exp_down[ex],ws,rank,false));
                }
            } else if (a.is_moe) {
                assert(b.moe_inter_loc*ws == a.moe_inter_loc);
                const uint32_t h = e->info.hidden_size, n = b.moe_inter_loc;
                auto check = [&](auto* src, auto* dst, bool down, size_t group) {
                    size_t span = (down ? n : h*n) / group;
                    for (size_t j=0; j<e->info.num_experts*(down ? h : 1); ++j)
                        assert(!memcmp(src+(j*ws+rank)*span, dst+j*span, span*sizeof(*src)));
                };
                check(a.d_moe_gate_q,b.d_moe_gate_q,false,8);
                check(a.d_moe_gate_s,b.d_moe_gate_s,false,32);
                check(a.d_moe_up_q,b.d_moe_up_q,false,8);
                check(a.d_moe_up_b,b.d_moe_up_b,false,32);
                check(a.d_moe_down_q,b.d_moe_down_q,true,8);
                check(a.d_moe_down_s,b.d_moe_down_s,true,32);
                check(a.d_moe_down_b,b.d_moe_down_b,true,32);
            }
            // 576 rows have five scale blocks, the last of them half full.
            if (a.gate_proj.kind == MAT_BLOCK_FP8 && a.gate_proj.bits > 1) assert(a.gate_proj.bits == 128);
            bool rows = a.is_moe || e->info.hidden_size != 512 || same(a.gate_proj,b.gate_proj,ws,rank,true);
            bool cols = same(a.o_proj,b.o_proj,ws,rank,false);
            if (i == 6 && a.o_proj.kind != MAT_MXFP8) cols = false;
            if (!rows || !cols) {
                fprintf(stderr,"TP%u rank %u layer %zu rows=%d cols=%d\n",ws,rank,i,rows,cols);
                ok = false;
            }
            const size_t kv = local->kv_heads_loc * e->info.head_dim;
            const size_t start = (rank*e->info.num_kv_heads/ws)*e->info.head_dim;
            if (b.k_proj.N != kv || memcmp(b.k_proj.d_w,
                static_cast<float*>(a.k_proj.d_w)+start*a.k_proj.K, kv*a.k_proj.K*4)) ok=false;
        }
        be_engine_free(local);
    }
    if (!ok) return 4;
"""


with TemporaryDirectory() as directory:
    tmp = Path(directory)
    # Test bad splits directly. Some tiny heads also fail the single-rank width check.
    build_loader(tmp, INSPECT, extra=CHECK, setup=r"""
    if (getenv("BAD_SPLIT")) {
        for (uint32_t ws : {2u,4u}) for (uint32_t rank=0; rank<ws; ++rank) {
            opts.tp_world_size = ws;
            opts.tp_rank = rank;
            be_engine* local = nullptr;
            if (be_engine_load(&opts, &local, nullptr) == BE_OK || local) return 3;
        }
        return 0;
    }
    """)
    for h, inter in ((512, 548), (137, 12)):
        model(tmp, h=h, inter=inter)
        subprocess.run([tmp/"loader", tmp], check=True)
    model(tmp, formats=["jt2", "jt3", "jt4", "jt5", "jt6"])
    subprocess.run([tmp/"loader", tmp, "buffered"], check=True)
    # 128 x 128 scale blocks. The splits start on a block edge, in its middle, or at a quarter of it.
    for width, inter in ((384, 384), (512, 512), (512, 576)):
        model(tmp, width=width, inter=inter, formats=["b8"])
        subprocess.run([tmp/"loader", tmp, "buffered"], check=True)
    model(tmp, h=128, inter=384, experts=3, formats=["nv"])
    subprocess.run([tmp/"loader", tmp, "buffered"], check=True)
    model(tmp, h=128, inter=128, experts=3, formats=["cti", "aoi"])
    subprocess.run([tmp/"loader", tmp, "buffered"], check=True)
    model(tmp, width=128, formats=["mx"], norm=32)
    subprocess.run([tmp/"loader", tmp, "buffered"], check=True)
    # Input signs come with affine weights and, through a separate path, with the others.
    model(tmp, formats=["affine", "nv", "ao8"], signs=True)
    subprocess.run([tmp/"loader", tmp, "buffered"], check=True)
    for args in [dict(width=128, formats=["mx"], norm=128),
                 dict(inter=160, experts=3, formats=["mx"]), dict(inter=317), dict(kv=3),
                 dict(width=128, formats=["jt"]), dict(width=32, formats=["mx"]),
                 dict(width=32, formats=["mx8"]), dict(width=1184, formats=["b8"]), dict(width=16, formats=["aoi"]),
                 dict(width=16, formats=["cti"])]:
        model(tmp, **args)
        p = subprocess.run([tmp/"loader", tmp, "buffered"], env={"BAD_SPLIT":"1"},
                           capture_output=True, text=True)
        assert p.returncode == 0 and "cannot split" in p.stderr, (args, p.returncode, p.stderr)
    # Packed experts whose down projection has other bits or groups, on one Spark and on more.
    for down in ((4, 32), (8, 64)):
        model(tmp, h=128, inter=384, experts=3, formats=["nv"], down=down)
        for env in ({}, {"BAD_SPLIT": "1"}):
            p = subprocess.run([tmp/"loader", tmp, "buffered"], env=env, capture_output=True, text=True)
            assert p.returncode == (0 if env else 1) and "switch_mlp mixes bits/groups" in p.stderr, (down, env, p.returncode, p.stderr)
