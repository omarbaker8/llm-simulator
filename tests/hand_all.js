// Checks every text model against its real Hugging Face config (tests/real-data/huggingface/config_facts.json, read 2026-12-03)
// and hand-calculates its KV cache and weight size. Usage: node tests/hand_all.js
const fs = require('fs'), path = require('path');
global.window = {}; const P = path.join(__dirname, '..'); require(P + '/data.js'); const C = require(P + '/calc.js');
const F = JSON.parse(fs.readFileSync(path.join(__dirname, 'real-data/huggingface/config_facts.json')));
let n = 0, bad = 0;
const ok = (name, want, got, tol = 0) => { n++; const pass = typeof want === 'number' ? Math.abs(got - want) <= Math.abs(want) * tol : got === want; if (!pass) { bad++; console.log('DIFF', name, 'real', want, 'ours', got); } };
for (const m of window.VRAM_DATA.models) {
  const f = F[m.slug]; if (!f) continue;
  const G = C.geometry(m), K = C.kvLayout(m, G), mla = G.mla;
  const same = (k, mine) => { if (f[k] != null && mine != null) ok(`${m.slug} ${k}`, f[k], mine); };
  same('layers', m.num_of_layers); same('hidden', m.hidden_dim_size); same('heads', m.num_attention_heads); same('vocab', m.vocab_size);
  same('experts', m.num_of_experts); same('active', m.num_of_active_experts); same('moe_ffn', m.moe_ffn_intermediate_size);
  if (mla) same('kv_latent', m.kv_latent_dim); else { same('kv_heads', m.num_key_value_heads); same('head_dim', m.attention_head_dim); }
  if (m.uses_sliding_window) same('window', m.sliding_window_size);
  if (f.layer_types) {
    const cnt = (re) => Object.entries(f.layer_types).reduce((a, [k, v]) => a + (re.test(k) ? v : 0), 0);
    if (!m.kv_source_layer_count) ok(`${m.slug} sliding layers`, cnt(/slid/), K.swa);
    ok(`${m.slug} linear layers`, cnt(/linear|mamba|conv/), K.lin);
  }
  // Plain full-attention models: KV per token by hand = 2 x layers x KV heads x head size x 2 bytes.
  if (!mla && !K.swa && !K.lin && !K.groups && !m.kv_source_layer_count && f.kv_heads && f.layers && f.heads && f.hidden) {
    const hd = f.head_dim || f.hidden / f.heads;
    ok(`${m.slug} KV bytes for 8,192 tokens`, 2 * f.layers * f.kv_heads * hd * 2 * 8192, C.kvBytesSeq(K, 8192, 2), 1e-9);
  }
  // BF16 weights by hand = parameters x 2 bytes (Ergo keeps its word table in 4 bytes), plus unread vision / lookup parameters.
  const pr = Number(m.num_of_params) * 1e9, un = Number(m.num_of_unread_params || 0) * 1e9;
  ok(`${m.slug} BF16 weight bytes`, pr * 2 + un * 2 + (m.embed_fp32 ? m.vocab_size * m.hidden_dim_size * 2 : 0), C.weightBytes(G, 'fp16', 'vllm'), 1e-9);
}
console.log(`${Object.keys(F).length} models, ${n} checks, ${bad} differ`);
if (bad) process.exitCode = 1;
