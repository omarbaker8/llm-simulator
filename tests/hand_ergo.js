// Amazon Ergo: 72 hand calculations from config.json and tensor shapes, compared with calc.js. Usage: node tests/hand_ergo.js
global.window={};const P=require('path').join(__dirname,'..');require(P+'/data.js');const C=require(P+'/calc.js');const D=window.VRAM_DATA;
const M=D.models.find(m=>m.slug==='amazon-ergo'),GP=k=>D.gpus.find(g=>g.key===k),GiB=2**30;
const B={mode:'inference',quant:'mxfp4',kvQuant:'fp16',runtime:'vllm',numGpus:8,cluster:false,parallelism:'tensor',interconnect:'nvlink_gen5',batch:1,users:1,seq:8192,outputTokens:512,prefixShare:0,offload:false,offloadTarget:'cpu_ram',offloadFrac:0,offloadKv:false,spec:false,specDraft:1,specAccept:.7,specTokens:4,specType:'sequential',elec:.12,carbon:400,opt:{}};
const run=(gk,o={})=>C.calculate({...B,...o},M,GP(gk));const seg=(r,k)=>(r.memory.segments.find(s=>s.key===k)||{}).gib;
const tr=(r,k)=>{const t=r.trace.find(x=>x.k===k);return t?parseFloat(String(t.v).replace(/,/g,'').match(/[\d.]+/)[0]):NaN};
let bad=0,n=0;const T=(name,e,a,tol=0.5)=>{n++;const d=(a/e-1)*100,ok=Math.abs(d)<=tol;if(!ok)bad++;console.log(ok?'ok  ':'DIFF',name.padEnd(66),e.toPrecision(7).padStart(12),Number(a).toPrecision(7).padStart(12),(d>=0?'+':'')+d.toFixed(2)+'%')};
// ---- config.json literals ----
const h=8192,L=64,H=64,kvh=8,hd=128,V=262144,E=256,k=8,moeL=63;
const attn=L*(h*(H+2*kvh)*hd+H*hd*h),dense=2*h*32768,routed=moeL*E*2*h*4096,shared=moeL*2*h*8192,router=moeL*(h*E+E),norms=L*(2*hd+6*h)+moeL*(E*h+h)+h,tab=V*h;
const tot=attn+dense+routed+shared+router+norms+2*tab, kept=tot-routed-tab; // kept = always-run BF16 part incl. lm_head
const act=kept+routed*k/E;
console.log('--- parameters');
T('total',tot,C.geometry(M).P,.01);T('routed experts',routed,C.geometry(M).routed,.01);T('active matmul',act,C.geometry(M).Amm,.01);
console.log('--- weights, GB');
const w=(q,rt)=>C.weightBytes(C.geometry(M),q,rt)/1e9,rest=tot-2*tab;
T('FP32',tot*4/1e9,w('fp32','vllm'));T('BF16 (input table FP32)',(tot*2+tab*2)/1e9,w('fp16','vllm'));T('MXFP8',(routed*8.25/8+kept*2+tab*4)/1e9,w('fp8','vllm'));T('MXFP4',(routed*4.25/8+kept*2+tab*4)/1e9,w('mxfp4','vllm'));T('MXFP4 GGUF',(routed*4.25/8+(kept+tab)*2)/1e9,w('mxfp4','llamacpp'));
T('NVFP4 (same policy)',(routed*4.5/8+kept*2+tab*4)/1e9,w('nvfp4','vllm'));T('INT8',(rest*8.0625/8+tab*4)/1e9,w('int8','vllm'));T('INT4 AWQ',(rest*4.15625/8+tab*4)/1e9,w('int4','vllm'));T('MLX 4-bit',tot*4.5/8/1e9,w('int4','mlx'));
const G8=8.03e9,O8=128256*4096;for(const [q,b] of [['q8_0',8.5],['q6_k',6.56],['q5_k_m',5.70],['q5_k_s',5.57],['q4_k_m',4.89],['q4_k_s',4.67],['q4_0',4.64],['iq4_xs',4.46],['q3_k_l',4.30],['q3_k_m',4.00],['q3_k_s',3.64]]){const ob=q==='q8_0'?8.5:6.5625;const body=(G8*C.QUANTS[q].bpw-O8*ob)/(G8-O8);T('GGUF '+q,((tot-tab)*body+tab*ob)/8/1e9,w(q,'llamacpp'))}
console.log('--- KV cache');
const K=C.kvLayout(M,C.geometry(M));const kv=(t,b)=>(16*t+48*Math.min(t,512))*2*kvh*hd*b;
for(const t of [256,512,8192,131072,1048576])for(const b of [2,1])T(`one sequence ${t} tok, ${b} B (bytes)`,kv(t,b),C.kvBytesSeq(K,t,b),.001);
T('32 users 8,192 tok, FP8, per GPU TP8 (GiB)',32*kv(8192,1)/8/GiB,seg(run('b300_288',{users:32,kvQuant:'fp8'}),'kv'),.01);
T('32 users, half the prompt shared, per GPU (GiB)',(16*(3840+32*3840+32*512)+48*32*512)*2*kvh*hd*2/8/GiB,seg(run('b300_288',{users:32,prefixShare:.5}),'kv'),.01);
T('1M context FP16 TP16 (8 KV heads: shard by 8), per GPU',kv(1048576,2)/8/GiB,seg(run('b300_288',{numGpus:16,seq:1048576,outputTokens:1024}),'kv'),.01);
console.log('--- memory per GPU, 8x B300 vLLM default');
const r0=run('b300_288');const wT=routed*4.25/8+kept*2+tab*4;
const actB=(7680*(4*h+2*(8*4096+8192))*2+V*4)/8;
T('weights',wT/8/GiB,seg(r0,'weights'));T('kv',kv(8192,2)/8/GiB,seg(r0,'kv'),.01);T('activations',actB/GiB,seg(r0,'act'));T('total per GPU',(wT+kv(8192,2))/8/GiB+actB*1.03/GiB+.55+.75+.25,r0.memory.perGpu);T('budget',.9*267.7,r0.memory.capPerGpu);
console.log('--- decode step, ms');
const sl=(tp)=>{const s=4096/tp;return tp>1&&s<1024?.32+.68*s/1024:1};
const me=(tp,n)=>.75*(sl(tp)+(1-sl(tp))*Math.min(1,(n-1)/31));
const ar=(tp,n,bw,lat)=>2*L*(lat*1e-6+2*(tp-1)/tp*n*h*2/(bw*.7*1e9));
function dec({tp=8,n=1,bw=8000,eff=.80,step=.3,lus=120,q=4.25,ctx=7936,lbw=900,lat=8,kvs=8}){const t=1-(1-k/E)**n;const mem=((kept*2+routed*q/8*t/me(tp,n))/tp+n*kv(ctx,2)/kvs)/(bw*1e9*eff);return (mem+step*1e-3+L*lus*1e-6+ar(tp,n,lbw,lat))*1e3}
T('8x B300 vLLM, 1 user',dec({}),r0.perf.decodeStepMs);T('8x B300 SGLang, 1 user',dec({eff:.81,step:.25}),run('b300_288',{runtime:'sglang'}).perf.decodeStepMs);T('8x B300 TRT-LLM (4 us x 20)',dec({eff:.84,step:.2,lus:80}),run('b300_288',{runtime:'trtllm'}).perf.decodeStepMs);
T('4x B300 vLLM',dec({tp:4,kvs:4}),run('b300_288',{numGpus:4}).perf.decodeStepMs);T('8x B300 vLLM, 32 users',dec({n:32}),run('b300_288',{users:32}).perf.decodeStepMs);T('8x B300 vLLM MXFP8',dec({q:8.25}),run('b300_288',{quant:'fp8'}).perf.decodeStepMs);
T('8x MI300X vLLM xGMI',dec({bw:5300,eff:.8*.88,lbw:448,lat:12}),run('mi300x_192',{interconnect:'amd_xgmi'}).perf.decodeStepMs);
console.log('--- prefill');
// Only experts run on low-precision tensor cores; MXFP4 weights meet MXFP8 activations (vLLM #71117, SGLang fp8_fp4 kernel) = FP8 rate (2x)
const T0=7680,pAt=H*(16*T0*T0/2+48*512*(T0-256))*4*hd;
const ttft=(tf,tp,pf,xq)=>{const lin=2*T0*(kept+routed*k/E/xq);return (lin+pAt)/pf/(tf*1e12*tp/(1+.04*Math.log2(tp)))};
T('attention FLOPs + matmul FLOPs (TFLOP)',(2*act*T0+pAt)/1e12,tr(r0,'Prefill FLOPs'));
const com=(tp,c)=>ar(tp,c,900,8)+L*6e-6;
T('TTFT 8x B300 vLLM MXFP4 (ms)',ttft(2250,8,.55,2)*1e3+com(8,7680)*1e3+dec({}),r0.perf.ttft,1);
T('TTFT 8x B300 vLLM MXFP8 (ms)',ttft(2250,8,.55,2)*1e3+com(8,7680)*1e3+dec({q:8.25}),run('b300_288',{quant:'fp8'}).perf.ttft,1);
T('TTFT 16x B300 vLLM BF16 (ms)',ttft(2250,16,.55,1)*1e3+com(16,7680)*1e3+run('b300_288',{quant:'fp16',numGpus:16}).perf.decodeStepMs,run('b300_288',{quant:'fp16',numGpus:16}).perf.ttft,1);
console.log('--- official DSpark draft (3,238,110,721 params, BF16, 5 layers, 8 KV heads, 32,768 window)');
const sp=run('b300_288',{spec:true,specDraft:3.238,specTokens:8,specType:'parallel',specAccept:.85});
T('draft weights + KV per GPU (GiB)',(3238110721*2/8+5*8192*2*kvh*hd*2/8)/GiB,seg(sp,'draft'),1);
console.log('--- fine-tuning, r=16');
const ftb={mode:'finetuning',ftQuant:'fp16',seq:2048,outputTokens:1,numGpus:8,loraRank:16,gradSteps:1,numSamples:1000,tokensPerSample:2048,numEpochs:1,opt:{optimizer_type:'adamw',zero_stage:3,flash_attention:true,gradient_checkpointing:true,gradient_checkpointing_ratio:1}};
const lora=16*(L*((h+10240)+(h+h))+moeL*2*(E*(h+4096)+(h+8192))+2*(h+32768));
T('LoRA parameters',lora,seg(run('b300_288',{...ftb,ftMethod:'lora'}),'lora')*8*GiB/4,.05);
T('LoRA frozen weights, GB total',(tot*2+tab*2)/1e9,seg(run('b300_288',{...ftb,ftMethod:'lora'}),'weights')*8*GiB/1e9,.05);
T('QLoRA weights, GB total',((tot-2*tab)*4.127/8+tab*2+tab*4)/1e9,seg(run('b300_288',{...ftb,ftMethod:'qlora'}),'weights')*8*GiB/1e9,.1);
T('Full FT weights+grads+optim+master, GB',(tot*16)/1e9,['weights','grads','optim'].reduce((a,x)=>a+seg(run('b300_288',{...ftb,ftMethod:'full'}),x),0)*8*GiB/1e9,.5);
const swA=512*(1-512/4096);T('LoRA train FLOPs per token (GFLOP)',(2*act*3+4*(16*1024+48*swA)*H*hd*4)/1e9,tr(run('b300_288',{...ftb,ftMethod:'lora'}),'FLOPs / token'));
console.log('--- power');
T('watts 8x B300',8*1100*Math.min(1,.2+.5*((tr(r0,'Memory time'))/r0.perf.decodeStepMs)*.8),r0.watts,1);T('cost $/h',r0.watts/1000*.12,r0.energy.elecPerHour,.01);
console.log('--- extra paths');
// pipeline: 8 stages, 1 user. No all-reduce; MoE multiplier 2.5 off tensor-parallel; hop = latency + h*2 bytes
{const r=run('b300_288',{parallelism:'pipeline'});const mem=(kept*2+routed*4.25/8/32/.75+kv(7936,2))/(8000e9*.8);const hop=7*(8e-6+h*2/900e9);
T('8x B300 pipeline decode step',(mem+.3e-3+L*15e-6+hop)*1e3,r.perf.decodeStepMs,.5);T('pipeline weights per GPU',wT/8/GiB,seg(r,'weights'),.01)}
{const r=run('b300_288',{users:64});const t=1-(31/32)**64;const pf=ttft(2250,8,.55,2)+com(8,7680);T('64 users: decode + shared prefill, ms',dec({n:64})+64/512*pf*1e3,r.perf.stepMs,.5);T('64 users: total tokens/s',64/((dec({n:64})/1e3)+64/512*pf),r.perf.throughput,.5);T('64 users: queued first token, ms',64*pf*1e3+dec({n:64}),r.perf.ttftQueued,.5);}
{const r=run('rtx_6000_blackwell_server_96',{runtime:'llamacpp',parallelism:'pipeline',interconnect:'pcie5',seq:640,outputTokens:128});
const mem=(kept*2+routed*4.25/8/32/.75+kv(576,2))/(1597e9*.74);T('8x RTX PRO 6000 Server llama.cpp decode, ms',(mem+.35e-3+L*25e-6+7*(18e-6+h*2/52e9))*1e3,r.perf.decodeStepMs,.5)}
{const r=run('b300_288',{offload:true,offloadFrac:.25});T('25% offloaded: weights left per GPU',wT*.75/8/GiB,seg(r,'weights'),.01);
const rd=kept*2+routed*4.25/8/32;const mem=((kept*2+routed*4.25/8/32/me(8,1))*.75/8+kv(7936,2)/8)/(8000e9*.8);T('25% offloaded: decode step, ms',(mem+rd*.25/(25e9*8)+.3e-3+L*120e-6+ar(8,1,900,8))*1e3,r.perf.decodeStepMs,.5)}
{const o={spec:true,specDraft:3.24,specTokens:8,specType:'parallel',specAccept:.85};const r=run('b300_288',o);const En=(1-.85**9)/.15;
const dkv=5*8192*2*kvh*hd*2;const ratio=dkv/kv(8192,2);const td=(3238110721*2/8+kv(7936,2)/8*ratio)/(8000e9*.8)+.15e-3+5*6e-6;
const n=9,tc=1-(31/32)**n;const vm=((kept*2+routed*4.25/8*tc/me(8,n))/8+kv(7936,2)/8)/(8000e9*.8);const tv=vm+.3e-3+L*120e-6+ar(8,n,900,8);
T('DSpark draft: tokens/s',En/(td+tv),r.perf.tps,.5)}
{const r=run('b300_288',{...ftb,ftMethod:'lora',numGpus:16});const f=2*act*3+4*(16*1024+48*swA)*H*hd*4;const tps0=.42*.92*2250e12*16/f;
const tokS=2048*16;const commS=.3*15/16*(lora*4+3*tot*4)/(900e9);console.log('LoRA ZeRO-3 16 GPUs fits?',r.memory.pct.toFixed(0)+'%');if(r.perf){T('LoRA training tokens/s',tokS/(tokS/tps0+commS),r.perf.trainTps,.5)}}
{const r=run('b300_288',{seq:1048576,outputTokens:1024,kvQuant:'fp8'});T('1M context FP8: KV per GPU GiB',kv(1048576,1)/8/GiB,seg(r,'kv'),.01);const p=1048576-1024;const at=H*(16*p*p/2+48*512*(p-256))*4*hd;const cp=(2*p*(kept+routed/32/2)+at)/.55/(2250e12*8/1.12);const ch=p/16384;T('1M context: first token, seconds',cp+64*L*6e-6+[...Array(64)].map((_,i)=>ar(8,16384,900,8)).reduce((a,b)=>a+b)+r.perf.decodeStepMs/1e3,r.perf.ttft/1e3,1)}
console.log(n,'checks,',bad,'differ');
if(bad)process.exitCode=1;
