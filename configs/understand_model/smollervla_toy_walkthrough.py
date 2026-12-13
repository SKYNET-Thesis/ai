"""
SmollerVLA-R4 toy walkthrough: SAME formulas as smollervla_train.py / SmollerVLA_architecture.html, tiny dimensions,
deterministic (no random numbers) so you can reproduce every value. NOT the real model's output.

Toy sizes (real size in brackets):
  raw state 2 -> padded A_s=3 [6 -> 32]; action real 2 -> padded A=3 [6 -> 32]; chunk T=2 [50]
  LFM feature dim D=2 [1024]; prefix tokens L=4 [161]; P=L+1=5 [162]; state_proj out S=4 [960]
  expert E=4 [480]; H=2 query heads, Hkv=1, Dh=2 (GQA 2:1) [15/5/64]; Kd=Hkv*Dh=2 [320]; FFN=4 [1280]
  layers NL=2: layer0 self-attn, layer1 cross-attn [16]; Euler steps n=2 [10]
STAND-INS (same as the HTML): the frozen LFM tower + LM layers (features given as numbers), no RoPE, causal suffix mask.
"""
import numpy as np, math
np.set_printoptions(precision=4, suppress=True, linewidth=140)
def W(r, c, a, b, k):            # deterministic weight matrix [r,c], entries in {-0.3..0.3}
    return np.array([[((a*i + b*j + k) % 7 - 3) / 10 for j in range(c)] for i in range(r)])
def bvec(n, k): return np.array([((k + 2*i) % 5 - 2) / 20 for i in range(n)])
def lin(x, w, b=None): return x @ w + (0 if b is None else b)   # weights stored [in,out]
sig = lambda z: 1/(1+np.exp(-z)); silu = lambda z: z*sig(z)
def rms(x, eps=1e-6): return x/np.sqrt((x**2).mean(-1, keepdims=True)+eps)
def ln(x, eps=1e-5): m=x.mean(-1,keepdims=True); v=x.var(-1,keepdims=True); return (x-m)/np.sqrt(v+eps)
def softmax(z): z=z-z.max(-1,keepdims=True); e=np.exp(z); return e/e.sum(-1,keepdims=True)
def show(name, x): print(f"{name} {tuple(np.shape(x))}\n{np.round(x,4)}\n")

print("="*20, "S0 state normalise + pad")
raw=np.array([0.5,0.4]); mu=np.array([0.1,-0.2]); sd=np.array([1.0,2.0])
s=(raw-mu)/sd; s_pad=np.concatenate([s,[0.0]]); show("s_norm",s); show("s_pad",s_pad)

print("="*20, "S1 token pooling (N=3 tokens -> 2), exact adaptive_avg_pool1d")
vis=np.array([[1.0,0.0],[0.0,2.0],[3.0,1.0]]); N=3; M=2
pooled_vis=np.stack([vis[math.floor(i*N/M):math.ceil((i+1)*N/M)].mean(0) for i in range(M)])
print("bins:",[(math.floor(i*N/M),math.ceil((i+1)*N/M)) for i in range(M)]); show("vis_pooled",pooled_vis)

print("="*20, "S2 prefix sequence = [label, vis0, vis1, task]  (frozen LM layers = STAND-IN: identity)")
label=np.array([[0.5,-0.5]]); task=np.array([[-1.0,1.0]])
feats=np.concatenate([label,pooled_vis,task]); mask=np.ones(4); L=4; show("feats",feats)

print("="*20, "S3 conditioner")
Ws=W(3,4,1,2,0); bs=bvec(4,0)                                   # state_proj 3->4
sf=lin(s_pad,Ws,bs); show("state_proj sf",sf)
Wm=W(2,2,2,1,1); bm=bvec(2,1)
z=lin(feats,Wm,bm); show("mapper pre-act z",z); a=silu(z); show("SiLU(z)",a); x=ln(a); show("LayerNorm -> x",x)
Wb=W(4,2,1,1,2); bb=bvec(2,2); tok=lin(sf,Wb,bb); show("state token",tok)
x=np.concatenate([x,tok[None]]); m=np.concatenate([mask,[1.0]]); show("x (P=5)",x)
pooled=(x*m[:,None]).sum(0)/max(m.sum(),1); show("masked mean pooled",pooled)
W1=W(2,3,1,3,1); b1=bvec(3,1); W2=W(3,2,2,2,0); b2=bvec(2,0)
h=silu(lin(pooled,W1,b1)); show("gate hidden",h); g=sig(lin(h,W2,b2)); show("gates g (2 layers)",g)
Wkv=W(2,4,3,1,2); bkv=bvec(4,2); kv=lin(x,Wkv,bkv); k0,v0=kv[:,:2],kv[:,2:]; show("k0",k0); show("v0",v0)
layer_bias=np.zeros((2,2,2))
K=[(k0+layer_bias[l,0])*g[l] for l in range(2)]; V=[(v0+layer_bias[l,1])*g[l] for l in range(2)]
for l in range(2): show(f"K_cache layer{l} [P,Kd] (=[1,Hkv,P,Dh])",K[l]); show(f"V_cache layer{l}",V[l])

print("="*20, "S4 flow-matching pair (training)")
act_mu=np.array([0.0,1.0]); act_sd=np.array([2.0,0.5]); a_raw=np.array([[1.0,1.5],[-1.0,1.25]])
a=np.concatenate([(a_raw-act_mu)/act_sd,np.zeros((2,1))],1); show("a normalised+padded",a)
eps=np.array([[0.5,-1.0,0.3],[-0.4,0.2,1.1]]); t=0.6
xt=t*eps+(1-t)*a; ut=eps-a; show("x_t",xt); show("u_t",ut); print("check x_t - t*u_t == a:",np.allclose(xt-t*ut,a),"\n")

# expert weights
E,H,Hkv,Dh,F,T=4,2,1,2,4,2
Win=W(3,4,1,1,3); bin_=bvec(4,3); Wt1=W(8,4,2,1,0); bt1=bvec(4,0); Wt2=W(4,4,1,2,1); bt2=bvec(4,1)
def time_emb(t,dim=4):
    f=np.linspace(0,1,dim//2); per=4e-3*(4.0/4e-3)**f; ang=2*math.pi*t/per; return np.concatenate([np.sin(ang),np.cos(ang)])
def embed(xt,t):
    ae=lin(xt,Win,bin_); te=np.tile(time_emb(t),(T,1)); h=lin(np.concatenate([ae,te],1),Wt1,bt1)
    return ae,te,lin(silu(h),Wt2,bt2)
layers=[]
for l in range(2):
    d=dict(Wq=W(4,4,1,2,l),Wo=W(4,4,2,1,l+1),Wg=W(4,4,1,1,l)*0.2,bg=np.full(4,4.0),Wgate=W(4,F,1,2,l),Wup=W(4,F,2,1,l),Wdn=W(F,4,1,1,l))
    if l==0: d.update(Wk=W(4,2,1,1,0),Wv=W(4,2,2,1,1))     # self-attn: Linear(E->Kd)
    else:    d.update(Wk=W(2,2,1,2,1),Wv=W(2,2,2,2,0))     # cross-attn: Linear(Kd->Kd) on the cache
    layers.append(d)
Wout=W(4,3,1,2,1); bout=bvec(3,1)

def expert(xt,t,verbose=False):
    ae,te,h=embed(xt,t)
    if verbose: show("action_in_proj(x_t)",ae); show("time_emb (same row repeated)",te[:1]); show("suffix h0 [T,E]",h)
    for l,d in enumerate(layers):
        u=rms(h); q=(u@d["Wq"]).reshape(T,H,Dh).transpose(1,0,2)            # [H,T,Dh]
        if l==0:
            ke=(u@d["Wk"]); ve=(u@d["Wv"]); Kf=np.concatenate([K[0],ke]); Vf=np.concatenate([V[0],ve])
            mk=np.zeros((T,P+T)); mk[:,P:]=np.triu(np.full((T,T),-1e9),1)     # causal over the suffix
        else:
            Kf=K[1]@d["Wk"]; Vf=V[1]@d["Wv"]; mk=np.zeros((T,P))
        sc=np.einsum("htd,pd->htp",q,Kf)/math.sqrt(Dh)+mk; pr=softmax(sc); Y=np.einsum("htp,pd->htd",pr,Vf)  # Hkv=1 -> shared
        Y=Y.transpose(1,0,2).reshape(T,H*Dh); gate=sig(u@d["Wg"]+d["bg"]); Yg=Y*gate
        h=h+Yg@d["Wo"]; u2=rms(h); h=h+(silu(u2@d["Wgate"])*(u2@d["Wup"]))@d["Wdn"]
        if verbose:
            print(f"--- expert layer {l} ({'self' if l==0 else 'cross'}), keys={Kf.shape[0]}")
            show("u=RMSNorm(h)",u); show("Q head0 [T,Dh]",q[0]); show("K used",Kf); show("scores/sqrt(Dh)+mask, head0",sc[0]); show("softmax rows, head0",pr[0])
            show("Y (concat heads)",Y); show("G1 gate sigmoid(Wu+4)",gate); show("Y*gate",Yg); show("h after layer",h)
    return lin(rms(h),Wout,bout)
P=5
print("="*20, "S5-S7 forward pass at t=0.6"); v=expert(xt,t,True); show("v_theta",v)
print("="*20, "S7 training loss")
se=(ut-v)**2; show("(u_t - v)^2",se); print("mean over all 3 dims:",se.mean().round(4),"| mean over 2 real dims:",se[:,:2].mean().round(4),"\n")
print("="*20, "S8 inference (2 Euler steps, cache reused)")
x=eps.copy()
for i in range(2):
    ti=1-i/2; vi=expert(x,ti); xn=x-vi/2; print(f"step {i}: t={ti}"); show(" v",vi); show(" x_new = x - v/2",xn); x=xn
out=x[:,:2]*act_sd+act_mu; show("crop to 2 real dims, then *sigma+mu = final action [T,2]",out)
