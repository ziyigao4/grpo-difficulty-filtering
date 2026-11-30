"""
Re-creates the figures in results/figures/ from numbers transcribed from the raw eval/step logs
(the same numbers as results/final_results.md). Use src/analyze.py instead when raw artifacts are available.
  python results/plot_from_transcribed.py
"""
import os
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"), exist_ok=True)
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
C={"A":"#4C72B0","B":"#8172B2","C":"#DD8452","D":"#55A868","E":"#C44E52","F":"#937860"}; N={"A":"A baseline","B":"B drop (skip zero-adv compute)","C":"C drop+refill (DAPO)","D":"D history skip","E":"E skip-only (A grad)","F":"F renorm-only (B grad, full compute)"}
BASE={"gsm8k":0.626,"math":0.512}
ck={ # run: [(GPU h, gsm8k pass@1, math pass@1)]   (500 problems each, n=4)
"A_s0":[(1.2,.742,.537),(2.4,.751,.538),(3.6,.761,.565),(4.8,.764,.550),(5.9,.772,.550),(6.0,.770,.559)],
"A_s1":[(1.2,.747,.536),(2.4,.740,.534),(3.6,.758,.536),(4.7,.754,.548),(5.9,.763,.556),(6.0,.757,.553)],
"C_s0":[(1.7,.731,.543),(3.7,.736,.542),(5.7,.754,.543),(6.0,.751,.545)],
"C_s1":[(1.7,.752,.545),(3.7,.737,.542),(5.8,.755,.545),(6.0,.755,.551)],
"D_s0":[(1.2,.742,.546),(2.4,.747,.536),(3.6,.751,.551),(4.9,.761,.555),(6.0,.759,.553)],
"D_s1":[(1.2,.749,.542),(2.4,.754,.542),(3.6,.768,.555),(4.9,.758,.544),(6.0,.765,.560)],
"A_s2":[(1.2,.757,.545),(2.4,.753,.549),(3.6,.747,.544),(4.8,.748,.562),(5.9,.751,.568),(6.0,.748,.558)],
"B_s0":[(0.8,.760,.534),(1.6,.739,.537),(2.2,.746,.546),(2.9,.758,.547),(3.5,.749,.562),(4.1,.761,.561),(4.7,.758,.557),(5.2,.772,.553),(5.8,.772,.560),(6.0,.773,.565)],
"B_s1":[(0.8,.744,.539),(1.5,.756,.537),(2.2,.750,.534),(2.9,.759,.552),(3.5,.771,.556),(4.1,.766,.564),(4.7,.776,.569),(5.3,.773,.559),(5.9,.784,.543),(6.0,.780,.552)],
"C_s2":[(1.7,.744,.549),(3.6,.747,.537),(5.7,.756,.563),(6.0,.753,.559)],
"D_s2":[(1.2,.750,.545),(2.4,.748,.542),(3.6,.749,.553),(4.8,.762,.565),(6.0,.761,.573)]}
ck.update({
"B_s2":[(0.8,.750,.549),(1.6,.743,.539),(2.3,.758,.538),(2.9,.754,.546),(3.5,.760,.554),(4.1,.756,.564),(4.7,.767,.555),(5.3,.762,.569),(5.9,.765,.561),(6.0,.766,.562)],
"E_s0":[(0.8,.738,.540),(1.6,.754,.538),(2.3,.743,.538),(2.9,.745,.544),(3.6,.754,.558),(4.2,.767,.556),(4.8,.768,.555),(5.3,.773,.556),(5.9,.759,.554),(6.0,.762,.556)],
"E_s1":[(0.8,.741,.538),(1.6,.742,.539),(2.3,.753,.534),(2.9,.767,.542),(3.6,.756,.541),(4.2,.764,.558),(4.8,.771,.565),(5.4,.784,.564),(6.0,.782,.565),(6.0,.781,.567)],
"F_s0":[(1.2,.750,.541),(2.4,.745,.545),(3.6,.759,.570),(4.8,.757,.570),(5.9,.751,.568),(6.0,.745,.561)],
"F_s1":[(1.2,.736,.551),(2.4,.749,.545),(3.6,.751,.543),(4.8,.762,.554),(5.9,.761,.561),(6.0,.760,.546)]})
SEEDS={"A":(0,1,2),"B":(0,1,2),"C":(0,1,2),"D":(0,1,2),"E":(0,1),"F":(0,1)}
fig,axes=plt.subplots(1,2,figsize=(12,4.6))
for j,ds in enumerate(["gsm8k","math"]):
    ax=axes[j]
    for cfg in "ABCD":
        seeds=[[(0,BASE[ds])]+[(h,v[j]) for h,*v in ck[f"{cfg}_s{s}"]] for s in SEEDS[cfg]]
        g=np.linspace(0,6,61); ys=np.stack([np.interp(g,*zip(*sd)) for sd in seeds])
        for sd in seeds: ax.plot(*zip(*sd[1:]),"o",ms=3,alpha=.4,color=C[cfg])
        ax.plot(g,ys.mean(0),color=C[cfg],lw=2,label=N[cfg]); ax.fill_between(g,ys.min(0),ys.max(0),color=C[cfg],alpha=.18,lw=0)
    ax.axhline(BASE[ds],color="gray",ls=":",label="base model")
    ax.set_title(f"{ds.upper()} test pass@1 (500 problems, n=4)"); ax.set_xlabel("cumulative GPU hours"); ax.set_ylabel("pass@1"); ax.grid(alpha=.3)
axes[0].legend(fontsize=8); fig.suptitle("Main figure: accuracy vs compute (mean over seeds: A-D 3, E/F 2; band = min-max)"); fig.tight_layout(); fig.savefig("fig_main_real.png",dpi=150)

dyn={ # run: "h,p,reward,cumtokM" every 25 steps
"A_s0":"0.30,0.74,0.65 0.60,0.49,0.80 0.91,0.49,0.79 1.21,0.45,0.80 1.50,0.44,0.81 1.80,0.41,0.82 2.10,0.40,0.84 2.40,0.43,0.81 2.70,0.45,0.83 3.00,0.36,0.85 3.30,0.41,0.83 3.60,0.38,0.84 3.89,0.35,0.85 4.18,0.34,0.87 4.47,0.39,0.84 4.77,0.33,0.86 5.05,0.33,0.88 5.34,0.32,0.88 5.64,0.30,0.85 5.93,0.32,0.87 6.01,0.28,0.89",
"A_s1":"0.30,0.74,0.66 0.60,0.46,0.79 0.90,0.47,0.81 1.20,0.47,0.81 1.51,0.48,0.80 1.81,0.41,0.82 2.11,0.42,0.81 2.41,0.44,0.80 2.70,0.45,0.84 3.00,0.41,0.84 3.29,0.41,0.82 3.58,0.41,0.83 3.87,0.33,0.89 4.16,0.38,0.84 4.46,0.35,0.86 4.74,0.31,0.88 5.03,0.32,0.87 5.32,0.29,0.85 5.61,0.34,0.88 5.90,0.32,0.86 6.00,0.34,0.86",
"C_s0":"0.37,0.70,0.65 0.82,0.47,0.80 1.26,0.47,0.79 1.71,0.45,0.80 2.18,0.42,0.82 2.66,0.40,0.83 3.17,0.36,0.85 3.66,0.40,0.84 4.15,0.40,0.83 4.68,0.32,0.85 5.20,0.35,0.85 5.72,0.30,0.88 6.00,0.31,0.88",
"C_s1":"0.36,0.76,0.66 0.81,0.47,0.79 1.27,0.45,0.81 1.75,0.41,0.83 2.23,0.43,0.82 2.71,0.37,0.81 3.21,0.36,0.85 3.71,0.38,0.83 4.20,0.35,0.86 4.73,0.33,0.86 5.26,0.32,0.85 5.79,0.29,0.87 6.02,0.21,0.89",
"D_s0":"0.30,0.69,0.66 0.60,0.46,0.80 0.91,0.46,0.80 1.21,0.44,0.80 1.50,0.45,0.82 1.81,0.62,0.70 2.12,0.60,0.71 2.42,0.60,0.70 2.73,0.60,0.72 3.05,0.56,0.74 3.34,0.41,0.80 3.65,0.47,0.80 3.95,0.47,0.78 4.25,0.44,0.79 4.56,0.48,0.77 4.86,0.43,0.80 5.16,0.41,0.81 5.46,0.46,0.80 5.77,0.45,0.76 6.01,0.43,0.79",
"B_s0":"0.44,0.59,0.73 0.83,0.46,0.80 1.19,0.42,0.82 1.56,0.41,0.83 1.91,0.38,0.84 2.25,0.36,0.85 2.57,0.34,0.86 2.89,0.30,0.85 3.20,0.31,0.89 3.51,0.29,0.87 3.82,0.29,0.86 4.11,0.26,0.90 4.40,0.24,0.90 4.68,0.22,0.90 4.97,0.26,0.89 5.24,0.23,0.91 5.52,0.23,0.90 5.80,0.23,0.91 6.00,0.20,0.91",
"B_s1":"0.44,0.60,0.73 0.82,0.45,0.81 1.19,0.43,0.81 1.55,0.38,0.82 1.90,0.40,0.84 2.25,0.39,0.83 2.58,0.33,0.86 2.90,0.32,0.87 3.23,0.34,0.85 3.53,0.29,0.87 3.83,0.29,0.87 4.13,0.27,0.90 4.43,0.29,0.87 4.72,0.27,0.89 5.02,0.28,0.88 5.32,0.27,0.89 5.60,0.23,0.90 5.89,0.24,0.90 6.00,0.24,0.88",
"D_s1":"0.30,0.74,0.66 0.60,0.46,0.79 0.90,0.48,0.81 1.20,0.45,0.81 1.50,0.48,0.79 1.82,0.64,0.70 2.13,0.60,0.70 2.44,0.57,0.70 2.74,0.59,0.75 3.04,0.56,0.74 3.34,0.43,0.79 3.64,0.49,0.79 3.94,0.41,0.82 4.25,0.47,0.76 4.56,0.47,0.80 4.86,0.44,0.82 5.16,0.43,0.78 5.46,0.44,0.78 5.75,0.45,0.79 6.01,0.43,0.77"}
fig,axes=plt.subplots(1,3,figsize=(15,4.3))
for run,s in dyn.items():
    a=np.array([[float(v) for v in t.split(",")] for t in s.split()]); ls="-" if run.endswith("0") else "--"
    axes[0].plot(a[:,0],a[:,1],ls,color=C[run[0]],label=run); axes[1].plot(a[:,0],a[:,2],ls,color=C[run[0]],label=run)
axes[0].set_title("p = valid-group fraction (first round, 25-step mean; B 50-step)"); axes[1].set_title("train reward (25-step mean; B 50-step)")
for ax in axes[:2]: ax.set_xlabel("GPU hours"); ax.grid(alpha=.3)
axes[0].legend(fontsize=7,ncol=3)
G={"A":14.14,"B":13.93,"C":39.37,"D":14.46}; U={"A":28.46,"B":9.30,"C":29.99,"D":29.16}; cf=list("ABCD")
axes[2].bar(cf,[G[c] for c in cf],color=[C[c] for c in cf],alpha=.5,label="G generate+score"); axes[2].bar(cf,[U[c] for c in cf],bottom=[G[c] for c in cf],color=[C[c] for c in cf],label="U update")
for i,c in enumerate(cf): axes[2].text(i,G[c]+U[c]+1,f"{G[c]+U[c]:.0f}s",ha="center")
axes[2].set_title("seconds per step (C: 3.07 generation rounds/step)"); axes[2].legend(fontsize=8); axes[2].grid(alpha=.3,axis="y")
fig.tight_layout(); fig.savefig("fig_dynamics_real.png",dpi=150)

pk={"base":[.506,.615,.701,.772,.830,.878,.913],"A_s0":[.557,.641,.711,.773,.827,.872,.910],"C_s0":[.552,.635,.707,.769,.823,.867,.900],"D_s0":[.561,.645,.715,.775,.828,.869,.897],"B_s0":[.564,.648,.716,.776,.831,.877,.907]}
ks=[1,2,4,8,16,32,64]; fig,axes=plt.subplots(1,2,figsize=(12,4.3))
for t,v in pk.items():
    kw=dict(color="k",ls=":") if t=="base" else dict(color=C[t[0]])
    axes[0].plot(ks,v,marker="o",ms=3,label=t,**kw); axes[1].plot(ks,np.array(v)-np.array(pk["base"]),marker="o",ms=3,label=t,**kw)
for ax in axes: ax.set_xscale("log",base=2); ax.set_xlabel("k"); ax.grid(alpha=.3); ax.legend(fontsize=8)
axes[0].set_title("MATH-500 subset pass@k (300 problems, n=64)"); axes[1].set_title("pass@k minus base"); axes[1].axhline(0,color="gray",lw=1)
fig.tight_layout(); fig.savefig("fig_passk_real.png",dpi=150)

fig,axes=plt.subplots(1,2,figsize=(12,4.6))
for j,ds in enumerate(["gsm8k","math"]):
    ax=axes[j]
    for cfg in "ABEF":
        seeds=[[(0,BASE[ds])]+[(h,v[j]) for h,*v in ck[f"{cfg}_s{s}"]] for s in SEEDS[cfg]]
        g=np.linspace(0,6,61); ys=np.stack([np.interp(g,*zip(*sd)) for sd in seeds])
        ls="--" if cfg in "EF" else "-"
        ax.plot(g,ys.mean(0),ls,color=C[cfg],lw=2,label=N[cfg]); ax.fill_between(g,ys.min(0),ys.max(0),color=C[cfg],alpha=.12,lw=0)
    ax.axhline(BASE[ds],color="gray",ls=":",label="base model")
    ax.set_title(f"{ds.upper()} pass@1: why does B win?"); ax.set_xlabel("cumulative GPU hours"); ax.set_ylabel("pass@1"); ax.grid(alpha=.3)
axes[0].legend(fontsize=8); fig.suptitle("Ablation: E (same gradient as A, skips zero-adv compute) tracks B; F (B's normalizer, full compute) tracks A")
fig.tight_layout(); fig.savefig("fig_ablation_real.png",dpi=150)
