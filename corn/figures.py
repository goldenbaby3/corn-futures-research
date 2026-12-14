"""Generate the portfolio figures from local cached data and evaluation tables."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager, dates as md
import numpy as np
import pandas as pd
from .data import quotes
from .stats import BEGIN, RELAX

OUT = Path("figures")
INK, TEAL, GOLD, RED = "#153348", "#007970", "#c57513", "#ad4937"
SUB = "#516a79"
FONTS = ["Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei"]


def setup():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in FONTS if f in fonts), None)
    if not font:
        raise RuntimeError("Install Noto Sans CJK SC to render the Chinese charts.")
    plt.rcParams.update({"font.family":font, "font.size":11, "text.color":INK,
                         "xtick.color":SUB,"ytick.color":SUB,"axes.unicode_minus":False,
                         "axes.spines.top":False,"axes.spines.bottom":False,
                         "axes.spines.left":False,"axes.spines.right":False,
                         "xtick.major.size":0, "ytick.major.size":0})
    OUT.mkdir(exist_ok=True)


def canvas(title, note):
    fig, ax = plt.subplots(2,1,figsize=(12,6.7))
    fig.subplots_adjust(top=.79, bottom=.11, left=.085, right=.96, hspace=.47)
    fig.text(.07,.905,title,fontsize=20,weight="bold")
    fig.text(.07,.841,note,color=SUB,fontsize=11)
    for a in ax:
        a.grid(axis="y",color="#dde6e8", lw=.7)
        a.set_axisbelow(True)
        a.margins(x=.005)
    return fig, ax


def overview():
    q = quotes("C0")
    fig,(a,b) = canvas("大连玉米期货  /  价格与日内波动",
                       "2016—2023    ·    阴影标记 2020.01.23 至 2022.12.06 的疫情观察期    ·    数据来自新浪财经 C0")
    for ax in [a,b]:
        ax.axvspan(pd.Timestamp(BEGIN),pd.Timestamp(RELAX),color="#fbebcd", alpha=.75)
        ax.xaxis.set_major_locator(md.YearLocator())
        ax.xaxis.set_major_formatter(md.DateFormatter("%Y"))
    a.plot(q.index,q.c,color=TEAL,lw=1.6)
    a.set_title("连续合约收盘价（元 / 吨）",loc="left",fontsize=12)
    b.plot(q.index,(q.c/q.o-1).abs().rolling(20).mean()*1e4,color=INK,lw=1.5)
    b.set_title("过去 20 个交易日的平均绝对日内收益（基点）",loc="left",fontsize=12)
    fig.savefig(OUT/"market.png",dpi=145)


def compare():
    p = pd.read_csv("results/predictions.csv",index_col=0,parse_dates=True)
    fig,(a,b) = canvas("方向预测与成本检验  /  样本外",
                       "2019—2023    ·    上图为最近 60 个交易日，下图使用全期信号    ·    预测绝对值超过 6 个基点时交易")
    sub = p.tail(60)
    a.bar(np.arange(len(sub)),sub.y*1e4,color="#9ab3bf",label="实际日内收益")
    a.plot(np.arange(len(sub)),sub.Attention*1e4,color=RED,lw=2,label="LSTM + 时间注意力")
    a.set_xticks(np.arange(0,60,7),sub.index.strftime("%m/%d")[::7])
    a.set_title("日内收益（基点）",loc="left",fontsize=12)
    a.legend(ncol=2,frameon=False,loc="upper right",fontsize=10,bbox_to_anchor=(1,1.22))
    pos = np.sign(p.Attention)*(abs(p.Attention)>.0006)
    for t,c,color,label in [("y",0,TEAL,"C0 · 无成本"),("y",3,GOLD,"C0 · 单边 3 bp"),
                            ("fixed",3,INK,"固定月合约 · 单边 3 bp")]:
        wealth = (1+p[t]*pos-abs(pos)*2*c/1e4).cumprod()
        b.plot(p.index,wealth,color=color,lw=1.5,label=label)
    b.xaxis.set_major_locator(md.YearLocator())
    b.xaxis.set_major_formatter(md.DateFormatter("%Y"))
    b.legend(ncol=3,frameon=False,loc="upper right",fontsize=10,bbox_to_anchor=(1,1.22))
    b.set_title("模拟净值（初始为 1）",loc="left",fontsize=12)
    fig.savefig(OUT/"signals.png",dpi=145)


def quality():
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    m = pd.read_csv("results/quality/trade_sources.csv")
    z = np.select([m.origin.eq("unavailable"), m.origin.eq("qty_kg"), m.estimated],
                  [0,1,2], default=3)
    colors = ["#e0e6ea", "#e2a342", "#6e97b4", TEAL]
    names = ["缺失", "数量字段估算", "净重字段估算", "净重未标估算"]
    fig = plt.figure(figsize=(12,5.2))
    fig.text(.06,.88,"中国玉米进口  /  每个月的重量来自哪里？",fontsize=19,weight="bold")
    fig.text(.06,.8,"96 个月均取得进口金额。补采和单位核验后，可用重量由 78 个月增至 89 个月。",color=SUB)
    a = fig.add_axes([.095,.17,.6,.55])
    a.imshow(z.reshape(8,12),cmap=ListedColormap(colors),aspect="auto",vmin=0,vmax=3)
    a.set_xticks(range(12), [f"{i}月" for i in range(1,13)])
    a.set_yticks(range(8),range(2016,2024))
    for x in np.arange(.5,12):
        a.axvline(x,color="white",lw=2)
    for y in np.arange(.5,8):
        a.axhline(y,color="white",lw=2)
    a.legend(handles=[Patch(color=colors[k],label=f"{names[k]}  ·  {(z==k).sum()}") for k in [3,2,1,0]],
             loc="center left",bbox_to_anchor=(1.04,.5),frameon=False,labelspacing=1.3)
    fig.text(.095,.032,"来源  UN Comtrade  /  HS 1005     ·     灰色月份仍保留金额，缺失重量不当作零吨。",fontsize=10,color=SUB)
    fig.savefig(OUT/"quality.png",dpi=145)


if __name__ == "__main__":
    setup()
    overview()
    compare()
    quality()
