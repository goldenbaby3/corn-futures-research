"""Draw feature-range and directional-bias diagnostics from public result tables."""
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from .figures import setup, OUT, INK, SUB, TEAL, GOLD
from .residual import OUT as TABLES


def main():
    setup()
    drift = pd.read_csv(TABLES/"feature_drift.csv")
    score = pd.read_csv(TABLES/"scores.csv")
    score = score[score.period!="all"].copy()
    score["rate"] = 100*score.pred_up/score.signals
    rates = score.pivot(index="period",columns="model",values="rate")
    mean = 100*drift.groupby(["year","panel"]).share.mean().unstack()
    fig,(a,b) = plt.subplots(1,2,figsize=(12,5.4))
    fig.subplots_adjust(left=.065,right=.97,bottom=.22,top=.68,wspace=.25)
    fig.text(.058,.89,"输入分布和预测方向发生了什么变化？",fontsize=19,weight="bold")
    fig.text(.058,.805,"左图比较原始值与相对变化，右图比较固定门槛与滚动门槛。两项检查均使用全部样本外交易日。",
             color=SUB)
    ticks = np.arange(len(mean))
    for ax,df,names,labels,title,limit in [
        (a,mean,["A2","C1"],["原始输入","相对变化"],"特征超出训练范围的平均比例",26),
        (b,rates,["A2","C3"],["原分类器","残差 LSTM + 滚动门槛"],"预测上涨的交易日占比",100)]:
        for j,(name,color) in enumerate(zip(names,[GOLD,TEAL])):
            pos = ticks+(j-.5)*.35
            ax.bar(pos,df[name],width=.32,color=color,label=labels[j])
            for xx,v in zip(pos,df[name]):
                ax.text(xx,v+.018*limit,f"{v:.1f}",ha="center",fontsize=9,color=INK)
        ax.set_xticks(ticks,df.index)
        ax.set_ylim(0,limit)
        ax.yaxis.set_major_formatter("{x:.0f}%")
        ax.grid(axis="y",color="#e6ebec")
        ax.set_axisbelow(True)
        ax.set_title(title,loc="left",pad=12)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.12),frameon=False,ncol=2,fontsize=10)
    fig.text(.06,.033,"左图按 32 个特征等权计算。超出范围的比例受缩尾影响。右图反映预测方向的分布，不代表命中率。",color=SUB,fontsize=10)
    fig.savefig(OUT/"drift.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    main()
