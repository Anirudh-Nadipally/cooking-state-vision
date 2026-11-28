"""Build the README figure from committed counts. Run from the repository root."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

root = Path(__file__).resolve().parents[1] / "results"
gate = json.loads((root/"detail_gate.json").read_text())["models"]["finetuned"]["conditions"]
conditions = {"clean": "Original", "dim": "Dimmed", "detail_56": "56×56 detail",
              "motion_15": "15px motion blur", "low_detail": "28×28 detail",
              "dim_low_detail": "Dim + 28×28", "blank": "Blank"}
policies = [("matched_confidence", "Confidence only"), ("confidence_and_detail", "Confidence + image detail")]
colors = ["#18736b", "#b8422e", "#e3e8e8"]
fig, axes = plt.subplots(1, 2, figsize=(11.1, 5.25), sharey=True)
fig.patch.set_facecolor("white")
for ax, (key, title) in zip(axes, policies):
    ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=12)
    for y, condition in enumerate(conditions):
        r = gate[condition][key]
        left = 0
        for field, color in zip(("correct_accepted","wrong_accepted","deferred"),colors):
            value = r[field]
            ax.barh(y, value, left=left, height=0.55, color=color)
            if value >= 42:
                ax.text(left + value/2, y, str(value), ha="center", va="center",
                        color="#243435" if field=="deferred" else "white", fontsize=9)
            left += value
    ax.set_xlim(0,802)
    ax.set_yticks(range(len(conditions)), list(conditions.values()), fontsize=10)
    ax.set_xticks([0,200,400,600,802])
    ax.tick_params(axis="both", length=0, pad=6, labelcolor="#39494a")
    ax.spines[:].set_visible(False)
axes[0].invert_yaxis()
fig.subplots_adjust(left=.125,right=.98,top=.73,bottom=.19,wspace=.08)
fig.text(.025,.94,"Which predictions does the model keep?",fontsize=19,weight="bold",color="#122e2a")
fig.text(.025,.865,"Fine-tuned DINOv2  ·  Same 802 test images in each row  ·  Policies matched on clean validation coverage",fontsize=10.5,color="#405954")
fig.legend([Patch(color=c) for c in colors],["Correct and accepted","Wrong and accepted","Deferred"],
           loc="lower center",bbox_to_anchor=(.5,.015),ncol=3,frameon=False,fontsize=10)
fig.savefig(root/"figures"/"visibility_gate.png",dpi=150,facecolor="white")
