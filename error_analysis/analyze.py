"""Reproduce the aggregate and per-turn Kaggle error analysis."""
from hashlib import sha256
from pathlib import Path
import json
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
archive = ROOT / "hinglish-results.zip"
target_file = ROOT / "data/processed/targets.csv"
with zipfile.ZipFile(archive) as z:
    frames = {Path(n).stem: pd.read_csv(z.open(n)) for n in z.namelist()}
scores, classes, contrasts, changes, recency, summary = (
    frames[key] for key in ("scores", "per_class", "contrasts", "emotion_changes", "recency", "summary")
)
all_targets = pd.read_csv(target_file, keep_default_na=False)
test = all_targets.query("split == 'test'").copy()
conditions = ["current", "same", "other", "both"]
labels = sorted(test.gold.unique())
n = len(test)
seeds = [13, 42, 87]
assert n == 1332 and test.turn_id.is_unique
assert set(zip(scores.condition, scores.seed)) == {(c, s) for c in conditions for s in seeds}
assert len(scores) == 12 and scores.targets.eq(n).all()

def save(table, name):
    table.to_csv(OUT / (name + ".csv"), index=False, float_format="%.8f")

def equal(left, right):
    np.testing.assert_allclose(left, right, rtol=0, atol=1e-8)

def integer_hits(frame):
    values = frame.accuracy * frame.targets
    equal(values, values.round())
    return values.round().astype(int)

scores["errors"] = n - integer_hits(scores)
changes["errors"] = changes.targets - integer_hits(changes)
for row in scores.itertuples():
    key = (row.condition, row.seed)
    part = classes.set_index(["condition", "seed"]).sort_index().loc[key].set_index("label").loc[labels]
    equal(part.support, test.gold.value_counts().loc[labels])
    equal(part.f1.mean(), row.macro_f1)
    sub = changes.set_index(["condition", "seed"]).sort_index().loc[key].set_index("group")
    equal(sub.loc["changed", "targets"], test.gold.ne(test.same_gold).sum())
    equal(sub.targets.sum(), n)
    equal(sub.errors.sum(), row.errors)
    if row.condition in ("same", "other"):
        lag = recency.set_index(["condition", "seed"]).sort_index().loc[key].set_index("lag")
        equal(lag.targets, test[row.condition + "_lag"].value_counts().loc[lag.index])
        equal(np.average(lag.accuracy, weights=lag.targets), row.accuracy)
for row in summary.itertuples():
    values = scores[scores.condition.eq(row.condition)].macro_f1
    equal([row.mean, row.std, row.count], [values.mean(), values.std(), len(values)])
for row in contrasts.itertuples():
    means = scores.groupby("condition").macro_f1.mean()
    equal(row.difference_f1_points, 100 * (means[row.left] - means[row.right]))
save(scores, "run_errors")
save(contrasts, "paired_contrasts")
f1 = classes.pivot_table(index="label", columns="condition", values="f1")[conditions] * 100
f1["same_minus_other"] = f1.same - f1.other
f1["both_minus_same"] = f1.both - f1.same
f1.insert(0, "test_turns", test.gold.value_counts())
save(f1.reset_index(), "class_scores_and_differences")
sub = changes.groupby(["group", "condition"]).agg(targets=("targets","first"),
    mean_accuracy=("accuracy","mean"), mean_errors=("errors","mean")).reset_index()
save(sub, "emotion_change_errors")
recency["lag_band"] = pd.cut(recency.lag,[0,1,2,3,np.inf],labels=["1","2","3","4+"])
recency["correct"] = integer_hits(recency)
recency["baseline_correct"] = (recency.current_accuracy * recency.targets).round().astype(int)
r = recency.groupby(["condition","lag_band","seed"], observed=True)[
    ["targets","correct","baseline_correct"]].sum()
r["gain_points"] = 100 * (r.correct - r.baseline_correct) / r.targets
save(r.reset_index(), "recency_by_seed")
save(r.groupby(["condition","lag_band"], observed=True).agg(targets=("targets","first"),
    mean_gain_points=("gain_points","mean")).reset_index(), "recency_summary")
# These two reference rules use gold annotations unavailable to the classifier.
rules = {"train_majority": [all_targets.query("split == 'train'").gold.mode().iat[0]] * n,
         "copy_same_gold": test.same_gold, "copy_other_gold": test.other_gold}
reference = []
for rule, pred in rules.items():
    reference.append(dict(rule=rule, correct=int(test.gold.eq(pred).sum()), targets=n,
        accuracy=test.gold.eq(pred).mean(), macro_f1=f1_score(test.gold, pred, labels=labels,
        average="macro", zero_division=0)))
save(pd.DataFrame(reference), "label_reference_rules")
for source in ("same", "other"):
    counts = pd.crosstab(test[source+"_gold"], test.gold).reindex(index=labels, columns=labels,
                                                                fill_value=0)
    save(counts.reset_index(), source + "_gold_transitions")

fig, ax = plt.subplots(figsize=(7.1, 4))
delta = f1.same_minus_other.sort_values()
ax.barh(delta.index.str.title(), delta, color=["#a14b30" if x < 0 else "#21647b" for x in delta])
ax.axvline(0, color="black", linewidth=.8)
ax.set_xlabel("Same minus Other (F1 points, mean of three seeds)")
ax.set_title("The effect of speaker context varies by emotion", loc="left")
for spine in ("top","right"):
    ax.spines[spine].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "context_by_emotion.png", dpi=210)
plt.close(fig)
log = dict(inputs={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
    for p in (archive, target_file)}, seed_ids=seeds, conditions=conditions,
    test_turns=n, eligible_dialogues=test.dialogue_id.nunique(), eligible_episodes=test.episode.nunique(),
    checks=["complete grid", "class support and macro-F1", "subgroup counts and errors",
            "lag counts and weighted accuracy", "seed mean and SD", "paired contrast point estimates"],
    )

# Reconcile per-turn files, including context identities, with the prepared data.
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
pred_archive = ROOT / "hinglish-predictions.zip"
ids = ["split","turn_id","dialogue_id","gold","same_id","other_id","same_lag","other_lag"]
views = {}
test = test.set_index("turn_id", drop=False)
details, pairs, matrices = [], [], []
with zipfile.ZipFile(pred_archive) as z:
    for c in conditions:
        for seed in seeds:
            raw = pd.read_csv(z.open(f"{c}_s{seed}/predictions.csv"),keep_default_na=False)
            expected = all_targets.query("split in ['val','test']").set_index("turn_id",drop=False)
            assert raw.turn_id.is_unique and set(raw.turn_id)==set(expected.index)
            assert raw[ids].reset_index(drop=True).equals(expected.loc[raw.turn_id,ids].reset_index(drop=True))
            assert raw.seed.eq(seed).all() and raw.condition.eq(c).all() and raw.predicted.isin(labels).all()
            pr = raw.set_index("turn_id").loc[test.index,"predicted"]
            views[c,seed] = pr
            p, r, f, support = precision_recall_fscore_support(test.gold,pr,labels=labels,zero_division=0)
            ref = classes.query("condition == @c and seed == @seed").set_index("label").loc[labels]
            equal(f,ref.f1)
            equal(pr.eq(test.gold).mean(), scores.query("condition == @c and seed == @seed").accuracy.iat[0])
            cm = confusion_matrix(test.gold,pr,labels=labels)
            for i, label in enumerate(labels):
                details.append(dict(condition=c,seed=seed,label=label,support=support[i],
                    predicted=cm[:,i].sum(),correct=cm[i,i],precision=p[i],recall=r[i],f1=f[i]))
                for j, guess in enumerate(labels):
                    matrices.append(dict(condition=c,seed=seed,gold=label,predicted=guess,count=cm[i,j]))
save(pd.DataFrame(details),"precision_recall")
matrix = pd.DataFrame(matrices)
save(matrix,"confusion_counts")
for left,right in (("same","other"),("same","current"),("same","both")):
    for seed in seeds:
        a,b = [views[c,seed].eq(test.gold) for c in (left,right)]
        pairs.append(dict(left=left,right=right,seed=seed,left_only=(a&~b).sum(),
            right_only=(b&~a).sum(),both_correct=(a&b).sum(),both_wrong=(~a&~b).sum()))
save(pd.DataFrame(pairs),"paired_turn_outcomes")

# Same bootstrap convention as the Kaggle evaluator; second pass changes the cluster only.
cirows = []
codes = pd.Categorical(test.gold,categories=labels).codes.astype(int)
for unit in ["dialogue_id","episode"]:
    group, names = pd.factorize(test[unit])
    draws = np.random.default_rng(2024).multinomial(len(names),np.full(len(names),1/len(names)),size=2000)
    resamples = {}
    for c in conditions:
        results = []
        for seed in seeds:
            guess = pd.Categorical(views[c,seed],categories=labels).codes.astype(int)
            counts = np.zeros((len(names),8,8),int)
            np.add.at(counts,(group,codes,guess),1)
            boot = (draws @ counts.reshape(len(names),64)).reshape(-1,8,8)
            denom = boot.sum(1) + boot.sum(2)
            results.append(np.divide(2*boot.diagonal(axis1=1,axis2=2),denom,
                out=np.zeros_like(denom,dtype=float),where=denom>0).mean(axis=1))
        resamples[c] = np.mean(results,axis=0)
    for row in contrasts.itertuples():
        lo,hi=np.quantile(100*(resamples[row.left]-resamples[row.right]),[.025,.975])
        if unit=="dialogue_id":
            equal([lo,hi],[row.ci_low,row.ci_high])
        cirows.append(dict(cluster=unit,clusters=len(names),left=row.left,right=row.right,
            f1_points=row.difference_f1_points,ci_low=lo,ci_high=hi))
save(pd.DataFrame(cirows),"bootstrap_sensitivity")

# Normalize whitespace and case only. Repeated short replies can be legitimate.
def normalize(text):
    return text.str.casefold().str.split().str.join(" ")
train = all_targets.query("split == 'train'")
seen = normalize(test.text).isin(set(normalize(train.text)))
seen_triples = set(zip(*(normalize(train[col]) for col in ["text","same_text","other_text"])))
triple_seen = [key in seen_triples for key in zip(*(normalize(test[col]) for col in ["text","same_text","other_text"]))]
overlap = []
for title,mask in [("seen target text",seen),("new target text",~seen)]:
    for c in conditions:
        for seed in seeds:
            prediction = views[c,seed][mask]
            overlap.append(dict(subset=title,condition=c,seed=seed,targets=mask.sum(),
              accuracy=prediction.eq(test.gold[mask]).mean(),macro_f1=f1_score(test.gold[mask],
              prediction,labels=labels,average="macro",zero_division=0)))
save(pd.DataFrame(overlap),"text_overlap")
wide = test[["episode","dialogue_id","speaker","text","gold","same_text","same_gold","other_text","other_gold","same_lag","other_lag"]].copy()
for c in conditions:
    for seed in seeds:
        wide[f"{c}_{seed}"] = views[c,seed]
    wide[c+"_hits"] = sum(views[c,s].eq(test.gold).astype(int) for s in seeds)
save(wide.reset_index(),"turn_audit")
strata = {"Same wins vs Other":(wide.same_hits==3)&(wide.other_hits==0),
          "Other wins vs Same":(wide.other_hits==3)&(wide.same_hits==0),
          "Both loses vs Same":(wide.same_hits==3)&(wide.both_hits==0),
          "All conditions miss":wide[[c+"_hits" for c in conditions]].sum(axis=1)==0}
# Fixed selection rule: SHA-256 order with a fixed salt, three per stratum,
# unique dialogue across the sample. Strata can overlap before sampling.
samples = []
used = set()
for title, mask in strata.items():
    candidates = sorted(wide.index[mask],key=lambda t:sha256(f"review-13/{title}/{t}".encode()).digest())
    chosen = 0
    for t in candidates:
        case = wide.loc[t]
        if case.dialogue_id in used:
            continue
        used.add(case.dialogue_id)
        samples.append(dict(stratum=title,eligible_before_sampling=len(candidates),turn_id=t,**case.to_dict()))
        chosen += 1
        if chosen==3: break
save(pd.DataFrame(samples),"review_sample")
log["inputs"][pred_archive.name]=sha256(pred_archive.read_bytes()).hexdigest()
log["checks"] += ["all 12 runs and 2496 validation/test IDs per run aligned to targets",
                  "test prediction accuracy and all per-class F1 reproduced",
                  "all five original dialogue-bootstrap intervals reproduced"]
log.update(repeated_target_text=int(seen.sum()),repeated_target_context_triples=int(sum(triple_seen)),
           eligible_test_episodes_seen_in_train=int(test.episode.isin(train.episode).groupby(test.episode).all().sum()),
           qualitative_strata={name:int(mask.sum()) for name,mask in strata.items()})
(OUT/"audit.json").write_text(json.dumps(log,indent=2)+"\n")

# Row normalization weights every gold class equally in the display.
pooled = matrix.query("condition == 'same'").pivot_table(
    index="gold", columns="predicted", values="count", aggfunc="sum").loc[labels, labels]
rates = pooled.div(pooled.sum(axis=1),axis=0)*100
fig,ax = plt.subplots(figsize=(7.8,5.6))
im = ax.imshow(rates,vmin=0,vmax=75,cmap="Blues")
ax.set_xticks(range(8),labels,rotation=35,ha="right")
ax.set_yticks(range(8),[f"{label} ({test.gold.eq(label).sum()})" for label in labels])
ax.set_xlabel("Predicted emotion")
ax.set_ylabel("Gold emotion (unique test turns)")
ax.set_title("Where Same-speaker predictions go wrong",loc="left")
for i in range(8):
    for j in range(8):
        v=rates.iloc[i,j]
        ax.text(j,i,f"{v:.0f}",ha="center",va="center",color="white" if v>43 else "#16242e")
fig.colorbar(im,ax=ax,label="Percent within gold emotion")
fig.tight_layout()
fig.savefig(OUT/"same_confusion.png",dpi=210)
plt.close(fig)

# Audit errors on each turn, requiring all three seeds to agree on correctness.
seed_stability = []
for c in conditions:
    for hits in range(4):
        seed_stability.append(dict(condition=c,seeds_correct=hits,turns=(wide[c+"_hits"]==hits).sum()))
save(pd.DataFrame(seed_stability),"seed_stability")
