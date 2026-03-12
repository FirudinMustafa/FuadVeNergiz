import ast, json, os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, ConfusionMatrixDisplay)
import joblib

warnings.filterwarnings("ignore")
os.makedirs("output", exist_ok=True)
os.makedirs("output/plots", exist_ok=True)

print("=" * 60)
print("STEP 1 - Preprocessing & Visualization")
print("=" * 60)

df = pd.read_excel("transactions_2009_2011_FINAL.xlsx")
df["items_list"] = df["Items"].apply(ast.literal_eval)
df = df.dropna(subset=["CustomerID"])
df["CustomerID"] = df["CustomerID"].astype(int).astype(str)
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
df["YearMonth"] = df["InvoiceDate"].dt.to_period("M")

print(f"Total transactions : {len(df):,}")
print(f"Unique customers   : {df['CustomerID'].nunique():,}")
print(f"Unique invoices    : {df['Invoice'].nunique():,}")
print(f"Date range         : {df['InvoiceDate'].min().date()} -> {df['InvoiceDate'].max().date()}")

monthly = df.groupby("YearMonth").size().reset_index(name="count")
monthly["YearMonthStr"] = monthly["YearMonth"].astype(str)
fig, ax = plt.subplots(figsize=(12, 4))
ax.bar(monthly["YearMonthStr"], monthly["count"], color="#4C72B0", edgecolor="white")
ax.set_title("Monthly Transaction Volume", fontsize=14, fontweight="bold")
ax.set_xlabel("Month"); ax.set_ylabel("# Transactions")
plt.xticks(rotation=45, ha="right", fontsize=8)
plt.tight_layout()
plt.savefig("output/plots/monthly_transactions.png", dpi=120); plt.close()

all_items_all = [item for basket in df["items_list"] for item in basket]
item_counts = pd.Series(all_items_all).value_counts().head(15)
fig, ax = plt.subplots(figsize=(10, 5))
item_counts.sort_values().plot(kind="barh", ax=ax, color="#55A868")
ax.set_title("Top 15 Most Frequent Products", fontsize=14, fontweight="bold")
ax.set_xlabel("Frequency")
plt.tight_layout()
plt.savefig("output/plots/top_products.png", dpi=120); plt.close()

df["basket_size"] = df["items_list"].apply(len)
fig, ax = plt.subplots(figsize=(9, 4))
df["basket_size"].clip(upper=20).value_counts().sort_index().plot(
    kind="bar", ax=ax, color="#C44E52", edgecolor="white")
ax.set_title("Basket Size Distribution (capped at 20)", fontsize=14, fontweight="bold")
ax.set_xlabel("# Items in Basket"); ax.set_ylabel("# Transactions")
plt.tight_layout()
plt.savefig("output/plots/basket_size.png", dpi=120); plt.close()

top_countries = df["Country"].value_counts().head(10)
fig, ax = plt.subplots(figsize=(9, 4))
top_countries.plot(kind="bar", ax=ax, color="#8172B2", edgecolor="white")
ax.set_title("Top 10 Countries by Transaction Count", fontsize=14, fontweight="bold")
ax.set_xlabel("Country"); ax.set_ylabel("# Transactions")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("output/plots/top_countries.png", dpi=120); plt.close()

# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 2 - Association Rule Mining (Data-Leakage-Free)")
print("=" * 60)

# Define time periods
max_month   = df["YearMonth"].max()
label_month = max_month      # Dec 2011 — true holdout labels
prev_month  = max_month - 1  # Nov 2011 — live (prediction-time) features

# ✅ FIX 1: Mine rules ONLY from history — exclude the label month (Dec 2011).
#    This prevents the model from "seeing the future" during rule discovery.
df_history = df[df["YearMonth"] < label_month]

customer_monthly_hist = (
    df_history.groupby(["CustomerID", "YearMonth"])["items_list"]
    .apply(lambda baskets: list(set(item for b in baskets for item in b)))
    .reset_index(name="basket")
)
all_baskets = customer_monthly_hist["basket"].tolist()
print(f"  Baskets for rule mining (pre-{label_month}): {len(all_baskets):,}")

te = TransactionEncoder()
te_array = te.fit_transform(all_baskets)
basket_df = pd.DataFrame(te_array, columns=te.columns_)

print("  Running Apriori (min_support=0.02, max_len=3)...")
# ✅ FIX 2: max_len=3 → antecedent has at most 2 items, consequent 1 item
#    This matches the assignment format: {Item1, Item2} → {Item3}
frequent_items = apriori(basket_df, min_support=0.02, use_colnames=True, max_len=3)
print(f"  Frequent itemsets found: {len(frequent_items):,}")

rules = association_rules(frequent_items, metric="confidence", min_threshold=0.3)
# ✅ FIX 3: Keep only single-item consequents (assignment: one item on right side)
rules = rules[rules["consequents"].apply(len) == 1]
rules = rules.sort_values("lift", ascending=False).reset_index(drop=True)
print(f"  Association rules found: {len(rules):,}")
print(rules[["antecedents", "consequents", "support", "confidence", "lift"]].head(10).to_string())

rules_json = []
for _, row in rules.head(50).iterrows():
    rules_json.append({
        "antecedents": list(row["antecedents"]),
        "consequents": list(row["consequents"]),
        "support":     round(row["support"], 4),
        "confidence":  round(row["confidence"], 4),
        "lift":        round(row["lift"], 4),
    })
with open("output/top_rules.json", "w") as f:
    json.dump(rules_json, f, indent=2)

fig, ax = plt.subplots(figsize=(9, 5))
sc = ax.scatter(rules["support"], rules["confidence"],
                c=rules["lift"], cmap="RdYlGn", alpha=0.7, s=40)
plt.colorbar(sc, ax=ax, label="Lift")
ax.set_title("Association Rules — Support vs Confidence (colour = Lift)",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Support"); ax.set_ylabel("Confidence")
plt.tight_layout()
plt.savefig("output/plots/rules_scatter.png", dpi=120); plt.close()

# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 3 - Feature Engineering (Sliding-Window)")
print("=" * 60)

# ✅ FIX 4: Target item = most frequent item in history data.
#    Previously this was the top rule's consequent (random / unstable).
all_hist_items = [item for basket in all_baskets for item in basket]
item_freq_hist = pd.Series(all_hist_items).value_counts()
top_consequent = item_freq_hist.index[0]
print(f"  Target item: '{top_consequent}'  (most frequent in history)")

top_rules = rules.head(100)

rule_items = set()
for _, rule in top_rules.iterrows():
    rule_items.update(rule["antecedents"])
    rule_items.update(rule["consequents"])
rule_items = sorted(rule_items)

# Pre-compute rule column names once (avoids re-joining in the inner loop)
rule_cols = []
for _, rule in top_rules.iterrows():
    ant_str = "+".join(sorted(rule["antecedents"]))
    con_str = "+".join(sorted(rule["consequents"]))
    rule_cols.append((set(rule["antecedents"]), f"rule_{ant_str}_to_{con_str}"))

print(f"  Item binary features   : {len(rule_items)}")
print(f"  Rule satisfaction flags: {len(rule_cols)}")

# Build full customer-month basket mapping (including Dec 2011 for test labels)
cust_month_items: dict = {}
for (cid, ym), grp in df.groupby(["CustomerID", "YearMonth"]):
    cust_month_items[(cid, ym)] = set(
        item for basket in grp["items_list"] for item in basket
    )

def build_feature_row(bought: set) -> dict:
    row = {item: int(item in bought) for item in rule_items}
    for ant_set, col in rule_cols:
        row[col] = int(ant_set.issubset(bought))
    return row

# ✅ FIX 5: Sliding-window approach — generates many more training samples
#    and gives a proper temporal holdout (Nov→Dec is never seen during training).
#
#    Training pairs : (T, T+1) for all consecutive months within history
#                     → Dec 2009→Jan 2010, Jan 2010→Feb 2010, … Oct 2011→Nov 2011
#    Test pair      : Nov 2011 → Dec 2011  (true unseen holdout)

hist_months = sorted(df_history["YearMonth"].unique())

feature_rows_train: list[dict] = []
feature_rows_test:  list[dict] = []

# Training: all consecutive month pairs inside history
for i in range(len(hist_months) - 1):
    feat_m = hist_months[i]
    lbl_m  = hist_months[i + 1]

    feat_custs = {cid for (cid, ym) in cust_month_items if ym == feat_m}
    lbl_buyers = {cid for (cid, ym) in cust_month_items if ym == lbl_m}

    for cid in feat_custs & lbl_buyers:
        bought      = cust_month_items[(cid, feat_m)]
        bought_next = cust_month_items.get((cid, lbl_m), set())
        row = build_feature_row(bought)
        row["label"] = int(top_consequent in bought_next)
        feature_rows_train.append(row)

# Test: Nov 2011 → Dec 2011
feat_custs_test = {cid for (cid, ym) in cust_month_items if ym == prev_month}
lbl_buyers_test = {cid for (cid, ym) in cust_month_items if ym == label_month}

for cid in feat_custs_test & lbl_buyers_test:
    bought      = cust_month_items[(cid, prev_month)]
    bought_next = cust_month_items.get((cid, label_month), set())
    row = build_feature_row(bought)
    row["label"] = int(top_consequent in bought_next)
    feature_rows_test.append(row)

train_df = pd.DataFrame(feature_rows_train)
test_df  = pd.DataFrame(feature_rows_test)
feature_cols = [c for c in train_df.columns if c != "label"]

print(f"  Training samples : {len(train_df):,}  ({len(hist_months)-1} month-pair windows, Dec 2009 - Nov 2011)")
print(f"  Test samples     : {len(test_df):,}  (Nov->Dec 2011 holdout)")
print(f"  Feature columns  : {len(feature_cols)}")
print(f"  Train label dist :\n{train_df['label'].value_counts().to_string()}")
print(f"  Test  label dist :\n{test_df['label'].value_counts().to_string()}")

X_train = train_df[feature_cols]
y_train = train_df["label"]
X_test  = test_df[feature_cols]
y_test  = test_df["label"]

# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 4 - Training Random Forest Classifier")
print("=" * 60)

clf = RandomForestClassifier(n_estimators=200, max_depth=8,
                              class_weight="balanced", random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
y_prob = clf.predict_proba(X_test)[:, 1]

print(classification_report(y_test, y_pred, target_names=["No", "Yes"]))

try:
    auc = roc_auc_score(y_test, y_prob)
    print(f"  ROC-AUC: {auc:.4f}")
except Exception:
    auc = None

fig, ax = plt.subplots(figsize=(5, 4))
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=["No", "Yes"])
disp.plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title(f"Confusion Matrix  (AUC={auc:.3f})" if auc else "Confusion Matrix",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("output/plots/confusion_matrix.png", dpi=120); plt.close()

imp = pd.Series(clf.feature_importances_, index=feature_cols).nlargest(20)
fig, ax = plt.subplots(figsize=(9, 5))
imp.sort_values().plot(kind="barh", ax=ax, color="#4C72B0")
ax.set_title("Top 20 Feature Importances (Random Forest)", fontsize=13, fontweight="bold")
ax.set_xlabel("Importance")
plt.tight_layout()
plt.savefig("output/plots/feature_importance.png", dpi=120); plt.close()

joblib.dump(clf, "output/model.pkl")
joblib.dump(te,  "output/transaction_encoder.pkl")

feature_meta = {
    "feature_columns": list(feature_cols),
    "item_columns":    rule_items,
    "rule_columns":    [c for c in feature_cols if c.startswith("rule_")],
    "top_rules": [
        {
            "antecedents": list(row["antecedents"]),
            "consequents": list(row["consequents"]),
            "col": f"rule_{'+'.join(sorted(row['antecedents']))}_to_{'+'.join(sorted(row['consequents']))}"
        }
        for _, row in top_rules.iterrows()
    ]
}
with open("output/feature_meta.json", "w") as f:
    json.dump(feature_meta, f, indent=2)

report_dict = classification_report(y_test, y_pred,
                                    target_names=["No", "Yes"],
                                    output_dict=True)

metadata = {
    "target_item":    top_consequent,
    "feature_period": str(prev_month),
    "label_period":   str(label_month),
    "train_samples":  len(train_df),
    "test_samples":   len(test_df),
    "n_rules_used":   len(top_rules),
    "n_rules_total":  len(rules),
    "auc":            round(auc, 4) if auc else None,
    "accuracy":       round(report_dict["accuracy"], 4),
    "precision_yes":  round(report_dict["Yes"]["precision"], 4),
    "recall_yes":     round(report_dict["Yes"]["recall"], 4),
    "f1_yes":         round(report_dict["Yes"]["f1-score"], 4),
}
with open("output/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("Done.")
