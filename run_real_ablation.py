import inspect
import os
import re
from unittest.mock import patch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sentence_transformers import SentenceTransformer, util

from engine import DomainContextEngine


def clean_str(val) -> str:
    if pd.isna(val):
        return ""
    s = str(val).lower()
    s = re.sub(r"[^\w\sа-яіїєґ0-9-]", " ", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()


def tfidf_dev_test(df_dev: pd.DataFrame, df_test: pd.DataFrame):
    """Навчає TF-IDF лише на dev (як у Табл. 4.2)."""
    d1, d2 = [clean_str(x) for x in df_dev["title_1"]], [clean_str(x) for x in df_dev["title_2"]]
    t1, t2 = [clean_str(x) for x in df_test["title_1"]], [clean_str(x) for x in df_test["title_2"]]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1).fit(d1 + d2)
    s_dev = np.clip(np.asarray(vec.transform(d1).multiply(vec.transform(d2)).sum(axis=1)).ravel(), 0.0, 1.0)
    s_test = np.clip(np.asarray(vec.transform(t1).multiply(vec.transform(t2)).sum(axis=1)).ravel(), 0.0, 1.0)
    return s_dev, s_test


def e5_scores(df: pd.DataFrame, model: SentenceTransformer) -> np.ndarray:
    q = ["query: " + str(t) for t in df["title_1"]]
    c = ["passage: " + str(t) for t in df["title_2"]]
    eq = model.encode(q, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False)
    ec = model.encode(c, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False)
    return util.pairwise_cos_sim(eq, ec).cpu().numpy()


def call_engine(query_text: str, cand: dict, base_score: float, use_geo: bool, query_authority: str = "") -> dict:
    """Адаптивний виклик DomainContextEngine.evaluate_match залежно від його сигнатури."""
    sig = inspect.signature(DomainContextEngine.evaluate_match)
    kwargs = {
        "query_text": query_text,
        "candidate_row": cand,
        "base_semantic_score": float(base_score),
    }
    if "query_authority" in sig.parameters:
        kwargs["query_authority"] = query_authority
    if "use_geo" in sig.parameters:
        kwargs["use_geo"] = use_geo
        return DomainContextEngine.evaluate_match(**kwargs)
    if "w_geod" in sig.parameters and not use_geo:
        kwargs["w_geod"] = 0.0
        return DomainContextEngine.evaluate_match(**kwargs)

    if not use_geo and hasattr(DomainContextEngine, "has_street_conflict"):
        with patch.object(DomainContextEngine, "has_street_conflict", return_value=False):
            return DomainContextEngine.evaluate_match(**kwargs)
    return DomainContextEngine.evaluate_match(**kwargs)


def run_stage(df_sub: pd.DataFrame, base_sim: np.ndarray, use_geo: bool) -> np.ndarray:
    scores = np.zeros(len(df_sub), dtype=float)
    for i, (_, row) in enumerate(df_sub.iterrows()):
        cand = {
            "title": str(row.get("title_2", "")),
            "text": "",
            "authority": str(row.get("authority_2", "")),
        }
        q_auth = str(row.get("authority_1", ""))
        res = call_engine(str(row.get("title_1", "")), cand, base_sim[i], use_geo=use_geo, query_authority=q_auth)
        scores[i] = float(res.get("final_score", base_sim[i]))
    return scores


def tune_th_dev(y_dev: np.ndarray, s_dev: np.ndarray) -> float:
    """Підбір порогу на dev за максимумом F1; при рівному F1 обирає вищу Accuracy на dev."""
    best_th, best_f1, best_acc = 0.88, -1.0, -1.0
    for th in np.round(np.arange(0.50, 0.96, 0.01), 2):
        pred = (s_dev >= th).astype(int)
        f1 = f1_score(y_dev, pred, zero_division=0)
        acc = accuracy_score(y_dev, pred)
        if f1 > best_f1 or (np.isclose(f1, best_f1) and acc > best_acc):
            best_f1, best_acc, best_th = f1, acc, float(th)
    return round(best_th, 2)

def eval_cfg(name: str, y_test: np.ndarray, s_test: np.ndarray, th: float) -> dict:
    pred = (s_test >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return {
        "Конфігурація": name,
        "Поріг (dev)": th,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "Precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
        "F1-Score": round(float(f1_score(y_test, pred, zero_division=0)), 4),
    }


def eval_three_class(name: str, y_test: np.ndarray, scores: np.ndarray, th_dup: float = 0.88, th_rev: float = 0.76) -> dict:
    dup_mask = scores >= th_dup
    rev_mask = (scores >= th_rev) & (scores < th_dup)
    uniq_mask = scores < th_rev

    dup_total = int(dup_mask.sum())
    dup_tp = int(((y_test == 1) & dup_mask).sum())
    dup_fp = int(((y_test == 0) & dup_mask).sum())
    dup_precision = round(dup_tp / dup_total, 4) if dup_total > 0 else 0.0

    rev_total = int(rev_mask.sum())
    rev_dups = int(((y_test == 1) & rev_mask).sum())
    rev_uniq = int(((y_test == 0) & rev_mask).sum())

    uniq_total = int(uniq_mask.sum())
    uniq_fn = int(((y_test == 1) & uniq_mask).sum())

    return {
        "Конфігурація": name,
        "DUPLICATE (всього)": dup_total,
        "TP у DUPLICATE": dup_tp,
        "FP у DUPLICATE": dup_fp,
        "Precision у DUPLICATE": dup_precision,
        "REVIEW (всього, %)": f"{rev_total} ({rev_total / len(y_test) * 100:.1f}%)",
        "REVIEW (дубл. / унік.)": f"{rev_dups} / {rev_uniq}",
        "UNIQUE (всього)": uniq_total,
        "FN у UNIQUE": uniq_fn,
    }


def check_conflict_penalties(df_test: pd.DataFrame, y_test: np.ndarray, e5_t: np.ndarray, ner_t: np.ndarray, geo_t: np.ndarray):
    mask = (y_test == 0) & (e5_t >= 0.85)
    idxs = np.where(mask)[0]
    print(f"\n=== ПЕРЕВІРКА ШТРАФІВ НА СКЛАДНИХ НЕГАТИВНИХ ПАРАХ (y=0, E5>=0.85; знайдено {len(idxs)}) ===")
    for i in idxs[:10]:
        print(
            f"  [idx={i}] E5={e5_t[i]:.3f} -> NER={ner_t[i]:.3f} -> GEO={geo_t[i]:.3f} | "
            f"'{str(df_test.iloc[i]['title_1'])[:40]}' vs '{str(df_test.iloc[i]['title_2'])[:40]}'"
        )


def save_fig_4_11(y_dev: np.ndarray, s_dev_full: np.ndarray, full_row: dict, out_dir: str):
    grid = np.round(np.arange(0.01, 1.00, 0.01), 2)
    f1s = [f1_score(y_dev, (s_dev_full >= th).astype(int), zero_division=0) for th in grid]
    th_opt = full_row["Поріг (dev)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    ax1.plot(grid, f1s, linewidth=2.2, color="#1f77b4", label="E5 + NER + гео (dev)")
    ax1.axvline(th_opt, color="#d62728", linestyle="--", linewidth=1.8, label=f"Оптимальний поріг θ = {th_opt:.2f}")
    ax1.set_xlabel("Поріг відсікання (θ)")
    ax1.set_ylabel("F1-Score (dev, 105 пар)")
    ax1.set_title("Підбір порогу для повного конвеєра (dev)")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="lower left", fontsize=9)

    cm = np.array([[full_row["TN"], full_row["FP"]], [full_row["FN"], full_row["TP"]]])
    ax2.imshow(cm, cmap="Blues")
    ax2.set_xticks([0, 1])
    ax2.set_yticks([0, 1])
    ax2.set_xticklabels(["Unique (0)", "Duplicate (1)"])
    ax2.set_yticklabels(["Unique (0)", "Duplicate (1)"])
    ax2.set_xlabel("Прогнозований клас")
    ax2.set_ylabel("Справжній клас (test)")
    ax2.set_title(f"Матриця невідповідностей: E5 + NER + гео\n(test, N = 195; F1 = {full_row['F1-Score']:.4f})")
    for r in range(2):
        for c in range(2):
            col = "white" if cm[r, c] > cm.max() / 2 else "black"
            ax2.text(c, r, str(cm[r, c]), ha="center", va="center", color=col, fontsize=13, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_4_11_ablation_final.png"), dpi=300)
    plt.close(fig)


def test_table_4_6_examples(model: SentenceTransformer):
    cases = [
        ("Нічого для нас без нас: Забезпечення відкритості Ради безбар'єрності Рівного",
         "Про забезпечення реальної відкритості Ради безбар'єрності м. Рівне: запровадження відеофіксації", "Рівненська міська рада"),
        ("Перейменування Першотравневого проспекту на честь Володимира Черниша",
         "Перейменування Першотравневого проспекту на проспект Університетський", "Полтавська міська рада"),
        ("Відновлення функціонування дитячих гуртків ОДЮК на Першому Занасипі",
         "Відновлення функціонування дитячих гуртків ОДЮК на Третьому Занасипі", "Кременчуцька міська рада"),
        ("Про відновлення зупинок громадського транспорту в мікрорайоні Огнівка",
         "Про забезпечення належного транспортного сполучення та відновлення зупинок в м-ні САДИ-2", "Полтавська міська рада"),
        ("Ремонт асфальтного покриття біля школи №15",
         "Ремонт асфальтного покриття біля ДНЗ №80", "Полтавська міська рада"),
        ("Капітальний ремонт тротуару по вул. Науковій",
         "Капітальний ремонт тротуару по вул. Городоцькій", "Львівська міська рада"),
    ]
    print("\n=== ТАБЛИЦЯ 4.6 / В.1 (РЕАЛЬНІ БАЛИ З ENGINE.PY) ===")
    for q, c, auth in cases:
        eq = model.encode("query: " + q, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False)
        ec = model.encode("passage: " + c, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False)
        b = float(util.cos_sim(eq, ec).item())
        res = call_engine(q, {"title": c, "text": "", "authority": auth}, b, use_geo=True, query_authority=auth)
        print(f"E5={b:.3f} -> Final={res.get('final_score', b):.3f} | Verdict={res.get('verdict')} | Reasons={res.get('reasons', [])} | {q[:45]}...")


def main():
    out_dir = "outputs_ablation_4_4_1"
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_excel("ground_truth_300_balanced.xlsx")
    y = df["is_similar"].astype(int).values
    df_dev, df_test, y_dev, y_test = train_test_split(
        df, y, train_size=105, test_size=195, stratify=y, random_state=42
    )
    df_dev = df_dev.reset_index(drop=True)
    df_test = df_test.reset_index(drop=True)

    model = SentenceTransformer("intfloat/multilingual-e5-small")

    tfidf_dev, tfidf_test = tfidf_dev_test(df_dev, df_test)
    e5_dev, e5_test = e5_scores(df_dev, model), e5_scores(df_test, model)
    ner_dev, ner_test = run_stage(df_dev, e5_dev, use_geo=False), run_stage(df_test, e5_test, use_geo=False)
    geo_dev, geo_test = run_stage(df_dev, e5_dev, use_geo=True), run_stage(df_test, e5_test, use_geo=True)

    configs = [
        ("TF-IDF / BM25", tfidf_dev, tfidf_test),
        ("Лише E5", e5_dev, e5_test),
        ("E5 + NER", ner_dev, ner_test),
        ("E5 + NER + гео", geo_dev, geo_test),
    ]

    rows = []
    for name, s_d, s_t in configs:
        th = tune_th_dev(y_dev, s_d)
        rows.append(eval_cfg(name, y_test, s_t, th))

    res_df = pd.DataFrame(rows)
    print("\n=== ТАБЛИЦЯ 4.5 (АБЛЯЦІЯ НА TEST = 195 ПАР; ПОРОГИ З DEV = 105 ПАР) ===")
    print(res_df.to_string(index=False))
    res_df.to_csv(os.path.join(out_dir, "table_4_5_ablation.csv"), index=False, encoding="utf-8-sig")

    three_class_rows = [
        eval_three_class("Лише E5", y_test, e5_test, th_dup=0.88, th_rev=0.76),
        eval_three_class("E5 + NER", y_test, ner_test, th_dup=0.88, th_rev=0.76),
        eval_three_class("E5 + NER + гео", y_test, geo_test, th_dup=0.88, th_rev=0.76),
    ]
    df_3c = pd.DataFrame(three_class_rows)
    print("\n=== ТАБЛИЦЯ ТРИКЛАСНОЇ СХЕМИ (DUPLICATE >= 0.88 | REVIEW [0.76; 0.88) | UNIQUE < 0.76) ===")
    print(df_3c.to_string(index=False))
    df_3c.to_csv(os.path.join(out_dir, "table_three_class_test.csv"), index=False, encoding="utf-8-sig")

    check_conflict_penalties(df_test, y_test, e5_test, ner_test, geo_test)
    save_fig_4_11(y_dev, geo_dev, rows[-1], out_dir)
    test_table_4_6_examples(model)
    print(f"\n[*] Результати збережено у ./{out_dir}/")


if __name__ == "__main__":
    main()