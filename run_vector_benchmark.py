import os
import re
import time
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
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sentence_transformers import SentenceTransformer, util


def clean_str(val) -> str:
    if pd.isna(val):
        return ""
    s = str(val).lower()
    s = re.sub(r"[^\w\sа-яіїєґ0-9-]", " ", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()


def compute_tfidf_dev_test(df_dev: pd.DataFrame, df_test: pd.DataFrame):
    """Навчає TF-IDF лише на dev (без витоку IDF) і вимірює час інференсу на test."""
    dev_t1 = [clean_str(x) for x in df_dev["title_1"]]
    dev_t2 = [clean_str(x) for x in df_dev["title_2"]]
    test_t1 = [clean_str(x) for x in df_test["title_1"]]
    test_t2 = [clean_str(x) for x in df_test["title_2"]]

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    vec.fit(dev_t1 + dev_t2)

    m1_dev = vec.transform(dev_t1)
    m2_dev = vec.transform(dev_t2)
    s_dev = np.clip(np.asarray(m1_dev.multiply(m2_dev).sum(axis=1)).ravel(), 0.0, 1.0)

    t0 = time.perf_counter()
    m1_test = vec.transform(test_t1)
    m2_test = vec.transform(test_t2)
    s_test = np.clip(np.asarray(m1_test.multiply(m2_test).sum(axis=1)).ravel(), 0.0, 1.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(df_test)

    return s_dev, s_test, elapsed_ms


def compute_transformer_dev_test(df_dev: pd.DataFrame, df_test: pd.DataFrame, model_name: str, is_e5: bool = False):
    """Завантажує модель один раз, рахує dev (прогрів) і вимірює інференс на test."""
    model = SentenceTransformer(model_name)

    def prep(df: pd.DataFrame):
        if is_e5:
            q = ["query: " + str(t) for t in df["title_1"]]
            c = ["passage: " + str(t) for t in df["title_2"]]
        else:
            q = [str(t) for t in df["title_1"]]
            c = [str(t) for t in df["title_2"]]
        return q, c

    q_dev, c_dev = prep(df_dev)
    emb_q_dev = model.encode(q_dev, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False)
    emb_c_dev = model.encode(c_dev, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False)
    s_dev = util.pairwise_cos_sim(emb_q_dev, emb_c_dev).cpu().numpy()

    q_test, c_test = prep(df_test)
    t0 = time.perf_counter()
    emb_q_test = model.encode(q_test, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False)
    emb_c_test = model.encode(c_test, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False)
    s_test = util.pairwise_cos_sim(emb_q_test, emb_c_test).cpu().numpy()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(df_test)

    return s_dev, s_test, elapsed_ms


def tune_threshold_dev(y_dev: np.ndarray, scores_dev: np.ndarray) -> tuple[float, float]:
    """Перебір θ ∈ [0.01; 0.99] з кроком 0.01 ВИКЛЮЧНО на dev."""
    grid = np.round(np.arange(0.01, 1.00, 0.01), 2)
    best_th = 0.50
    best_f1 = -1.0
    for th in grid:
        pred = (scores_dev >= th).astype(int)
        score = f1_score(y_dev, pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_th = float(th)
    return round(best_th, 2), round(float(best_f1), 4)


def eval_on_test(
    name: str,
    y_test: np.ndarray,
    scores_test: np.ndarray,
    th: float,
    f1_dev: float,
    ms_per_pair: float,
) -> dict:
    pred = (scores_test >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    auc = roc_auc_score(y_test, scores_test) if len(np.unique(y_test)) > 1 else np.nan

    return {
        "Модель / Підхід": name,
        "Поріг (θ_opt)": th,
        "F1 (dev)": f1_dev,
        "Accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "Precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
        "F1-Score": round(float(f1_score(y_test, pred, zero_division=0)), 4),
        "Specificity": round(float(spec), 4),
        "ROC-AUC": round(float(auc), 4) if not np.isnan(auc) else None,
        "Середній час інференсу, мс": round(float(ms_per_pair), 1),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Усього пар": int(len(y_test)),
        "_scores": scores_test,
        "_preds": pred,
    }


def save_fig_4_7_tfidf(y_test: np.ndarray, tfidf_row: dict, out_dir: str) -> None:
    """Рис. 4.7: Гістограма розподілу оцінок лексичного бейзлайну + ROC-крива на test."""
    scores = tfidf_row["_scores"]
    th = tfidf_row["Поріг (θ_opt)"]
    auc = tfidf_row["ROC-AUC"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    bins = np.linspace(0, 1, 26)
    ax1.hist(scores[y_test == 0], bins=bins, alpha=0.65, color="#e07a5f", edgecolor="white", label="Унікальні пари (0)")
    ax1.hist(scores[y_test == 1], bins=bins, alpha=0.65, color="#2a9d8f", edgecolor="white", label="Дублікати (1)")
    ax1.axvline(th, color="#1d3557", linestyle="--", linewidth=2, label=f"Поріг θ = {th:.2f} (dev)")
    ax1.set_xlabel("Коефіцієнт подібності (TF-IDF)")
    ax1.set_ylabel("Кількість пар (test)")
    ax1.set_title("Розподіл оцінок подібності лексичного бейзлайну (test)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=9)

    fpr, tpr, _ = roc_curve(y_test, scores)
    ax2.plot(fpr, tpr, color="#f4a261", linewidth=2.5, label=f"ROC-крива (AUC = {auc:.4f})")
    ax2.plot([0, 1], [0, 1], linestyle="--", color="#1d3557", label="Випадковий вибір")
    ax2.set_xlabel("Частота хибнопозитивних (FPR)")
    ax2.set_ylabel("Частота істиннопозитивних (TPR)")
    ax2.set_title("ROC-аналіз лексичного бейзлайну (test)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_4_7_tfidf_dist_roc.png"), dpi=300)
    plt.close(fig)


def save_fig_4_8_f1_and_roc(y_dev: np.ndarray, dev_curves: dict, y_test: np.ndarray, test_rows: list, out_dir: str) -> None:
    """Рис. 4.8: F1(θ) на dev (ліворуч) + порівняльні ROC-криві на test (праворуч)."""
    grid = np.round(np.arange(0.01, 1.00, 0.01), 2)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    for (row, color) in zip(test_rows, colors):
        label = row["Модель / Підхід"]
        s_dev = dev_curves[label]
        f1s = [f1_score(y_dev, (s_dev >= th).astype(int), zero_division=0) for th in grid]
        ax1.plot(grid, f1s, linewidth=2, color=color, label=f"{label} (θ={row['Поріг (θ_opt)']:.2f})")

    ax1.set_xlabel("Поріг відсікання (θ)")
    ax1.set_ylabel("F1-Score (вибірка dev, 105 пар)")
    ax1.set_title("Залежність F1-Score від порогу θ (dev)")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="lower left", fontsize=8.5)

    for (row, color) in zip(test_rows, colors):
        fpr, tpr, _ = roc_curve(y_test, row["_scores"])
        ax2.plot(fpr, tpr, linewidth=2, color=color, label=f"{row['Модель / Підхід']} (AUC={row['ROC-AUC']:.4f})")

    ax2.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Випадковий вибір")
    ax2.set_xlabel("Частота хибнопозитивних (FPR)")
    ax2.set_ylabel("Частота істиннопозитивних (TPR)")
    ax2.set_title("ROC-криві моделей на контрольній вибірці test (195 пар)")
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_4_8_f1_dev_and_roc_test.png"), dpi=300)
    plt.close(fig)


def draw_cm_on_ax(ax, row: dict):
    cm = np.array([[row["TN"], row["FP"]], [row["FN"], row["TP"]]])
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Unique (0)", "Duplicate (1)"])
    ax.set_yticklabels(["Unique (0)", "Duplicate (1)"])
    ax.set_xlabel("Прогнозований клас")
    ax.set_ylabel("Справжній клас (test)")
    ax.set_title(f"{row['Модель / Підхід']}\n(θ = {row['Поріг (θ_opt)']:.2f}, F1 = {row['F1-Score']:.4f})", fontsize=10.5)
    thresh = cm.max() / 2.0
    for r in range(2):
        for c in range(2):
            col = "white" if cm[r, c] > thresh else "black"
            ax.text(c, r, str(cm[r, c]), ha="center", va="center", color=col, fontsize=13, fontweight="bold")


def save_fig_4_9_cms(test_rows: list, out_dir: str) -> None:
    """Рис. 4.9: 4 окремі матриці для Word-таблиці 2×2 + одна зведена картинка."""
    slugs = ["a_tfidf", "b_minilm", "c_labse", "d_e5"]

    for row, slug in zip(test_rows, slugs):
        fig, ax = plt.subplots(figsize=(5.0, 4.3))
        draw_cm_on_ax(ax, row)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"fig_4_9{slug}.png"), dpi=300)
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.6))
    for ax, row in zip(axes.ravel(), test_rows):
        draw_cm_on_ax(ax, row)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_4_9_all_cm_test.png"), dpi=300)
    plt.close(fig)


def print_error_examples(df_test: pd.DataFrame, y_test: np.ndarray, test_rows: list) -> None:
    """Друкує реальні приклади з test для опису під Табл. 4.2 і Табл. 4.3."""
    tfidf_row = test_rows[0]
    e5_row = test_rows[-1]

    print("\n--- ПРИКЛАДИ З TEST: TF-IDF пропустив (FN), а E5 знайшла (TP) ---")
    mask_e5_wins = (y_test == 1) & (tfidf_row["_preds"] == 0) & (e5_row["_preds"] == 1)
    idxs = np.where(mask_e5_wins)[0]
    if len(idxs) == 0:
        print("  (немає таких пар у поточному test-спліті)")
    for i in idxs[:5]:
        print(
            f"  [idx={i}] TF-IDF={tfidf_row['_scores'][i]:.3f}, E5={e5_row['_scores'][i]:.3f}\n"
            f"    1) {df_test.iloc[i]['title_1']}\n"
            f"    2) {df_test.iloc[i]['title_2']}"
        )

    print("\n--- ПРИКЛАДИ З TEST: Хибнопозитивні спрацювання E5 (FP) ---")
    mask_e5_fp = (y_test == 0) & (e5_row["_preds"] == 1)
    idxs_fp = np.where(mask_e5_fp)[0]
    for i in idxs_fp[:5]:
        print(
            f"  [idx={i}] E5={e5_row['_scores'][i]:.3f} (TF-IDF={tfidf_row['_scores'][i]:.3f})\n"
            f"    1) {df_test.iloc[i]['title_1']}\n"
            f"    2) {df_test.iloc[i]['title_2']}"
        )


def main():
    out_dir = "outputs_benchmark_4_3_1"
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_excel("ground_truth_300_balanced.xlsx")
    y = df["is_similar"].astype(int).values

    df_dev, df_test, y_dev, y_test = train_test_split(
        df, y, train_size=105, test_size=195, stratify=y, random_state=42
    )
    df_dev = df_dev.reset_index(drop=True)
    df_test = df_test.reset_index(drop=True)

    print(
        f"[*] Поділ Ground Truth (N={len(df)}): "
        f"dev={len(df_dev)} (dup={int(y_dev.sum())}, uniq={int((y_dev == 0).sum())}) | "
        f"test={len(df_test)} (dup={int(y_test.sum())}, uniq={int((y_test == 0).sum())})"
    )

    models_spec = [
        ("Jaccard / TF-IDF Baseline", "tfidf", False),
        ("Multilingual-MiniLM-L12-v2", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", False),
        ("LaBSE", "sentence-transformers/LaBSE", False),
        ("intfloat/multilingual-e5-small", "intfloat/multilingual-e5-small", True),
    ]

    dev_curves = {}
    test_rows = []
    for label, src, is_e5 in models_spec:
        print(f"[*] Оцінювання: {label} ...")
        if src == "tfidf":
            s_dev, s_test, ms_pair = compute_tfidf_dev_test(df_dev, df_test)
        else:
            s_dev, s_test, ms_pair = compute_transformer_dev_test(df_dev, df_test, src, is_e5=is_e5)

        th_opt, f1_dev = tune_threshold_dev(y_dev, s_dev)
        dev_curves[label] = s_dev
        test_rows.append(eval_on_test(label, y_test, s_test, th_opt, f1_dev, ms_pair))

    # Таблиця 4.2
    cols_4_2 = [
        "Модель / Підхід",
        "Поріг (θ_opt)",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "Specificity",
        "ROC-AUC",
        "Середній час інференсу, мс",
    ]
    df_4_2 = pd.DataFrame([{c: r[c] for c in cols_4_2} for r in test_rows])
    print("\n=== ТАБЛИЦЯ 4.2 (НА TEST = 195 ПАР; ПОРОГИ З DEV = 105 ПАР) ===")
    print(df_4_2.to_string(index=False))
    df_4_2.to_csv(os.path.join(out_dir, "table_4_2_benchmark_test.csv"), index=False, encoding="utf-8-sig")

    # Таблиця 4.3
    cols_4_3 = ["Модель / Підхід", "Поріг (θ_opt)", "TN", "FP", "FN", "TP", "Усього пар"]
    df_4_3 = pd.DataFrame([{c: r[c] for c in cols_4_3} for r in test_rows])
    print("\n=== ТАБЛИЦЯ 4.3 (МАТРИЦІ НЕВІДПОВІДНОСТЕЙ НА TEST = 195 ПАР) ===")
    print(df_4_3.to_string(index=False))
    df_4_3.to_csv(os.path.join(out_dir, "table_4_3_confusion_test.csv"), index=False, encoding="utf-8-sig")

    # Приклади для текстового розбору
    print_error_examples(df_test, y_test, test_rows)

    # Генерація графіків (Рис. 4.7, 4.8, 4.9)
    save_fig_4_7_tfidf(y_test, test_rows[0], out_dir)
    save_fig_4_8_f1_and_roc(y_dev, dev_curves, y_test, test_rows, out_dir)
    save_fig_4_9_cms(test_rows, out_dir)

    print(f"\n[*] Усі CSV-таблиці та рисунки збережено у ./{out_dir}/")


if __name__ == "__main__":
    main()