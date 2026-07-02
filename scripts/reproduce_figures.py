from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

MODEL_SIZES = {
    "GPT-2 124M": 0.124,
    "GPT-2 335M": 0.335,
    "GPT-2 774M": 0.774,
    "GPT-2 1.5B": 1.5,
    "LLaMA 7B": 7,
    "Alpaca 7B": 7,
    "Vicuna 7B": 7,
    "Gemma 7B": 7,
    "Mistral 7B": 7,
    "LLaMA 13B": 13,
    "Alpaca 13B": 13,
    "Vicuna 13B": 13,
    "LLaMA 30B": 30,
    "LLaMA 65B": 65,
}

def color_for_model(model):
    if model.startswith("GPT") or model.startswith("gpt"):
        return "#4C78A8"
    if model.startswith("LLaMA") or model.startswith("llama"):
        return "#F58518"
    if model.startswith(("Alpaca", "Vicuna", "alpaca", "vicuna")):
        return "#54A24B"
    return "#B279A2"

def summarize_columns(df, value_name):
    tidy = df.melt(var_name="model", value_name=value_name)
    summary = (
        tidy.groupby("model", as_index=False)
        .agg(
            mean=(value_name, "mean"),
            sd=(value_name, "std"),
            n=(value_name, "count"),
        )
    )
    summary["parameter_size_b"] = summary["model"].map(MODEL_SIZES)
    return summary.sort_values(["parameter_size_b", "model"], na_position="last")


def save_bar_chart(summary, title, ylabel, output_name):
    model_labels = summary["model"].astype(str).tolist()
    means = summary["mean"].tolist()
    standard_deviations = summary["sd"].tolist()

    plt.figure(figsize=(12, 6))
    plt.bar(
        model_labels,
        means,
        yerr=standard_deviations,
        color=[color_for_model(model) for model in model_labels],
        capsize=4,
        edgecolor="black",
    )
    plt.title(title)
    plt.xlabel("Model")
    plt.ylabel(ylabel)
    plt.xticks(rotation=45, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / output_name, dpi=300)
    plt.close()


# Fig. 2a: next-word prediction loss across models
fig2a_path = RAW_DIR / "Source_Data_Fig2" / "Source_Data_Fig2a.xlsx"
fig2a = pd.read_excel(fig2a_path)
fig2a_summary = summarize_columns(fig2a, "nwp_loss")
fig2a_summary.to_csv(TABLE_DIR / "fig2a_next_word_prediction_loss.csv", index=False)
save_bar_chart(
    fig2a_summary,
    "Fig. 2a: Next-Word Prediction Loss Across Models",
    "Mean next-word prediction loss",
    "fig2a_next_word_prediction_loss.png",
)


# Fig. 2b1: attention divergence across quarter-layers
fig2b1_path = RAW_DIR / "Source_Data_Fig2" / "Source_Data_Fig2b1.xlsx"
fig2b1 = pd.read_excel(fig2b1_path)
fig2b1_summary = fig2b1.mean().reset_index()
fig2b1_summary.columns = ["model_part", "mean_js_divergence"]
fig2b1_summary[["model", "quarter"]] = fig2b1_summary["model_part"].str.split("-part", expand=True)
fig2b1_summary["quarter"] = fig2b1_summary["quarter"].astype(int)
fig2b1_summary.to_csv(TABLE_DIR / "fig2b1_attention_divergence.csv", index=False)

plt.figure(figsize=(8, 5))
for model, model_df in fig2b1_summary.groupby("model"):
    plt.plot(
        model_df["quarter"],
        model_df["mean_js_divergence"],
        marker="o",
        label=model,
    )
plt.title("Fig. 2b: Attention Divergence Across Model Depth")
plt.xlabel("Quarter of model depth")
plt.ylabel("Mean J-S divergence")
plt.xticks([1, 2, 3, 4])
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(FIGURE_DIR / "fig2b_attention_divergence.png", dpi=300)
plt.close()


# Fig. 2c: layer-wise instruction sensitivity for selected models
fig2c_path = RAW_DIR / "Source_Data_Fig2" / "Source_Data_Fig2c.xlsx"
fig2c_sheets = pd.read_excel(fig2c_path, sheet_name=None)

plt.figure(figsize=(10, 6))
fig2c_rows = []
for model, df in fig2c_sheets.items():
    layer_means = df.mean()
    layer_numbers = list(range(1, len(layer_means) + 1))
    plt.plot(layer_numbers, layer_means, label=model)
    for layer, value in zip(layer_numbers, layer_means):
        fig2c_rows.append({"model": model, "layer": layer, "mean_score": value})

pd.DataFrame(fig2c_rows).to_csv(TABLE_DIR / "fig2c_layerwise_scores.csv", index=False)
plt.title("Fig. 2c: Layer-Wise Scores Across LLaMA and Fine-Tuned Variants")
plt.xlabel("Layer")
plt.ylabel("Mean score")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(FIGURE_DIR / "fig2c_layerwise_scores.png", dpi=300)
plt.close()


# Fig. 2d: heatmap of layer-wise values across models
fig2d_path = RAW_DIR / "Source_Data_Fig2" / "Source_Data_Fig2d.xlsx"
fig2d = pd.read_excel(fig2d_path).rename(columns={"Unnamed: 0": "model"})
fig2d = fig2d.set_index("model")
fig2d.to_csv(TABLE_DIR / "fig2d_layer_heatmap_values.csv")

plt.figure(figsize=(14, 5))
plt.imshow(fig2d, aspect="auto", cmap="viridis")
plt.colorbar(label="Score")
plt.title("Fig. 2d: Layer-Wise Pattern Across Models")
plt.xlabel("Layer")
plt.ylabel("Model")
layer_tick_positions = list(range(0, len(fig2d.columns), 10))
layer_tick_labels = list(range(1, len(fig2d.columns) + 1, 10))
plt.yticks(list(range(len(fig2d.index))), fig2d.index.astype(str).tolist())
plt.xticks(layer_tick_positions, layer_tick_labels)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "fig2d_layer_heatmap.png", dpi=300)
plt.close()


# Fig. 3a: model alignment with eye-movement patterns
fig3a_path = RAW_DIR / "Source_Data_Fig3" / "Source_Data_Fig3a.xlsx"
fig3a = pd.read_excel(fig3a_path)
fig3a_summary = summarize_columns(fig3a, "eye_movement_alignment")
fig3a_summary.to_csv(TABLE_DIR / "fig3a_eye_movement_alignment.csv", index=False)
save_bar_chart(
    fig3a_summary,
    "Fig. 3a: LLM Alignment With Eye-Movement Patterns",
    "Mean normalized R-squared score",
    "fig3a_eye_movement_alignment.png",
)


# Fig. 3b: alignment across five reading sections
fig3b_path = RAW_DIR / "Source_Data_Fig3" / "Source_Data_Fig3b.xlsx"
fig3b_sheets = pd.read_excel(fig3b_path, sheet_name=None)
fig3b_rows = []

plt.figure(figsize=(10, 6))
for model, df in fig3b_sheets.items():
    section_means = df.mean()
    sections = list(range(1, len(section_means) + 1))
    plt.plot(sections, section_means, marker="o", label=model)
    for section, value in zip(sections, section_means):
        fig3b_rows.append({"model": model, "section": section, "mean_alignment": value})

pd.DataFrame(fig3b_rows).to_csv(TABLE_DIR / "fig3b_reading_section_alignment.csv", index=False)
plt.title("Fig. 3b: Eye-Movement Alignment Across Reading Sections")
plt.xlabel("Reading section")
plt.ylabel("Mean normalized R-squared score")
plt.xticks([1, 2, 3, 4, 5])
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(FIGURE_DIR / "fig3b_reading_section_alignment.png", dpi=300)
plt.close()


# Fig. 4a: model alignment with fMRI brain activity
fig4a_path = RAW_DIR / "Source_Data_Fig4" / "Source_Data_Fig4a.xlsx"
fig4a = pd.read_excel(fig4a_path)
fig4a_summary = summarize_columns(fig4a, "brain_alignment")
fig4a_summary.to_csv(TABLE_DIR / "fig4a_model_brain_alignment.csv", index=False)
save_bar_chart(
    fig4a_summary,
    "Fig. 4a: LLM Alignment With fMRI Brain Activity",
    "Mean normalized correlation coefficient",
    "fig4a_model_brain_alignment.png",
)


# Fig. 4b: simplified hemisphere contrast plot
fig4b_path = RAW_DIR / "Source_Data_Fig4" / "Source_Data_Fig4b.xlsx"
fig4b_sheets = pd.read_excel(fig4b_path, sheet_name=None)
fig4b_rows = []

for comparison, df in fig4b_sheets.items():
    for hemisphere in df.columns:
        for value in df[hemisphere].dropna():
            fig4b_rows.append(
                {
                    "comparison": comparison,
                    "hemisphere": hemisphere,
                    "contrast_value": value,
                }
            )

fig4b = pd.DataFrame(fig4b_rows)
fig4b.to_csv(TABLE_DIR / "fig4b_hemisphere_contrast_values.csv", index=False)

labels = []
values = []
for comparison in fig4b["comparison"].unique():
    for hemisphere in ["left hemisphere", "right hemisphere"]:
        subset = fig4b[
            (fig4b["comparison"] == comparison)
            & (fig4b["hemisphere"] == hemisphere)
        ]["contrast_value"]
        if not subset.empty:
            labels.append(f"{comparison}\n{hemisphere.replace(' hemisphere', '')}")
            values.append(subset.tolist())

plt.figure(figsize=(14, 6))
boxplot_positions = list(range(1, len(labels) + 1))
plt.boxplot(values, positions=boxplot_positions, showfliers=False)
plt.title("Fig. 4b Simplified: Hemisphere Contrast Values")
plt.xlabel("Model comparison and hemisphere")
plt.ylabel("Contrast value")
plt.xticks(boxplot_positions, labels, rotation=45, ha="right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "fig4b_hemisphere_contrast_boxplot.png", dpi=300)
plt.close()


print("Reproduced all available simplified figures.")
print(f"Figures saved in: {FIGURE_DIR}")
print(f"Summary tables saved in: {TABLE_DIR}")
