# When LLMs Learn to Read, Do They Start to Think Like Us?

This project reproduces figures from a paper that sits at the intersection of AI, language, and the human brain:

> Gao, C. et al. **Increasing alignment of large language models with language processing in the human brain**. *Nature Computational Science* 5, 1080-1090 (2025). https://doi.org/10.1038/s43588-025-00863-0

The simple question this paper asks is :

**When language models get larger, do they become more similar to how humans process language?**

Not similar in a vague, or in a sci-fi way. Similar in measurable ways: how well their internal signals line up with human eye movements during reading, and how well they line up with fMRI brain activity while people read natural language.

This repository turns that paper into a small, readable reproduction project. It starts with the official source-data files, rebuilds simplified versions of Fig. 2, Fig. 3, and Fig. 4, and explains what those figures are trying to say.

## The Story

Imagine a person reading and their brain activity is being monitored via an fMRI scanner.

While reading, their eyes move across the words. Some words are easy, some words take longer, and some parts of sentences demand more attention. At the same time, the scanner records changes in brain activity as the person understands the text they read.

Now imagine feeding that same text to different language models like GPT-2, LLaMA, and instruction-tuned models such as Alpaca and Vicuna.

The central question then becomes:

**Do the model's internal patterns resemble some aspects of human reading?**

The reproduced figures tell a three-part story:

1. First, check how the models behave on the text itself.
2. Then, compare model signals with human eye movements.
3. Finally, compare model signals with fMRI activity in the brain.

The main takeaway is nuanced: larger base models tend to align more strongly with human reading behavior and brain activity, but instruction tuning does not automatically make a model more brain-like.

## What This Project Reproduces

This is not a pixel-perfect redraw of the Nature paper. It is a simplified reproduction built from the paper's public source data.

The project reproduces the core story from:

- **Fig. 2:** how different language models behave internally
- **Fig. 3:** how model signals relate to human eye movements
- **Fig. 4:** how model signals relate to fMRI brain activity

The raw data comes from the official Springer Nature supplementary source-data files. The code downloads those files, reads the Excel sheets, reshapes them into tidy tables, and redraws the figures with Python.

## Methodology: How the Reproduction Happened

The process was designed to be simple, inspectable, and reproducible.

### Step 1: Start from the paper's official source data

Instead of manually copying numbers from the PDF, the project uses the source-data ZIP files published with the paper. These files contain the Excel workbooks behind Fig. 2, Fig. 3, and Fig. 4.

The download script fetches those files directly:

```bash
python scripts/download_source_data.py
```

The raw files are saved under `data/raw/`, but they are not committed to the repository. That keeps the GitHub project lightweight and makes the data provenance clear. You can download the raw data from the paper or via cloning this project and following the instructions below.

### Step 2: Read the Excel sheets with Python

Each reproduced panel starts by loading the relevant workbook with `pandas`.

Some source-data files are simple tables. Others contain multiple sheets, such as layer-wise results or comparisons across reading sections. The script treats each figure panel as its own small analysis task.

### Step 3: Convert wide scientific tables into tidy tables

Paper source data is often arranged for publication, not analysis. Many tables place model names across columns:

```text
GPT-2 124M | GPT-2 335M | LLaMA 7B | ...
```

For plotting, it is cleaner to reshape those tables into rows:

```text
model      | value
GPT-2 124M | 0.426691
GPT-2 124M | 0.185473
...
```

The key transformation is:

```python
tidy_data = wide_data.melt(
    var_name="model",
    value_name="normalized_correlation",
)
```

This makes it easier to group by model, calculate summaries, and generate consistent plots.

### Step 4: Summarize the values

For each figure, the script calculates useful summaries such as:

- mean scores
- standard deviations
- sample counts
- layer-wise averages
- section-wise alignment values
- hemisphere contrast distributions

Those summaries are saved as CSV files under `outputs/tables/`, so the numbers behind the plots can be inspected directly.

### Step 5: Redraw the figures

Finally, the project uses `matplotlib` to generate readable versions of the paper's figure panels. The goal is not to mimic every visual detail of the original article. The goal is to preserve the scientific message while making the figures understandable in a GitHub README.

## How This Connects to the Human Brain

This paper is interesting because it does not only ask whether language models perform well on text. It asks whether their internal patterns resemble biological signals from human language processing.

There are two human signals in the reproduced figures:

### Eye movements and fMRI Brain Activity

When humans read, their eyes do not glide smoothly across a sentence. They jump, pause, refocus, and sometimes slow down. Those patterns reveal where reading is easy, where it is demanding, and where the brain may be doing more linguistic work.

If an LLM's internal signals align with eye-movement data, that suggests the model may be sensitive to some of the same structure that affects human reading behavior.

fMRI measures changes related to blood flow in the brain. It is not a direct recording of thoughts, but it gives researchers a way to see which brain regions are more active during a task.

In this paper, participants read naturalistic text while fMRI data was recorded. The researchers then compared model-derived signals with brain activity patterns. Stronger alignment means the model's representations explain more of the variation observed in the brain during language processing.

That is the exciting part: the comparison is not just model versus benchmark. It is model versus human behavior and model versus human brain activity.

## The Figure Story

### 1. Can a model predict the next word well enough to matter?

![Fig. 2a: Next-word prediction loss](outputs/figures/fig2a_next_word_prediction_loss.png)

The story begins with next-word prediction. Before comparing a model to the brain, it is useful to ask whether the model understands the reading material well enough to make reasonable predictions.

Lower prediction loss means the model is better at predicting the next word in the same text humans were reading. This is the baseline: if a model struggles with the text itself, any brain comparison becomes harder to interpret.

### 2. What happens inside the model as depth increases?

![Fig. 2b: Attention divergence across model depth](outputs/figures/fig2b_attention_divergence.png)

A transformer is not one single representation. It has layers, and those layers can behave differently.

This figure looks at attention divergence across model depth. In plain English, it asks whether the model's internal attention patterns change as information moves from early layers to deeper layers.

That matters because human-language alignment may not live equally everywhere inside a model. Some layers may be better matches for behavior or brain activity than others.

### 3. Does instruction tuning make models more human-like?

![Fig. 2c: Layer-wise scores](outputs/figures/fig2c_layerwise_scores.png)

Instruction tuning makes models better at following prompts, answering questions, and behaving like assistants. But this paper asks a different question: does that tuning make the model more similar to human language processing?

The answer is not automatically yes. A model can become more useful for chat without becoming more aligned with the human reading system.

### 4. What does the full layer-by-model landscape look like?

![Fig. 2d: Layer heatmap](outputs/figures/fig2d_layer_heatmap.png)

The heatmap gives a wider view. Instead of looking at one model or one layer at a time, it shows the landscape across models and layers.

This helps reveal whether alignment is concentrated in particular model depths, whether larger models show stronger patterns, and whether fine-tuned models behave differently from their base versions.

### 5. Do model signals line up with where humans look?

![Fig. 3a: Eye-movement alignment](outputs/figures/fig3a_eye_movement_alignment.png)

Now the project moves from model internals to human behavior.

Eye movements are a window into reading. When a word is surprising, difficult, or important, readers often spend more time on it. This figure asks whether model-derived signals predict those human reading patterns.

The more a model aligns with eye movements, the more its language-processing signal resembles behavior observed in real readers.

### 6. Does the eye-movement alignment hold across the reading experience?

![Fig. 3b: Reading-section alignment](outputs/figures/fig3b_reading_section_alignment.png)

This figure breaks the reading experience into sections.

That makes the question more subtle: is model-human alignment just a single average, or does it continue across different parts of the text?

If the relationship holds across sections, it suggests the alignment is not just a lucky spike. It may reflect a more stable relationship between model representations and human reading behavior.

### 7. Do larger models resemble brain activity more strongly?

![Fig. 4a: fMRI brain alignment](outputs/figures/fig4a_model_brain_alignment.png)

Here the comparison moves from eye movements to fMRI activity. The figure summarizes how strongly different model signals align with brain activity recorded while humans read.

This is where the project becomes especially interesting: the models are not being judged only by their text prediction ability. They are being compared with biological data from the human brain.

### 8. Where does that brain-alignment contrast appear?

![Fig. 4b: Hemisphere contrast values](outputs/figures/fig4b_hemisphere_contrast_boxplot.png)

The final reproduced figure looks at hemisphere contrast values.

The simplified boxplot is a reminder that brain alignment is not just one score. The brain is spatial, distributed, and asymmetric. Language processing often involves specialized networks, and the strength of model-brain alignment can vary across those biological contexts.

## Why This Project Matters

This project is useful because it turns a research paper into a story and improve upon my understanding about LLM's, their correlation with the human brain especially in the present era where we have access to newer models like GPT-5.5.

It demonstrates how to:

- start from a real scientific article
- use official public source data
- clean and reshape scientific tables
- rebuild figures with Python
- connect AI model behavior to neuroscience experiments
- explain technical results in plain language

## Repository Structure

```text
.
|-- data/
|   `-- raw/                         # Downloaded official source data, not committed
|-- outputs/
|   |-- figures/                     # Reproduced figure images
|   `-- tables/                      # Clean CSV summaries generated from source data
|-- scripts/
|   |-- download_source_data.py      # Downloads Source Data Fig. 2, 3, and 4
|   `-- reproduce_figures.py         # Recreates all simplified figure panels
|-- .gitignore
|-- README.md
`-- requirements.txt
```

## How to Reproduce the Figures

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the official source data:

```bash
python scripts/download_source_data.py
```

Generate the figures and summary tables:

```bash
python scripts/reproduce_figures.py
```

Expected outputs:

```text
outputs/figures/fig2a_next_word_prediction_loss.png
outputs/figures/fig2b_attention_divergence.png
outputs/figures/fig2c_layerwise_scores.png
outputs/figures/fig2d_layer_heatmap.png
outputs/figures/fig3a_eye_movement_alignment.png
outputs/figures/fig3b_reading_section_alignment.png
outputs/figures/fig4a_model_brain_alignment.png
outputs/figures/fig4b_hemisphere_contrast_boxplot.png
```

## Outputs

The project creates two kinds of outputs:

- `outputs/figures/`: recreated figure images for the README and portfolio view
- `outputs/tables/`: clean CSV summaries that make the plotted values easier to inspect

Keeping the tables makes the project more transparent. Someone reading the repo can check both the final figures and the intermediate summaries used to create them.

## Data and Credit

The raw source data is not committed to this repository. The download script fetches the official supplementary source-data files from Springer Nature for the paper.

Please check the paper page and publisher license before reusing the source data or reproduced figures outside learning, review, or portfolio contexts.

Original paper:

- Gao, C. et al. **Increasing alignment of large language models with language processing in the human brain**. *Nature Computational Science* 5, 1080-1090 (2025).
- DOI: https://doi.org/10.1038/s43588-025-00863-0

## Final Takeaway

This project is a small example of scientific storytelling through code.

It begins with a research question, follows the paper's public data, rebuilds the figures, and ends with a clearer view of the result: as language models scale, some of their internal patterns appear to line up more strongly with human reading behavior and brain activity, but being instruction-tuned does not automatically make a model more brain-like.
