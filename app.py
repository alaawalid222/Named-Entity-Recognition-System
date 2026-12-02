import inspect
import os
from functools import lru_cache
from typing import Any

import gradio as gr


MODEL_ID = os.getenv("NER_MODEL_ID", "2laaaa/distilbert-conll-ner")
ENTITY_COLORS = {
    "PER": "#f6d782",
    "ORG": "#a8d5f2",
    "LOC": "#a9dfbf",
    "MISC": "#e6c1ed",
}
EXAMPLES = [
    ["Barack Obama visited Google headquarters in Mountain View."],
    ["Microsoft CEO Satya Nadella met European leaders in Brussels."],
    ["The New York Times reported that Serena Williams won in Paris."],
]

APP_CSS = """
.gradio-container {
    max-width: 1180px !important;
    margin: 0 auto !important;
}
.app-shell {
    background:
        radial-gradient(ellipse at 12% 0%, rgba(196, 209, 255, 0.26), transparent 34%),
        radial-gradient(ellipse at 92% 8%, rgba(192, 235, 222, 0.28), transparent 30%);
}
.hero {
    padding: 38px 12px 24px;
    text-align: center;
}
.hero h1 {
    margin: 10px 0 8px;
    font-size: clamp(2rem, 5vw, 3.1rem);
    letter-spacing: -0.045em;
    line-height: 1.08;
}
.hero p {
    max-width: 650px;
    margin: 0 auto;
    color: #64748b;
    font-size: 1.04rem;
    line-height: 1.7;
}
.eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 12px;
    border: 1px solid #dbe4f3;
    border-radius: 999px;
    background: rgba(255,255,255,.75);
    color: #52617a;
    font-size: .78rem;
    font-weight: 650;
    letter-spacing: .06em;
    text-transform: uppercase;
}
.eyebrow-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #27ae80;
    box-shadow: 0 0 0 3px #dff5eb;
}
.panel {
    height: 100%;
    padding: 22px !important;
    border: 1px solid #e6eaf2 !important;
    border-radius: 18px !important;
    background: rgba(255,255,255,.88) !important;
    box-shadow: 0 12px 34px rgba(32, 49, 82, .055) !important;
}
.panel-title {
    margin: 0 0 4px;
    font-size: 1.08rem;
    font-weight: 700;
    letter-spacing: -.015em;
}
.panel-hint {
    margin: 0 0 16px;
    color: #748198;
    font-size: .9rem;
}
#ner-input textarea {
    min-height: 220px !important;
    border-radius: 12px !important;
    line-height: 1.7 !important;
}
#analyze-btn {
    box-shadow: 0 6px 14px rgba(79, 70, 229, .18);
}
#result-text {
    min-height: 218px;
    border: 1px solid #e9edf4;
    border-radius: 12px;
    background: #fbfcfe;
    padding: 18px;
    line-height: 2;
}
.summary {
    min-height: 28px;
    margin: 4px 0 12px;
    color: #56647a;
}
.summary strong {
    color: #26344d;
}
.entity-table {
    border-radius: 12px !important;
}
@media (max-width: 700px) {
    .hero { padding: 24px 4px 16px; }
    .panel { padding: 16px !important; }
    #ner-input textarea { min-height: 170px !important; }
}
"""


@lru_cache(maxsize=1)
def load_ner_pipeline() -> Any:
    import torch
    from transformers import AutoTokenizer, pipeline

    ner_pipeline = pipeline(
        "token-classification",
        model=MODEL_ID,
        tokenizer=AutoTokenizer.from_pretrained(MODEL_ID),
        aggregation_strategy="simple",
        device=0 if torch.cuda.is_available() else -1,
    )
    accepted_inputs = inspect.signature(ner_pipeline.model.forward).parameters
    ner_pipeline.tokenizer.model_input_names = [
        name
        for name in ner_pipeline.tokenizer.model_input_names
        if name in accepted_inputs
    ]
    if "input_ids" not in ner_pipeline.tokenizer.model_input_names:
        raise RuntimeError(f"The tokenizer for {MODEL_ID} has no model-compatible input IDs.")
    return ner_pipeline


def build_highlights(text: str, entities: list[dict[str, Any]]) -> list[tuple[str, str | None]]:
    """Convert model character offsets into the segments expected by HighlightedText."""
    highlights: list[tuple[str, str | None]] = []
    cursor = 0

    for entity in sorted(entities, key=lambda item: (item["start"], item["end"])):
        start = max(cursor, int(entity["start"]))
        end = min(len(text), int(entity["end"]))
        label = str(entity["entity_group"])
        if end <= start:
            continue

        if start > cursor:
            highlights.append((text[cursor:start], None))
        highlights.append((text[start:end], label))
        cursor = end

    if cursor < len(text):
        highlights.append((text[cursor:], None))

    return highlights


def analyze_text(text: str) -> tuple[list[tuple[str, str | None]], str, list[list[str]]]:
    if not text or not text.strip():
        return [], "Add some text to get started.", []

    entities = load_ner_pipeline()(text)
    rows = [
        [
            str(entity["entity_group"]),
            text[int(entity["start"]):int(entity["end"])],
            f'{int(entity["start"])}-{int(entity["end"])}',
        ]
        for entity in entities
    ]
    if not rows:
        summary = "No named entities found. Try a sentence with people, places, or organizations."
    else:
        type_count = len({row[0] for row in rows})
        summary = f"**{len(rows)} entities detected** across **{type_count} types**."

    return build_highlights(text, entities), summary, rows


def clear_analysis() -> tuple[str, list[tuple[str, str | None]], str, list[list[str]]]:
    return "", [], "Add some text to get started.", []


with gr.Blocks(
    title="Named Entity Recognition",
    elem_classes=["app-shell"],
) as demo:
    gr.HTML(
        """
        <header class="hero">
          <div class="eyebrow"><span class="eyebrow-dot"></span> AI-powered text analysis</div>
          <h1>Make meaning <span style="color:#5b5bd6">visible.</span></h1>
          <p>Discover the people, organizations, places, and other real-world entities
          hiding in your text. Paste a sentence and let the highlights do the talking.</p>
        </header>
        """
    )

    with gr.Row(equal_height=True):
        with gr.Column(scale=1, elem_classes=["panel"]):
            gr.HTML(
                '<div class="panel-title">Your text</div>'
                '<div class="panel-hint">Paste or type a sentence to analyze.</div>'
            )
            text_input = gr.Textbox(
                label="Input text",
                show_label=False,
                lines=8,
                max_lines=14,
                max_length=5000,
                placeholder="For example: Ada Lovelace wrote the first algorithm in London...",
                elem_id="ner-input",
                autofocus=True,
            )
            with gr.Row():
                analyze_button = gr.Button(
                    "Analyze text",
                    variant="primary",
                    size="lg",
                    elem_id="analyze-btn",
                    scale=3,
                )
                clear_button = gr.Button(
                    "Clear",
                    variant="secondary",
                    size="lg",
                    scale=1,
                )
            gr.Examples(
                examples=EXAMPLES,
                inputs=text_input,
                label="Or try an example",
                examples_per_page=3,
            )

        with gr.Column(scale=1, elem_classes=["panel"]):
            gr.HTML(
                '<div class="panel-title">Entity highlights</div>'
                '<div class="panel-hint">Detected spans appear with a color for each entity type.</div>'
            )
            highlights = gr.HighlightedText(
                label="Detected entities",
                show_label=False,
                combine_adjacent=True,
                show_legend=True,
                color_map=ENTITY_COLORS,
                elem_id="result-text",
            )
            summary = gr.Markdown(
                "Your analysis will appear here.",
                elem_classes=["summary"],
            )
            entity_table = gr.Dataframe(
                headers=["Type", "Entity", "Character span"],
                datatype=["str", "str", "str"],
                type="array",
                value=[],
                row_count=0,
                column_count=3,
                interactive=False,
                wrap=True,
                show_label=False,
                elem_classes=["entity-table"],
            )

    analyze_button.click(
        fn=analyze_text,
        inputs=text_input,
        outputs=[highlights, summary, entity_table],
    )
    text_input.submit(
        fn=analyze_text,
        inputs=text_input,
        outputs=[highlights, summary, entity_table],
    )
    clear_button.click(
        fn=clear_analysis,
        outputs=[text_input, highlights, summary, entity_table],
        queue=False,
    )


if __name__ == "__main__":
    demo.launch(
        theme=gr.themes.Soft(
            primary_hue="indigo",
            secondary_hue="blue",
            neutral_hue="slate",
        ),
        css=APP_CSS,
        show_error=True,
    )
