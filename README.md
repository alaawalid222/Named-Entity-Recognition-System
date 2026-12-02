---
title: Named Entity Recognition
sdk: gradio
app_file: app.py
---

# Named Entity Recognition deployment

This Gradio app uses the project's published DistilBERT token-classification
model (`2laaaa/distilbert-conll-ner`). It highlights detected person (PER),
organization (ORG), location (LOC), and miscellaneous (MISC) spans.

The interface includes example sentences, highlighted predictions, an entity
count, and a table with each entity's character span. Submit text with the
**Analyze text** button or press Enter; use **Clear** to reset the workspace.

## Run locally

From the project directory:

```bash
python -m pip install -r requirements.txt
python app.py
```

The model downloads from Hugging Face on first run. Set `NER_MODEL_ID` to use a
different compatible Hugging Face token-classification model:

```powershell
$env:NER_MODEL_ID = "your-account/your-model"
python app.py
```

## Deploy to Hugging Face Spaces

1. Create a Space and select **Gradio** as its SDK.
2. Upload `app.py`, `requirements.txt`, and this `README.md` to the Space.
3. The Space installs the requirements and downloads the public model when it
   starts. If using a private model, add a Hugging Face token as a Space secret
   and configure authentication before loading the model.

The app deploys the DistilBERT model referenced by the notebook's prediction
and Hub-upload cells. The separately saved BiLSTM-CRF checkpoint is not used by
this interface.
