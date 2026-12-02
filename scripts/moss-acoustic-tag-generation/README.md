# MOSS sound annotations

These files define an offline annotation workflow for vocal-imitation/reference-SFX pairs from QVIM DEV, QVIM EVAL, and ESC-50-Voice. `moss.py` runs acoustic extraction on each reference SFX. The literal prompt describes metadata-based extraction; a dataset-specific caller must supply the metadata and parse its JSON response. Associate annotations with the corresponding imitation/reference pair.

## Acoustic keywords

The **Acoustic Keywords** column describes how the reference sounds, using audible qualities such as pitch, texture, rhythm, or reverberation. For example, a clip might be described as `low-pitched, sharp, reverberant`. The script runs MOSS-Audio-4B-Instruct with the [acoustic prompt](prompts/acoustic_keyword_gen_instruction.txt) and parses the keyword line.

## Literal keywords

The [literal prompt](prompts/literal_keyword_extraction_instruction.txt) instructs MOSS to extract source information from dataset metadata as text.

| Column | What it describes |
| --- | --- |
| **Sound category** | The broad source or event, such as `rain`. Comes from QVIM’s `Class` or ESC-50-Voice’s `category`. |
| **Additional literal descriptors** | More specific context supplied by the dataset, such as `falls hard on cement` from a QVIM reference filename. Leave this blank when the metadata provides no extra detail, as with the current ESC-50-Voice fields. |

The literal prompt also returns the normalized source phrase and provenance for review. `moss.py` provides a shared inference function. A dataset runner still needs to supply the literal metadata and parse the JSON response.

## Combined search hint

The [combined hint prompt](prompts/combined_text_hint_instruction.txt) gives a text LLM the literal and acoustic fields to produce a concise, natural search hint that can accompany a vocal imitation.
