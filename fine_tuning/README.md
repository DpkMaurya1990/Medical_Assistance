# Medical QLoRA Fine-Tuning

This folder documents the domain fine-tuning extension for the Medical Assistance project.

## Objective

Fine-tune `mistralai/Mistral-7B-Instruct-v0.2` on medical multiple-choice Q&A data using QLoRA and evaluate the resulting LoRA adapter against the clean base model.

## Dataset

Dataset used:

`medalpaca/medical_meadow_medqa`

The dataset was converted into supervised fine-tuning format:

- `system`: medical assistant behavior and safety instruction
- `user`: medical question and answer options
- `assistant`: reference answer

Prepared split:

- Train: 9,160 examples
- Validation: 509 examples
- Test: 509 examples
- Fixed evaluation subset: 20 examples

## Fine-Tuning Stack

- `transformers`
- `peft`
- `trl` / `SFTTrainer`
- `bitsandbytes`
- QLoRA 4-bit quantization
- LoRA adapter training

The base model was loaded in 4-bit precision and only the LoRA adapter weights were trained.

## Training Summary

Base model:

`mistralai/Mistral-7B-Instruct-v0.2`

Training approach:

- Initial QLoRA run: 200 steps
- Continued adapter training: additional 300 steps
- Training runtime: Google Colab T4 GPU
- Local laptop used only for dataset preparation and notebook development

## Evaluation Summary

Evaluation was performed on a fixed 20-question medical multiple-choice set using option-level exact match.

Final clean comparison:

| Model | Correct | Accuracy |
|---|---:|---:|
| Base Mistral-7B-Instruct | 7 / 20 | 35% |
| Continued QLoRA Adapter | 7 / 20 | 35% |

The continued adapter matched the base model on this small evaluation set. Further improvement may require reasoning-rich labels, longer training, prompt-format changes, or a larger evaluation benchmark.

## Files

- `Medical_Finetuning_QLoRA.ipynb`: end-to-end dataset preparation, QLoRA training, adapter loading, and evaluation notebook
- `evaluation_summary_20q.json`: summary metrics
- `evaluation_details_20q.json`: per-question base vs adapter predictions
