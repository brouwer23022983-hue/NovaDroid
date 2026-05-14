# Nova Local Reasoning Training

Doel: Nova laten groeien richting een eigen lokale reasoning-core zonder cloud-API. Dit is geen training vanaf nul zoals een frontiermodel; dat vraagt enorme clusters en honderden miljarden tokens. De haalbare route is: open lokaal basismodel, eigen Nova-data, LoRA/SFT, daarna DPO en eventueel GGUF-quantisatie.

## Fases

1. `phase_0_runtime`
   Installeer `llama.cpp` en een Nederlands GGUF-model. Dit maakt Nova bruikbaar zonder API.

2. `phase_1_identity`
   Train Nova's identiteit, spreekstijl, robotveiligheid en basisinstructies. Mix `training/nova_seed.jsonl` met `BramVanroy/alpaca-cleaned-dutch`.

3. `phase_2_conversation`
   Leer vloeiend Nederlands gesprek voeren met `BramVanroy/no_robots_dutch`,
   `BramVanroy/ultrachat_200k_dutch`, `aacudad/86k_DUTCH_conversational` en
   `yhavinga/Openhermes-2.5-dutch-97k`.

4. `phase_3_reasoning`
   Voeg redeneren toe met Nederlandse leesbegrip- en QA-data zoals
   `BramVanroy/belebele_dutch`, `AgentWaller/dutch-oasst1-qa-format` en
   `Nelis5174473/Dutch-QA-Pairs-Rijksoverheid`. `openai/gsm8k` staat nog in
   het manifest maar is voorlopig uitgeschakeld omdat we nu alleen Nederlands willen.

5. `phase_4_preference`
   DPO alignment met `BramVanroy/ultra_feedback_dutch_cleaned`, zodat Nova betere antwoorden verkiest boven zwakkere antwoorden.

6. `phase_5_optional_pretraining`
   Alleen als je serieuze GPU/storage hebt: stream samples uit
   `GPT-NL/GPT-NL_Public_Corpus`, `wikimedia/wikipedia` met config `20231101.nl`
   en `HuggingFaceFW/fineweb-2` met config `nld_Latn`. Gated corpora zoals
   OSCAR en CulturaX staan in het manifest, maar blijven uitgeschakeld tot we
   authenticatie, opslag en licenties strak hebben.

## Commands

Prepare SFT data:

```powershell
python training/prepare_datasets.py --phase phase_1_identity --limit 5000
python training/prepare_datasets.py --phase phase_2_conversation --limit 20000
python training/prepare_datasets.py --phase phase_3_reasoning --limit 8000
```

Train een LoRA-adapter:

```powershell
python training/train_sft_lora.py --data data/training/phase_1_identity_sft.jsonl --output models/nova-phase1-lora
```

DPO-fase:

```powershell
python training/prepare_datasets.py --phase phase_4_preference --limit 20000
python training/train_dpo_lora.py --data data/training/phase_4_preference_dpo.jsonl --output models/nova-phase4-dpo-lora
```

Let op: LoRA-training vraagt een werkende `.venv`, de packages uit
`requirements-training.txt` en CUDA-PyTorch. De full-training runner bouwt de datasets
wel op CPU, maar start LoRA niet als `torch.cuda.is_available()` false is.
