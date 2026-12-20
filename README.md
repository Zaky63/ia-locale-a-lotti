# Batch LLM inference on a used workstation

Scripts, question lists and hashes behind the article [«IA locale a lotti su una workstation usata: che cosa abbiamo misurato»](https://my-ia.it/articoli/ia-locale-a-lotti/) (20 December 2026, my-ia.it, in Italian). Full documentation in Italian: [LEGGIMI.md](LEGGIMI.md).

**Question:** can a 2014 workstation with a 16 GB GPU do useful LLM work on documents that must stay on-premises? **Short answer:** yes, if the work runs in batches. A 35B MoE model does almost the same work as a 125B one in a seventh of the time, and the bigger model does not hallucinate less on the given context.

## Machine and engine

HP Z440, Xeon E5-1620 v3 (4C/8T), 32 GB DDR4-2133, RTX 5060 Ti 16 GB on PCIe 3.0 ×8, driver 620.70.06, Ubuntu Server 26.04.1, llama.cpp `b12977` (v1.1.1, official CUDA 12.8 build). Models larger than RAM are loaded with `-lm mmap` and stream their weights from an NVMe disk.

## Main results

Second run (L19). Seed 42, temperature 0, reasoning off, 4 parallel requests, 16,384 context, direct answers.

| Test | Qwen3.6 35B-A3B, 4-bit | Qwen3.8-Flash-Next 125B, 3-bit | same 125B, 4-bit |
|---|---:|---:|---:|
| MMLU-Pro (980 questions) | 64.90 | 68.37 | 70.71 |
| SuperGPQA (1,000) | 43.20 | 43.40 | 45.70 |
| IFBench, loose (300) | 37.67 | 45.67 | 43.67 |
| Time for the three tests | 34 min | 4 h 23 min | 21 h 28 min |

| FaithEval | Qwen3.6 35B | Qwen3.8 125B |
|---|---:|---:|
| Says the answer is not there (500 unanswerable) | 58.0 | 43.6 |
| Flags the conflict (500 inconsistent) | 78.4 | 90.4 |
| Control: correct letter (300 counterfactual) | 58.67 | 61.67 |

- Rules and thresholds were written before measuring. All comparisons are paired, with an exact McNemar test, and every count was redone with an independent script.
- The 125B beats the 35B on MMLU-Pro and IFBench, barely but repeatably. More bits buy nothing measurable: the 8-bit 35B equals its 4-bit, and the 4-bit 125B does not beat its 3-bit.
- On FaithEval the 125B flags contradictions more often, but answers from its own knowledge more often when the answer is missing from the text.

## Layout

| Folder | Content |
|---|---|
| `test-standard/` | MMLU-Pro, SuperGPQA, IFBench: question preparation, overnight runner, scoring, independent recount |
| `faitheval/` | FaithEval: preparation, runner, scoring, independent recount |
| `motore/` | llama.cpp configuration benchmarks (expert cache vs whole layers), GGUF inspection, 3-bit-experts variant (E3K) |
| `comune/` | resumable download with SHA-256 check |
| `elenchi/` | IDs of the questions used |
| `risultati/` | verdicts, per-model summaries (time, tokens, VRAM, disk reads), recounts |
| `impronte/` | SHA-256 of models, llama.cpp, dataset sources, prepared questions and all raw answers |

Questions and raw answers are not included: the datasets keep their own licences, and FaithEval is research-only. Regenerate them with the preparation scripts, then check them against the hashes in `impronte/`.

The scripts are published exactly as they were run. Their comments are the original lab notes, in Italian. Paths (`~/s01/…`, `/mnt/lab/…`) are those of our machine. The `frt3()` wait in the runners yields the GPU to another project on the same box and can be removed elsewhere.

## Licence

Scripts: MIT (`LICENSE`). Models and datasets: their authors' licences.

---

Written together with Claude. The choices, and the responsibility for what is written here, are mine.
