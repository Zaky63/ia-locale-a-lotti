# Velvet2-12B-A2.7B in llama.cpp

*English below.*

Una modifica a llama.cpp `b12977` (commit `1579b0254`) che fa girare [AlmawaveLabs/Velvet2-12B-A2.7B](https://huggingface.co/AlmawaveLabs/Velvet2-12B-A2.7B), architettura `velvet_moe`. È un lavoro indipendente: non viene da Almawave e non è nel ramo principale di llama.cpp. Qui c'è solo il supporto con le sue verifiche, nessuna valutazione del modello.

## Che cosa aggiunge

- **Architettura `velvet-moe`** (`new/velvet-moe.cpp`): 2 strati densi e 28 MoE, 64 esperti con 8 attivi, più un esperto condiviso. Di nuovo c'è l'interruttore dell'esperto condiviso: `g = 0,001 + 0,999 · sigmoid(W2 · silu(W1 · x) + b2)`.
- **YaRN senza arrotondamento** (`truncate: false`): llama.cpp di norma arrotonda i due estremi della correzione, Velvet2 no. Con l'arrotondamento il modello gira lo stesso, ma sui testi lunghi calcola altro.
- **Conversione** (`new/velvet.py`): separa le matrici degli esperti, che nell'originale sono unite, e scarta il modulo MTP, che in risposta non serve.
- **Tokenizzatore `velvet2`:** la regola di separazione delle parole.

## Come si usa

```bash
git clone --branch b12977 --depth 1 https://github.com/ggml-org/llama.cpp
python3 applica_velvet2.py llama.cpp        # oppure: git -C llama.cpp apply ../velvet2_b12977.patch
# poi si compila llama.cpp come al solito
python3 llama.cpp/convert_hf_to_gguf.py CARTELLA_DEL_MODELLO --outtype bf16 --outfile velvet2-bf16.gguf
llama-quantize velvet2-bf16.gguf velvet2-Q4_K_M.gguf Q4_K_M
llama-server -m velvet2-Q4_K_M.gguf --jinja -ngl 99
```

Il Q4_K_M pesa 7,6 GB. Il ragionamento si spegne con `--chat-template-kwargs '{"enable_thinking":false}'`. I pesi si scaricano da Hugging Face dopo aver accettato le condizioni; qui non ci sono.

## Verifiche

Revisione del modello `72a67a8b`, il riferimento è il codice di Almawave con Transformers 5.9.0 calcolato a 32 bit.

- **Token:** identici a Hugging Face su 4.580 domande (1.648.691 token).
- **Probabilità**, su 35 domande e 12.013 posizioni. Soglie fissate prima: stessa parola più probabile almeno nel 99% dei casi, KLD media entro 0,001.

| Condizione | KLD media | Stessa parola |
|---|---:|---:|
| GGUF BF16, GPU, memoria KV a 16 bit | 0,00154 | 98,69% |
| GGUF F32, senza GPU, memoria KV a 32 bit | 0,0000019 | 100% |
| Codice di Almawave in BF16 contro se stesso in F32 (7 domande) | 0,00386 | 96,53% |

La prima condizione non passava le soglie. La causa sono gli arrotondamenti a 16 bit del motore, non la modifica: tolti quelli, i due programmi coincidono. La condizione del controllo è stata quindi cambiata dopo aver visto quei numeri, a soglie invariate. Gli esiti completi sono in `../risultati/velvet2_cancelli.json`.

Non provati: contesti lunghi (la domanda più lunga del confronto sulle probabilità è di 848 token), chiamate a strumenti, altre schede video.

## File

`applica_velvet2.py` applica la modifica (`velvet2_b12977.patch` è la stessa in forma di patch). `prompt.py` e `g1.py` controllano i token; `g2_rif.py`, `logit.cpp` e `g2_cfr.py` le probabilità; `strati.cpp` e `strati.py` confrontano strato per strato. `costruisci_v2.sh` è la catena usata sulla nostra macchina, con i nostri percorsi.

La modifica è scritta leggendo il codice e la configurazione pubblicati da Almawave con licenza Apache 2.0; la regola del tokenizzatore è ripresa dal loro `tokenizer.json`. Il codice di Almawave non è incluso. Se vuoi portarla nel ramo principale di llama.cpp, fai pure.

---

## English

A patch for llama.cpp `b12977` that runs [AlmawaveLabs/Velvet2-12B-A2.7B](https://huggingface.co/AlmawaveLabs/Velvet2-12B-A2.7B) (`velvet_moe`). Independent work, not from Almawave and not upstream. It contains support code and correctness checks only, no evaluation of the model.

It adds the gated shared expert, YaRN with `truncate: false`, the conversion (fused expert matrices split, MTP dropped) and the `velvet2` pre-tokenizer. See the commands above.

Checks against Almawave's reference code: tokens identical on 4,580 prompts (1,648,691 tokens); next-token distributions on 12,013 positions agree with mean KLD 1.9e-6 and 100% top-1 in F32 on CPU with an F32 KV cache. In BF16 on GPU, mean KLD is 0.00154 and top-1 98.69%, below the 99% threshold set beforehand; the gap comes from the engine's 16-bit rounding, and the check condition was changed after seeing it, with the thresholds unchanged. For scale, the reference code in BF16 differs from itself in F32 by 0.00386.
