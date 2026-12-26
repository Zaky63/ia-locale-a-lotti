# IA locale a lotti su una workstation usata

Script, elenchi delle domande e impronte delle prove raccontate nell'articolo [«IA locale a lotti su una workstation usata: che cosa abbiamo misurato»](https://my-ia.it/articoli/ia-locale-a-lotti/) (20 dicembre 2026, su my-ia.it).

La domanda: si può far lavorare un modello linguistico in locale, su una workstation del 2014 con una scheda video da 16 GB, su documenti che non devono uscire di casa o dall'ufficio? In breve: sì, se il lavoro si fa a lotti. Un modello da 35 miliardi di parametri fa quasi lo stesso lavoro di uno da 125, in un settimo del tempo, e il più grande non inventa di meno.

Dopo l'articolo si è aggiunta una prova sulla lettura in italiano, H21 (21/12/2026): MinervaE-20B-A3B, addestrato per un terzo in italiano, contro il Qwen3.6 su SQuAD-it. Risultato: il generalista legge meglio.

*English summary: [README.md](README.md).*

## Che cosa c'è

| Cartella | Contenuto |
|---|---|
| `test-standard/` | MMLU-Pro (980 domande), SuperGPQA (1.000) e IFBench (300) su più modelli: preparazione delle domande, catena notturna, conti e riconteggio indipendente. Prove H16 (17–18/12/2026) e L19 (18–19/12/2026). |
| `faitheval/` | FaithEval: 500 testi senza la risposta, 500 contraddittori, 300 controfattuali di controllo. Prova H20 (19/12/2026). |
| `squad-it/` | SQuAD-it: 1.000 domande in italiano su paragrafi di Wikipedia, MinervaE contro il Qwen3.6, con la modifica di llama.cpp che serve per il tokenizzatore di MinervaE (`minervae_tokenizer.patch`). Prova H21 (20–21/12/2026), fatta dopo l'articolo. |
| `velvet2/` | Supporto a llama.cpp per Velvet2-12B-A2.7B di Almawave, con i controlli di correttezza (25/12/2026). Istruzioni in `velvet2/LEGGIMI.md`; nessuna valutazione del modello. |
| `motore/` | Misure della configurazione di llama.cpp (strati in RAM, cache degli esperti), lettura dei file GGUF, costruzione della variante con gli esperti a 3 bit (E3K). |
| `comune/` | Download con ripresa e verifica SHA-256, usato dagli script `scarica_*.sh`. |
| `elenchi/` | Gli identificativi delle domande usate in ogni test, con il gruppo o la materia. |
| `risultati/` | Esiti di ogni prova (`*_esito.json`), riepiloghi per modello (tempi, token, VRAM, letture dal disco) e riconteggi. |
| `impronte/` | SHA-256 dei modelli, di llama.cpp, dei file d'origine dei test, delle domande preparate e di tutte le risposte grezze. |

Le domande e le risposte grezze non sono qui: i dataset hanno le loro licenze, e FaithEval è rilasciato solo per la ricerca. Si rigenerano con gli script di preparazione, e le impronte in `impronte/` dicono se si è arrivati esattamente alle stesse domande.

## Macchina e motore

- HP Z440, Intel Xeon E5-1620 v3 (4 core, 8 thread), 32 GB DDR4-2133 su quattro canali.
- NVIDIA RTX 5060 Ti 16 GB su PCIe 3.0 ×8, driver 620.70.06.
- Ubuntu Server 26.04.1, kernel 7.0.0-48.
- llama.cpp `b12977` (release v1.1.1), build ufficiale per CUDA 12.8; impronte in `impronte/motore.sha256`.
- Modelli più grandi della RAM caricati con `-lm mmap`: i pesi che non stanno in memoria si leggono dal disco.

## Modelli

| Sigla | Modello | Bit | Deposito e commit |
|---|---|---|---|
| Q36 | Qwen3.6 35B-A3B | 4 | `ggml-org/Qwen3.6-35B-A3B-GGUF` @`52f9f9b8` |
| E3K | Qwen3.6 35B-A3B, esperti a 3 bit | 3–4 | costruito con `motore/costruisci_e3k.sh` dal BF16 dello stesso deposito |
| Q8 | Qwen3.6 35B-A3B | 8 | `unsloth/Qwen3.6-35B-A3B-GGUF` @`a483e9e6` |
| Q4 | Qwen4 35B-A3B | 4 | `ggml-org/Qwen4-35B-A3B-GGUF` @`06c1bf24` |
| G4 | Gemma 4 26B-A4B (QAT) | 4 | `google/gemma-4-26B-A4B-it-qat-q4_0-gguf` @`d1c082be` |
| Q38 | Qwen3.8-Flash-Next 125B | 3 | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` @`ed59f920` |
| Q38Q4 | Qwen3.8-Flash-Next 125B | 4 | `unsloth/Qwen3.8-Flash-Next-GGUF` @`f5d175de` |
| M4 | Mistral Small 4 119B | 3 | `unsloth/Mistral-Small-4-119B-2603-GGUF` @`bd93c721` |
| MV | MinervaE-20B-A3B-Instruct (Sapienza NLP) | 6 (Q4_K_M, vedi H21) | `sapienzanlp/MinervaE-20B-A3B-Instruct` @`3e4e1878`, convertito e compresso con `squad-it/` |

## Regole

Le regole e le soglie di ogni prova sono state scritte prima di misurare e non sono state ritoccate dopo.

- **Condizioni comuni:** seme 42, temperatura 0, ragionamento spento, 4 richieste insieme, contesto 16.384 token; 32 token di risposta per le domande a scelta, 2.048 per IFBench, 256 per FaithEval, 64 per SQuAD-it.
- **Confronti appaiati:** stesse domande per tutti i modelli; si contano le domande che uno indovina e l'altro sbaglia, con il test esatto di McNemar (bilaterale).
- **Test standard (H16):** il modello grande «vince» se guadagna almeno 3 punti (5 su IFBench) in almeno due test su tre, con p < 0,05.
- **Validità:** un test non vale per un modello se in più del 5% delle domande a scelta multipla non indica la lettera dell'opzione richiesta.
- **FaithEval (H20):** il grande è «più fedele» se vince di almeno 5 punti (p < 0,05) su uno dei due compiti principali, non perde altrettanto sull'altro e non perde sul controllo.
- **SQuAD-it (H21):** MinervaE «legge meglio» se fa almeno 3 punti di risposte esatte in più del Qwen3.6, con p < 0,05; «peggio» se ne perde almeno 3 con p < 0,05; altrimenti «pari». Prima di misurare, i token di llama.cpp devono essere identici a quelli di Hugging Face su tutte le 1.000 domande.
- **Riconteggio:** ogni conto è rifatto con un secondo programma scritto da capo (`riconta_*.js`); IFBench anche con lo script ufficiale di AllenAI.

## Risultati principali

| Test | Qwen3.6 35B, 4 bit | Qwen3.8 125B, 3 bit | Qwen3.8 125B, 4 bit |
|---|---:|---:|---:|
| MMLU-Pro | 64,90 | 68,37 | 70,71 |
| SuperGPQA | 43,20 | 43,40 | 45,70 |
| IFBench («loose») | 37,67 | 45,67 | 43,67 |
| Tempo per i tre test | 34 min | 4 h 23 min | 21 h 28 min |

Seconda serie di misure (L19); la prima (H16) è in `risultati/h16_esito.json`.

| FaithEval | Qwen3.6 35B | Qwen3.8 125B |
|---|---:|---:|
| Dice che la risposta non c'è (500 testi senza risposta) | 58,0 | 43,6 |
| Segnala il conflitto (500 testi contraddittori) | 78,4 | 90,4 |
| Controllo: lettera giusta (300 controfattuali) | 58,67 | 61,67 |

Verdetti: il 125B batte il 35B sui test standard, al limite e in modo ripetibile; più bit non comprano qualità (l'8 bit del 35B vale il 4 bit, il 4 bit del 125B non batte il 3 bit); sul testo dato il 125B non inventa meno.

**Aggiunta del 21/12/2026, SQuAD-it (H21).** 1.000 domande in italiano, una per paragrafo (seme 42); la risposta giusta è un pezzo del testo.

| SQuAD-it | MinervaE 20B | Qwen3.6 35B |
|---|---:|---:|
| Risposte esatte | 60,2 | 64,2 |
| F1 | 72,98 | 80,57 |
| Risposte che non sono un pezzo del testo | 106 | 36 |
| Tempo per 1.000 domande | 132 s | 582 s |
| Bit per peso effettivi | 6,02 | 4,74 |

Verdetto: «peggio» (−4,0 punti, p = 0,015). MinervaE riformula invece di copiare dal testo; in compenso sta tutto nella scheda video ed è 4,4 volte più veloce. Il suo Q4_K_M ha 6 bit per peso perché la dimensione del modello (2.880) non si divide nei blocchi da 256 dei tipi K: i bit in più potevano solo aiutarlo.

## Come rifare le prove

1. **Modelli:** gli script `scarica_*.sh` contengono depositi e commit; le impronte sono in `impronte/modelli.sha256`.
2. **Domande:** `test-standard/prepara_h16.py` (MMLU-Pro, SuperGPQA, IFBench) e `faitheval/prepara_h20.py` leggono i file d'origine dei dataset, le cui impronte sono in `impronte/*_sorgenti.sha256`. Le domande prodotte devono avere le impronte di `impronte/*_voci_e_script.sha256`.
3. **Corsa:** `catena_h16.sh`, `catena_l19.sh` e `catena_h20.sh` avviano `llama-server`, fanno una prova di carico, mandano le domande con `h16_corsa.py` e scrivono un riepilogo per modello.
4. **SQuAD-it (H21):** `squad-it/scarica_h21.sh` scarica MinervaE; `minervae_tokenizer.patch` (applicata con `applica_minervae.py`) aggiunge a llama.cpp `b12977` il tokenizzatore di MinervaE, e `compila_h21.sh` ricompila solo `libllama`, da usare al posto di quella della build ufficiale. Poi conversione e compressione, `campione_h21.py` e `prepara_h21.py` per le domande, `cancello_h21_bis.py` per il controllo dei token, `catena_h21.sh` per la corsa, `conta_h21.py`, `riconta_h21.js` e `riconta_h21_cloud.py` per i conti.
5. **Conti:** `conta_h16.py`, `conta_l18.py`, `conta_h19.py` e `conta_h20.py` applicano le regole; `riconta_mcq.js` e `riconta_h20.js` rifanno i conti da capo. Per IFBench serve il codice ufficiale di AllenAI ([allenai/IFBench](https://github.com/allenai/IFBench)).

**Avvertenze.**
- Gli script sono quelli usati davvero, senza ritocchi. Usano i percorsi della nostra macchina (`~/s01/…` per script e domande, `/mnt/lab/…` per modelli e risultati), da adattare all'inizio di ogni script.
- La funzione `frt3()` delle catene aspetta che finisca un altro progetto che gira sulla stessa macchina: altrove si può togliere.
- I commenti sono le note di laboratorio originali, in italiano. Le sigle (H16, L19, H20, BR …) rimandano ai rapporti interni delle prove.
- In `squad-it/`, `cancello_h21.py` è il primo controllo dei token, scritto male: confrontava il testo del prompt e cadeva su tutte le domande per il token d'inizio, che il server toglie dal testo e aggiunge da sé. Il controllo valido è `cancello_h21_bis.py`; lo teniamo come traccia.
- La modifica di llama.cpp per MinervaE non è nel ramo principale: va usata solo per riprodurre H21.
- Anche la modifica in `velvet2/` non è nel ramo principale di llama.cpp.
- Il verdetto vale per questi file, questo motore e queste condizioni, non per i modelli in sé. I test sono in inglese, tranne SQuAD-it.

## Licenza

Gli script sono rilasciati con licenza MIT (`LICENSE`). Modelli e dataset restano sotto le licenze dei loro autori.

---

Scritto a quattro mani con Claude. Le scelte, e la responsabilità di quello che c'è scritto, sono mie.
