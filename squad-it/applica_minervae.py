#!/usr/bin/env python3
"""OS4IA-S02 H21: unica modifica a llama.cpp b12977 - riconoscimento del tokenizzatore di MinervaE e sua regola di separazione.
Uso: python3 -I applica_minervae.py <cartella_llama.cpp>   (fallisce se un punto di inserimento non compare esattamente una volta)"""
import sys, os
d = sys.argv[1]
def edit(rel, old, new):
    p = os.path.join(d, rel); t = open(p, encoding="utf-8").read()
    if t.count(old) != 1: sys.exit("ERRORE: %s: punto di inserimento trovato %d volte: %r" % (rel, t.count(old), old[:70]))
    open(p, "w", encoding="utf-8").write(t.replace(old, new))
# 1. enum
edit("src/llama-vocab.h", "    LLAMA_VOCAB_PRE_TYPE_RAON              = 68,\n",
     "    LLAMA_VOCAB_PRE_TYPE_RAON              = 68,\n    LLAMA_VOCAB_PRE_TYPE_MINERVAE          = 69,\n")
# 2. regola di separazione: tokenizer.json, pre_tokenizer.pretokenizers[0].pattern.Regex, con (?i:...) riscritto a classi [xX]
# originale: (?i:'s|'t|'re|'ve|'m|'ll|'d| ?dell['’]| ?all['’]| ?dall['’]| ?quell['’]| ?nell['’]| ?sull['’]| ?un['’]| ?l['’]| ?d['’]| ?c['’]| ?s['’]| ?po['’]| ?t['’]| ?m['’]| ?v['’]| ?com['’]| ?quant['’]| ?quand['’]| ?quest['’]| ?bell['’]| ?sant['’])| ?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
def ci(w): return "".join("[%s%s]" % (c, c.upper()) if c.isalpha() else c for c in w)
ap = ["dell", "all", "dall", "quell", "nell", "sull", "un", "l", "d", "c", "s", "po", "t", "m", "v", "com", "quant", "quand", "quest", "bell", "sant"]
alt = ["'[sS]", "'[tT]", "'[rR][eE]", "'[vV][eE]", "'[mM]", "'[lL][lL]", "'[dD]"] + [" ?" + ci(w) + "['’]" for w in ap]
rx = "(?:" + "|".join(alt) + ")| ?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
cpp = rx.replace("\\", "\\\\")
edit("src/llama-vocab.cpp", "            case LLAMA_VOCAB_PRE_TYPE_TINY_AYA:\n                regex_exprs = {",
     "            case LLAMA_VOCAB_PRE_TYPE_MINERVAE:\n                regex_exprs = {\n                    // regex from tokenizer.json of sapienzanlp/MinervaE-20B-A3B-Instruct, with (?i:...) written out as [xX] classes\n"
     "                    // (the Italian elisions dell', all', dall', quell', nell', sull', un', l', d', c', s', po', t', m', v', com', quant', quand', quest', bell', sant' take ' or U+2019)\n"
     "                    \"" + cpp + "\",\n                };\n                break;\n            case LLAMA_VOCAB_PRE_TYPE_TINY_AYA:\n                regex_exprs = {")
# 3. riconoscimento del nome scritto dalla conversione
edit("src/llama-vocab.cpp", "            } else {\n                throw std::runtime_error(format(\"unknown pre-tokenizer type: '%s'\", tokenizer_pre.c_str()));",
     "            } else if (\n                tokenizer_pre == \"minervae\") {\n                pre_type = LLAMA_VOCAB_PRE_TYPE_MINERVAE;\n                clean_spaces = false;\n"
     "            } else {\n                throw std::runtime_error(format(\"unknown pre-tokenizer type: '%s'\", tokenizer_pre.c_str()));")
# 4. conversione: impronta del tokenizzatore (chkhsh calcolato dalla conversione con transformers 4.57.6, BOS incluso)
edit("conversion/base.py", "            res = \"raon\"\n",
     "            res = \"raon\"\n        if chkhsh == \"91d56536bcae0b58745eed8940246d243c19b60008c9a93fd278bd6c488d7870\":\n            # ref: https://huggingface.co/sapienzanlp/MinervaE-20B-A3B-Instruct\n            res = \"minervae\"\n")
# 5. gestore dedicato in unicode.cpp (come per qwen2/qwen35/raon): il ripiego std::regex rifiuta le espressioni con categorie unicode e caratteri non ASCII (U+2019)
inc = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "minervae_unicode_funz.cpp.inc"), encoding="utf-8").read()
edit("src/unicode.cpp", "template <typename CharT>\nstatic std::vector<size_t> unicode_regex_split_stl(",
     inc + "template <typename CharT>\nstatic std::vector<size_t> unicode_regex_split_stl(")
edit("src/unicode.cpp", "        bpe_offsets = unicode_regex_split_custom_raon(text, offsets);\n    }\n",
     "        bpe_offsets = unicode_regex_split_custom_raon(text, offsets);\n    } else if (regex_expr == \"" + cpp + "\") {\n        // MinervaE: must match the LLAMA_VOCAB_PRE_TYPE_MINERVAE regex in llama-vocab.cpp byte for byte\n        bpe_offsets = unicode_regex_split_custom_minervae(text, offsets);\n    }\n")
print("ok")
