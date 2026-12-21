// MinervaE regex from tokenizer.json (sapienzanlp/MinervaE-20B-A3B-Instruct), (?i:...) written out as [xX] classes; must match LLAMA_VOCAB_PRE_TYPE_MINERVAE in llama-vocab.cpp:
//   '[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD]  |  <space>?(dell|all|dall|quell|nell|sull|un|l|d|c|s|po|t|m|v|com|quant|quand|quest|bell|sant)['U+2019]  (case-insensitive)
//   | <space>?[\p{L}\p{M}]+ | \p{N} | <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
static std::vector<size_t> unicode_regex_split_custom_minervae(const std::string & text, const std::vector<size_t> & offsets) {
    static const std::string ELISIONS[] = { "dell", "all", "dall", "quell", "nell", "sull", "un", "l", "d", "c", "s", "po", "t", "m", "v", "com", "quant", "quand", "quest", "bell", "sant" };

    std::vector<size_t> bpe_offsets; // store the offset of each word
    bpe_offsets.reserve(offsets.size()); // Reserve memory for the approximate size

    const auto cpts = unicode_cpts_from_utf8(text);

    size_t start = 0;
    for (auto offset : offsets) {
        const size_t offset_ini = start;
        const size_t offset_end = start + offset;
        assert(offset_end <= cpts.size());
        start = offset_end;

        static const uint32_t OUT_OF_RANGE = 0xFFFFFFFF;
        auto _get_cpt = [&] (const size_t pos) -> uint32_t {
            return (offset_ini <= pos && pos < offset_end) ? cpts[pos] : OUT_OF_RANGE;
        };

        auto _get_flags = [&] (const size_t pos) -> unicode_cpt_flags {
            return (offset_ini <= pos && pos < offset_end) ? unicode_cpt_flags_from_cpt(cpts[pos]) : unicode_cpt_flags{};
        };

        size_t _prev_end = offset_ini;
        auto _add_token = [&] (const size_t end) -> size_t {
            assert(_prev_end <= end && end <= offset_end);
            size_t len = end - _prev_end;
            if (len > 0) {
                bpe_offsets.push_back(len);
            }
            _prev_end = end;
            return len;
        };

        for (size_t pos = offset_ini; pos < offset_end; /*pos++*/ ) {
            const uint32_t cpt = _get_cpt(pos);
            const auto flags = _get_flags(pos);

            // regex: '[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD]
            if (cpt == '\'' && pos+1 < offset_end) {
                uint32_t cpt_next = unicode_tolower(_get_cpt(pos+1));
                if (cpt_next == 's' || cpt_next == 't' || cpt_next == 'm' || cpt_next == 'd') {
                    pos += _add_token(pos+2);
                    continue;
                }
                if (pos+2 < offset_end) {
                    uint32_t cpt_next_next = unicode_tolower(_get_cpt(pos+2));
                    if ((cpt_next == 'r' && cpt_next_next == 'e') ||
                        (cpt_next == 'v' && cpt_next_next == 'e') ||
                        (cpt_next == 'l' && cpt_next_next == 'l')) {
                        pos += _add_token(pos+3);
                        continue;
                    }
                }
            }

            // regex: <space>?(dell|all|dall|quell|nell|sull|un|l|d|c|s|po|t|m|v|com|quant|quand|quest|bell|sant)['U+2019]  (case-insensitive)
            {
                const size_t p = pos + (cpt == ' ');
                size_t match_end = 0;
                for (const auto & w : ELISIONS) {
                    bool ok = true;
                    for (size_t k = 0; k < w.size(); ++k) {
                        const uint32_t c = _get_cpt(p + k);
                        if (c == OUT_OF_RANGE || unicode_tolower(c) != (uint32_t) w[k]) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) {
                        continue;
                    }
                    const uint32_t a = _get_cpt(p + w.size());
                    if (a == '\'' || a == 0x2019) {
                        match_end = p + w.size() + 1;
                        break;
                    }
                }
                if (match_end > 0) {
                    pos += _add_token(match_end);
                    continue;
                }
            }

            // regex: <space>?[\p{L}\p{M}]+
            {
                size_t p = pos + (cpt == ' ');
                if (_get_flags(p).is_letter || _get_flags(p).is_accent_mark) {
                    while (_get_flags(p).is_letter || _get_flags(p).is_accent_mark) {
                        p++;
                    }
                    pos = p;
                    _add_token(pos);
                    continue;
                }
            }

            // regex: \p{N}
            if (flags.is_number) {
                pos++;
                _add_token(pos);
                continue;
            }

            // regex: <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
            auto flags2 = (cpt == ' ' ? _get_flags(pos+1) : flags);
            if (!(flags2.is_whitespace | flags2.is_letter | flags2.is_accent_mark | flags2.is_number) && flags.as_uint()) {
                pos += (cpt == ' ');
                while (!(flags2.is_whitespace | flags2.is_letter | flags2.is_accent_mark | flags2.is_number) && flags2.as_uint()) {
                    flags2 = _get_flags(++pos);
                }
                uint32_t cpt2 = _get_cpt(pos);
                while (cpt2 == '\r' || cpt2 == '\n') {
                    cpt2 = _get_cpt(++pos);
                }
                _add_token(pos);
                continue;
            }

            size_t num_whitespaces = 0;
            size_t last_end_r_or_n = 0;
            while (_get_flags(pos+num_whitespaces).is_whitespace) {
                uint32_t cpt2 = _get_cpt(pos+num_whitespaces);
                if (cpt2 == '\r' || cpt2 == '\n') {
                    last_end_r_or_n = pos + num_whitespaces + 1;
                }
                num_whitespaces++;
            }

            // regex: \s*[\r\n]+
            if (last_end_r_or_n > 0) {
                pos = last_end_r_or_n;
                _add_token(pos);
                continue;
            }

            // regex: \s+(?!\S)
            if (num_whitespaces > 1 && _get_cpt(pos+num_whitespaces) != OUT_OF_RANGE) {
                pos += num_whitespaces - 1;
                _add_token(pos);
                continue;
            }

            // regex: \s+
            if (num_whitespaces > 0) {
                pos += num_whitespaces;
                _add_token(pos);
                continue;
            }

            // no matches
            _add_token(++pos);
        }
    }

    return bpe_offsets;
}

