"""Single-syllable IPA correspondences adapted from English Wiktionary contributors.
Sources: Module:cmn-pron/data, Module:yue-pron, Module:nan-pron,
Module:wuu-pron and Module:wuu-pron/data, aligned to the 2026-11-01 dump (revision IDs in the pronunciation standards).
Adaptation distributed under CC BY-SA 4.0. See docs/pronunciation-standards.md.
"""

PY_INITIAL = {
    'b': 'p', 'p': 'pʰ', 'd': 't', 't': 'tʰ', 'g': 'k', 'k': 'kʰ', 'h': 'x', 'j': 't͡ɕ',
    'q': 't͡ɕʰ', 'x': 'ɕ', 'ẑ': 'ʈ͡ʂ', 'ĉ': 'ʈ͡ʂʰ', 'ŝ': 'ʂ', 'r': 'ɻ', 'z': 't͡s', 'c': 't͡sʰ',
}

PY_NEUTRAL = {
    'p': 'b̥', 't': 'd̥', 'k': 'g̊', 't͡ɕ': 'd͡ʑ̥', 'ʈ͡ʂ': 'ɖ͡ʐ̥', 't͡s': 'd͡z̥',
}

PY_FINAL = {
    'a': 'ä', 'o': 'ɔ', 'e': 'ɤ', 'ê': 'ɛ', 'ai': 'aɪ̯', 'ei': 'eɪ̯', 'au': 'ɑʊ̯', 'ou': 'oʊ̯',
    'em': 'əm', 'aim': 'aɪ̯m', 'an': 'än', 'en': 'ən', 'ên': 'ɛn', 'aŋ': 'ɑŋ', 'oŋ': 'ʊŋ',
    'eŋ': 'ɤŋ', 'êŋ': 'ɛŋ', 'ia': 'i̯ä', 'io': 'i̯ɔ', 'iê': 'i̯ɛ', 'iai': 'i̯aɪ̯',
    'iau': 'i̯ɑʊ̯', 'iou': 'i̯oʊ̯', 'ian': 'i̯ɛn', 'iaŋ': 'i̯ɑŋ', 'ua': 'u̯ä', 'uo': 'u̯ɔ',
    'uê': 'u̯ɛ', 'uai': 'u̯aɪ̯', 'uei': 'u̯eɪ̯', 'uom': 'u̯ɔm', 'uan': 'u̯än', 'un': 'u̯ən',
    'uaŋ': 'u̯ɑŋ', 'uŋ': 'u̯əŋ', 'ü': 'y', 'üo': 'y̯ɔ', 'üê': 'y̯ɛ', 'üan': 'y̯ɛn', 'ün': 'yn',
    'üŋ': 'i̯ʊŋ', 'ɨ': 'ɻ̩', 'm': 'm̩', 'n': 'n̩', 'ŋ': 'ŋ̍',
}

YUE_INITIAL = {
    'b': 'p', 'p': 'pʰ', 'm': 'm', 'f': 'f', 'd': 't', 't': 'tʰ', 'n': 'n', 'l': 'l', 'g': 'k',
    'k': 'kʰ', 'ng': 'ŋ', 'gw': 'kʷ', 'kw': 'kʷʰ', 'z': 't͡s', 'c': 't͡sʰ', 's': 's', 'h': 'h',
    'w': 'w', 'j': 'j', '': '',
}

YUE_NUCLEUS = {
    'aa': 'aː', 'a': 'ɐ', 'e': 'ɛː', 'er': 'e', 'i': 'iː', 'ir': 'ɪ', 'o': 'ɔː', 'or': 'o',
    'oe': 'œː', 'eo': 'ɵ', 'u': 'uː', 'ur': 'ʊ', 'yu': 'yː',
}

YUE_CODA = {
    'i': 'i̯', 'u': 'u̯', 'y': 'y̯', 'm': 'm', 'n': 'n', 'ng': 'ŋ', 'p': 'p̚', 't': 't̚',
    'k': 'k̚', '': '',
}

POJ_INITIAL = {
    'p': 'p', 'ph': 'pʰ', 'm': 'm', 'b': 'b', 'f': 'f', 't': 't', 'th': 'tʰ', 'n': 'n', 'l': 'l',
    'd': 'd', 'ch': 't͡s', 'chh': 't͡sʰ', 'j': 'd͡z', 's': 's', 'sh': 'ʃ', 'k': 'k', 'kh': 'kʰ',
    'ng': 'ŋ', 'g': 'ɡ', 'h': 'h', 'r': 'ɹ', 'w': 'w', 'y': 'j', '': '', 'Kaohsiung-j': 'z',
}

POJ_FINAL = {
    'a': 'a', 'ah': 'aʔ', 'ahⁿ': 'ãʔ', 'ai': 'ai', 'aih': 'aiʔ', 'aiⁿ': 'ãi', 'aihⁿ': 'ãiʔ',
    'ak': 'ak̚', 'am': 'am', 'an': 'an', 'aⁿ': 'ã', 'ang': 'aŋ', 'ap': 'ap̚', 'at': 'at̚',
    'au': 'au', 'auh': 'auʔ', 'auhⁿ': 'ãuʔ', 'auⁿ': 'ãu', 'e': 'e', 'ee': 'ɛ', 'eeh': 'ɛʔ',
    'eek': 'ɛk̚', 'eeng': 'ɛŋ', 'eh': 'eʔ', 'ehⁿ': 'ẽʔ', 'ei': 'ei', 'ek': 'iɪk̚', 'eks': 'iɪks',
    'em': 'ɛm', 'en': 'ɛn', 'eⁿ': 'ẽ', 'eng': 'iɪŋ', 'eoi': 'ɵy', 'er': 'ə', 'erh': 'əʔ',
    'erm': 'əm', 'ern': 'ən', 'ert': 'ət̚', 'erk': 'ək̚', 'et': 'ɛt̚', 'ep': 'ep̚',
    'eu': 'eu', 'euⁿ': 'ẽu', 'i': 'i', 'ia': 'ia', 'iah': 'iaʔ', 'iahⁿ': 'iãʔ', 'iak': 'iak̚',
    'iam': 'iam', 'ian': 'iɛn', 'iaⁿ': 'iã', 'iang': 'iaŋ', 'iap': 'iap̚', 'iat': 'iɛt̚',
    'iau': 'iau', 'iauh': 'iauʔ', 'iauhⁿ': 'iãuʔ', 'iauⁿ': 'iãu', 'ie': 'ie', 'iee': 'iɛ',
    'ieⁿ': 'iɛ̃', 'ih': 'iʔ', 'ihⁿ': 'ĩʔ', 'im': 'im', 'in': 'in', 'iⁿ': 'ĩ', 'ing': 'iŋ',
    'io': 'io', 'ioa': 'iua', 'ioaⁿ': 'iuã', 'ioh': 'ioʔ', 'io͘h': 'iɔʔ', 'io͘': 'iɔ',
    'iop': 'iop', 'iok': 'iɔk̚', 'ioⁿ': 'iɔ̃', 'iom': 'iom', 'iong': 'iɔŋ', 'ip': 'ip̚',
    'ir': 'ɯ', 'irh': 'ɯʔ', 'irn': 'ən', 'it': 'it̚', 'iu': 'iu', 'iua': 'iua', 'iuh': 'iuʔ',
    'iuⁿ': 'iũ', 'iuaⁿ': 'iuã', 'iuhⁿ': 'iũʔ', 'ieeⁿ': 'iɛ̃', 'm': 'm̩', 'mh': 'm̩ʔ', 'ng': 'ŋ̍',
    'ngh': 'ŋ̍ʔ', 'o': 'o', 'o͘': 'ɔ', 'oa': 'ua', 'oah': 'uaʔ', 'oahⁿ': 'uãʔ', 'oai': 'uai',
    'oaih': 'uaiʔ', 'oaihⁿ': 'uãiʔ', 'oaiⁿ': 'uãi', 'oan': 'uan', 'oaⁿ': 'uã', 'oang': 'uaŋ',
    'oat': 'uat̚', 'oak': 'uak̚', 'oe': 'ue', 'oeh': 'ueʔ', 'oehⁿ': 'uẽʔ', 'oeⁿ': 'uẽ',
    'oee': 'uɛ', 'oh': 'oʔ', 'o͘h': 'ɔʔ', 'ohⁿ': 'ɔ̃ʔ', 'oi': 'ɔi', 'oiⁿ': 'ɔ̃i', 'ok': 'ɔk̚',
    'om': 'ɔm', 'oⁿ': 'ɔ̃', 'ong': 'ɔŋ', 'op': 'ɔp̚', 'ot': 'ɔt̚', 'ou': 'ou', 'u': 'u',
    'uⁿ': 'ũ', 'uh': 'uʔ', 'uhⁿ': 'ũʔ', 'ui': 'ui', 'uiⁿ': 'uĩ', 'uih': 'uiʔ', 'uihⁿ': 'uĩʔ',
    'uk': 'ok̚', 'um': 'om', 'un': 'un', 'ung': 'oŋ', 'ut': 'ut̚', 'y': 'y', 'yn': 'yn',
    "Tong'an-iai": 'iai', 'Zhangpu-e': 'iei', 'Zhangpu-eⁿ': 'ɛ̃', 'Zhangzhou-eⁿ': 'ɛ̃',
    'Penang-eⁿ': 'ɛ̃', 'Zhangpu-ehⁿ': 'ɛ̃ʔ', 'Zhangzhou-ehⁿ': 'ɛ̃ʔ', 'Kaohsiung-o': 'ɤ',
    'Kaohsiung-io': 'iɤ', 'Kaohsiung-oh': 'ɤʔ', 'Kaohsiung-ioh': 'iɤʔ', 'Tainan-o': 'ɤ',
    'Tainan-io': 'iɤ', 'Tainan-oh': 'ɤʔ', 'Tainan-ioh': 'iɤʔ', 'Zhangpu-oe': 'uɛ',
    'Zhangpu-oeⁿ': 'uɛ̃', 'Zhangpu-oeh': 'uɛʔ', 'Zhangpu-eng': 'ɛŋ', 'Zhangpu-ek': 'ɛk̚',
    'Singapore-eng': 'eŋ', 'Singapore-ek': 'ek̚', 'Penang-eng': 'eŋ', 'Penang-ek': 'ek̚',
    'Penang-ik': 'ik̚', 'Zhangpu-o͘': 'ɔu', 'Zhangpu-oⁿ': 'ɔ̃u', 'Changtai-eng': 'eŋ',
    'Changtai-ek': 'ek̚', 'Changtai-o': 'ɔ', 'Changtai-io': 'iɔ', 'Changtai-oh': 'ɔʔ',
    'Changtai-ioh': 'iɔʔ', 'Changtai-o͘': 'eu', 'Changtai-o͘ⁿ': 'ẽu', "Hui'an-eng": 'eŋ',
    "Hui'an-ek": 'ek̚', "Hui'an-en": 'en', "Hui'an-et": 'et̚', "Hui'an-em": 'em',
    'Longyan-ong': 'oŋ', 'Longyan-ok': 'ok̚', 'Longyan-iong': 'ioŋ', 'Longyan-iok': 'iok̚',
    'Longyan-oⁿ': 'õ', 'Longyan-ioⁿ': 'iõ', 'Longyan-oeⁿ': 'uɛ̃', 'Longyan-ir': 'ɹ̩',
    'Lukang-ir': 'ɨ', 'Klang-eng': 'eŋ', 'Klang-ek': 'ek̚',
}

WU_INITIAL = {
    'p': 'p', 'ph': 'pʰ', 'b': 'b', 'm': 'm', 'f': 'f', 'v': 'v', 't': 't', 'th': 'tʰ', 'd': 'd',
    'n': 'n', 'l': 'l', 'ts': 't͡s', 'tsh': 't͡sʰ', 's': 's', 'z': 'z', 'c': 't͡ɕ', 'ch': 't͡ɕʰ',
    'dz': 'd͡z', 'j': 'd͡ʑ', 'gn': 'n̠ʲ', 'sh': 'ɕ', 'zh': 'ʑ', 'k': 'k', 'kh': 'kʰ', 'g': 'ɡ',
    'ng': 'ŋ', 'h': 'h', 'gh': 'ɦ', '': '',
}

WU_FINAL = {
    'sh': {
        'a': 'a', 'o': 'o', 'au': 'ɔ', 'eu': 'ɤ', 'e': 'e', 'oe': 'ø', 'i': 'i', 'ia': 'ia',
        'io': 'io', 'iau': 'iɔ', 'ieu': 'iɤ', 'ie': 'ie', 'u': 'u', 'ua': 'ua', 'ue': 'ue',
        'uoe': 'uø', 'iu': 'y', 'ioe': 'yø', 'an': 'ã', 'aon': 'ɑ̃', 'en': 'ən', 'on': 'oŋ',
        'aq': 'aʔ', 'oq': 'oʔ', 'eq': 'əʔ', 'ian': 'iã', 'iaon': 'iɑ̃', 'in': 'in', 'ion': 'ioŋ',
        'iaq': 'iaʔ', 'ioq': 'ioʔ', 'iq': 'iɪʔ', 'uan': 'uã', 'uaon': 'uɑ̃', 'uen': 'uən',
        'uaq': 'uaʔ', 'ueq': 'uəʔ', 'iun': 'yn', 'iuq': 'yɪʔ', 'er': 'əl', 'y': 'ɹ̩',
    },
    'jd': {
        'a': 'a', 'o': 'o', 'au': 'ɔ', 'ae': 'e', 'oe': 'ø', 'i': 'i', 'ia': 'ia', 'iae': 'ie̞',
        'io': 'iu', 'iau': 'iɔ', 'ie': 'ɪ', 'u': 'u', 'ua': 'ua', 'uae': 'ue̞', 'ue': 'uɪ',
        'iu': 'y', 'ioe': 'yø', 'an': 'ã', 'aon': 'ɑ̃', 'en': 'əŋ', 'on': 'oŋ', 'aq': 'aʔ',
        'aoq': 'ɔʔ', 'oq': 'oʔ', 'eq': 'əʔ', 'ian': 'iã', 'iaon': 'iɑ̃', 'in': 'iŋ',
        'ion': 'ioŋ', 'iaq': 'iaʔ', 'iaoq': 'iɔʔ', 'ioq': 'ioʔ', 'iq': 'iɪʔ', 'uan': 'uã',
        'uaon': 'uɑ̃', 'uen': 'uəŋ', 'uaq': 'uaʔ', 'uaoq': 'uɔʔ', 'uoq': 'uoʔ', 'ueq': 'uəʔ',
        'iun': 'yŋ', 'er': 'øl', 'y': 'ɹ̩', 'yu': 'ɹ̩ʷ',
    },
    'sj': {
        'a': 'ɑ', 'ae': 'ɛ', 'e': 'e', 'oe': 'ø', 'au': 'ɔ', 'o': 'o', 'eu': 'ɯ', 'i': 'i',
        'ia': 'iɑ', 'iae': 'iɛ', 'ie': 'ie', 'iau': 'iɔ', 'io': 'io', 'iu': 'y', 'ieu': 'iɯ',
        'u': 'u', 'ua': 'uɑ', 'uae': 'uɛ', 'ue': 'ue', 'uiau': 'uiɔ', 'ioe': 'yø', 'an': 'æ̃',
        'aon': 'ɒ̃', 'en': 'əŋ', 'on': 'oŋ', 'ian': 'iæ̃', 'iaon': 'iɒ̃', 'in': 'iŋ',
        'ion': 'ioŋ', 'uan': 'uæ̃', 'uaon': 'uɒ̃', 'uen': 'uəŋ', 'iun': 'yœ̃', 'aq': 'aʔ',
        'aeq': 'æʔ', 'oeq': 'œʔ', 'aoq': 'ɒʔ', 'eoq': 'ʌʔ', 'eq': 'əʔ', 'oq': 'oʔ', 'iaq': 'iaʔ',
        'iaeq': 'iæʔ', 'iaoq': 'iɒʔ', 'ieq': 'iʌʔ', 'iq': 'iɪʔ', 'ioq': 'ioʔ', 'uaq': 'uaʔ',
        'uaeq': 'uæʔ', 'uaoq': 'uɒʔ', 'ueq': 'uəʔ', 'iuq': 'yœʔ', 'er': 'əl', 'y': 'ɹ̩',
    },
    'cm': {
        'a': 'ɑ', 'e': 'e', 'oe': 'ø', 'ai': 'ɛ', 'ae': 'æ', 'eu': 'ɵ', 'au': 'ɔ', 'o': 'o',
        'ei': 'ei', 'i': 'i', 'ia': 'iɑ', 'ie': 'ie', 'iai': 'iɛ', 'iae': 'iæ', 'ieu': 'iɵ',
        'iau': 'iɔ', 'io': 'io', 'u': 'u', 'ua': 'uɑ', 'ue': 'ue', 'uai': 'uɛ', 'uae': 'uæ',
        'uo': 'uo', 'uei': 'uei', 'iu': 'y', 'ioe': 'yø', 'en': 'ən', 'an': 'ã', 'aon': 'ɑ̃',
        'on': 'oŋ', 'in': 'in', 'ian': 'iã', 'iaon': 'iɑ̃', 'uen': 'uən', 'uan': 'uã',
        'uaon': 'uɑ̃', 'iun': 'yn', 'ion': 'yoŋ', 'aeq': 'æʔ', 'aq': 'ɑʔ', 'eq': 'əʔ',
        'oeq': 'øʔ', 'oq': 'oʔ', 'iaq': 'iɑʔ', 'iq': 'iəʔ', 'uaeq': 'uæʔ', 'uaq': 'uɑʔ',
        'ueq': 'uəʔ', 'uoq': 'uoʔ', 'ioeq': 'yøʔ', 'ioq': 'yoʔ', 'er': 'əl', 'y': 'ɹ̩',
        'ueu': 'uɵ', 'uon': 'uoŋ', 'ui': 'ui',
    },
    'cs': {
        'a': 'a', 'o': 'o', 'au': 'ɔ', 'eu': 'ɤ', 'e': 'e', 'ae': 'ɛ', 'oe': 'ø', 'i': 'i',
        'iuu': 'iu', 'ia': 'ia', 'iau': 'iɔ', 'ieu': 'iɤ', 'ioe': 'yø', 'u': 'u', 'ua': 'ua',
        'ue': 'ue', 'uae': 'uɛ', 'iu': 'y', 'an': 'ã', 'aon': 'ɑ', 'en': 'ən', 'on': 'oŋ',
        'ian': 'iã', 'iaon': 'iɑ', 'in': 'in', 'ieon': 'iʌŋ', 'ion': 'ioŋ', 'uan': 'uã',
        'uaon': 'uɑ', 'uen': 'uən', 'iun': 'yn', 'aq': 'aʔ', 'aeq': 'æʔ', 'oeq': 'œʔ',
        'eq': 'əʔ', 'eoq': 'ʌʔ', 'oq': 'oʔ', 'aoq': 'ɔʔ', 'iaq': 'iaʔ', 'iaeq': 'iæʔ',
        'ioeq': 'yœʔ', 'iq': 'iɪʔ', 'ieq': 'iʌʔ', 'ioq': 'ioʔ', 'iaoq': 'iɔʔ', 'uaq': 'uaʔ',
        'uaeq': 'uæʔ', 'uoeq': 'uœʔ', 'ueq': 'uəʔ', 'uaoq': 'uɔʔ', 'er': 'əl', 'y': 'ɹ̩',
    },
    'sz': {
        'a': 'ɑ', 'o': 'o', 'au': 'æ', 'eu': 'øy', 'e': 'e', 'oe': 'ø', 'ou': 'əu', 'i': 'i',
        'ia': 'iɑ', 'io': 'io', 'iau': 'iæ', 'ieu': 'ʏ', 'ioe': 'yø', 'ie': 'ɪ', 'u': 'u',
        'ua': 'uɑ', 'ue': 'ue', 'uoe': 'uø', 'iu': 'y', 'an': 'ã', 'aon': 'ɑ̃', 'en': 'ən',
        'on': 'oŋ', 'aq': 'ɑʔ', 'oq': 'oʔ', 'eq': 'əʔ', 'aeq': 'aʔ', 'ian': 'iã', 'iaon': 'iɑ̃',
        'in': 'in', 'ion': 'ioŋ', 'iaq': 'iɑʔ', 'ioq': 'ioʔ', 'iq': 'iɪʔ', 'iaeq': 'iaʔ',
        'uan': 'uã', 'uaon': 'uɑ̃', 'uen': 'uən', 'ueq': 'uəʔ', 'uaeq': 'uaʔ', 'iun': 'yn',
        'iuq': 'yəʔ', 'iuaeq': 'yaʔ', 'er': 'əl', 'y': 'ɹ̩', 'yu': 'ɹ̩ʷ',
    },
    'ks': {
        'a': 'a', 'au': 'ɔ', 'ae': 'ɛ', 'oe': 'ø', 'o': 'o', 'e': 'ei', 'ou': 'əu', 'i': 'i',
        'ia': 'ia', 'iau': 'iɔ', 'ie': 'ɪ', 'ioe': 'iø', 'u': 'u', 'ua': 'ua', 'uae': 'uɛ',
        'uoe': 'uø', 'ue': 'uei', 'iu': 'y', 'en': 'ən', 'an': 'ã', 'on': 'oŋ', 'in': 'in',
        'ian': 'iã', 'ion': 'ioŋ', 'uen': 'uən', 'uan': 'uã', 'iun': 'yn', 'eq': 'əʔ',
        'aq': 'aʔ', 'oq': 'oʔ', 'iq': 'iəʔ', 'iaq': 'iaʔ', 'ioq': 'ioʔ', 'ueq': 'uəʔ',
        'uaq': 'uaʔ', 'iuq': 'yəʔ', 'er': 'əl', 'y': 'ɹ̩', 'yu': 'ɹ̩ʷ',
    },
    'yx': {
        'a': 'a', 'o': 'o', 'ou': 'ʊ', 'ai': 'ɛ', 'e': 'ə', 'au': 'au', 'eu': 'əu', 'i': 'i',
        'ia': 'ia', 'io': 'io', 'ie': 'iɪ', 'iau': 'iau', 'ieu': 'iəu', 'u': 'u', 'ua': 'ua',
        'uai': 'uɛ', 'ue': 'uə', 'iu': 'y', 'an': 'aŋ', 'en': 'ən', 'on': 'oŋ', 'ian': 'iaŋ',
        'in': 'in', 'ion': 'ioŋ', 'uan': 'uaŋ', 'uen': 'uən', 'iun': 'yən', 'aq': 'aʔ',
        'oq': 'oʔ', 'eq': 'əʔ', 'iaq': 'iaʔ', 'ioq': 'ioʔ', 'iq': 'iəʔ', 'uaq': 'uaʔ',
        'ueq': 'uəʔ', 'iuq': 'yəʔ', 'er': 'əl', 'y': 'ɹ̩',
    },
    'cz': {
        'a': 'a', 'ae': 'ɛ', 'oe': 'ɵ', 'o': 'o', 'ie': 'ɪ', 'ai': 'ai', 'ei': 'ei', 'au': 'aɯ',
        'ou': 'ɤɯ', 'i': 'i', 'ia': 'ia', 'ioe': 'iɵ', 'io': 'io', 'iau': 'iaɯ', 'iou': 'iɤɯ',
        'u': 'u', 'ua': 'ua', 'uae': 'uɛ', 'uoe': 'uɵ', 'uai': 'uai', 'iu': 'y', 'an': 'aŋ',
        'en': 'əŋ', 'on': 'oŋ', 'ian': 'iaŋ', 'in': 'iŋ', 'ion': 'ioŋ', 'uan': 'uaŋ',
        'uen': 'uəŋ', 'iun': 'yiŋ', 'aq': 'aʔ', 'eq': 'əʔ', 'oq': 'oʔ', 'iaq': 'iaʔ',
        'iq': 'iɪʔ', 'ioq': 'ioʔ', 'ueq': 'uəʔ', 'iuq': 'yeʔ', 'er': 'əl', 'y': 'ɹ̩',
        'yu': 'ɹ̩ʷ',
    },
    'jj': {
        'a': 'a', 'au': 'ɔ', 'ai': 'ɛ', 'ou': 'ə', 'o': 'o', 'e': 'e', 'eu': 'ʏ', 'i': 'i',
        'ia': 'ia', 'iau': 'iɔ', 'iai': 'iɛ', 'ieu': 'iʏ', 'u': 'u', 'ua': 'ua', 'uai': 'uɛ',
        'ue': 'ue', 'iu': 'y', 'iua': 'ya', 'iuai': 'yɛ', 'iou': 'yə', 'iue': 'ye', 'aen': 'ã',
        'oen': 'ũ', 'en': 'əŋ', 'on': 'oŋ', 'an': 'aŋ', 'ienn': 'iɪ̃', 'iaen': 'iã',
        'ioen': 'iũ', 'in': 'iŋ', 'ien': 'iəŋ', 'ion': 'ioŋ', 'ian': 'iaŋ', 'uaen': 'uã',
        'uen': 'uəŋ', 'uan': 'uaŋ', 'iun': 'yəŋ', 'iuan': 'yaŋ', 'aq': 'aʔ', 'oq': 'ɔʔ',
        'eq': 'əʔ', 'oeq': 'oʔ', 'iq': 'ieʔ', 'iaq': 'iaʔ', 'ioq': 'iɔʔ', 'ieq': 'iəʔ',
        'uaq': 'uaʔ', 'ueq': 'uəʔ', 'iuaq': 'yaʔ', 'ioeq': 'yoʔ', 'er': 'er', 'y': 'ɹ̩',
    },
    'jx': {
        'a': 'a', 'ae': 'ɛ', 'e': 'e', 'au': 'ɔ', 'oe': 'ɤə', 'o': 'o', 'i': 'i', 'ia': 'ia',
        'iae': 'iɛ', 'ie': 'ie', 'iau': 'iɔ', 'ieu': 'iəu', 'u': 'u', 'ua': 'ua', 'uae': 'uɛ',
        'ue': 'ue', 'uoe': 'uɤə', 'iu': 'y', 'ioe': 'yɤə', 'en': 'ən', 'an': 'ã', 'aon': 'ɑ̃',
        'on': 'oŋ', 'in': 'in', 'ian': 'iã', 'iaon': 'iɑ̃', 'ion': 'ioŋ', 'uen': 'un',
        'yan': 'uã', 'uaon': 'uɑ̃', 'iun': 'yn', 'eq': 'əʔ', 'aq': 'aʔ', 'oq': 'oʔ', 'iq': 'iɪʔ',
        'iaq': 'iaʔ', 'ioq': 'ioʔ', 'ueq': 'uəʔ', 'uaq': 'uaʔ', 'iuq': 'yəʔ', 'er': 'l̩',
        'y': 'ɹ̩', 'yu': 'ɹ̩ʷ',
    },
    'tx': {
        'a': 'a', 'ae': 'æ', 'e': 'ɛ', 'au': 'ɔ', 'o': 'o', 'eu': 'əɯ', 'i': 'i', 'ia': 'ia',
        'iae': 'iæ', 'ie': 'iɛ', 'iau': 'iɔ', 'ieu': 'iəɯ', 'u': 'u', 'ua': 'ua', 'uae': 'uæ',
        'ui': 'ui', 'ue': 'uɛ', 'an': 'ã', 'aon': 'ɔ̃', 'en': 'ən', 'on': 'õ', 'ian': 'iã',
        'iaon': 'iɔ̃', 'in': 'in', 'ion': 'ion', 'uan': 'uã', 'uaon': 'uɔ̃', 'uen': 'un',
        'aq': 'aʔ', 'oq': 'oʔ', 'eq': 'əʔ', 'iaq': 'iaʔ', 'ioq': 'ioʔ', 'iq': 'iəʔ',
        'uaq': 'uaʔ', 'ueq': 'uəʔ', 'er': 'əl', 'y': 'ɹ̩',
    },
    'hn': {
        'a': 'a', 'o': 'o', 'e': 'e', 'oe': 'ɤ', 'ae': 'ɛ', 'au': 'ɔ', 'eu': 'ɤɯ', 'i': 'i',
        'ia': 'ia', 'ie': 'ie', 'iae': 'iɛ', 'iau': 'iɔ', 'ieu': 'iɤɯ', 'u': 'u', 'ua': 'ua',
        'ue': 'ue', 'uoe': 'uɤ', 'uae': 'uɛ', 'en': 'ən', 'an': 'ã', 'aon': 'ɑ̃', 'on': 'õ',
        'in': 'in', 'ian': 'iã', 'iaon': 'iɑ̃', 'ion': 'ion', 'uen': 'uən', 'uan': 'uã',
        'uaon': 'uɑ̃', 'aq': 'aʔ', 'eq': 'əʔ', 'oq': 'oʔ', 'iaq': 'iaʔ', 'iq': 'iəʔ',
        'ioq': 'ioʔ', 'uaq': 'uaʔ', 'ueq': 'uəʔ', 'er': 'əl', 'y': 'ɹ̩',
    },
    'hy': {
        'a': 'a', 'ae': 'ɛ', 'o': 'o', 'e': 'e', 'oe': 'ə', 'au': 'ɔ', 'i': 'i', 'ia': 'ia',
        'ie': 'iɛ', 'iau': 'iɔ', 'ieu': 'iɤ', 'u': 'u', 'ua': 'ua', 'uae': 'uɛ', 'ue': 'ue',
        'uoe': 'uə', 'iu': 'y', 'ioe': 'yə', 'an': 'ã', 'en': 'ən', 'aon': 'ɔ̃', 'on': 'õ',
        'ian': 'iã', 'in': 'iən', 'iaon': 'iɔ̃', 'ion': 'iõ', 'uan': 'ã', 'uen': 'uən',
        'uaon': 'ɔ̃', 'iun': 'yən', 'aq': 'aʔ', 'eq': 'əʔ', 'oq': 'oʔ', 'iaq': 'iaʔ',
        'iq': 'iəʔ', 'ioq': 'ioʔ', 'uaq': 'uaʔ', 'er': 'l̩', 'y': 'ɹ̩',
    },
    'dq': {
        'a': 'a', 'au': 'ɔ', 'uo': 'uɔ', 'e': 'ɛ', 'oe': 'ɤ', 'i': 'i', 'ieu': 'iʏ', 'ia': 'ia',
        'iau': 'iɔ', 'ie': 'ie', 'u': 'u', 'ua': 'ua', 'ue': 'uɛ', 'uoe': 'uɤ', 'an': 'ã',
        'en': 'ən', 'on': 'oŋ', 'ian': 'iã', 'in': 'in', 'ion': 'ioŋ', 'uan': 'uã', 'uen': 'uən',
        'aq': 'aʔ', 'eq': 'əʔ', 'oq': 'oʔ', 'iaq': 'iaʔ', 'iq': 'iəʔ', 'ioq': 'ioʔ',
        'uaq': 'uaʔ', 'uoq': 'uoʔ', 'er': 'əl', 'y': 'ɹ̩',
    },
    'hz': {
        'a': 'ɑ', 'e': 'ɛ', 'au': 'ɔ', 'o': 'o', 'ei': 'ei', 'i': 'i', 'ia': 'iɑ', 'ie': 'iɛ',
        'iau': 'iɔ', 'ieu': 'iø', 'u': 'u', 'ua': 'ua', 'ue': 'uɛ', 'uo': 'uo', 'uei': 'ui',
        'iu': 'y', 'aen': 'ẽ̞', 'en': 'en', 'an': 'ɑŋ', 'on': 'oŋ', 'aq': 'ɑʔ', 'eq': 'əʔ',
        'oq': 'oʔ', 'ien': 'iẽ̞', 'in': 'in', 'ian': 'iæ̃', 'ion': 'ioŋ', 'iaq': 'iɑʔ',
        'iq': 'iəʔ', 'ioq': 'ioʔ', 'uen': 'un', 'uan': 'uæ̃', 'uon': 'uõ', 'uaq': 'uɑʔ',
        'uoq': 'uoʔ', 'iuon': 'yõ', 'iun': 'yn', 'iuq': 'yəʔ', 'er': 'əl', 'y': 'ɹ̩',
        'yu': 'ɹ̩ʷ', 'eu': 'ey', 'uwa': 'ɹ̩ʷa', 'uwe': 'ɹ̩ʷɛ', 'uwei': 'ɹ̩ʷei', 'uwan': 'ɹ̩ʷæ̃',
        'uwaq': 'ɹ̩ʷɑʔ', 'uwon': 'ɹ̩ʷõ', 'uwen': 'ɹ̩ʷen', 'uweq': 'ɹ̩ʷəʔ',
    },
    'xs': {
        'a': 'a', 'e': 'e', 'o': 'o', 'au': 'ɒ', 'i': 'i', 'ia': 'ia', 'io': 'io', 'iau': 'iɒ',
        'u': 'u', 'ua': 'ua', 'ue': 'ue', 'uo': 'uo', 'iu': 'y', 'iuo': 'yo', 'ae': 'ɛ̃',
        'oe': 'ə̃', 'ie': 'iɛ̃', 'ioe': 'yə̃', 'uae': 'uɛ̃', 'uoe': 'uə̃', 'an': 'ã',
        'aon': 'ɒ̃', 'en': 'əŋ', 'on': 'oŋ', 'ian': 'ã', 'in': 'iŋ', 'uan': 'uã', 'uaon': 'uɒ̃',
        'uen': 'uəŋ', 'uon': 'uoŋ', 'iuaon': 'yɒ̃', 'iun': 'yŋ', 'ion': 'yoŋ', 'aq': 'aʔ',
        'oq': 'oʔ', 'eq': 'əʔ', 'iaq': 'iaʔ', 'ioq': 'yoʔ', 'iq': 'iəʔ', 'uaq': 'uaʔ',
        'uoq': 'uoʔ', 'er': 'ɚ', 'y': 'ɹ̩',
    },
    'fy': {
        'a': 'a', 'ae': 'ɛ', 'au': 'ɔ', 'o': 'o', 'ou': 'ʊ', 'ei': 'ei', 'i': 'i', 'ia': 'ia',
        'iae': 'iɛ', 'iau': 'iɔ', 'iou': 'iʊ', 'u': 'u', 'ua': 'ua', 'uae': 'uɛ', 'uo': 'uo',
        'iu': 'y', 'iuae': 'yɛ', 'iuo': 'yo', 'an': 'ã', 'aen': 'ɛ̃', 'aon': 'ɔ̃', 'en': 'eŋ',
        'on': 'oŋ', 'ian': 'iã', 'iaen': 'iɛ̃', 'in': 'iŋ', 'uan': 'uã', 'uaen': 'uɛ̃',
        'uaon': 'uɔ̃', 'uen': 'ueŋ', 'iuaen': 'yɛ̃', 'iaon': 'yɔ̃', 'iun': 'yŋ', 'ion': 'yoŋ',
        'aq': 'ɐʔ', 'eq': 'eʔ', 'eoq': 'əʔ', 'oq': 'oʔ', 'iaq': 'iɐʔ', 'iq': 'iɪʔ', 'ioq': 'yoʔ',
        'uaq': 'uɐʔ', 'uoq': 'uoʔ', 'er': 'l̩', 'y': 'ɹ̩',
    },
    'sx': {
        'a': 'a', 'e': 'e', 'eu': 'ɤ', 'au': 'ɒ', 'o': 'o', 'i': 'i', 'ia': 'ia', 'ie': 'ie',
        'ieu': 'iɤ', 'iau': 'iɒ', 'io': 'io', 'u': 'u', 'ua': 'ua', 'ue': 'ue', 'uo': 'uo',
        'iu': 'y', 'aen': 'æ̃', 'een': 'ẽ', 'oen': 'ø̃', 'an': 'aŋ', 'en': 'əŋ', 'aon': 'ɒŋ',
        'on': 'oŋ', 'iaen': 'iæ̃', 'ien': 'iẽ', 'ioen': 'iø̃', 'ian': 'iaŋ', 'in': 'iŋ',
        'iaon': 'iɒŋ', 'ion': 'ioŋ', 'uaen': 'uæ̃', 'uen': 'uẽ', 'uoen': 'uø̃', 'uan': 'uaŋ',
        'uaon': 'uɒŋ', 'uon': 'uoŋ', 'aq': 'aʔ', 'aeq': 'æʔ', 'eq': 'eʔ', 'eoq': 'əʔ',
        'oeq': 'øʔ', 'oq': 'oʔ', 'iaq': 'iaʔ', 'iq': 'ieʔ', 'ioeq': 'iøʔ', 'ioq': 'ioʔ',
        'uaq': 'uaʔ', 'uaeq': 'uæʔ', 'ueq': 'ueʔ', 'uoeq': 'uøʔ', 'uoq': 'uoʔ', 'er': 'əl',
        'y': 'ɹ̩',
    },
    'cx': {
        'a': 'a', 'o': 'o', 'au': 'ɔ', 'e': 'e', 'eu': 'ɤ', 'i': 'i', 'ia': 'ia', 'io': 'io',
        'iau': 'iɔ', 'ieu': 'iɤ', 'u': 'u', 'ua': 'ua', 'uo': 'uo', 'ue': 'ue', 'iu': 'y',
        'an': 'ã', 'aen': 'æ̃', 'een': 'ẽ', 'oen': 'œ̃', 'aon': 'ɔ̃', 'en': 'əŋ', 'on': 'oŋ',
        'ian': 'iã', 'ien': 'iẽ', 'ioen': 'yœ̃', 'iaon': 'iɔ̃', 'in': 'iŋ', 'iun': 'yəŋ',
        'ion': 'ioŋ', 'uan': 'uã', 'uaen': 'uæ̃', 'uoen': 'uœ̃', 'uaon': 'uɔ̃', 'uen': 'uəŋ',
        'aq': 'aʔ', 'oq': 'oʔ', 'eq': 'eʔ', 'iaq': 'iaʔ', 'ioq': 'yoʔ', 'iq': 'ieʔ',
        'iuq': 'yeʔ', 'uaq': 'uaʔ', 'ueq': 'ueʔ', 'er': 'əl', 'y': 'ɹ̩', 'yu': 'ɹ̩ʷ',
    },
    'nb': {
        'a': 'a', 'o': 'o', 'au': 'ɔ', 'e': 'e', 'ae': 'ɛ', 'oe': 'ø', 'ei': 'ɐɪ', 'eu': 'œʏ',
        'ou': 'əu', 'i': 'i', 'ia': 'ia', 'iau': 'iɔ', 'ie': 'ie', 'ieu': 'iʏ', 'u': 'u',
        'ua': 'ua', 'uo': 'uo', 'uae': 'uɛ', 'uei': 'uɐɪ', 'iu': 'y', 'io': 'yo', 'an': 'ã',
        'aon': 'ɔ̃', 'en': 'əŋ', 'on': 'oŋ', 'aq': 'ɐʔ', 'oq': 'oʔ', 'ian': 'iã', 'in': 'iŋ',
        'iaq': 'iɐʔ', 'iq': 'iɪʔ', 'un': 'ũ', 'uan': 'uã', 'uaon': 'uɔ̃', 'uen': 'uəŋ',
        'uaq': 'uɐʔ', 'iun': 'yəŋ', 'ion': 'yoŋ', 'iuq': 'yəʔ', 'ioq': 'yoʔ', 'yun': 'ɹ̩ʷøŋ',
        'yuq': 'ɹ̩ʷœʔ', 'er': 'əl', 'y': 'ɹ̩', 'yu': 'ɹ̩ʷ',
    },
    'zs': {
        'a': 'a', 'au': 'ɔ', 'o': 'o', 'e': 'e', 'ei': 'ai', 'ou': 'au', 'ae': 'ɛ', 'i': 'i',
        'ia': 'ia', 'iau': 'iɔ', 'ieu': 'iu', 'iae': 'iɛ', 'u': 'u', 'ua': 'ua', 'uo': 'uo',
        'ue': 'ɔ', 'uei': 'uai', 'uae': 'uɛ', 'iu': 'y', 'oen': 'ø', 'an': 'ã', 'aon': 'ɔ',
        'en': 'ɐŋ', 'on': 'oŋ', 'ien': 'ĩ', 'ioen': 'ỹ', 'ian': 'iã', 'in': 'iŋ', 'ion': 'yoŋ',
        'un': 'ũ', 'uan': 'uã', 'uaon': 'uɔ', 'uen': 'uɐŋ', 'aq': 'ɐʔ', 'oq': 'oʔ', 'iaq': 'iɐʔ',
        'iq': 'iəʔ', 'uaq': 'uɐʔ', 'iuq': 'yɐʔ', 'er': 'əl', 'y': 'ɹ̩', 'yu': 'ɹ̩ʷ',
    },
}

POJ_LECTS = {
    'ax': 'Anxi', 'ct': 'Changtai', 'dh': 'Dehua', 'ha': "Hui'an", 'jj': 'Jinjiang',
    'kh': 'Kaohsiung', 'kl': 'Klang', 'km': 'Kinmen', 'ly': 'Longyan', 'lk': 'Lukang',
    'na': "Nan'an", 'ph': 'Philippines', 'pn': 'Penang', 'qz': 'Quanzhou', 'qzd': 'Quanzhou',
    'sg': 'Singapore', 'sghmg': 'Hongmaogang', 'sgdlp': 'Dalinpu', 'ta': "Tong'an",
    'tn': 'Tainan', 'tp': 'Taipei', 'xm': 'Xiamen', 'xmd': 'Xiamen-d', 'yc': 'Yongchun',
    'yl': 'Yilan', 'zp': 'Zhangpu', 'zz': 'Zhangzhou', 'zzd': 'Zhangzhou',
}

WU_INITIAL_OVERRIDE = {
    'sh': {
        'dz': '?',
    },
    'jd': {
        'dz': '?', 'zh': '?',
    },
    'sj': {
        'p': 'ɓ', 't': 'ɗ', 'f': 'ɸ', 'v': 'β', 'ch': 'cʰ', 'c': 'c', 'j': 'ɟ', 'sh': 'ç',
        'zh': '?', 'dz': '?',
    },
    'cm': {
        'v': 'fv', 'z': 'sz', 'zh': 'ɕʑ', 'gh': 'hɦ',
    },
    'cs': {
        'p': 'ɓ', 't': 'ɗ', 'f': 'ɸ', 'v': 'β', 'dz': '?',
    },
    'sz': {
        'dz': '?', 'zh': '?',
    },
    'ks': {
        'zh': '?', 'h': 'x',
    },
    'yx': {
    },
    'cz': {
    },
    'jj': {
    },
    'jx': {
        'dz': '?', 'vh': 'ʔv',
    },
    'tx': {
    },
    'hn': {
    },
    'hy': {
        'dz': '?',
    },
    'dq': {
        'dz': '?',
    },
    'hz': {
        'zh': '?',
    },
    'xs': {
    },
    'fy': {
    },
    'sx': {
    },
    'cx': {
    },
    'nb': {
    },
    'zs': {
    },
}
