# Wiktionary, XXT, and PolyphonicBench pronunciation standards

PolyphonicBench (Python package `sinitic`) uses separate transcription conventions for its two tracks: Wiktionary romanizations (and Baxter 2014 Middle Chinese) on the English Wiktionary track, and native Academia Sinica survey IPA (with Zhou Fagao Middle Chinese and *Guangyun* tones) on the [Xiaoxuetang (XXT) track](#xiaoxuetang-xxt-track). For Wiktionary, its component parsers implement a subset of English Wiktionary's
input conventions and produce package-specific tokens. Their scope is one
prepared reading at a time, intended to be a single written syllable.
[Wiktionary pronunciation template](https://en.wiktionary.org/wiki/Template:zh-pron/documentation) ·
[Component parser](../src/sinitic/data/phonetic_normalization.py)

- **Prepared CSVs.** The extractor resolves Mandarin Han shorthand, and the
  dataset builder separates alternatives and locality labels from the
  spellings. Modern spelling is composed where possible using Unicode NFC.
  The benchmark filters multisyllabic entries and retains source tone notation.
  [Prepared dataset format](../datasets/README.md)
- **Prompt spelling.** `normalize_modern_spelling()` trims surrounding
  whitespace and makes the Hokkien and Wu spelling adjustments described
  below. It can pass through a multisyllabic reading.
- **Model components.** `parse_modern()` and `parse_baxter()` return onset,
  rhyme including the coda, and tone, or a diagnostic for a rejected input.
  The onset is `ZERO` when empty. Modern forms use the longest listed onset
  that leaves a rhyme, with exceptions for standalone syllabic consonants.
  The modern parsers check spelling shape without a full syllable inventory.
  For instance, `zzzz6` passes the Jyutping shape check, and an unseparated
  Pinyin word such as `māmā` can be treated as one syllable. Word-level
  syllabification, template markup, and contextual sandhi are outside the
  component parsers' scope.

## Mandarin

**Wiktionary** uses Hanyu Pinyin with tone marks in the Chinese pronunciation
template. An unmarked syllable has neutral tone. The template accepts Han
shorthand for documented regional variants and uses 一 and 不 to indicate
tone sandhi in context. [Template documentation](https://en.wiktionary.org/wiki/Template:zh-pron/documentation#Parameters) ·
[Mandarin pronunciation module](https://en.wiktionary.org/wiki/Module:cmn-pron)

**Sinitic** preserves the prepared Pinyin, including case and diacritics,
in prompts. The extractor expands standalone Han shorthand using the
snapshot's regional Pinyin table. Standalone 一 and 不 use `yī` and `bù`.
The parser maps macron, acute, caron, and grave to `1`, `2`, `3`, and `4`,
respectively, and unmarked syllables to `5`. It reads precomposed and
decomposed marks. Numbered forms such as `ma3` and raw template shorthand
are outside its input format. It represents `ü` as `v` in rhyme tokens
and keeps `ê` as its own rhyme. It treats written `y` and `w` as possible
onsets and handles syllabic `m`, `n`, and `ng`. For example, `nǚ` yields
`(n, v, 3)` and `yī` yields `(y, i, 1)`.
[Dataset preparation](../datasets/README.md#wiktionary-source)

## Cantonese

**Wiktionary** uses Jyutping for standard Guangzhou and Hong Kong Cantonese.
The pronunciation field uses ASCII tone digits `1`–`6` after the written
syllable. Wiktionary renders the digits in superscript. A hyphen indicates
tone change. For example, 樣 `joeng6-2` records base tone `6` and changed tone
`2`. [Cantonese entry guidelines](https://en.wiktionary.org/wiki/Wiktionary:About_Chinese/Cantonese#Romanisation_considerations) ·
[Cantonese pronunciation module](https://en.wiktionary.org/wiki/Module:yue-pron)

**Sinitic** preserves both digits in normalized spellings and prompts.
The component parser accepts ASCII letters in either case, lowercases the
segments, and uses only the base tone for correspondence models. `joeng6-2`
yields `(j, oeng, 6)`. Standalone `m` and `ng` are syllabic rhymes. The
digits must be ASCII in parser input.

## Southern Min Hokkien

**Wiktionary** uses extended Pe̍h-ōe-jī (POJ), with `ee`, `er`, and `ir` for
regional readings, a caron for tone `6`, and a double acute for tone `9`.
A double hyphen marks light tone. The entries for 昨 `chăng` and 夆
`hŏng` show two Taiwanese POJ spellings with breve marks and give double-acute
Tâi-lô equivalents. The group tag `ml` covers Xiamen, Quanzhou, and
Zhangzhou. [Template documentation](https://en.wiktionary.org/wiki/Template:zh-pron/documentation#Parameters) ·
[Hokkien pronunciation module](https://en.wiktionary.org/wiki/Module:nan-pron) ·
[Hokkien phrase examples](https://en.wiktionary.org/wiki/Appendix:Basic_Chinese_phrases#Taiwanese_(Hokkien,_Sinitic_language)) ·
[昨](https://en.wiktionary.org/wiki/昨#Pronunciation_2) ·
[夆](https://en.wiktionary.org/wiki/夆#Etymology_3)

**Sinitic** changes the breve to a double acute only in `chăng` and `hŏng`,
giving `cha̋ng` and `hőng`. This spelling adjustment keeps any attached `--`
and preserves case. The parser assigns `light` to an attached `--`, including
forms with a written tone mark such as `--bōe`. Otherwise it maps acute,
grave, circumflex, caron, macron, vertical line above, and double acute to
tones `2`, `3`, `5`, `6`, `7`, `8`, and `9`, respectively. Unmarked syllables
with final `p`, `t`, `k`, or `h` get tone `4`, including when the stop is followed
by the nasalization mark `ⁿ` (as in `sahⁿ`). Other unmarked syllables get
tone `1`. The component parser represents dotted `o͘` as `oo` and superscript
`ⁿ` as `nn`. Standalone `m`, `mh`, `ng`, and `ngh` are syllabic rhymes.
Dataset preparation splits slash-separated readings and expands `ml` to
`xm`, `qz`, and `zz` for the locality datasets. Each membership retains the
links from its own source group.

## Northern Wu

**Wiktionary** uses Wugniu with extensions for features including sandhi.
The leading tone label gives the realized tone, and a second label can
record the underlying tone. Uppercase letters can qualify a tone or sandhi
category, as in Jiaxing `3B`. Locality prefixes identify the lect, and an
unprefixed reading defaults to Shanghai.
[Wu tone notation](https://en.wiktionary.org/wiki/Wiktionary:About_Wu#Tone_notation) ·
[Northern Wu template parameters](https://en.wiktionary.org/wiki/Template:zh-pron/documentation#Parameters) ·
[Wu pronunciation module](https://en.wiktionary.org/wiki/Module:wuu-pron)

**Sinitic** expects a leading digit `0`–`8` and ASCII syllable letters,
typically lowercase. The main pattern permits uppercase qualifiers after
either tone digit. A second pattern allows fully uppercase syllables with
unqualified digits. It collapses an exactly repeated tone label in the
normalized spelling, so `5khuaon5` becomes `5khuaon`. Distinct or differently
qualified tones stay in source order. For example, `1aen5` produces the
single tone token `1-5`, while `3Bkhon` yields `(kh, on, 3B)`. Standalone
`m`, `n`, `ng`, and `gn` are syllabic rhymes. The parser applies one rule
across localities. Wiktionary's module has locality-specific inventories
and accepts sandhi chains, which are outside the parser's scope. Dataset
preparation splits semicolon-separated locality groups and comma-separated
alternatives. It assigns unprefixed readings to `sh` and retains explicit
prefixes as source metadata, including those outside the published localities.
[Shanghai example 曠](https://en.wiktionary.org/wiki/曠#Pronunciation) ·
[Hangzhou example 晏](https://en.wiktionary.org/wiki/晏#Pronunciation)

## Middle Chinese

**Wiktionary** renders its historical initial and final inventories in
Baxter 2014 spelling. The final can begin with a glide such as `j` or `w`.
For example, 弓 `kjuwng` has initial `k` and final `juwng`.
[Baxter module](https://en.wiktionary.org/wiki/Module:ltc-pron/baxter) ·
[Middle Chinese tables](https://en.wiktionary.org/wiki/Appendix:Middle_Chinese) ·
[弓](https://en.wiktionary.org/wiki/弓#Pronunciation)

**Sinitic** stores the whole Baxter spelling in the source JSONL, CSVs,
and prompts. The component parser searches Wiktionary-derived initial and
written final inventories, including coronal, labial, and palatal final
variants. It checks the components independently of whether that combination
is attested. The parser also permits an empty initial, a bare `+` final, and
15 additional `ie` and `wie` finals such as `ien` and `wien` beyond the
linked renderer's combinations. It accepts lowercase letters, `+`, and the
ASCII apostrophe, with optional uppercase `X` or `H` at the end. The
apostrophe can be an onset, and the rhyme token encodes `+` as `PLUS`.
Tone is `rising` for `X`, `departing` for `H`, `checked` for an unmarked
stem ending in `p`, `t`, or `k`, and `level` for other unmarked stems.
[Wiktionary tone symbols](https://en.wiktionary.org/wiki/Module:ltc-pron/data)

The IPA adapter converts Wiktionary spelling to Baxter 1992 for SinoPy.
Entry identifiers distinguish historical candidates that share a transcription.
[IPA adapter](../src/sinitic/data/baxter_ipa.py)


## Modern IPA in pronunciation predictor scoring

New pronunciation predictor checkpoints (*Forward* and *Bidirectional*; code/extra alias `reflex`) use segmental IPA for forward distances in training
diagnostics, development cutoff selection, and prediction. The converter
accepts either a source spelling (`modern_ipa`) or the model’s parsed
syllable (`ipa_realizations`). It handles single syllables and keeps the
source tone category separate. It retains the optional Mandarin glottal onset written ˀ in the dump.
It does not compute phrase sandhi or productive erhua.

The local conversion tables and rules are adapted from English Wiktionary
contributors under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/):
[Mandarin data](https://en.wiktionary.org/wiki/Module:cmn-pron/data),
[Cantonese](https://en.wiktionary.org/wiki/Module:yue-pron),
[Hokkien](https://en.wiktionary.org/wiki/Module:nan-pron),
[Wu](https://en.wiktionary.org/wiki/Module:wuu-pron) and
[Wu finals](https://en.wiktionary.org/wiki/Module:wuu-pron/data).
These offline adapters were compared with the executable modules in the dataset’s
1 November 2026 dump. The reference revisions are
[cmn-pron 91727169](https://en.wiktionary.org/w/index.php?oldid=91727169),
[cmn-pron/data 91727147](https://en.wiktionary.org/w/index.php?oldid=91727147),
[yue-pron 86847258](https://en.wiktionary.org/w/index.php?oldid=86847258),
[nan-pron 91974822](https://en.wiktionary.org/w/index.php?oldid=91974822),
[wuu-pron 89531896](https://en.wiktionary.org/w/index.php?oldid=89531896), and
[wuu-pron/data 92712096](https://en.wiktionary.org/w/index.php?oldid=92712096).


The paper uses [CLTS phonetic distance](../src/sinitic/methods/clts_distance.py) over joined onset and rhyme, with a separate tone category. The weights are 0.85 for segmental distance and 0.15 for tone mismatch.

## Xiaoxuetang (XXT) track

The XXT track keeps Academia Sinica's native survey IPA and historical reconstructions rather than converting them into Wiktionary romanizations. See the [XXT guide](../datasets/xxt/README.md) for reconstruction instructions and [`src/sinitic/xxt/xxt_adapter.py`](../src/sinitic/xxt/xxt_adapter.py) for parsing and scoring.

- **Triplet format.** Every XXT reading is stored as a pipe-separated triplet `onset|rhyme|tone` inside the CSV columns `modern_spelling`, `mc_baxter`, and `baxter` (the column names are retained for schema compatibility with the Wiktionary track). `parse()` in `src/sinitic/xxt/xxt_adapter.py` splits on `|` and rejects partial or empty fields.
- **Historical Middle Chinese.** The primary XXT track pairs Zhou Fagao's onset and rhyme reconstruction (survey `016`) with the *Guangyun* entry's tone category (survey `020`: `平`, `上`, `去`, `入`). Empty onset `0` is encoded as `ZERO` in triplets and stripped to the empty string for CLTS BIPA, covering all 25,519 complete, unambiguous entries in `016` while preserving native alveolo-palatal `ȵ`.
- **Modern survey readings.** Modern pronunciations use native survey IPA with citation tone contour from the seven selected surveys: Beijing (`027`, Mandarin), Guangzhou (`272`, Cantonese), Xiamen (`222`) and Zhangzhou (`221`, Southern Min Hokkien), and Shanghai (`120`), Suzhou (`118`), and Shaoxing (`130`, Northern Wu). Slash-separated onset, rhyme, or tone alternatives are expanded when unambiguous; unresolved rows are excluded during build.
- **Source encoding repairs (`v2` hygiene).** [`src/sinitic/xxt/build_data.py`](../src/sinitic/xxt/build_data.py) repairs six verified transcription/encoding typos found in `sources.sqlite`:
  - `TYPO_ONSET_REPAIRS`: `pʰ`` → `pʰ` (Suzhou `118`, 劈)
  - `TYPO_RHYME_REPAIRS`: `̃ɪk` → `ɪk` (Xiamen `222`, 白), `́ɔ` → `ɔ` (Guangzhou `272`, 馱), `ɲ̀` → `ɲ̍` (Shanghai `120`), `ŋ̀` → `ŋ̍` (Shaoxing `130`), and duplicate combining tilde `aĩ̃` / `aĩ̃` → `aĩ` (Zhangzhou `221`)
- **CLTS v2.3.0 BIPA scoring.** `xxt_to_clts_ipa()` delegates to `normalize_xxt_component()` in [`src/sinitic/methods/clts_distance.py`](../src/sinitic/methods/clts_distance.py), resolving Sinological symbols natively under CLTS `v2.3.0` BIPA without lossy consonant substitutions (including apical vowels `ɿ, ʅ, ʮ, ʯ`, alveolo-palatal `ȵ`, syllabic nasals `ɲ̍, ŋ̍`, centralized `ä`, and lowered `e̞`). Both modern and Zhou `016` forms use the same `0.85` segmental + `0.15` tone mismatch weights (`clts_joined_score` with the `bal40` feature-weight profile). `historical_tokens()` returns canonical CLTS tokens plus the tone category for downstream reconstruction.

