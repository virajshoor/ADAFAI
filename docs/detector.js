/**
 * ADAFAI core, ported to dependency-free JavaScript so detection runs entirely
 * in the browser (GitHub Pages has no backend, and nothing is uploaded).
 *
 * This is a line-by-line port of adafai/stylometry.py, adafai/unicode_forensics.py,
 * adafai/discourse.py, adafai/detector.py (always-on signals only), and
 * adafai/spans.py. Thresholds and
 * weights are identical to the Python originals; keep the two in lockstep.
 * The torch-based signals (perplexity, Binoculars, watermarks) cannot run in a
 * browser and are intentionally absent - the UI says so.
 */

const WORD_RE = /\p{L}[\p{L}\u0300-\u036f]*(?:['’]\p{L}[\p{L}\u0300-\u036f]*)*/gu;
const SENT_RE = /[^.!?]+[.!?]+|[^.!?]+$/gd;
const PUNCT_CHARS = ".,;:!?—–-\"'()";

/* Same boundary protection as stylometry.py: abbreviation, initial, and
   decimal periods are not sentence boundaries. */
const PLACEHOLDER = "\uE000";
const ABBREV_RE = /\b(?:Mr|Mrs|Ms|Dr|St|vs|Jr|Sr|Prof|cf|etc|Inc|Ltd|No|Fig|Eq|al|e\.g|i\.e)\./g;
const INITIAL_RE = /\b[A-Z]\./g;
const DECIMAL_RE = /(?<=\d)\.(?=\d)/g;

export const AI_TELL_PHRASES = [
  "delve into", "delve", "boasts", "boast", "bolster", "bolstered",
  "underscore", "underscores", "underscoring", "tapestry", "testament",
  "meticulous", "meticulously", "intricate", "intricacies", "interplay",
  "pivotal", "landscape", "realm", "beacon", "cacophony", "myriad",
  "plethora", "holistic", "paradigm shift", "cutting-edge", "game-changer",
  "leverage", "leveraging", "harness", "illuminate", "facilitate",
  "navigate the complexities", "unlock the potential", "seamlessly",
  "in today's world", "in the ever-evolving", "when it comes to",
  "it is important to note", "it's important to note", "in conclusion",
  "in summary", "in essence", "on the other hand", "furthermore",
  "moreover", "notably", "commendable", "robust", "at its core",
  "plays a pivotal role", "stands as a testament", "rich tapestry",
  "as an ai language model", "vibrant",
];

function normalize(text) {
  return text.normalize("NFC").toLowerCase().replaceAll("’", "'");
}

function words(text) {
  return normalize(text).match(WORD_RE) ?? [];
}

export function wordCount(text) {
  return words(text).length;
}

// Prefer a single longest match over double-counting nested phrases.
const phraseAlternatives = [...AI_TELL_PHRASES].sort((a, b) => b.length - a.length)
  .map((p) => p.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replaceAll(" ", "\\s+")).join("|");
const phraseRe = new RegExp(
  "(?<![\\p{L}\\p{N}_])(?:" + phraseAlternatives + ")(?![\\p{L}\\p{N}_])", "gu",
);

export function phraseMatches(text) {
  return [...normalize(text).matchAll(phraseRe)].map((m) => m[0].replace(/\s+/g, " "));
}

function protect(text) {
  return text
    .replace(DECIMAL_RE, PLACEHOLDER)
    .replace(ABBREV_RE, (m) => m.replaceAll(".", PLACEHOLDER))
    .replace(INITIAL_RE, (m) => m.replaceAll(".", PLACEHOLDER));
}

export function sentenceSpans(text) {
  const restored = protect(text);
  const spans = [];
  for (const m of restored.matchAll(SENT_RE)) {
    if (m[0].trim()) {
      spans.push({ start: m.indices[0][0], end: m.indices[0][1],
                   text: text.slice(m.indices[0][0], m.indices[0][1]).trim() });
    }
  }
  return spans;
}

export function mattr(wordList, window = 50) {
  const n = wordList.length;
  if (n === 0) return 0.0;
  if (n <= window) return new Set(wordList).size / n;
  const counts = new Map();
  for (const w of wordList.slice(0, window)) counts.set(w, (counts.get(w) ?? 0) + 1);
  let distinct = counts.size;
  let total = distinct;
  for (let i = window; i < n; i++) {
    const oldW = wordList[i - window];
    const oldC = counts.get(oldW) - 1;
    counts.set(oldW, oldC);
    if (oldC === 0) distinct -= 1;
    const newW = wordList[i];
    const newC = counts.get(newW) ?? 0;
    if (newC === 0) distinct += 1;
    counts.set(newW, newC + 1);
    total += distinct;
  }
  return total / ((n - window + 1) * window);
}

function sentenceLengthCV(sentences) {
  const lengths = sentences.map((s) => words(s).length).filter((n) => n > 0);
  if (lengths.length < 2) return 1.0;
  const mean = lengths.reduce((a, b) => a + b, 0) / lengths.length;
  if (mean === 0) return 1.0;
  const variance = lengths.reduce((a, x) => a + (x - mean) ** 2, 0) / lengths.length;
  return Math.sqrt(variance) / mean;
}

function punctuationEntropy(text) {
  const counts = new Map();
  for (const c of text) if (PUNCT_CHARS.includes(c)) counts.set(c, (counts.get(c) ?? 0) + 1);
  const total = [...counts.values()].reduce((a, b) => a + b, 0);
  if (total === 0) return 0.0;
  let entropy = 0.0;
  for (const c of counts.values()) {
    const p = c / total;
    entropy -= p * Math.log2(p);
  }
  return entropy;
}

function repeatedTrigramRatio(wordList) {
  if (wordList.length < 3) return 0.0;
  const n = wordList.length - 2;
  const counts = new Map();
  for (let i = 0; i < n; i++) {
    const key = `${wordList[i]} ${wordList[i + 1]} ${wordList[i + 2]}`;
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  let repeated = 0;
  for (const c of counts.values()) if (c > 1) repeated += c - 1;
  return repeated / n;
}

function countOccurrences(haystack, needle) {
  if (!needle) return 0;
  return haystack.split(needle).length - 1;
}

function aiPhraseDensity(text, wordCount) {
  if (wordCount === 0) return 0.0;
  const hits = phraseMatches(text).length;
  return (hits * 1000) / wordCount;
}

// Python rounds exact decimal ties to even. Binary fractions exactly
// halfway at d places are odd multiples of 1/2^(d+1), e.g. 11.625.
function decimalRound(x, d) {
  if (Number.isInteger(x * 2 ** d - 0.5)) {
    return 2 * Math.round(x * 10 ** d / 2) / 10 ** d;
  }
  return Number(x.toFixed(d));
}
const round2 = (x) => decimalRound(x, 2);
const round4 = (x) => decimalRound(x, 4);

export function analyzeStylometry(text) {
  const w = words(text);
  const sentences = sentenceSpans(text).map((s) => s.text);
  const wordCount = w.length;
  if (wordCount === 0) {
    return { word_count: 0, sentence_count: 0, lexical_diversity_mattr: 0.0,
             sentence_length_cv: 0.0, repeated_trigram_ratio: 0.0,
             ai_phrase_density_per_1000w: 0.0, punctuation_entropy: 0.0, score: 0.0 };
  }

  const diversity = mattr(w);
  const cv = sentenceLengthCV(sentences);
  const repTri = repeatedTrigramRatio(w);
  const phraseDensity = aiPhraseDensity(text, wordCount);
  const punctEnt = punctuationEntropy(text);

  const phraseTerm = Math.min(phraseDensity / 5.0, 1.0);
  const cvTerm = Math.max(0.0, (0.6 - cv) / 0.6);
  const diversityTerm = Math.max(0.0, (0.75 - diversity) / 0.75);
  const repTerm = Math.min(repTri / 0.15, 1.0);

  const score = 0.35 * phraseTerm + 0.25 * cvTerm + 0.20 * diversityTerm + 0.20 * repTerm;

  return {
    word_count: wordCount,
    sentence_count: sentences.length,
    lexical_diversity_mattr: round4(diversity),
    sentence_length_cv: round4(cv),
    repeated_trigram_ratio: round4(repTri),
    ai_phrase_density_per_1000w: round2(phraseDensity),
    punctuation_entropy: round4(punctEnt),
    score: round4(Math.min(Math.max(score, 0.0), 1.0)),
  };
}

/* ---- discourse.py port: the rhetorical scaffold that survives rewriting ----
   See the Python module for the full rationale. Thresholds are identical. */

const PUNCH_LINE_MAX_WORDS = 10;
const SELF_QA_MAX_ANSWER_WORDS = 5;
const MIN_PARAGRAPHS = 3;

const NEGATION = "(?:[a-z']*n't|not)";
export const NEGATION_PIVOT_RES = [
  new RegExp("\\bnot\\s+(?:just|merely|simply|only)\\b", "g"),
  new RegExp(`\\b${NEGATION}\\b[^.!?]{0,60}?\\bbut\\b`, "g"),
  new RegExp("\\b(?:isn't|is not|aren't|are not|wasn't|was not)\\s+whether\\b", "g"),
  new RegExp("\\bbut\\s+rather\\b", "g"),
  new RegExp(`\\b${NEGATION}\\b[^.!?]{0,60}?;\\s*(?:it|they|this|that|we|he|she)\\b`, "g"),
];
export const TRICOLON_RE = /\b\w+[^.!?;:()]{1,60},[^.!?;:()]{1,60},\s*(?:and|or)\b/g;

function paragraphsOf(text) {
  return text.split(/\n\s*\n/).map((p) => p.trim()).filter((p) => p);
}

function negationPivots(text) {
  const low = normalize(text);
  return NEGATION_PIVOT_RES.flatMap((re) => [...low.matchAll(re)].map((m) => m[0]));
}

function selfQaCount(sentences) {
  let n = 0;
  for (let i = 1; i < sentences.length; i++) {
    const nWords = words(sentences[i]).length;
    if (sentences[i - 1].trimEnd().endsWith("?") && nWords > 0 && nWords <= SELF_QA_MAX_ANSWER_WORDS) n++;
  }
  return n;
}

function punchLineRatio(paras) {
  const multi = paras.filter((p) => sentenceSpans(p).length >= 2);
  if (multi.length < MIN_PARAGRAPHS) return null;
  const punched = multi.filter((p) => {
    const sents = sentenceSpans(p);
    return words(sents[sents.length - 1].text).length <= PUNCH_LINE_MAX_WORDS;
  }).length;
  return punched / multi.length;
}

function paragraphLengthCV(paras) {
  if (paras.length < MIN_PARAGRAPHS) return null;
  const lengths = paras.map((p) => words(p).length);
  const mean = lengths.reduce((a, b) => a + b, 0) / lengths.length;
  if (mean === 0) return null;
  const variance = lengths.reduce((a, x) => a + (x - mean) ** 2, 0) / lengths.length;
  return Math.sqrt(variance) / mean;
}

export function analyzeDiscourse(text) {
  const w = words(text);
  const wordCount = w.length;
  if (wordCount === 0) {
    return { word_count: 0, paragraph_count: 0, negation_pivots_per_1000w: 0.0,
             tricolons_per_1000w: 0.0, self_qa_per_1000w: 0.0, punch_line_ratio: null,
             paragraph_length_cv: null, negation_pivot_hits: [], score: 0.0 };
  }

  const sentences = sentenceSpans(text).map((s) => s.text);
  const paras = paragraphsOf(text);
  const pivots = negationPivots(text);
  const tricolons = [...text.toLowerCase().matchAll(TRICOLON_RE)];
  const qas = selfQaCount(sentences);
  const punch = punchLineRatio(paras);
  const paraCv = paragraphLengthCV(paras);

  const pivotsPer1000 = (pivots.length * 1000) / wordCount;
  const trisPer1000 = (tricolons.length * 1000) / wordCount;
  const qaPer1000 = (qas * 1000) / wordCount;

  const pivotTerm = Math.min(pivotsPer1000 / 5.0, 1.0);
  const triTerm = Math.min(trisPer1000 / 8.0, 1.0);
  const qaTerm = Math.min(qaPer1000 / 3.0, 1.0);
  const punchTerm = punch === null ? 0.0 : Math.min(Math.max((punch - 0.4) / 0.4, 0.0), 1.0);
  const paraCvTerm = paraCv === null ? 0.0 : Math.max(0.0, (0.5 - paraCv) / 0.5);

  const score = 0.30 * pivotTerm + 0.20 * triTerm + 0.15 * qaTerm
    + 0.15 * punchTerm + 0.20 * paraCvTerm;

  return {
    word_count: wordCount,
    paragraph_count: paras.length,
    negation_pivots_per_1000w: round2(pivotsPer1000),
    tricolons_per_1000w: round2(trisPer1000),
    self_qa_per_1000w: round2(qaPer1000),
    punch_line_ratio: punch === null ? null : round4(punch),
    paragraph_length_cv: paraCv === null ? null : round4(paraCv),
    negation_pivot_hits: [...new Set(pivots)].sort().slice(0, 6),
    score: round4(Math.min(Math.max(score, 0.0), 1.0)),
  };
}

/* Tables keyed by explicit escapes - the characters themselves are invisible
   or confusable, which is the entire point of the check. */
const INVISIBLE = new Map([
  ["\u200B", "ZERO WIDTH SPACE"],
  ["\u200C", "ZERO WIDTH NON-JOINER"],
  ["\u200D", "ZERO WIDTH JOINER"],
  ["\u2060", "WORD JOINER"],
  ["\uFEFF", "ZERO WIDTH NO-BREAK SPACE (BOM)"],
  ["\u00AD", "SOFT HYPHEN"],
  ["\u180E", "MONGOLIAN VOWEL SEPARATOR"],
  ["\u061C", "ARABIC LETTER MARK"],
  ["\u200E", "LEFT-TO-RIGHT MARK"],
  ["\u200F", "RIGHT-TO-LEFT MARK"],
]);

const EXOTIC_SPACES = new Map([
  ["\u00A0", "NO-BREAK SPACE"],
  ["\u202F", "NARROW NO-BREAK SPACE"],
  ["\u2009", "THIN SPACE"],
  ["\u2002", "EN SPACE"],
  ["\u2003", "EM SPACE"],
  ["\u2007", "FIGURE SPACE"],
]);

const HOMOGLYPHS = new Map([
  ["\u0410", "A"], ["\u0412", "B"], ["\u0415", "E"], ["\u041A", "K"], ["\u041C", "M"],
  ["\u041D", "H"], ["\u041E", "O"], ["\u0420", "P"], ["\u0421", "C"], ["\u0422", "T"],
  ["\u0425", "X"], ["\u0430", "a"], ["\u0435", "e"], ["\u043E", "o"], ["\u0440", "p"],
  ["\u0441", "c"], ["\u0445", "x"], ["\u0443", "y"], ["\u0391", "A"], ["\u0392", "B"],
  ["\u0395", "E"], ["\u0397", "H"], ["\u0399", "I"], ["\u039A", "K"], ["\u039C", "M"],
  ["\u039D", "N"], ["\u039F", "O"], ["\u03A1", "P"], ["\u03A4", "T"], ["\u03A7", "X"],
]);

const UNICODE_WORD_RE = /[\p{L}\p{M}]+/gu;

function findIn(text, table) {
  const hits = {};
  for (const [ch, name] of table) {
    const n = countOccurrences(text, ch);
    if (n) hits[name] = { codepoint: `U+${ch.codePointAt(0).toString(16).toUpperCase().padStart(4, "0")}`, count: n };
  }
  return hits;
}

const SCRIPT_RES = [
  ["LATIN", /\p{Script=Latin}/u], ["GREEK", /\p{Script=Greek}/u],
  ["CYRILLIC", /\p{Script=Cyrillic}/u], ["ARABIC", /\p{Script=Arabic}/u],
  ["HEBREW", /\p{Script=Hebrew}/u], ["CJK", /\p{Script=Han}/u],
  ["HIRAGANA", /\p{Script=Hiragana}/u], ["KATAKANA", /\p{Script=Katakana}/u],
  ["HANGUL", /\p{Script=Hangul}/u], ["DEVANAGARI", /\p{Script=Devanagari}/u],
  ["THAI", /\p{Script=Thai}/u], ["ARMENIAN", /\p{Script=Armenian}/u],
  ["GEORGIAN", /\p{Script=Georgian}/u],
];

function mixedHomoglyphs(text) {
  const hits = {};
  for (const word of text.match(UNICODE_WORD_RE) ?? []) {
    if (!/\p{Script=Latin}/u.test(word)) continue;
    for (const c of word) {
      if (!HOMOGLYPHS.has(c)) continue;
      const cp = "U+" + c.codePointAt(0).toString(16).toUpperCase().padStart(4, "0");
      const label = HOMOGLYPHS.get(c) + " (" + cp + ")";
      hits[label] ??= { codepoint: cp, count: 0 };
      hits[label].count++;
    }
  }
  return hits;
}

export function analyzeUnicode(text) {
  const wordCount = (text.match(UNICODE_WORD_RE) ?? []).length;
  if (!text) {
    return { word_count: 0, invisible_characters: {}, exotic_spaces: {},
             homoglyphs: {}, typography: {}, scripts: [], flags: [], score: 0.0 };
  }

  const invisible = findIn(text, INVISIBLE);
  const spaces = findIn(text, EXOTIC_SPACES);
  const homoglyphs = mixedHomoglyphs(text);

  const curly = [..."‘’“”"].reduce((a, c) => a + countOccurrences(text, c), 0);
  const straight = countOccurrences(text, "'") + countOccurrences(text, '"');
  const emDash = countOccurrences(text, "—");
  const enDash = countOccurrences(text, "–");
  const ellipsis = countOccurrences(text, "…");
  const totalQuotes = curly + straight;

  const typography = {
    curly_quotes: curly,
    straight_quotes: straight,
    curly_quote_ratio: totalQuotes ? round4(curly / totalQuotes) : null,
    em_dashes: emDash,
    en_dashes: enDash,
    ellipsis_char: ellipsis,
    em_dashes_per_1000w: wordCount ? round2((emDash * 1000) / wordCount) : 0.0,
  };

  const flags = [];
  if (Object.keys(invisible).length) flags.push("invisible formatting characters present");
  if (Object.keys(homoglyphs).length) flags.push("mixed-script homoglyphs within words");
  if (Object.keys(spaces).length) flags.push("exotic space characters present");
  if ([...text].some((c) => !INVISIBLE.has(c) && !EXOTIC_SPACES.has(c)
      && !" \t\r\n".includes(c) && /[\p{C}\p{Z}]/u.test(c))) {
    flags.push("non-printable characters present");
  }

  const sumCounts = (obj) => Object.values(obj).reduce((a, v) => a + v.count, 0);
  const invisibleTerm = Object.keys(invisible).length ? Math.min(sumCounts(invisible) / 3.0, 1.0) : 0.0;
  const homoglyphTerm = Object.keys(homoglyphs).length ? 1.0 : 0.0;
  const spaceTerm = Object.keys(spaces).length ? Math.min(sumCounts(spaces) / 5.0, 1.0) : 0.0;

  let typoTerm = 0.0;
  if (totalQuotes >= 4 && curly / totalQuotes > 0.9) typoTerm += 0.5;
  if (wordCount >= 100 && (emDash * 1000) / wordCount > 8) typoTerm += 0.5;
  typoTerm = Math.min(typoTerm, 1.0);

  const score = Math.min(
    0.45 * invisibleTerm + 0.30 * homoglyphTerm + 0.10 * spaceTerm + 0.15 * typoTerm,
    1.0,
  );

  const scripts = new Set();
  for (const c of text) {
    if (/\p{L}/u.test(c)) {
      const hit = SCRIPT_RES.find(([, re]) => re.test(c));
      scripts.add(hit ? hit[0] : "OTHER");
    }
  }

  return {
    word_count: wordCount,
    invisible_characters: invisible,
    exotic_spaces: spaces,
    homoglyphs,
    typography,
    scripts: [...scripts].sort(),
    flags,
    score: round4(score),
  };
}

export const MIN_WORDS_FOR_VERDICT = 150;

import { MODEL as HC3 } from "./hc3_weights.js";

import { MODEL as ABSTRACTS } from "./abstract_weights.js";

// ASCII word buckets match zlib.crc32 in adafai.abstracts.
function wordBucket(word) {
  let crc = -1;
  for (const ch of word) {
    crc ^= ch.charCodeAt(0);
    for (let bit = 0; bit < 8; bit++) {
      crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0);
    }
  }
  return ((~crc) >>> 0) % ABSTRACTS.buckets.length;
}

function classifyAbstract(text, { stylometry: s, discourse: d }) {
  const tokens = text.toLowerCase().match(/[a-z]+/g) ?? [];
  const n = Math.max(1, tokens.length);
  const size = Math.max(1, [...text].length);
  const sizes = tokens.map((t) => t.length);
  const counts = new Map();
  for (const word of tokens) counts.set(word, (counts.get(word) ?? 0) + 1);
  const values = {
    sentence_length_cv: s.sentence_length_cv,
    lexical_diversity_mattr: s.lexical_diversity_mattr,
    repeated_trigram_ratio: s.repeated_trigram_ratio,
    ai_phrase_density_per_1000w: Math.min(20, s.ai_phrase_density_per_1000w),
    punctuation_entropy: s.punctuation_entropy,
    negation_pivots_per_1000w: Math.min(20, d.negation_pivots_per_1000w),
    tricolons_per_1000w: Math.min(20, d.tricolons_per_1000w),
    self_qa_per_1000w: Math.min(20, d.self_qa_per_1000w),
    digit_share: (text.match(/[0-9]/g) ?? []).length / size,
    uppercase_share: (text.match(/[A-Z]/g) ?? []).length / size,
    mean_word_length: sizes.reduce((a, b) => a + b, 0) / n,
    long_word_share: sizes.filter((x) => x > 7).length / n,
    short_word_share: sizes.filter((x) => x === 1).length / n,
  };
  const terms = {};
  let z = ABSTRACTS.intercept;
  for (const [key, coef] of Object.entries(ABSTRACTS.coefficients)) {
    if (key.startsWith("frequency ")) {
      const field = key.slice("frequency ".length);
      values[key] = /^[a-z]/.test(field)
        ? field.split(" ").reduce((c, w) => c + (counts.get(w) ?? 0), 0) / n
        : countOccurrences(text, field) / size;
    }
    const term = (values[key] - ABSTRACTS.means[key]) * coef;
    terms[key] = round4(term);
    z += term;
  }
  const bins = new Set([...counts.keys()].filter((w) => w.length > 1).map(wordBucket));
  const words = [...bins].sort((a, b) => a - b)
    .reduce((a, i) => a + ABSTRACTS.buckets[i], 0) / Math.sqrt(Math.max(1, bins.size));
  terms.word_patterns = round4(words);
  z += words;
  const score = round4(1 / (1 + Math.exp(-Math.max(-50, Math.min(z, 50)))));
  return {
    score,
    verdict: score > ABSTRACTS.ai_above ? "likely AI-generated" :
      score < ABSTRACTS.human_below ? "likely human" : "uncertain",
    note: "Fitted on RAID research abstracts and their paraphrases. Not validated for essays or general prose. This is not proof of authorship.",
    profile_details: {
      logit_contributions: terms,
      intercept: ABSTRACTS.intercept,
      human_below: ABSTRACTS.human_below,
      ai_above: ABSTRACTS.ai_above,
    },
  };
}

function classifyHC3({ stylometry: s, discourse: d }) {
  const values = {
    sentence_length_cv: s.sentence_length_cv,
    lexical_diversity_mattr: s.lexical_diversity_mattr,
    repeated_trigram_ratio: s.repeated_trigram_ratio,
    ai_phrase_density_per_1000w: Math.min(20, s.ai_phrase_density_per_1000w),
    punctuation_entropy: s.punctuation_entropy,
    negation_pivots_per_1000w: Math.min(20, d.negation_pivots_per_1000w),
    tricolons_per_1000w: Math.min(20, d.tricolons_per_1000w),
    self_qa_per_1000w: Math.min(20, d.self_qa_per_1000w),
  };
  const terms = {};
  let z = HC3.intercept;
  for (const [key, coef] of Object.entries(HC3.coefficients)) {
    const term = (values[key] - HC3.means[key]) * coef;
    terms[key] = round4(term);
    z += term;
  }
  const score = round4(1 / (1 + Math.exp(-Math.max(-50, Math.min(z, 50)))));
  return {
    score,
    verdict: score > HC3.ai_above ? "likely AI-generated" :
      score < HC3.human_below ? "likely human" : "uncertain",
    note: "Fitted on older HC3 English Q&A. Not validated for essays, other languages or newer models. This index is not proof of authorship.",
    profile_details: {
      logit_contributions: terms,
      intercept: HC3.intercept,
      human_below: HC3.human_below,
      ai_above: HC3.ai_above,
    },
  };
}

export function analyze(text, profile = "general") {
  if (!["general", "hc3", "abstracts"].includes(profile)) throw new Error("Unknown profile");
  const signals = { stylometry: analyzeStylometry(text), unicode: analyzeUnicode(text),
                    discourse: analyzeDiscourse(text) };
  // Discourse is weighted on par with stylometry on purpose: the surface
  // statistics stylometry measures are exactly what a humanizer pass
  // rewrites, while the rhetorical scaffold is what survives it.
  const weights = { stylometry: 0.30, discourse: 0.35 };

  const total = Object.values(weights).reduce((a, b) => a + b, 0);
  const score = Object.entries(weights).reduce((a, [k, w]) => a + signals[k].score * w, 0) / total;

  const wordCount = signals.stylometry.word_count;
  let reason;
  if (wordCount < MIN_WORDS_FOR_VERDICT) {
    reason = `${wordCount} words is below the ${MIN_WORDS_FOR_VERDICT}-word floor.`;
  } else {
    const letters = text.match(/\p{L}/gu) ?? [];
    const latin = letters.filter((c) => /\p{Script=Latin}/u.test(c)).length;
    if (!letters.length || latin < 0.8 * letters.length) {
      reason = "Not enough Latin-script text for these English writing signals.";
    } else if (signals.stylometry.repeated_trigram_ratio >= 0.8) {
      reason = "Too much repeated material for a useful comparison.";
    }
  }
  let verdict;
  if (reason) verdict = "insufficient evidence";
  else if (score < 0.30) verdict = "likely human";
  else if (score < 0.70) verdict = "uncertain";
  else verdict = "likely AI-generated";

  const result = { profile, score: reason ? null : round4(score), verdict, word_count: wordCount, signals };
  result.note = verdict === "insufficient evidence"
    ? reason + " No authorship score; details are descriptive only."
    : "Heuristic ensemble with unfitted weights - triage signal, not proof. Never use as sole evidence in an academic-integrity or disciplinary decision.";
  if (profile === "abstracts" && !reason) Object.assign(result, classifyAbstract(text, signals));
  if (profile === "hc3" && !reason) Object.assign(result, classifyHC3(signals));
  if (signals.unicode.flags.length) result.provenance_flags = signals.unicode.flags;
  return result;
}

/* ---- spans.py port: per-sentence localization + reasons ---- */

export const MIN_WORDS_LOCAL = 8;
export const CONTEXT_WORDS = 100;

function present(text, table) {
  const out = [];
  for (const [ch, name] of table) {
    if (text.includes(ch)) out.push([name, countOccurrences(text, ch)]);
  }
  return out;
}

function bisectLeft(arr, x) {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] < x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

export function analyzeSpans(text) {
  const spans = sentenceSpans(text);
  const wordMatches = [...text.matchAll(WORD_RE)];
  const wordList = wordMatches.map((m) => normalize(m[0]));
  const wordStarts = wordMatches.map((m) => m.index);
  const half = CONTEXT_WORDS / 2;

  const sentences = spans.map(({ start, end, text: sent }, i) => {
    const low = normalize(sent);
    const nWords = (low.match(WORD_RE) ?? []).length;
    const reasons = [];

    const matches = phraseMatches(sent);
    const phraseHits = [...new Set(matches)].sort();
    const hits = matches.length;

    const i0 = bisectLeft(wordStarts, start);
    const i1 = bisectLeft(wordStarts, end);
    const ctx = wordList.slice(Math.max(0, i0 - half), i1 + half);
    const diversity = mattr(ctx);
    const rep = repeatedTrigramRatio(ctx);

    const invisible = present(sent, INVISIBLE);
    const exotic = present(sent, EXOTIC_SPACES);
    const homoglyphs = Object.entries(mixedHomoglyphs(sent)).map(([k, v]) => [k, v.count]);
    const typo = [..."‘’“”"].reduce((a, c) => a + countOccurrences(sent, c), 0) + countOccurrences(sent, "—");

    // Sentence-visible slice of the discourse signal (adafai.discourse):
    // the rhetorical habits a humanizer pass leaves behind.
    const pivots = NEGATION_PIVOT_RES.flatMap((re) => [...low.matchAll(re)].map((m) => m[0]));
    const tricolon = [...low.matchAll(TRICOLON_RE)].length > 0;
    const selfQa = i > 0 && spans[i - 1].text.trimEnd().endsWith("?")
      && nWords > 0 && nWords <= SELF_QA_MAX_ANSWER_WORDS;

    const phraseTerm = Math.min(hits / 2.0, 1.0);
    const diversityTerm = Math.max(0.0, (0.75 - diversity) / 0.75);
    const repTerm = Math.min(rep / 0.15, 1.0);

    let score = 0.40 * phraseTerm + 0.20 * diversityTerm + 0.20 * repTerm
      + 0.10 * (pivots.length ? 1.0 : 0.0)
      + 0.10 * (tricolon ? 1.0 : 0.0)
      + 0.10 * (selfQa ? 1.0 : 0.0);
    if (phraseHits.length) {
      const shown = phraseHits.slice(0, 4).map((p) => `'${p}'`).join(", ");
      const more = phraseHits.length > 4 ? ` (+${phraseHits.length - 4} more)` : "";
      reasons.push(`AI-tell phrase${phraseHits.length > 1 ? "s" : ""}: ${shown}${more}`);
    }
    for (const [name, c] of invisible) reasons.push(`invisible character ${name} x${c} (formatting only)`);
    for (const [name, c] of homoglyphs) reasons.push(`lookalike character ${name} x${c} within a mixed-script word`);
    for (const [name, c] of exotic) reasons.push(`exotic space character ${name} x${c}`);
    if (diversityTerm > 0 && ctx.length >= 30) {
      reasons.push(`low local lexical diversity (MATTR ${diversity.toFixed(2)}; human baseline ~0.75+)`);
    }
    if (rep > 0) reasons.push(`${(rep * 100).toFixed(1)}% of nearby word trigrams repeat`);
    if (pivots.length) {
      const shown = [...new Set(pivots)].sort().slice(0, 2).map((p) => `'${p}'`).join(", ");
      reasons.push(`negation pivot ${shown} - 'not X, but Y' rhetoric, a discourse-level AI tell`);
    }
    if (tricolon) reasons.push("rule-of-three list ('X, Y, and Z') - a discourse-level AI tell");
    if (selfQa) reasons.push("self-answered question");
    if (typo) reasons.push("typographic polish (em dash / curly quotes) (formatting only)");
    if (!reasons.length) reasons.push("no AI signals in this sentence");

    return {
      start, end, text: sent, word_count: nWords,
      score: round4(Math.min(Math.max(score, 0.0), 1.0)),
      low_confidence: nWords < MIN_WORDS_LOCAL,
      reasons,
    };
  });

  const flagged = sentences.filter((s) => s.score >= 0.5 && !s.low_confidence).length;
  const note = wordList.length < 150
    ? `${wordList.length} words is below the 150-word floor: sentence scores are shown for navigation only and are not meaningful statistically.`
    : null;

  return { sentences, sentence_count: sentences.length, flagged, note };
}
