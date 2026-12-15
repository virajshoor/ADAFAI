import {
  analyze,
  analyzeSpans,
  phraseMatches,
  wordCount,
} from "./detector.js";

const $ = (id) => document.getElementById(id);
const input = $("input");
const results = $("results");

const SAMPLE_AI = `In today's world, it is important to note that technology plays a pivotal role in shaping the intricate landscape of modern education. Furthermore, this cutting-edge report will delve into the myriad ways in which artificial intelligence can bolster learning outcomes and unlock the potential of every student. Moreover, it is crucial to underscore the robust interplay between educators and these seamlessly integrated tools. The rich tapestry of digital resources stands as a testament to human ingenuity, and navigating the complexities of this paradigm shift requires a holistic approach. When it comes to assessment, these platforms facilitate meticulous feedback at unprecedented scale, illuminating pathways that were previously obscured. On the other hand, critics argue that over-reliance on such systems may erode critical thinking. Notably, the commendable efforts of early adopters serve as a beacon for institutions still hesitant to embrace change. In conclusion, the vibrant ecosystem of educational technology represents a game-changer, and its transformative impact underscores the importance of thoughtful implementation for generations to come.\u200b`;

const SAMPLE_HUMAN = `okay so we finally got the apartment sorted. Took THREE trips to the hardware store because I kept buying the wrong size anchors, which, yeah. my bad. The shelves are up now though and honestly they look decent?? not perfect, one of them tilts a little if you put anything heavy on the left side, but whatever. Jess came over saturday and we painted the kitchen that green color she kept texting me about. it dried darker than the sample card. neither of us love it. we're keeping it anyway because repainting sounds like a nightmare and rent's due. oh and the landlord still hasn't answered about the leak under the sink - classic. I put a bucket there, problem "solved". If you're visiting next month just know the couch is also the guest bed and it squeaks. bring coffee, the machine here is ancient and makes this horrible grinding noise but it works. mostly.`;

function updateCount() {
  const n = wordCount(input.value);
  $("wordCount").textContent = `${n.toLocaleString()} word${n === 1 ? "" : "s"}`;
}

input.addEventListener("input", updateCount);
input.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") runAnalysis();
});

$("pasteBtn").addEventListener("click", async () => {
  try {
    input.value = await navigator.clipboard.readText();
    updateCount();
    input.focus();
  } catch {
    input.placeholder = "Clipboard blocked by the browser — paste manually with Ctrl/Cmd+V.";
  }
});
$("sampleAiBtn").addEventListener("click", () => { input.value = SAMPLE_AI; updateCount(); });
$("sampleHumanBtn").addEventListener("click", () => { input.value = SAMPLE_HUMAN; updateCount(); });
$("clearBtn").addEventListener("click", () => { input.value = ""; updateCount(); results.hidden = true; });
$("analyzeBtn").addEventListener("click", runAnalysis);
$("profile").addEventListener("change", () => { results.hidden = true; });

const VERDICT_CLASS = {
  "likely human": "human",
  "uncertain": "uncertain",
  "likely AI-generated": "ai",
  "insufficient evidence": "abstain",
};

async function runAnalysis() {
  const text = input.value;
  if (!text.trim()) {
    input.focus();
    input.placeholder = "Paste some text first.";
    return;
  }
  const btn = $("analyzeBtn");
  btn.disabled = true;
  btn.textContent = "Analyzing…";
  await new Promise((r) => setTimeout(r, 30)); // let the button repaint before heavy work

  const result = analyze(text, $("profile").value);
  renderVerdict(result);
  renderSignals(result);
  const abstained = result.score === null;
  $("reasonsCard").hidden = abstained;
  $("sentencesCard").hidden = abstained || result.profile !== "general";
  if (!abstained) renderWhy(result, text);
  if (!$("sentencesCard").hidden) renderDocument(text, analyzeSpans(text));

  btn.disabled = false;
  btn.textContent = "Analyze";
  results.hidden = false;
  results.scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderVerdict(result) {
  const cls = VERDICT_CLASS[result.verdict] ?? "abstain";
  $("verdictBanner").className = `card verdict-banner ${cls}`;
  const badge = $("verdictBadge");
  badge.className = `verdict-badge ${cls}`;
  badge.textContent = result.verdict;
  $("verdictScore").textContent = result.score === null ? "No score" : `index ${result.score.toFixed(2)}`;
  $("verdictWords").textContent = `${result.word_count.toLocaleString()} words · not a probability`;
  $("verdictNote").textContent = result.note;

  const flags = result.provenance_flags ?? [];
  $("provenance").hidden = flags.length === 0;
  $("provenanceList").replaceChildren(...flags.map((f) => li(`! ${f}`)));
}

function renderWhy(result, text) {
  const ai = [];
  const human = [];
  const info = $("profileInfo");
  const details = result.profile_details;
  info.hidden = !details;
  if (details) {
    const title = result.profile === "abstracts" ? "RAID abstract" : "HC3";
    info.textContent = `${title} contributions relative to training averages (logit units; intercept ${details.intercept.toFixed(3)}). The index is uncertain from ${details.human_below} to ${details.ai_above}. Component scores below are descriptive, not votes.`;
    const contributions = Object.entries(details.logit_contributions)
      .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
    for (const [key, value] of contributions) {
      if (!value) continue;
      (value > 0 ? ai : human).push(`${key.replaceAll("_", " ")}: ${value > 0 ? "+" : ""}${value}`);
    }
    $("whyAi").replaceChildren(...ai.map(li));
    $("whyHuman").replaceChildren(...human.map(li));
    return;
  }
  const s = result.signals.stylometry;
  const counts = new Map();
  for (const p of phraseMatches(text)) counts.set(p, (counts.get(p) ?? 0) + 1);
  const hits = [...counts]
    .sort((a, b) => b[1] - a[1]);
  if (hits.length) {
    const shown = hits.slice(0, 6).map(([p, n]) => `${p} ×${n}`).join(", ");
    ai.push(`${s.ai_phrase_density_per_1000w} AI-tell phrases per 1,000 words: ${shown}${hits.length > 6 ? ", …" : ""}`);
  } else {
    human.push("no AI-tell phrases (delve, tapestry, pivotal, furthermore, …)");
  }

  if (s.sentence_count >= 2) {
    if (s.sentence_length_cv < 0.6) {
      ai.push(`uniform sentence lengths (CV ${s.sentence_length_cv}; human writing is typically 0.6+)`);
    } else {
      human.push(`varied sentence lengths (CV ${s.sentence_length_cv} — “burstiness”)`);
    }
  }

  if (s.lexical_diversity_mattr < 0.75) {
    ai.push(`low lexical diversity (MATTR ${s.lexical_diversity_mattr}; human baseline ~0.75+)`);
  } else {
    human.push(`healthy lexical diversity (MATTR ${s.lexical_diversity_mattr})`);
  }

  if (s.repeated_trigram_ratio > 0) {
    ai.push(`${(s.repeated_trigram_ratio * 100).toFixed(1)}% of word trigrams repeat verbatim`);
  } else {
    human.push("no repeated word trigrams");
  }

  // Discourse structure: the rhetorical scaffold a humanizer pass leaves behind.
  const d = result.signals.discourse;
  if (d.negation_pivots_per_1000w >= 5) {
    ai.push(`${d.negation_pivots_per_1000w} negation pivots per 1,000 words ("not X, but Y" rhetoric): ${d.negation_pivot_hits.map((h) => `'${h}'`).join(", ")}`);
  } else if (d.negation_pivots_per_1000w === 0) {
    human.push("no negation-pivot rhetoric (not merely…, but rather…, not X; it Y)");
  }
  if (d.tricolons_per_1000w >= 8) {
    ai.push(`${d.tricolons_per_1000w} rule-of-three lists per 1,000 words ("X, Y, and Z")`);
  } else if (d.tricolons_per_1000w === 0) {
    human.push("no rule-of-three list cadence");
  }
  if (d.self_qa_per_1000w > 0) {
    ai.push(`${d.self_qa_per_1000w} self-answered questions per 1,000 words ("Slightly creepy? Sure.")`);
  } else {
    human.push("doesn't ask and answer its own questions");
  }
  if (d.punch_line_ratio !== null) {
    if (d.punch_line_ratio >= 0.8) ai.push(`${Math.round(d.punch_line_ratio * 100)}% of paragraphs end on a short punch-line — the zinger-per-paragraph cadence`);
    else if (d.punch_line_ratio <= 0.4) human.push("paragraphs end unevenly, not on per-paragraph punch-lines");
  }
  if (d.paragraph_length_cv !== null) {
    if (d.paragraph_length_cv < 0.5) ai.push(`uniform paragraph lengths (CV ${d.paragraph_length_cv}; human writing is lumpier)`);
    else human.push(`lumpy paragraph lengths (CV ${d.paragraph_length_cv})`);
  }

  if (!ai.length) ai.push("nothing — no signal fired above its threshold");
  if (!human.length) human.push("nothing stood out as human-typical");

  $("whyAi").replaceChildren(...ai.map(li));
  $("whyHuman").replaceChildren(...human.map(li));
}

function renderSignals(result) {
  const s = result.signals.stylometry;
  const u = result.signals.unicode;
  const d = result.signals.discourse;
  $("stylometryScore").textContent = s.score.toFixed(2);
  $("unicodeScore").textContent = u.score.toFixed(2);
  $("discourseScore").textContent = d.score.toFixed(2);

  $("stylometryMetrics").replaceChildren(
    ...Object.entries({
      "lexical diversity (MATTR)": s.lexical_diversity_mattr,
      "sentence-length CV": s.sentence_length_cv,
      "repeated trigrams": s.repeated_trigram_ratio,
      "AI-tell phrases / 1,000w": s.ai_phrase_density_per_1000w,
      "punctuation entropy": s.punctuation_entropy,
      sentences: s.sentence_count,
    }).flatMap(([k, v]) => [el("dt", k), el("dd", v)]),
  );

  $("discourseMetrics").replaceChildren(
    ...Object.entries({
      "negation pivots / 1,000w": d.negation_pivots_per_1000w,
      "rule-of-three lists / 1,000w": d.tricolons_per_1000w,
      "self-answered questions / 1,000w": d.self_qa_per_1000w,
      "paragraphs ending on a punch-line": d.punch_line_ratio === null ? "n/a (<3 paragraphs)" : `${Math.round(d.punch_line_ratio * 100)}%`,
      "paragraph-length CV": d.paragraph_length_cv ?? "n/a (<3 paragraphs)",
      paragraphs: d.paragraph_count,
    }).flatMap(([k, v]) => [el("dt", k), el("dd", v)]),
  );

  const uRows = [
    ["curly quotes", `${u.typography.curly_quotes} of ${u.typography.curly_quotes + u.typography.straight_quotes}`],
    ["em dashes / 1,000w", u.typography.em_dashes_per_1000w],
    ["ellipsis char", u.typography.ellipsis_char],
    ["invisible characters", nameCounts(u.invisible_characters)],
    ["exotic spaces", nameCounts(u.exotic_spaces)],
    ["homoglyph lookalikes", nameCounts(u.homoglyphs)],
    ["scripts", (u.scripts ?? []).join(", ") || "—"],
  ];
  $("unicodeMetrics").replaceChildren(...uRows.flatMap(([k, v]) => [el("dt", k), el("dd", v)]));
}

function nameCounts(obj) {
  const entries = Object.entries(obj);
  if (!entries.length) return "none";
  return entries.map(([name, v]) => `${name} ×${v.count}`).join("; ");
}

let flaggedEls = [];
let flaggedIdx = -1;

function renderDocument(text, spans) {
  const doc = $("document");
  const frag = document.createDocumentFragment();
  let pos = 0;
  flaggedEls = [];
  flaggedIdx = -1;

  for (const s of spans.sentences) {
    if (s.start > pos) frag.appendChild(document.createTextNode(text.slice(pos, s.start)));
    const span = el("span", text.slice(s.start, s.end));
    span.className = `sent ${highlightClass(s)}`;
    span.dataset.score = s.score;
    span.title = `score ${s.score.toFixed(2)} — click for why`;
    span.addEventListener("click", () => showSentenceDetail(span, s));
    if (s.score >= 0.5 && !s.low_confidence) flaggedEls.push(span);
    frag.appendChild(span);
    pos = s.end;
  }
  if (pos < text.length) frag.appendChild(document.createTextNode(text.slice(pos)));
  doc.replaceChildren(frag);
  $("sentenceDetail").hidden = true;

  $("flaggedCount").textContent =
    `${spans.flagged} of ${spans.sentence_count} sentences flagged` + (spans.note ? ` · ${spans.note}` : "");
}

function highlightClass(s) {
  const artifact = s.reasons.some((r) => r.includes("invisible character") || r.includes("lookalike character") || r.includes("exotic space"));
  if (s.low_confidence) return "hl-lc";
  if (artifact) return "hl-artifact";
  if (s.score >= 0.6) return "hl-high";
  if (s.score >= 0.35) return "hl-med";
  if (s.score >= 0.15) return "hl-low";
  return "";
}

function showSentenceDetail(span, s) {
  document.querySelectorAll(".sent.selected").forEach((x) => x.classList.remove("selected"));
  span.classList.add("selected");
  const detail = $("sentenceDetail");
  detail.hidden = false;
  const conf = s.low_confidence ? " · low confidence (short sentence)" : "";
  detail.replaceChildren(
    el("h3", `Sentence score: ${s.score.toFixed(2)}${conf}`),
    el("p", s.text, "detail-text"),
    el("strong", "Why:"),
    elFrom("ul", s.reasons.map((r) => li(r))),
  );
}

$("nextFlaggedBtn").addEventListener("click", () => {
  if (!flaggedEls.length) return;
  flaggedIdx = (flaggedIdx + 1) % flaggedEls.length;
  flaggedEls[flaggedIdx].scrollIntoView({ behavior: "smooth", block: "center" });
  flaggedEls[flaggedIdx].click();
});

function el(tag, text, cls) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (cls) node.className = cls;
  return node;
}

function elFrom(tag, children) {
  const node = document.createElement(tag);
  node.replaceChildren(...children);
  return node;
}

function li(text) {
  return el("li", text);
}
