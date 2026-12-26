// Browser port of lora_recipe.scoring.score_prediction (the Python scorer is authoritative).
// JSON.parse cannot tell 1 from 1.0, so int/float type checks are approximate here.
function firstJson(text) {
  const s = text.indexOf('{');
  if (s < 0) return null;
  let depth = 0, inStr = false, esc = false;
  for (let i = s; i < text.length; i++) {
    const c = text[i];
    if (inStr) {
      if (esc) esc = false; else if (c === '\\') esc = true; else if (c === '"') inStr = false;
      continue;
    }
    if (c === '"') inStr = true;
    else if (c === '{') depth++;
    else if (c === '}') {
      depth--;
      if (depth === 0) {
        try {
          const o = JSON.parse(text.slice(s, i + 1));
          return o && typeof o === 'object' && !Array.isArray(o) ? o : null;
        } catch (e) { return null; }
      }
    }
  }
  return null;
}
// Python's legacy equality: True == 1 and False == 0.
function looseEq(p, g) {
  if (Array.isArray(g)) return Array.isArray(p) && p.length === g.length && g.every((v, i) => looseEq(p[i], v));
  if (typeof g === 'number' && typeof p === 'boolean') return (p ? 1 : 0) === g;
  if (g && typeof g === 'object') {
    return p && typeof p === 'object' && !Array.isArray(p) &&
      Object.keys(p).length === Object.keys(g).length && Object.keys(g).every(k => k in p && looseEq(p[k], g[k]));
  }
  return p === g;
}
function strictEq(p, g) {
  if (typeof g === 'boolean') return typeof p === 'boolean' ? [true, p === g] : [false, false];
  if (typeof p === 'boolean') return [false, false];
  if (typeof g === 'number') return typeof p === 'number' && isFinite(p) ? [true, Math.abs(p - g) <= 1e-9] : [false, false];
  if (typeof g === 'string') return typeof p === 'string' ? [true, p === g] : [false, false];
  if (Array.isArray(g)) {
    if (!Array.isArray(p)) return [false, false];
    if (p.length !== g.length) return [true, false];
    for (let i = 0; i < g.length; i++) {
      const [t, v] = strictEq(p[i], g[i]);
      if (!t) return [false, false];
      if (!v) return [true, false];
    }
    return [true, true];
  }
  return [typeof p === typeof g, p === g];
}
function scorePrediction(text, gold) {
  const pred = firstJson(text);
  if (pred === null) return { json_valid: false, exact_match: false, strict_exact_match: false, failure_mode: 'invalid_json' };
  const keys = Object.keys(gold);
  const legacy = keys.every(k => k in pred && looseEq(pred[k], gold[k]));
  const r = (m) => ({ json_valid: true, exact_match: legacy, strict_exact_match: m === 'ok', failure_mode: m });
  if (keys.some(k => !(k in pred))) return r('missing_key');
  if (Object.keys(pred).some(k => !(k in gold))) return r('extra_key');
  for (const k of keys) {
    const [t, v] = strictEq(pred[k], gold[k]);
    if (!t) return r('type_mismatch');
    if (!v) return r('value_mismatch');
  }
  return r('ok');
}
if (typeof module !== 'undefined') module.exports = { scorePrediction, firstJson };
