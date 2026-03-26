# Assumes big.txt is in the same dir.
# Upgrades: bigram model, error model, edits2 optimization, Trie-based lookup

import re
from collections import Counter, defaultdict

# ── Trie ──────────────────────────────────────────────────────────────────────

class TrieNode:
    __slots__ = ('children', 'is_end')
    def __init__(self):
        self.children = {}
        self.is_end   = False

class Trie:
    def __init__(self):
        self.root = TrieNode()

    def insert(self, word):
        node = self.root
        for ch in word:
            node = node.children.setdefault(ch, TrieNode())
        node.is_end = True

    def __contains__(self, word):
        node = self.root
        for ch in word:
            if ch not in node.children:
                return False
            node = node.children[ch]
        return node.is_end


# ── Corpus loading ────────────────────────────────────────────────────────────

def words(text):
    return re.findall(r'\w+', text.lower())

_text  = open('big.txt').read()
_word_list = words(_text)

WORDS  = Counter(_word_list)           # unigram counts
_N     = sum(WORDS.values())           # total unigram tokens

# Trie for O(k) membership test (k = word length)
TRIE = Trie()
for w in WORDS:
    TRIE.insert(w)

# Bigram counts  P(w | prev)
BIGRAMS   = Counter(zip(_word_list, _word_list[1:]))
_BIGRAM_N = sum(BIGRAMS.values())


# ── Language model ─────────────────────────────────────────────────────────────

def P(word, N=_N):
    "Unigram probability of word."
    return WORDS[word] / N

def P_bigram(prev, word):
    """
    P(word | prev)  with add-1 (Laplace) smoothing so the score is never zero.
    Falls back to unigram when prev is unknown.
    """
    vocab = len(WORDS)
    if prev and WORDS[prev]:                       # prev seen in corpus
        return (BIGRAMS[(prev, word)] + 1) / (WORDS[prev] + vocab)
    return P(word)                                 # fallback: plain unigram


# ── Error / confusion model ───────────────────────────────────────────────────
# Rough character-confusion weights derived from typical typo studies.
# Lower  → the edit is more plausible → higher score.

_DELETE_WEIGHT    = 0.85   # user typed too few chars  (e.g. "speling")
_INSERT_WEIGHT    = 0.85   # user typed an extra char
_REPLACE_WEIGHT   = 0.75   # wrong key (spatially close keys get a bonus below)
_TRANSPOSE_WEIGHT = 0.90   # swapped adjacent chars

# Keys that are physically adjacent on a QWERTY keyboard
_ADJACENT = {
    'q': set('was'),   'w': set('qeasd'),  'e': set('wrsd'),
    'r': set('etdf'),  't': set('ryfg'),   'y': set('tugh'),
    'u': set('yihj'),  'i': set('uojk'),   'o': set('ipkl'),
    'p': set('ol'),    'a': set('qwsz'),   's': set('awedxz'),
    'd': set('serfcx'),'f': set('drtgvc'), 'g': set('ftyhbv'),
    'h': set('gyujnb'),'j': set('huikmn'), 'k': set('jiolm'),
    'l': set('kop'),   'z': set('asx'),    'x': set('zsdc'),
    'c': set('xdfv'),  'v': set('cfgb'),   'b': set('vghn'),
    'n': set('bhjm'),  'm': set('njk'),
}

def _edit_distance(a, b):
    "Standard dynamic-programming edit distance."
    la, lb = len(a), len(b)
    dp = list(range(lb + 1))
    for i in range(1, la + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, lb + 1):
            prev, dp[j] = dp[j], prev if a[i-1] == b[j-1] else 1 + min(prev, dp[j], dp[j-1])
    return dp[lb]

def error_prob(original, candidate):
    """
    Estimate P(original typed | candidate intended).
    Returns a weight in (0, 1]; higher → more plausible error.

    Strategy:
      - identical           → 1.0
      - edit_distance == 1  → use operation-specific weight (delete/insert/
                               replace/transpose), with adjacent-key bonus
      - edit_distance == 2  → 0.5  (two-edit corrections are less likely)
      - edit_distance >= 3  → 0.1  (very unlikely; included only as fallback)
    """
    if original == candidate:
        return 1.0

    lo, lc = len(original), len(candidate)
    dist = _edit_distance(original, candidate)

    if dist >= 3:
        return 0.1

    if dist == 2:
        return 0.5

    # ── dist == 1 ─────────────────────────────────────────────────────────────
    if lo == lc - 1:                          # user deleted a char (candidate longer)
        return _DELETE_WEIGHT
    if lo == lc + 1:                          # user inserted an extra char
        return _INSERT_WEIGHT
    if lo == lc:
        diff = [(o, c) for o, c in zip(original, candidate) if o != c]
        # transposition: two adjacent swapped chars, same length
        if (len(diff) == 2
                and diff[0][0] == diff[1][1]
                and diff[0][1] == diff[1][0]):
            return _TRANSPOSE_WEIGHT
        # single replace
        o_ch, c_ch = diff[0] if diff else (original[0], candidate[0])
        if c_ch in _ADJACENT.get(o_ch, set()):
            return min(_REPLACE_WEIGHT * 1.15, 1.0)   # adjacent-key bonus
        return _REPLACE_WEIGHT

    return 0.5   # safety fallback


# ── Candidate generation ──────────────────────────────────────────────────────

def known(ws):
    "Subset of ws that appear in the Trie dictionary."
    return set(w for w in ws if w in TRIE)

def edits1(word):
    "All strings one edit away from word."
    letters    = 'abcdefghijklmnopqrstuvwxyz'
    splits     = [(word[:i], word[i:])         for i in range(len(word) + 1)]
    deletes    = [L + R[1:]                    for L, R in splits if R]
    transposes = [L + R[1] + R[0] + R[2:]     for L, R in splits if len(R) > 1]
    replaces   = [L + c + R[1:]               for L, R in splits if R for c in letters]
    inserts    = [L + c + R                   for L, R in splits for c in letters]
    return set(deletes + transposes + replaces + inserts)

def edits2(word):
    "All strings two edits away from word."
    return (e2 for e1 in edits1(word) for e2 in edits1(e1))

def candidates(word):
    """
    Upgrade 4: only expand to edits2 when edits1 yields nothing.
    Returns (cand_set, edit_level) where edit_level is 0/1/2.
      0 → word itself is known
      1 → best candidates are one edit away
      2 → had to go two edits out (rare bigrams unreliable here)
    """
    c0 = known([word])
    if c0: return c0, 0
    c1 = known(edits1(word))
    if c1: return c1, 1
    c2 = known(edits2(word))
    if c2: return c2, 2
    return [word], 0


# ── Combined scoring ──────────────────────────────────────────────────────────

def score(original, candidate, prev=None):
    """
    Combined score = P(candidate | prev)  ×  P(original typed | candidate).
    """
    lm    = P_bigram(prev, candidate) if prev else P(candidate)
    noise = error_prob(original, candidate)
    return lm * noise


# ── Public API ────────────────────────────────────────────────────────────────

def correction(word, prev=None):
    """
    Most probable spelling correction for word.
    Bigram context (prev) is used for edit-level 0 and 1 only.
    For edit-level 2 the bigram signal is too noisy, so we fall back
    to unigram × error_prob which is more reliable.
    """
    cands, level = candidates(word)
    # Suppress bigram for edits2: rare collocations skew the ranking
    effective_prev = prev if level < 2 else None
    return max(cands, key=lambda c: score(word, c, effective_prev))

def correction_sentence(sentence):
    """
    Correct every word in a sentence using bigram context.
    Returns the corrected sentence as a string.
    """
    ws = words(sentence)
    out, prev = [], None
    for w in ws:
        c = correction(w, prev)
        out.append(c)
        prev = c
    return ' '.join(out)
