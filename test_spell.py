# Assumes spell-testset1.txt and spell-testset2.txt are in the same dir.

from spell import *

def unit_tests():
    # ── Basic correction ──────────────────────────────────────────────────────
    assert correction('speling')       == 'spelling'           # insert
    assert correction('korrectud')     == 'corrected'          # replace 2
    assert correction('bycycle')       == 'bicycle'            # replace
    assert correction('inconvient')    == 'inconvenient'       # insert 2
    assert correction('arrainged')     == 'arranged'           # delete
    assert correction('peotry')        == 'poetry'             # transpose
    assert correction('peotryy')       == 'poetry'             # transpose + delete
    assert correction('word')          == 'word'               # known
    assert correction('quintessential')== 'quintessential'     # unknown

    # ── words() tokenizer ─────────────────────────────────────────────────────
    assert words('This is a TEST.') == ['this', 'is', 'a', 'test']
    assert Counter(words('This is a test. 123; A TEST this is.')) == (
           Counter({'123': 1, 'a': 2, 'is': 2, 'test': 2, 'this': 2}))

    # ── Unigram probability ───────────────────────────────────────────────────
    assert P('quintessential') == 0
    assert 0.07 < P('the') < 0.08

    # ── Trie membership ───────────────────────────────────────────────────────
    assert 'the'    in TRIE
    assert 'zxqwvb' not in TRIE

    # ── Bigram model ──────────────────────────────────────────────────────────
    # P(word | prev) must be positive (Laplace smoothing)
    assert P_bigram('the', 'cat') > 0
    # Common bigram should score higher than a nonsense one
    assert P_bigram('in', 'the') > P_bigram('zz', 'the')

    # ── Error model ──────────────────────────────────────────────────────────
    assert error_prob('speling',    'spelling')     > 0      # 1-edit deletion
    assert error_prob('bycycle',    'bicycle')      > 0      # 1-edit replace
    assert error_prob('the',        'the')          == 1.0   # identical
    assert error_prob('inconvient', 'inconvenient') == 0.5   # 2-edit → 0.5
    # 1-edit should be more plausible than 2-edit
    assert error_prob('speling', 'spelling') > error_prob('inconvient', 'inconvenient')

    # ── Bigram-aware correction ───────────────────────────────────────────────
    # "the" as previous word should not break anything
    assert correction('speling', prev='the') == 'spelling'

    # ── correction_sentence ───────────────────────────────────────────────────
    result = correction_sentence('speling inconvient')
    assert 'spelling' in result
    assert 'inconvenient' in result

    return 'unit_tests pass'


def spelltest(tests, verbose=False):
    "Run correction(wrong) on all (right, wrong) pairs; report results."
    import time
    start = time.perf_counter()
    good, unknown = 0, 0
    n = len(tests)
    for right, wrong in tests:
        w = correction(wrong)          # no prev: isolated-word evaluation
        good    += (w == right)
        if w != right:
            unknown += (right not in WORDS)
            if verbose:
                print('correction({}) => {} ({}); expected {} ({})'
                      .format(wrong, w, WORDS[w], right, WORDS[right]))
    dt = time.perf_counter() - start
    print('{:.0%} of {} correct ({:.0%} unknown) at {:.0f} words per second'
          .format(good / n, n, unknown / n, n / dt))


def Testset(lines):
    "Parse 'right: wrong1 wrong2' lines into [('right', 'wrong1'), ...] pairs."
    return [(right, wrong)
            for (right, wrongs) in (line.split(':') for line in lines)
            for wrong in wrongs.split()]


print(unit_tests())
spelltest(Testset(open('spell-testset1.txt')))   # Development set
spelltest(Testset(open('spell-testset2.txt')))   # Final test set
