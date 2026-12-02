import argparse
import json
import numpy as np
import tensorflow as tf
from tokenizers import Tokenizer

import config as C
from model import build_models , build_attn_models
from data import load_pairs


class Translator:
    def __init__(self, run='main'):
        P = C.paths(run)
        hp = json.load(open(P['hparams']))
        self.attn = hp.get('attn', False)
        self.en_tok = Tokenizer.from_file(P['en_tok'])
        self.fr_tok = Tokenizer.from_file(P['fr_tok'])
        self.start = self.fr_tok.token_to_id(C.START)
        self.end = self.fr_tok.token_to_id(C.END)
        builder = build_attn_models if self.attn else build_models
        train_model, self.encoder, self.step = builder(
            self.en_tok.get_vocab_size(), self.fr_tok.get_vocab_size(),
            emb=hp['emb'], units=hp['units'], drop=0.0)
        train_model.load_weights(P['weights'])

    def _src(self, sentence):
        ids = self.en_tok.encode(sentence).ids[:C.MAX_LEN]
        return np.array([ids], dtype='int32')                  # (1, S)

    def _decode(self, ids):
        return self.fr_tok.decode([t for t in ids if t not in (self.start, self.end)])

    def _encode(self, sentence):
        outs = self.encoder(self._src(sentence), training=False)
        if self.attn:
            enc_out, h, c = outs                               # enc_out (1, S, U)
            return h, c, [enc_out]
        h, c = outs
        return h, c, []

    def _next(self, tok, h, c, extra):
        logits, h, c = self.step(
            [tf.constant([[tok]], dtype='int32'), h, c] + extra, training=False)
        return logits, h, c                                    # logits (1, 1, Vt)

    def greedy(self, sentence, max_len=50):
        h, c, extra = self._encode(sentence)
        tok, out = self.start, []
        for _ in range(max_len):
            logits, h, c = self._next(tok, h, c, extra)
            tok = int(np.argmax(logits[0, -1]))
            if tok == self.end:
                break
            out.append(tok)
        return self._decode(out)

    def beam(self, sentence, k=4, max_len=50, alpha=0.7):
        h, c, extra = self._encode(sentence)
        beams, done = [([self.start], 0.0, h, c)], []
        for _ in range(max_len):
            cands = []
            for toks, score, bh, bc in beams:
                logits, h2, c2 = self._next(toks[-1], bh, bc, extra)
                logp = tf.nn.log_softmax(logits[0, -1]).numpy()
                for i in np.argsort(logp)[-k:]:
                    cands.append((toks + [int(i)], score + float(logp[i]), h2, c2))
            cands.sort(key=lambda b: b[1], reverse=True)
            beams = []
            for b in cands[:k]:
                (done if b[0][-1] == self.end else beams).append(b)
            if not beams:
                break
        pool = done or beams
        best = max(pool, key=lambda b: b[1] / (len(b[0]) ** alpha))
        return self._decode(best[0])

SAMPLES = [
    'Hello, how are you?',
    'I love music.',
    'The weather is very nice today.',
    'Where is the nearest train station?',
    'We need to talk about the future of technology and how it changes our lives.',
]

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='main')
    ap.add_argument('--text', nargs='*', default=None)
    ap.add_argument('--from-train', type=int, default=0, help='also translate N training sentences')
    ap.add_argument('--k', type=int, default=4)
    args = ap.parse_args()

    tr = Translator(args.run)
    sentences = args.text or SAMPLES
    for s in sentences:
        print('EN    :', s)
        print('greedy:', tr.greedy(s))
        print('beam  :', tr.beam(s, k=args.k))
        print()
    if args.from_train:
        for en, fr in load_pairs('train', args.from_train):
            print('EN    :', en)
            print('truth :', fr)
            print('greedy:', tr.greedy(en))
            print()