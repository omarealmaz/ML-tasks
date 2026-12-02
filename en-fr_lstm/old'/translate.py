import numpy as np
import tensorflow as tf

# translation of actual unseen english sentences

def greedy(sentence, max_len=50):
    src = np.array([en_tok.encode(sentence).ids[:40]]) #tokenize english text and truncate to 40 tokens
    h, c = encoder_model(src, training=False) #pass the tokenized through encoder model once 
    tok, out = START_ID, [] #start decoding , empty output list
    for _ in range(max_len): 
        logits, h, c = step_model([np.array([[tok]]), h, c], training=False) #passes the starting char , h , c from encoder through decoder model putting all scores in "logits" 
       
        tok = int(np.argmax(logits[0, -1])) #
        if tok == END_ID: break
        out.append(tok)
    return fr_tok.decode(out)


def beam_search(sentence, k=4, max_len=50, alpha=0.7):
    src = np.array([en_tok.encode(sentence).ids[:40]])
    h, c = encoder_model(src, training=False)
    beams, done = [([START_ID], 0.0, h, c)], []
    for _ in range(max_len):
        cands = []
        for toks, score, h, c in beams:
            logits, h2, c2 = step_model([np.array([[toks[-1]]]), h, c], training=False)
            logp = tf.nn.log_softmax(logits[0, -1]).numpy()
            for i in np.argsort(logp)[-k:]:
                cands.append((toks + [int(i)], score + logp[i], h2, c2))
        cands.sort(key=lambda b: b[1], reverse=True)
        beams = []
        for b in cands[:k]:
            (done if b[0][-1] == END_ID else beams).append(b)
        if not beams: break
    done = done or beams
    best = max(done, key=lambda b: b[1] / (len(b[0]) ** alpha))   # length normalization
    return fr_tok.decode([t for t in best[0] if t not in (START_ID, END_ID)])