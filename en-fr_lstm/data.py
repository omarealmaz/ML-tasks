import os
import numpy as np
import tensorflow as tf
from datasets import load_dataset
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
import config as C


def load_pairs(split, n=None):

    ds = load_dataset('IWSLT/iwslt2017', 'iwslt2017-en-fr', split=split,
                      revision='refs/pr/11', trust_remote_code=True)
    if n:
        ds = ds.shuffle(seed=C.SEED).select(range(min(n, len(ds))))
    return [(x['translation']['en'], x['translation']['fr']) for x in ds]


def train_bpe(texts, vocab_size=C.VOCAB_SIZE): #takes list of strings , output vocab size
    tok = Tokenizer(models.BPE(unk_token=C.UNK)) #init empty bpe model
    tok.pre_tokenizer = pre_tokenizers.Metaspace() #replace spaces with "_"
    tok.decoder = decoders.Metaspace()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, #bpe trainer object
                                  special_tokens=[C.PAD, C.UNK, C.START, C.END])  # ids 0,1,2,3
    tok.train_from_iterator(texts, trainer) #func: use this trainer object on the list "texts"
    return tok


def get_tokenizers(train_pairs, P, vocab_size=C.VOCAB_SIZE):
    # Tokenizers are trained on TRAIN text only, never on validation or test.
    if os.path.exists(P['en_tok']) and os.path.exists(P['fr_tok']):
        return Tokenizer.from_file(P['en_tok']), Tokenizer.from_file(P['fr_tok'])
    en = train_bpe([p[0] for p in train_pairs], vocab_size)
    fr = train_bpe([p[1] for p in train_pairs], vocab_size)
    en.save(P['en_tok'])
    fr.save(P['fr_tok'])
    return en, fr


def pad(seqs, n):
    out = np.zeros((len(seqs), n), dtype='int32')      # zeros = PAD id #creates a numpy 2D arrays initialized with padding
    for i, s in enumerate(seqs):
        out[i, :len(s)] = s
    return out                                          # shape (len(seqs), n)


def encode(pairs, en_tok, fr_tok, max_len=C.MAX_LEN): #gives each token its id , length filtering , add SOS/EOS/PAD
    en_ids = [e.ids for e in en_tok.encode_batch([p[0] for p in pairs])]
    fr_ids = [f.ids for f in fr_tok.encode_batch([p[1] for p in pairs])]
    S = fr_tok.token_to_id(C.START)
    E = fr_tok.token_to_id(C.END)
    kept = [(e, f) for e, f in zip(en_ids, fr_ids)
            if 0 < len(e) <= max_len and 0 < len(f) <= max_len - 1] # length filtering 
    print(f'kept {len(kept)} of {len(pairs)} pairs after length filter')
    en = [e for e, _ in kept]
    fr = [f for _, f in kept]
    enc_in = pad(en, max_len)                           # (N, T)  (no. * 40)
    dec_in = pad([[S] + f for f in fr], max_len)        # (N, T)  [START] + french
    dec_out = pad([f + [E] for f in fr], max_len)       # (N, T)  french + [END]
    return enc_in, dec_in, dec_out


def make_ds(arrays, batch=C.BATCH, shuffle=True): #[Bulk Matrices in RAM]->[Individual Row Stream]->[Shuffle Buffer]->[Mini-Batches]
    enc_in, dec_in, dec_out = arrays
    ds = tf.data.Dataset.from_tensor_slices(({'enc_in': enc_in, 'dec_in': dec_in}, dec_out))
    if shuffle:
        ds = ds.shuffle(50_000, seed=C.SEED)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)   # yields (B, T) tensors