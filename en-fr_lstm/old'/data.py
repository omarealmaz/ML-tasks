from datasets import load_dataset


ds = load_dataset("IWSLT/iwslt2017", "iwslt2017-en-fr", revision="refs/pr/11" , trust_remote_code=True)
train = [(x["translation"]["en"] , x["translation"]["fr"] ) for x in ds["train"]] # loads train data as pairs 
val = [(x["translation"]["en"] , x["translation"]["fr"] ) for x in ds["validation"]] # loads val data as pairs
print( len(train) , len(val)) ; print(train[10])


# tokenizer , data batching(preparing data for models adding padding, SOS , EOS)

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

PAD, UNK, START, END = "[PAD]", "[UNK]", "[START]", "[END]"   # ids 0,1,2,3

def train_bpe(texts, vocab_size=16000):
    tok = Tokenizer(models.BPE(unk_token=UNK))
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    tok.decoder = decoders.Metaspace()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size,
                                  special_tokens=[PAD, UNK, START, END])
    tok.train_from_iterator(texts, trainer)
    return tok

import numpy as np, tensorflow as tf

def encode(pairs, en_tok, fr_tok, max_len=40):
    en = [e.ids[:max_len] for e in en_tok.encode_batch([p[0] for p in pairs])]
    fr = [f.ids[:max_len-1] for f in fr_tok.encode_batch([p[1] for p in pairs])]
    S, E = fr_tok.token_to_id(START), fr_tok.token_to_id(END)
    pad = lambda seqs, n: np.array([s + [0]*(n-len(s)) for s in seqs], dtype="int32")
    enc_in  = pad(en, max_len)
    dec_in  = pad([[S]+f for f in fr], max_len)
    dec_out = pad([f+[E] for f in fr], max_len)
    return enc_in, dec_in, dec_out #returns data as tokenized, padded, shifted(dec_in) of length 40 

def make_ds(arrays, batch=128, shuffle=True):#Pairs the data into Keras’(inputs, targets) format
    ds = tf.data.Dataset.from_tensor_slices(((arrays[0], arrays[1]), arrays[2]))
    if shuffle: ds = ds.shuffle(50_000)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE) 
