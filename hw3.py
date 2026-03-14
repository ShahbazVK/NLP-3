import sys
from collections import Counter

import nltk
from nltk.corpus import brown
import numpy
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression

# Load the Brown corpus with Universal Dependencies tags
# proportion is a float
# Returns a tuple of lists (sents, tags)
def load_training_corpus(proportion=1.0):
    brown_sentences = brown.tagged_sents(tagset='universal')
    num_used = int(proportion * len(brown_sentences))

    corpus_sents, corpus_tags = [None] * num_used, [None] * num_used
    for i in range(num_used):
        corpus_sents[i], corpus_tags[i] = zip(*brown_sentences[i])
    return (corpus_sents, corpus_tags)


# Generate word n-gram features
# words is a list of strings
# i is an int
# Returns a list of strings
def get_ngram_features(words, i):
    n = len(words)
    prev1 = words[i - 1] if i - 1 >= 0 else '<s>'
    next1 = words[i + 1] if i + 1 < n else '</s>'
    prev2 = words[i - 2] if i - 2 >= 0 else '<s>'
    next2 = words[i + 2] if i + 2 < n else '</s>'
    return [
        'prevbigram-' + prev1,
        'nextbigram-' + next1,
        'prevskip-' + prev2,
        'nextskip-' + next2,
        'prevtrigram-' + prev1 + '-' + prev2,
        'nexttrigram-' + next1 + '-' + next2,
        'centertrigram-' + prev1 + '-' + next1,
    ]


# Generate word-based features
# word is a string
# returns a list of strings
def get_word_features(word):
    features = ['word-' + word]
    if word and word[0].isupper():
        features.append('capital')
    if word and word.isalpha() and word.isupper():
        features.append('allcaps')
    # wordshape: lowercase->x, uppercase->X, digit->d
    shape = []
    for c in word:
        if c.islower():
            shape.append('x')
        elif c.isupper():
            shape.append('X')
        elif c.isdigit():
            shape.append('d')
        else:
            shape.append(c)
    wordshape = ''.join(shape)
    features.append('wordshape-' + wordshape)
    # short-wordshape: collapse consecutive same type
    short = []
    for c in word:
        if c.islower():
            short.append('x')
        elif c.isupper():
            short.append('X')
        elif c.isdigit():
            short.append('d')
        else:
            short.append(c)
    prev = None
    short_shape = []
    for s in short:
        if s != prev:
            short_shape.append(s)
            prev = s
    features.append('short-wordshape-' + ''.join(short_shape))
    if any(c.isdigit() for c in word):
        features.append('number')
    if '-' in word:
        features.append('hyphen')
    for j in range(1, 5):
        if len(word) >= j:
            features.append('prefix' + str(j) + '-' + word[:j])
            features.append('suffix' + str(j) + '-' + word[-j:])
    return features


# Wrapper function for get_ngram_features and get_word_features
# words is a list of strings
# i is an int
# prevtag is a string
# Returns a list of strings
def get_features(words, i, prevtag):
    ngram = get_ngram_features(words, i)
    word_feat = get_word_features(words[i])
    combined = ngram + word_feat
    combined.append('tagbigram-' + prevtag)
    result = []
    for f in combined:
        if f.startswith('wordshape-') or f.startswith('short-wordshape-'):
            result.append(f)
        else:
            result.append(f.lower())
    return result


# Remove features that occur fewer than a given threshold number of time
# corpus_features is a list of lists, where each sublist corresponds to a sentence and has elements that are lists of strings (feature names)
# threshold is an int
# Returns a tuple (corpus_features, common_features)
def remove_rare_features(corpus_features, threshold=5):
    count = Counter()
    for sent_feats in corpus_features:
        for word_feats in sent_feats:
            for f in word_feats:
                count[f] += 1
    common_features = {f for f, c in count.items() if c >= threshold}
    new_corpus_features = []
    for sent_feats in corpus_features:
        new_sent = [[f for f in word_feats if f in common_features] for word_feats in sent_feats]
        new_corpus_features.append(new_sent)
    return (new_corpus_features, common_features)


# Build feature and tag dictionaries
# common_features is a set of strings
# corpus_tags is a list of lists of strings (tags)
# Returns a tuple (feature_dict, tag_dict)
def get_feature_and_label_dictionaries(common_features, corpus_tags):
    feature_dict = {f: idx for idx, f in enumerate(sorted(common_features))}
    all_tags = set()
    for sent_tags in corpus_tags:
        for t in sent_tags:
            all_tags.add(t)
    tag_dict = {t: idx for idx, t in enumerate(sorted(all_tags))}
    return (feature_dict, tag_dict)

# Build the label vector Y
# corpus_tags is a list of lists of strings (tags)
# tag_dict is a dictionary {string: int}
# Returns a Numpy array
def build_Y(corpus_tags, tag_dict):
    flat = []
    for sent_tags in corpus_tags:
        for t in sent_tags:
            flat.append(tag_dict[t])
    return numpy.array(flat)

# Build a sparse input matrix X
# corpus_features is a list of lists, where each sublist corresponds to a sentence and has elements that are lists of strings (feature names)
# feature_dict is a dictionary {string: int}
# Returns a Scipy.sparse csr_matrix
def build_X(corpus_features, feature_dict):
    rows = []
    cols = []
    row_idx = 0
    for sent_feats in corpus_features:
        for word_feats in sent_feats:
            for f in word_feats:
                if f in feature_dict:
                    rows.append(row_idx)
                    cols.append(feature_dict[f])
            row_idx += 1
    values = [1] * len(rows)
    num_rows = row_idx
    num_cols = len(feature_dict)
    return csr_matrix((values, (rows, cols)), shape=(num_rows, num_cols))


# Train an MEMM tagger on the Brown corpus
# proportion is a float
# Returns a tuple (model, feature_dict, tag_dict)
def train(proportion=1.0):
    corpus_sents, corpus_tags = load_training_corpus(proportion)
    corpus_features = []
    for sent, tags in zip(corpus_sents, corpus_tags):
        words = list(sent)
        tag_list = list(tags)
        sent_feats = []
        for i in range(len(words)):
            prevtag = tag_list[i - 1] if i > 0 else '<S>'
            sent_feats.append(get_features(words, i, prevtag))
        corpus_features.append(sent_feats)
    corpus_features, common_features = remove_rare_features(corpus_features, threshold=5)
    feature_dict, tag_dict = get_feature_and_label_dictionaries(common_features, corpus_tags)
    X = build_X(corpus_features, feature_dict)
    Y = build_Y(corpus_tags, tag_dict)
    model = LogisticRegression(class_weight='balanced', solver='saga')
    model.fit(X, Y)
    return (model, feature_dict, tag_dict)



# Load the test set
# corpus_path is a string
# Returns a list of lists of strings (words)
def load_test_corpus(corpus_path):
    with open(corpus_path) as inf:
        lines = [line.strip().split() for line in inf]
    return [line for line in lines if len(line) > 0]


# Predict tags for a test sentence
# test_sent is a list containing a single list of strings
# model is a trained LogisticRegression
# feature_dict is a dictionary {string: int}
# reverse_tag_dict is a dictionary {int: string}
# Returns a tuple (Y_start, Y_pred)
def get_predictions(test_sent, model, feature_dict, reverse_tag_dict):
    words = test_sent[0]
    n = len(words)
    T = len(reverse_tag_dict)
    Y_pred = numpy.empty((n - 1, T, T))
    for i in range(1, n):
        features = [get_features(words, i, reverse_tag_dict[t_prime]) for t_prime in range(T)]
        batch_corpus = [features]
        X = build_X(batch_corpus, feature_dict)
        proba = model.predict_proba(X)
        Y_pred[i - 1, :, :] = numpy.log(proba + 1e-15)
    start_features = get_features(words, 0, '<S>')
    start_batch = [[start_features]]
    X_start = build_X(start_batch, feature_dict)
    Y_start = numpy.log(model.predict_proba(X_start) + 1e-15)
    return (Y_start, Y_pred)


# Perform Viterbi decoding using predicted log probabilities
# Y_start is a Numpy array of size (1, T)
# Y_pred is a Numpy array of size (n-1, T, T)
# Returns a list of strings (tags)
def viterbi(Y_start, Y_pred):
    n = Y_pred.shape[0] + 1
    T = Y_pred.shape[1]
    V = numpy.empty((n, T))
    BP = numpy.empty((n, T), dtype=numpy.intp)
    if Y_start.ndim == 1:
        V[0, :] = Y_start
    else:
        V[0, :] = Y_start[0, :]
    for i in range(1, n):
        for t in range(T):
            scores = V[i - 1, :] + Y_pred[i - 1, :, t]
            BP[i, t] = numpy.argmax(scores)
            V[i, t] = scores[BP[i, t]]
    path = []
    last = int(numpy.argmax(V[n - 1, :]))
    path.append(last)
    for i in range(n - 2, -1, -1):
        last = int(BP[i + 1, last])
        path.append(last)
    path.reverse()
    return path


# Predict tags for a test corpus using a trained model
# corpus_path is a string
# model is a trained LogisticRegression
# feature_dict is a dictionary {string: int}
# tag_dict is a dictionary {string: int}
# Returns a list of lists of strings (tags)
def predict(corpus_path, model, feature_dict, tag_dict):
    test_sents = load_test_corpus(corpus_path)
    reverse_tag_dict = {idx: tag for tag, idx in tag_dict.items()}
    results = []
    for sent in test_sents:
        Y_start, Y_pred = get_predictions([sent], model, feature_dict, reverse_tag_dict)
        path_indices = viterbi(Y_start, Y_pred)
        results.append([reverse_tag_dict[idx] for idx in path_indices])
    return results


def main(args):
    model, feature_dict, tag_dict = train(0.25)

    predictions = predict('test.txt', model, feature_dict, tag_dict)
    for test_sent in predictions:
        print(test_sent)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
