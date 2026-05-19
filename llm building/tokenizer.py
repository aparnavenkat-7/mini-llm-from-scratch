# simple BPE tokenizer - built from scratch
# took me a while to understand this lol but basically we merge frequent pairs

import re
from collections import defaultdict, Counter

class BPETokenizer:
    def __init__(self, vocab_size=1000):
        self.vocab_size = vocab_size
        self.merges = {}
        self.vocab = {}

    def get_word_freqs(self, text):
        # split text into words and count frequency
        words = re.findall(r'\w+', text.lower())
        freq = Counter(words)
        # represent each word as tuple of chars + end-of-word marker
        word_freqs = {}
        for word, count in freq.items():
            chars = tuple(list(word) + ['</w>'])
            word_freqs[chars] = count
        return word_freqs

    def get_pair_counts(self, word_freqs):
        pair_counts = defaultdict(int)
        for word, freq in word_freqs.items():
            for i in range(len(word) - 1):
                pair_counts[(word[i], word[i+1])] += freq
        return pair_counts

    def merge_pair(self, pair, word_freqs):
        new_word_freqs = {}
        merged = ''.join(pair)
        for word, freq in word_freqs.items():
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i+1]) == pair:
                    new_word.append(merged)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_word_freqs[tuple(new_word)] = freq
        return new_word_freqs

    def train(self, text):
        print("training tokenizer...")
        word_freqs = self.get_word_freqs(text)

        # start vocab with all unique chars
        all_chars = set()
        for word in word_freqs:
            for ch in word:
                all_chars.add(ch)
        self.vocab = {ch: i for i, ch in enumerate(sorted(all_chars))}

        # keep merging until we hit vocab size
        num_merges = self.vocab_size - len(self.vocab)
        for i in range(num_merges):
            pair_counts = self.get_pair_counts(word_freqs)
            if not pair_counts:
                break
            best_pair = max(pair_counts, key=pair_counts.get)
            word_freqs = self.merge_pair(best_pair, word_freqs)
            merged_token = ''.join(best_pair)
            self.merges[best_pair] = merged_token
            self.vocab[merged_token] = len(self.vocab)

        print(f"done! vocab size: {len(self.vocab)}")

    def encode(self, text):
        words = re.findall(r'\w+', text.lower())
        token_ids = []
        for word in words:
            chars = list(word) + ['</w>']
            # apply merges in order
            for pair, merged in self.merges.items():
                i = 0
                new_chars = []
                while i < len(chars):
                    if i < len(chars) - 1 and (chars[i], chars[i+1]) == pair:
                        new_chars.append(merged)
                        i += 2
                    else:
                        new_chars.append(chars[i])
                        i += 1
                chars = new_chars
            for ch in chars:
                if ch in self.vocab:
                    token_ids.append(self.vocab[ch])
        return token_ids

    def decode(self, token_ids):
        reverse_vocab = {v: k for k, v in self.vocab.items()}
        tokens = [reverse_vocab.get(tid, '?') for tid in token_ids]
        text = ''.join(tokens).replace('</w>', ' ')
        return text.strip()
