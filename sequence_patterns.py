import random
import torch

# Vocabulary size (numbers 0-9 for now)
VOCAB_SIZE = 10


def alternating():
    a = random.randint(0, 9)
    b = random.randint(0, 9)
    seq = [a, b, a, b]
    target = a
    return seq, target


def incrementing():
    start = random.randint(0, 5)
    seq = [start, start+1, start+2]
    target = start+3
    return seq, target


def even_numbers():
    start = random.randint(0, 4) * 2
    seq = [start, start+2, start+4]
    target = start+6
    return seq, target


def odd_numbers():
    start = random.randint(0, 4) * 2 + 1
    seq = [start, start+2, start+4]
    target = start+6
    return seq, target


def fibonacci():
    a = random.randint(0, 4)
    b = random.randint(0, 4)

    seq = [a, b, a+b]
    target = b + (a+b)

    return seq, target


PATTERNS = [
    alternating,
    incrementing,
    even_numbers,
    odd_numbers,
    fibonacci
]


def generate_pattern():
    pattern = random.choice(PATTERNS)
    return pattern()


def to_tensor(seq, target):
    x = torch.tensor(seq, dtype=torch.float32)
    y = torch.tensor(target, dtype=torch.long)

    return x, y