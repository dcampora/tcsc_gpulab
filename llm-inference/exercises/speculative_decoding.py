"""Exercise 5: verify draft tokens in multi-token target calls."""

from dataclasses import dataclass

import torch

from exercises import todo
from exercises.kv_cache import KVCache, cached_forward
from llm_lab.engine import check_length


def prompt_lookup(history, limit, max_ngram=4):
    if limit == 0:
        return []
    for size in range(min(max_ngram, len(history) - 1), 0, -1):
        suffix = history[-size:]
        for start in range(len(history) - size - 1, -1, -1):
            end = start + size
            if history[start:end] == suffix:
                return history[end:min(end + limit, len(history))]
    return []


@dataclass
class SpecStats:
    proposed: int = 0
    accepted: int = 0
    verify_calls: int = 0


def verify_greedy(proposed, target_ids):
    # 1. Check the draft against the target from left to right.
    for index, (guess, target) in enumerate(zip(proposed, target_ids)):
        if guess != target:
            # TODO 5a: Take the target's choices through index, including its correction.
            emitted = todo("TODO 5a: Select the matching prefix and the correction.")
            return emitted, index

    # 2. All guesses match. The target's last prediction is the bonus token.
    return target_ids, len(proposed)


@torch.inference_mode()
def speculative(engine, prompt, steps, emit, *, lookahead=4, draft=prompt_lookup):
    check_length(prompt, steps)
    cache = KVCache(engine, slots=1)
    stats = SpecStats()

    # 1. Prefill writes the prompt into the cache and predicts the first token.
    logits = cached_forward(engine, cache, [prompt], [0], [0])
    first = logits.argmax(-1).item()
    emit(first)
    history = [*prompt, first]
    cursor, remaining = len(prompt), steps - 1

    while remaining:
        # 2. Leave room for the target's correction or bonus token.
        proposed = draft(history, min(lookahead, remaining - 1))

        # 3. Process the last emitted token and all guesses in one target call.
        # The model predicts the token after each input, so we get one extra prediction.
        block = [history[-1], *proposed]
        logits = cached_forward(engine, cache, [block], [0], [cursor], all_logits=True)
        target_ids = logits[0].argmax(-1).tolist()
        emitted, accepted = verify_greedy(proposed, target_ids)

        # 4. Keep the cache positions for the pending token and accepted guesses.
        # TODO 5b: Advance the cursor by their count. The final emitted token
        # remains pending and will be processed on the next round.
        cursor += todo("TODO 5b: Count the cache entries that remain valid.")
        remaining -= len(emitted)
        history.extend(emitted)
        stats.proposed += len(proposed)
        stats.accepted += accepted
        stats.verify_calls += 1
        for token in emitted:
            emit(token)

    return stats
