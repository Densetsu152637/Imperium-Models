"""Characterisation of the task generators: a fingerprint of every generated task, so a refactor
of how the generator code is organised cannot change what any seed produces."""

import hashlib

from consul.tasks import KINDS, dumps, make_task


def fingerprint() -> str:
    digest = hashlib.sha256()
    for held in (False, True):
        for seed in range(400):
            for kind in (None, *KINDS):
                for clean in (None, True, False):
                    task = make_task(seed, kind, clean, held)
                    digest.update(dumps(task).encode("utf-8"))
    return digest.hexdigest()


def test_generated_tasks_are_unchanged():
    assert fingerprint() == GOLDEN


GOLDEN = "9c57f83572391d42f8aaab95657c1939099681c7eda482d9b8c5d0200bb8e91b"
