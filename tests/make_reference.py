"""
Writes tests/reference.json.gz from the current engine.

Run this only when a change in the engine's behaviour is intended; the
reference is what tests/test_engine.py checks the code against.

    python tests/make_reference.py
"""
import gzip
import json
import time

import engine_cases as cases

def main():
    t0 = time.time()
    one_ply = cases.make_agent(two_ply_search=False, value_scale=cases.CHOICE_VALUE_SCALE)
    two_ply = cases.make_agent(two_ply_search=True, value_scale=cases.CHOICE_VALUE_SCALE)
    reference = {
        "legal_moves": [cases.legal_move_case(g) for g in range(cases.N_GAMES)],
        "encodings": [cases.encoding_case(one_ply, g) for g in range(cases.ENCODING_GAMES)],
        "choices_one_ply": [cases.choice_case(one_ply, g) for g in range(cases.CHOICE_GAMES)],
        "choices_two_ply": [cases.choice_case(two_ply, g) for g in range(cases.CHOICE_GAMES)],
        "training_one_ply": cases.training_case(two_ply_search=False),
        "training_two_ply": cases.training_case(two_ply_search=True),
    }
    with gzip.open(cases.REFERENCE_FILE, "wt") as f:
        json.dump(reference, f)
    positions = sum(c["positions"] for c in reference["legal_moves"])
    print(f"wrote {cases.REFERENCE_FILE}: {positions} positions, {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
