"""Oracle case with the _sg2 safeguard: the A4(a) runs repeated with the closure as used in broadband, scored as in
score_controlled.oracle (rows <run>_sg2 of paper/scores/oracle.csv; the unsafeguarded rows keep the plain name).
    python scripts/paper/oracle_sg2.py RUN_sg2 [RUN_sg2 ...]
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from style import SC
import score_controlled as S

Q = S.oracle([(n, SC / "rom" / n / "oracle") for n in sys.argv[1:]], False)
print(Q[Q.run.isin(sys.argv[1:])][["run", "t_end", "horizon", "al_10", "al_50", "al_100", "pw_100", "crest_100"]].round(3).to_string())
