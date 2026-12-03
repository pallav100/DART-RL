from experiments._t.helpers import X
from laser import *
experiment = Experiment(name="t", base_model="a/b", stages=[], eval=EvalSpec(DatasetSpec("a/b","f")))
experiment.x = X
