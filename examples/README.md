# An offline two-hop question

Run the example from the repository root after installing the package and its base dependencies.

```sh
uv run --offline --no-sync python examples/offline.py
```

The question asks which city is home to the station designed by Mira Vale. Look for the station name in `planning_evidence`. The planner uses it to form the second subquery. In `top_five`, two passages connect Mira Vale to Saffron Station and Saffron Station to **Port Azure**. The reader abstains if either passage is missing.

The example supplies eight fictional triples and generates 4,992 unrelated weather bulletins in memory. With 5,000 passages, the normal fractional candidate budget allows five or more results. The example uses the package's graph builder, embedding index, seed construction, two PageRank solves, pooled restart, rank fusion and evaluation functions. A temporary graph export provides the index's provenance hash and is removed automatically.

All model inputs are local. Prewritten triples stand in for extraction, a binary word encoder supplies embeddings, and token overlap scores passages. Simple rules plan subqueries and read the answer. No network access, API keys, model weights or benchmark data are needed. The printed scores check this one synthetic example and carry no benchmark significance.

To explore how the answer depends on evidence, change the city in the second triple in [offline.py](offline.py) and run it again. The reference text and reference answer stay fixed in the evaluation block. The reader should report the new city while the evaluation flags disagreement with the original references.
