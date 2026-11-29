## Reranker canary: candidate vs released 0.5.22

Four rounds in ABBA order (released, candidate, candidate, released), 1 JVM(s) a round, each round's value the median over its JVMs; `warmups=3 pairIterations=30 batchIterations=10 generationTokens=24`. Rule: a regression passes up to max(2%, 2 x noise); noise above 5% is INCONCLUSIVE and fails. A tripwire on this runner, not a measurement.

| metric | R1 released | R2 candidate | R3 candidate | R4 released | candidate/released | noise | bound | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| coldLoadMillis | 809.15 | 919.88 | 852.81 | 538.25 | 1.316 | 40.21% | 80.42% | **INCONCLUSIVE** |
| pairP50Millis | 380.03 | 353.30 | 397.41 | 265.22 | 1.163 | 35.58% | 71.17% | **INCONCLUSIVE** |
| batchP50Millis | 2335.08 | 1409.75 | 1757.17 | 1607.04 | 0.803 | 36.94% | 73.87% | **INCONCLUSIVE** |

Reranker scores: R1 1 distinct · R2 1 distinct · R3 1 distinct · R4 1 distinct

Greedy tokens: R1 1 distinct · R2 1 distinct · R3 1 distinct · R4 1 distinct

### Failed
- coldLoadMillis: INCONCLUSIVE - regression +31.56% against a bound of 80.42%, noise 40.21% (above the 5% limit: this run measured nothing)
- pairP50Millis: INCONCLUSIVE - regression +16.34% against a bound of 71.17%, noise 35.58% (above the 5% limit: this run measured nothing)
- batchP50Millis: INCONCLUSIVE - regression -19.66% against a bound of 73.87%, noise 36.94% (above the 5% limit: this run measured nothing)
