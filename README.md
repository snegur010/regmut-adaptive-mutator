# regmut-adaptive-mutator
An adaptive mutation-operator scheduler for AFL++, implemented as a custom mutator. Instead of picking mutation operators from a fixed distribution, it learns online — with a logistic-regression model — which operator is most likely to discover new coverage, and it explicitly models operator interactions (how well an operator performs depending on the one applied just before it).

The scheduler is aimed at slow targets, where each execution is expensive and the value of a single run is high. In that regime it pays off to spend a little more effort choosing a good operator, so that each execution is as informative as possible.


# How it works

On every mutation the scheduler:

1) Computes five features for each of the eight operators from accumulated statistics.
2) Scores each operator with a logistic-regression logit z = w₀ + Σ wᵢxᵢ.
3) Turns the logits into a probability distribution via softmax(β·z) and samples an operator from it (exploitation vs. exploration is controlled by the temperature β).
4) Applies the operator to the input and returns the new test case to AFL++.
5) When AFL++ reports new coverage (via afl_custom_queue_new_entry), the result is attributed to the operator — and the operator pair — applied on the previous step, and the model is updated with one step of stochastic gradient descent.

# Operators

bitflip, byteflip, arith, interesting, delete, insert, overwrite, and crossover.
