# Assignment 5: Reinforcement Learning Theory

## Question 1

The vocabulary is {I, like, pizza}. Words may repeat, and an episode ends after
exactly three actions. Under the uniform random policy, every next word has
probability 1/3. Rewards occur only after the third word, and gamma = 1.

### 1. All one-word and two-word nonterminal states

One-word states (3):

- [I]
- [like]
- [pizza]

Two-word states (3² = 9):

- [I, I]
- [I, like]
- [I, pizza]
- [like, I]
- [like, like]
- [like, pizza]
- [pizza, I]
- [pizza, like]
- [pizza, pizza]

The empty state [] is the initial state, in addition to the states listed above.

### 2. Terminal states and nonzero rewards

There are **3³ = 27** possible full three-word sentences. Exactly **one**,
[I, like, pizza], earns +10. The other **26** earn 0.

These are ordered sequences, not combinations without repetition.

### 3. Values under the uniform random policy

With terminal-only rewards and gamma = 1:

V(s) = P(reaching [I, like, pizza] from s under the random policy) × 10.

**(a) s0 = []**

All three words must be selected correctly:

P(success | []) = (1/3) × (1/3) × (1/3) = 1/27.

**V([]) = 10/27 ≈ 0.370370.**

**(b) s1 = [I]**

Two correct words remain, like and then pizza:

P(success | [I]) = (1/3) × (1/3) = 1/9.

**V([I]) = 10/9 ≈ 1.111111.**

**(c) s2 = [I, like]**

Only the last word must be pizza:

P(success | [I, like]) = 1/3.

**V([I, like]) = 10/3 ≈ 3.333333.**

**(d) s3 = [I, pizza]**

The second word is already wrong, and the agent can only append words. It cannot
repair this prefix. No remaining third action can yield the goal sentence.

**P(success | [I, pizza]) = 0, so V([I, pizza]) = 0.**

Bellman checks: V([I]) = (0 + V([I, like]) + 0)/3 = 10/9;
V([]) = (V([I]) + 0 + 0)/3 = 10/27. Here nonterminal transitions have r=0.
On the third action the +10 reward is delivered on entering the successful
terminal state; after termination, future return is zero. The successful outcome's
payoff should not be confused with post-termination future value.

## Question 2

The off-policy Q-learning update is:

\[
Q(s,a)\leftarrow Q(s,a)+\alpha\left[r+\gamma\max_{a'}Q(s',a')-Q(s,a)\right].
\]

For s=[I], a=like, and s'=[I, like], the episode has **not** ended. Thus the
immediate reward is **r=0**, not +10. The next-state Q-values are 1.0, 0.5 and
2.0, so max Q(s',a') = 2.0.

Substitute alpha=0.5, gamma=1 and old Q([I],like)=1.0:

TD target = 0 + 1 × 2.0 = 2.0.

TD error = 2.0 - 1.0 = 1.0.

Q_new([I],like) = 1.0 + 0.5 × 1.0 = **1.5**.

The unchanged Q-values at state [I] remain Q([I],I)=1.0 and
Q([I],pizza)=0.5. This update bootstraps from the maximum next-action estimate;
it does not average the three next-state Q-values, even if behavior/exploration
is random. No +10 terminal reward is used at this intermediate transition.

---
Prepared with OpenAI Codex assistance. The accompanying notebook enumerates
all 27 outcomes and checks these values using exact fractions.
