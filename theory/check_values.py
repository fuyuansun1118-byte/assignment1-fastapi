"""Exact enumeration of every sentence in the Assignment 5 toy environment."""
from fractions import Fraction
from itertools import product
import json

VOCAB=('I','like','pizza')
GOAL=('I','like','pizza')


def value(prefix):
    prefix=tuple(prefix)
    assert len(prefix)<3
    completions=list(product(VOCAB,repeat=3-len(prefix)))
    rewards=[10 if prefix+c==GOAL else 0 for c in completions]
    return Fraction(sum(rewards),len(completions))


def verify():
    states={str(n):[list(x) for x in product(VOCAB,repeat=n)] for n in [1,2]}
    terminal=list(product(VOCAB,repeat=3))
    values={str(list(p)):str(value(p)) for p in [(),('I',),('I','like'),('I','pizza')]}
    assert [value(p) for p in [(),('I',),('I','like'),('I','pizza')]]==[Fraction(10,27),Fraction(10,9),Fraction(10,3),Fraction(0)]
    q_old=Fraction(1);alpha=Fraction(1,2);r=0;gamma=1
    next_q=[Fraction(1),Fraction(1,2),Fraction(2)]
    q_new=q_old+alpha*(r+gamma*max(next_q)-q_old)
    assert q_new==Fraction(3,2)
    return {'states':states,'terminal_count':len(terminal),
            'rewarding_terminal_count':sum(x==GOAL for x in terminal),
            'values':values,'Q_updated':str(q_new),'Q_updated_decimal':float(q_new)}

if __name__=='__main__':print(json.dumps(verify(),indent=2))
