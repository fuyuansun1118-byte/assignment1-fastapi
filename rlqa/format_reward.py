"""Text-only terminal rewards; no formatting is applied to model output."""
import re
import string
from collections import Counter

FORMAT_DESCRIPTION='One nonempty answer enclosed in a single pair of double quotation marks.'


def normalize(text):
    text=text.lower().translate(str.maketrans('','',string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',text).split())


def token_f1(prediction,reference):
    a=normalize(prediction).split();b=normalize(reference).split()
    if not a or not b:return float(a==b)
    overlap=sum((Counter(a)&Counter(b)).values())
    if not overlap:return 0.0
    precision=overlap/len(a);recall=overlap/len(b)
    return 2*precision*recall/(precision+recall)


def format_metrics(raw):
    # Validation ignores outer whitespace but never adds, removes or repairs quotes.
    text=raw.strip()
    starts=text.startswith('"');ends=text.endswith('"') and len(text)>1
    body=text[1:-1] if starts and ends else text
    nonempty=bool(re.search(r'[A-Za-z0-9]',body))
    valid=starts and ends and text.count('"')==2 and nonempty
    return {'starts_quote':starts,'ends_quote':ends,'format_valid':valid,
            'body':body if valid else text}


def terminal_reward(raw,reference=''):
    m=format_metrics(raw);text=raw.strip()
    # Partial rewards give exploratory rollouts a learning signal before full success.
    reward=2*float(m['starts_quote'])+2*float(m['ends_quote'])+4*float(m['format_valid'])
    reward+=0.5*float('"' in text)
    reward+=2.0*token_f1(m['body'],reference)
    if not re.search(r'[A-Za-z0-9]',text):reward-=8
    words=normalize(m['body']).split()
    if len(words)>=3:
        reward-=0.5*(1-len(set(words))/len(words))
    return reward
