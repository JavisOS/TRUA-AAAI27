"""Finite Horn closure for the explicit positive/negative ProofWriter format.

This verifier labels interventions only. It is never an input to the models.
"""

import json
import re
from collections import defaultdict


TOKEN = re.compile(r'\s*("(?:[^"\\]|\\.)*"|\(|\)|->)')
VARIABLES = {"someone", "something", "someoneelse", "somethingelse"}


def sexpr(text):
    tokens, end = [], 0
    while end < len(text):
        match = TOKEN.match(text, end)
        if match is None:
            if not text[end:].strip():
                break
            raise ValueError(f"Unsupported logical syntax: {text[end:]!r}")
        token = match.group(1)
        tokens.append(json.loads(token) if token.startswith('"') else token)
        end = match.end()
    stack, roots = [], []
    for token in tokens:
        if token == "(":
            node = []
            (stack[-1] if stack else roots).append(node)
            stack.append(node)
        elif token == ")":
            if not stack:
                raise ValueError("Unbalanced logical expression")
            stack.pop()
        else:
            if not stack:
                raise ValueError("Atom outside logical expression")
            stack[-1].append(token)
    if stack or len(roots) != 1:
        raise ValueError("Unbalanced logical expression")
    return roots[0]


def atom(value):
    if not isinstance(value, list) or len(value) != 4 or not all(isinstance(x, str) for x in value):
        raise ValueError(f"Unsupported atom: {value!r}")
    subject, predicate, object_, sign = value
    if sign not in {"+", "-", "~"}:
        raise ValueError(f"Unsupported polarity: {sign}")
    return subject, predicate, object_, "+" if sign == "+" else "-"


def parse_atom(text):
    return atom(sexpr(text))


def parse_rule(text):
    value = sexpr(text)
    if len(value) != 3 or value[1] != "->" or not value[0]:
        raise ValueError(f"Unsupported rule: {text}")
    body, head = tuple(atom(x) for x in value[0]), atom(value[2])
    bound = {x for literal in body for x in literal if x in VARIABLES}
    if any(x in VARIABLES and x not in bound for x in head):
        raise ValueError("Rule head has an unbound variable")
    return body, head


def opposite(literal):
    return (*literal[:3], "-" if literal[3] == "+" else "+")


def closure(facts, rules):
    known = set(facts)
    for _ in range(1000):
        index = defaultdict(list)
        for fact in sorted(known):
            index[(fact[1], fact[3])].append(fact)
        additions = set()
        for body, head in rules:
            bindings = [{}]
            for literal in body:
                next_bindings = []
                for binding in bindings:
                    for fact in index[(literal[1], literal[3])]:
                        candidate = dict(binding)
                        for term, actual in zip(literal[:3], fact[:3]):
                            if term in VARIABLES:
                                if term in candidate and candidate[term] != actual:
                                    break
                                candidate[term] = actual
                            elif term != actual:
                                break
                        else:
                            next_bindings.append(candidate)
                bindings = next_bindings
                if not bindings:
                    break
            for binding in bindings:
                additions.add(tuple(binding.get(term, term) for term in head))
        additions -= known
        if not additions:
            return known
        known |= additions
    raise ValueError("Closure did not converge")


def label(known, query):
    positive, negative = query in known, opposite(query) in known
    if positive and negative:
        raise ValueError("Query and its explicit negation are both derivable")
    return 1 if positive else (0 if negative else 2)


def has_conflict(known):
    return any(opposite(literal) in known for literal in known)


def theory(item, removed=()):
    removed = set(removed)
    facts = [parse_atom(value["representation"]) for key, value in item["triples"].items() if key not in removed]
    rules = [parse_rule(value["representation"]) for key, value in item["rules"].items() if key not in removed]
    return facts, rules
