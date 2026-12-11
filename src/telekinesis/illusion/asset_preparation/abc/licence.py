"""Decide per model whether its licence allows use, from a YAML policy.

A policy is an ordered list of rules over flattened metadata fields (see
``meta.flatten``). The first rule whose conditions all hold decides the
status. The evaluation is conservative:

* A model is ``allowed`` only by a rule that explicitly says so. The default
  status may not be ``allowed``.
* A rule that cannot be evaluated, because a field it uses is missing, empty
  or of an unexpected type, ends the evaluation with ``needs_review``. Later
  rules are not tried, so a later rule can never allow a model that an
  earlier, unevaluable rule might have excluded.
* An ``allowed`` model must have every attribution field filled; otherwise it
  is ``needs_review``.

Example policy::

    version: 1
    default: needs_review
    attribution_fields: [owner.name, createdBy.name, href]
    rules:
      - name: public_after_cutoff
        status: allowed
        require: [public]
        when:
          - {field: createdAt, op: date_gte, value: 2018-08-01}
          - {field: public, op: equals, value: true}
"""

import dataclasses
import datetime
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from telekinesis.illusion.asset_preparation.abc.meta import (
    is_filled,
    parse_timestamp,
)

ALLOWED = "allowed"
EXCLUDED = "excluded"
NEEDS_REVIEW = "needs_review"
STATUSES = (ALLOWED, EXCLUDED, NEEDS_REVIEW)
OPERATORS = ("equals", "in", "contains", "regex", "date_gte", "date_lt")
POLICY_VERSION = 1


@dataclasses.dataclass(frozen=True)
class Condition:
    """A test of one metadata field.

    Attributes:
        field: Dotted field name.
        op: One of ``OPERATORS``. ``equals`` and ``in`` compare values of the
            same type; ``contains`` tests list membership; ``regex`` fully
            matches a string; ``date_gte`` and ``date_lt`` compare
            timestamps.
        value: The value to compare with. For date operators a
            ``datetime.datetime`` with a time zone.
    """

    field: str
    op: str
    value: Any


@dataclasses.dataclass(frozen=True)
class Rule:
    """A named rule that sets a status when all its conditions hold.

    Attributes:
        name: Rule name, recorded with each decision.
        status: One of ``STATUSES``.
        require: Fields that must be filled, besides the condition fields.
        when: Conditions that must all hold. An empty list always holds.
    """

    name: str
    status: str
    require: tuple[str, ...]
    when: tuple[Condition, ...]


@dataclasses.dataclass(frozen=True)
class Policy:
    """A licence policy.

    Attributes:
        default: Status when no rule matches; never ``allowed``.
        attribution_fields: Fields copied as attribution, required for
            allowed models.
        rules: Rules in evaluation order.
    """

    default: str
    attribution_fields: tuple[str, ...]
    rules: tuple[Rule, ...]


@dataclasses.dataclass(frozen=True)
class LicenceDecision:
    """The licence status of a model and why.

    Attributes:
        status: One of ``STATUSES``.
        reason: Human-readable reason.
        rule: Name of the deciding rule, or ``None`` for the default.
        fields: Values of the fields the decision used.
    """

    status: str
    reason: str
    rule: str | None
    fields: dict[str, Any]


def load_policy(path: Path) -> Policy:
    """Load and validate a policy file.

    Args:
        path: The YAML policy file.

    Returns:
        The policy.

    Raises:
        ValueError: If the policy is invalid.
    """
    with path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file)
    return parse_policy(data)


def parse_policy(data: Any) -> Policy:
    """Validate a policy given as parsed YAML.

    Args:
        data: The parsed policy file.

    Returns:
        The policy.

    Raises:
        ValueError: If the policy is invalid.
    """
    if not isinstance(data, Mapping):
        raise ValueError("The policy must be a YAML mapping.")
    if data.get("version") != POLICY_VERSION:
        raise ValueError(f"version: must be {POLICY_VERSION}.")
    default = data.get("default", NEEDS_REVIEW)
    if default not in (EXCLUDED, NEEDS_REVIEW):
        raise ValueError("default: must be 'excluded' or 'needs_review'.")
    rules = []
    names = set()
    for number, rule in enumerate(data.get("rules") or (), start=1):
        parsed = _parse_rule(rule, number)
        if parsed.name in names:
            raise ValueError(f"Rule name '{parsed.name}' is used twice.")
        names.add(parsed.name)
        rules.append(parsed)
    return Policy(
        default=default,
        attribution_fields=_parse_names(
            data.get("attribution_fields") or (), "attribution_fields"
        ),
        rules=tuple(rules),
    )


def evaluate(policy: Policy, fields: Mapping[str, Any]) -> LicenceDecision:
    """Decide the licence status of one model.

    Args:
        policy: The policy.
        fields: The model's flattened metadata.

    Returns:
        The decision.
    """
    for rule in policy.rules:
        used = {}
        for name in (*rule.require, *(c.field for c in rule.when)):
            value = fields.get(name)
            if not is_filled(value):
                return LicenceDecision(
                    NEEDS_REVIEW,
                    f"rule '{rule.name}': field '{name}' is missing or empty",
                    rule.name,
                    used,
                )
            used[name] = value
        outcomes = [
            _test(condition, fields[condition.field]) for condition in rule.when
        ]
        for condition, outcome in zip(rule.when, outcomes):
            if outcome is None:
                return LicenceDecision(
                    NEEDS_REVIEW,
                    f"rule '{rule.name}': field '{condition.field}' has an "
                    f"ambiguous value for '{condition.op}'",
                    rule.name,
                    used,
                )
        if all(outcomes):
            return _finish(policy, rule, fields, used)
    return LicenceDecision(policy.default, "no rule matched", None, {})


def attribution(policy: Policy, fields: Mapping[str, Any]) -> dict[str, Any]:
    """Return the attribution fields of a model, ``None`` where missing."""
    return {name: fields.get(name) for name in policy.attribution_fields}


def _finish(
    policy: Policy,
    rule: Rule,
    fields: Mapping[str, Any],
    used: dict[str, Any],
) -> LicenceDecision:
    """Return a matched rule's decision, checking attribution if allowed."""
    if rule.status == ALLOWED:
        missing = [
            name
            for name in policy.attribution_fields
            if not is_filled(fields.get(name))
        ]
        if missing:
            return LicenceDecision(
                NEEDS_REVIEW,
                f"rule '{rule.name}' matched, but attribution field(s) "
                f"{', '.join(missing)} are missing",
                rule.name,
                used,
            )
    return LicenceDecision(
        rule.status, f"rule '{rule.name}' matched", rule.name, used
    )


def _test(condition: Condition, value: Any) -> bool | None:
    """Test a condition on a filled value; ``None`` means ambiguous."""
    expected = condition.value
    if condition.op == "equals":
        return _same(value, expected)
    if condition.op == "in":
        if isinstance(value, (list, dict)):
            return None
        return any(_same(value, option) for option in expected)
    if condition.op == "contains":
        if not isinstance(value, list):
            return None
        return any(_same(item, expected) for item in value)
    if condition.op == "regex":
        if not isinstance(value, str):
            return None
        return re.fullmatch(expected, value) is not None
    timestamp = parse_timestamp(value)
    if timestamp is None:
        return None
    if condition.op == "date_gte":
        return timestamp >= expected
    return timestamp < expected


def _same(value: Any, expected: Any) -> bool:
    """Compare values of the same type, so that ``True`` never equals ``1``."""
    return type(value) is type(expected) and value == expected


def _parse_rule(data: Any, number: int) -> Rule:
    if not isinstance(data, Mapping):
        raise ValueError(f"Rule {number}: must be a mapping.")
    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Rule {number}: 'name' must be a non-empty string.")
    status = data.get("status")
    if status not in STATUSES:
        raise ValueError(f"Rule '{name}': status must be one of {STATUSES}.")
    conditions = data.get("when") or ()
    if not isinstance(conditions, Sequence) or isinstance(conditions, str):
        raise ValueError(f"Rule '{name}': 'when' must be a list.")
    return Rule(
        name=name,
        status=status,
        require=_parse_names(
            data.get("require") or (), f"rule '{name}' require"
        ),
        when=tuple(_parse_condition(c, name) for c in conditions),
    )


def _parse_condition(data: Any, rule: str) -> Condition:
    if not isinstance(data, Mapping) or set(data) != {"field", "op", "value"}:
        raise ValueError(
            f"Rule '{rule}': each condition needs exactly field, op and value."
        )
    field, op, value = data["field"], data["op"], data["value"]
    if not isinstance(field, str) or not field:
        raise ValueError(f"Rule '{rule}': field must be a non-empty string.")
    if op not in OPERATORS:
        raise ValueError(f"Rule '{rule}': op must be one of {OPERATORS}.")
    if op == "in" and not isinstance(value, list):
        raise ValueError(f"Rule '{rule}': 'in' needs a list value.")
    if op == "regex":
        if not isinstance(value, str):
            raise ValueError(f"Rule '{rule}': 'regex' needs a string value.")
        re.compile(value)
    if op in ("date_gte", "date_lt"):
        value = _policy_timestamp(value, rule)
    return Condition(field=field, op=op, value=value)


def _policy_timestamp(value: Any, rule: str) -> datetime.datetime:
    """Return a policy date as a timestamp; a bare date means 00:00 UTC."""
    if isinstance(value, datetime.date) and not isinstance(
        value, datetime.datetime
    ):
        return datetime.datetime.combine(
            value, datetime.time(), tzinfo=datetime.timezone.utc
        )
    timestamp = parse_timestamp(value)
    if timestamp is None:
        raise ValueError(
            f"Rule '{rule}': date value {value!r} must be a date or a "
            "timestamp with a time zone."
        )
    return timestamp


def _parse_names(data: Any, where: str) -> tuple[str, ...]:
    if not isinstance(data, Sequence) or isinstance(data, str):
        raise ValueError(f"{where}: must be a list of field names.")
    if not all(isinstance(name, str) and name for name in data):
        raise ValueError(f"{where}: must be a list of field names.")
    return tuple(data)
