"""Tests of the ABC licence policy."""

import datetime

import pytest

from telekinesis.illusion.asset_preparation.abc import licence

_ATTRIBUTION = ["owner.name"]


def _policy(rules, default="needs_review", attribution=None):
    return licence.parse_policy(
        {
            "version": 1,
            "default": default,
            "attribution_fields": (
                _ATTRIBUTION if attribution is None else attribution
            ),
            "rules": rules,
        }
    )


_AFTER_CUTOFF = {
    "name": "public_after_cutoff",
    "status": "allowed",
    "when": [
        {
            "field": "createdAt",
            "op": "date_gte",
            "value": datetime.date(2018, 8, 1),
        },
        {"field": "public", "op": "equals", "value": True},
    ],
}


def _meta(**fields):
    base = {
        "createdAt": "2019-01-02T03:04:05.000+0000",
        "public": True,
        "owner.name": "Ada",
        "permissionSet": ["READ", "COPY"],
    }
    base.update(fields)
    return base


def test_matching_rule_allows():
    decision = licence.evaluate(_policy([_AFTER_CUTOFF]), _meta())
    assert decision.status == "allowed"
    assert decision.rule == "public_after_cutoff"
    assert decision.fields == {
        "createdAt": "2019-01-02T03:04:05.000+0000",
        "public": True,
    }


def test_no_rule_gives_default():
    decision = licence.evaluate(
        _policy([_AFTER_CUTOFF]), _meta(createdAt="2017-01-01T00:00:00+0000")
    )
    assert (decision.status, decision.rule) == ("needs_review", None)


def test_empty_policy_never_allows():
    assert licence.evaluate(_policy([]), _meta()).status == "needs_review"


@pytest.mark.parametrize(
    "fields",
    [
        {"createdAt": None},
        {"createdAt": ""},
        {"public": None},
    ],
)
def test_missing_field_needs_review(fields):
    decision = licence.evaluate(_policy([_AFTER_CUTOFF]), _meta(**fields))
    assert decision.status == "needs_review"
    assert "missing or empty" in decision.reason


def test_missing_field_in_rule_without_conditions():
    policy = _policy(
        [{"name": "r", "status": "allowed", "require": ["licence"]}]
    )
    assert licence.evaluate(policy, _meta()).status == "needs_review"


@pytest.mark.parametrize(
    "created_at",
    ["yesterday", "2019-01-02T03:04:05", 1546398245],
)
def test_ambiguous_date_needs_review(created_at):
    # No time zone, or not a timestamp at all.
    decision = licence.evaluate(
        _policy([_AFTER_CUTOFF]), _meta(createdAt=created_at)
    )
    assert decision.status == "needs_review"
    assert "ambiguous" in decision.reason


def test_unevaluable_rule_stops_before_later_allowing_rule():
    exclude_team = {
        "name": "exclude_enterprise",
        "status": "excluded",
        "when": [{"field": "isEnterpriseOwned", "op": "equals", "value": True}],
    }
    allow_all = {"name": "allow_all", "status": "allowed"}
    decision = licence.evaluate(_policy([exclude_team, allow_all]), _meta())
    assert decision.status == "needs_review"
    assert decision.rule == "exclude_enterprise"


def test_first_matching_rule_wins():
    exclude = {
        "name": "exclude_public",
        "status": "excluded",
        "when": [{"field": "public", "op": "equals", "value": True}],
    }
    decision = licence.evaluate(_policy([exclude, _AFTER_CUTOFF]), _meta())
    assert (decision.status, decision.rule) == ("excluded", "exclude_public")


def test_equals_does_not_confuse_bool_and_int():
    policy = _policy(
        [
            {
                "name": "r",
                "status": "allowed",
                "when": [{"field": "public", "op": "equals", "value": True}],
            }
        ]
    )
    assert licence.evaluate(policy, _meta(public=1)).status == "needs_review"


def test_contains_and_in_and_regex():
    policy = _policy(
        [
            {
                "name": "r",
                "status": "allowed",
                "when": [
                    {
                        "field": "permissionSet",
                        "op": "contains",
                        "value": "COPY",
                    },
                    {"field": "owner.name", "op": "in", "value": ["Ada", "Bo"]},
                    {"field": "owner.name", "op": "regex", "value": "A.a"},
                ],
            }
        ]
    )
    assert licence.evaluate(policy, _meta()).status == "allowed"
    assert (
        licence.evaluate(policy, _meta(permissionSet=["READ"])).status
        == "needs_review"
    )


def test_contains_on_non_list_is_ambiguous():
    policy = _policy(
        [
            {
                "name": "r",
                "status": "allowed",
                "when": [{"field": "public", "op": "contains", "value": "x"}],
            }
        ]
    )
    assert "ambiguous" in licence.evaluate(policy, _meta()).reason


def test_allowed_requires_attribution():
    decision = licence.evaluate(
        _policy([_AFTER_CUTOFF]), _meta(**{"owner.name": None})
    )
    assert decision.status == "needs_review"
    assert "attribution" in decision.reason


def test_date_lt_boundary():
    policy = _policy(
        [
            {
                "name": "old",
                "status": "excluded",
                "when": [
                    {
                        "field": "createdAt",
                        "op": "date_lt",
                        "value": datetime.date(2018, 8, 1),
                    }
                ],
            }
        ]
    )
    before = _meta(createdAt="2018-07-31T23:59:59.999+0000")
    on = _meta(createdAt="2018-08-01T00:00:00.000+0000")
    assert licence.evaluate(policy, before).status == "excluded"
    assert licence.evaluate(policy, on).status == "needs_review"


@pytest.mark.parametrize(
    "data",
    [
        {"version": 1, "default": "allowed"},
        {"version": 2},
        {"version": 1, "rules": [{"name": "r", "status": "maybe"}]},
        {
            "version": 1,
            "rules": [
                {
                    "name": "r",
                    "status": "allowed",
                    "when": [{"field": "x", "op": "gt", "value": 1}],
                }
            ],
        },
        {
            "version": 1,
            "rules": [
                {
                    "name": "r",
                    "status": "allowed",
                    "when": [
                        {
                            "field": "x",
                            "op": "date_gte",
                            "value": "2018-08-01T00:00:00",
                        }
                    ],
                }
            ],
        },
        {
            "version": 1,
            "rules": [
                {"name": "r", "status": "allowed"},
                {"name": "r", "status": "excluded"},
            ],
        },
    ],
)
def test_invalid_policies_are_rejected(data):
    with pytest.raises(ValueError):
        licence.parse_policy(data)


def test_shipped_policy_loads():
    from telekinesis.illusion.asset_preparation.abc.pipeline import (
        DEFAULT_POLICY,
    )

    policy = licence.load_policy(DEFAULT_POLICY)
    assert policy.default == "needs_review"
    # Licence verification is open: no rule may allow a model yet.
    assert all(rule.status != licence.ALLOWED for rule in policy.rules)
    education = licence.evaluate(
        policy, {"createdWithEducationPlan": True, "owner.type": 0}
    )
    company = licence.evaluate(
        policy, {"createdWithEducationPlan": False, "owner.type": 1}
    )
    user = licence.evaluate(
        policy, {"createdWithEducationPlan": False, "owner.type": 0}
    )
    assert (education.status, education.rule) == ("excluded", "education_plan")
    assert (company.status, company.rule) == ("needs_review", "company_owner")
    assert (user.status, user.rule) == ("needs_review", None)


def test_pipeline_config_process_statuses(tmp_path):
    from telekinesis.illusion.asset_preparation.abc.pipeline import (
        DEFAULT_CONFIG,
        PipelineConfig,
    )

    shipped = PipelineConfig.load(DEFAULT_CONFIG)
    assert shipped.process_statuses == ("allowed", "needs_review")

    path = tmp_path / "config.yaml"
    path.write_text("download: {workers: 2}\n", encoding="utf-8")
    assert PipelineConfig.load(path).process_statuses == ("allowed",)

    for statuses in ("[excluded]", "[]", "allowed"):
        path.write_text(
            f"licence: {{process_statuses: {statuses}}}\n", encoding="utf-8"
        )
        with pytest.raises(ValueError, match="process_statuses"):
            PipelineConfig.load(path)
