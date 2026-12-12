"""Streamlit renderers for the recruitment workspace's structured views."""

import streamlit as st

from ui.presentation import (
    GROUP_COLORS,
    assessment_components,
    format_number,
    group_label,
    markdown,
    plain,
    requirements_plan,
    source_details,
    status_label,
)


def requirements_section(title, payload, *, pending=False, details=()):
    st.subheader(title)
    plan = requirements_plan(payload)
    if plan is None:
        st.caption("No requirements are available in this session.")
        return
    if role := plain(payload.get("role")):
        st.markdown(f"**Role** · {markdown(role)}")
    if pending and payload.get("original_text"):
        st.text(plain(payload["original_text"], 1000))
    for priority, label in (("mandatory", "Mandatory"), ("optional", "Optional")):
        criteria = [item for item in plan.criteria if item.priority == priority]
        if not criteria:
            continue
        st.markdown(f"**{label}**")
        for item in criteria:
            threshold = f" · Minimum {item.minimum_months} months" if item.minimum_months is not None else ""
            st.markdown(f"- {markdown(item.label)}{threshold}")
    by_id = {row.get("identifier"): row for row in details}
    for item in plan.unresolved_requirements:
        detail = by_id.get(item.identifier, {})
        st.markdown(f"**{markdown(item.label)}** · Clarification needed")
        if detail.get("explanation"):
            st.caption(markdown(detail["explanation"]))
        for interpretation in detail.get("interpretations", ()):
            st.markdown(f"- {markdown(interpretation)}")


def group_badge(group):
    st.badge(group_label(group), color=GROUP_COLORS.get(group, "gray"))


def candidate_header(row, *, compact=False):
    title = markdown(row.get("candidate_name") or "Candidate", 120)
    score = format_number(row.get("match_score"))
    alignment = score if score == "Unavailable" else f"{score} / 100"
    if compact:
        st.markdown(f"**{title}** · **Alignment** · {alignment}")
    else:
        st.subheader(title)
        st.markdown(f"**Alignment** · {alignment}")
    parts = []
    for key, label in (("rank", "Displayed rank"), ("group_rank", "Group rank")):
        if type(row.get(key)) is int:
            parts.append(f"{label} {row[key]}")
    with st.container(horizontal=True, vertical_alignment="center"):
        group_badge(row.get("group"))
        if parts:
            st.caption(" · ".join(parts))


def _summary(label, values):
    if values:
        st.caption(f"{label} · {markdown(', '.join(str(value) for value in values), 350)}")


def _review_gaps(row):
    review = row.get("evidence_review") or {}
    return list(dict.fromkeys([*(review.get("missing_evidence") or ()), *(review.get("recorded_failures") or ()),
                              *(review.get("requires_verification") or ())]))


def candidate_summary(row):
    candidate_header(row, compact=True)
    parts = []
    if skills := row.get("matched_skills"):
        parts.append(f"**Skill evidence** · {markdown(', '.join(skills), 350)}")
    if gaps := _review_gaps(row):
        parts.append(f"**Evidence to review** · {markdown(', '.join(gaps), 350)}")
    if parts:
        st.markdown("  \n".join(parts))


def _component_values(score, weight, contribution):
    score_text = "Unavailable" if score is None else f"{format_number(score)} / 100"
    weight_text = "Unavailable" if weight is None else f"{format_number(weight, scale=100)}%"
    points = "Unavailable" if contribution is None else f"{format_number(contribution, digits=2)} points"
    return f"Score {score_text}  \nEffective weight {weight_text}  \nContribution {points}"


def components(row):
    st.markdown("#### Score breakdown")
    if not row.get("score_assessment"):
        st.caption("Component scores and weights are unavailable.")
        return
    for label, score, weight, contribution in assessment_components(row):
        if score is None and not weight and not contribution:
            st.caption(f"{label} · Unavailable or inapplicable")
            continue
        with st.container(gap="xsmall"):
            st.markdown(f"**{label}** · Score {format_number(score)} / 100" if score is not None else f"**{label}** · Score unavailable")
            weight_text = "Unavailable" if weight is None else f"{format_number(weight, scale=100)}%"
            points = "Unavailable" if contribution is None else f"{format_number(contribution, digits=2)} points"
            st.caption(f"Effective weight {weight_text} · Contribution {points}")


def compare_components(left, right, *, stacked):
    with st.expander("Compare score components and contributions"):
        for first, second in zip(assessment_components(left), assessment_components(right), strict=True):
            st.markdown(f"**{first[0]}**")
            panels = [st.container(gap="xsmall") for _ in range(2)] if stacked else st.columns(2, wrap=True)
            for panel, label, (_, score, weight, contribution) in zip(
                panels, ("First candidate", "Second candidate"), (first, second), strict=True
            ):
                with panel:
                    st.caption(label)
                    st.markdown(_component_values(score, weight, contribution))


def _citation(row, source, evidence_type=""):
    ref = source_details(row, source)
    if ref is None:
        return
    with st.container(gap="xsmall"):
        if ref["excerpt"]:
            st.text(ref["excerpt"], width="stretch", wrap=True)
        label = " · ".join(part for part in (ref["label"], ref["section"], evidence_type) if part)
        st.caption(f"Source · {markdown(label, 260)}")
        if ref["chunk"] or ref["span"]:
            with st.expander("Technical source details"):
                if ref["chunk"]:
                    st.text(f"Chunk ID {ref['chunk']}", width="stretch", wrap=True)
                if ref["span"]:
                    st.caption(f"Characters {ref['span'][0]}–{ref['span'][1]}")


def _observations(row, observations):
    for item in observations:
        labels = [status_label(item["status"]) if item.get("status") else None, item.get("category"),
                  item.get("strength"), item.get("precision")]
        text = " · ".join(plain(label).replace("_", " ").capitalize() for label in labels if label)
        _citation(row, item.get("source") or {}, text)
        if skill_source := item.get("skill_source"):
            _citation(row, skill_source, "Linked skill evidence")


def _duration(row, duration):
    if not duration:
        return
    values = [f"{label} {duration[key]} months"
              for key, label in (("reported_months", "Reported"), ("dated_months", "Dated coverage"),
                                 ("possible_upper_bound_months", "Possible upper bound"))
              if type(duration.get(key)) is int]
    st.caption(f"Duration evidence · {status_label(duration.get('status'))}")
    if values:
        st.caption(" · ".join(values))
    _observations(row, duration.get("observations", ()))
    for text in duration.get("limitations", ()):
        st.caption(markdown(text))


def candidate_detail(row, *, compact=False, show_components=True):
    candidate_header(row, compact=compact)
    if not compact:
        st.caption("Alignment summarizes the recorded evidence for this job. A human reviewer makes hiring decisions.")
    review = row.get("evidence_review") or {}
    if review.get("status"):
        st.caption(markdown(review["status"]))
    _summary("Evidence to review", _review_gaps(row))
    if show_components:
        components(row)
    st.markdown("#### Criterion assessments")
    assessment = row.get("score_assessment") or {}
    evidence = row.get("candidate_evidence") or {}
    evidence_by_id = {record.get("requirement_id"): record for record in evidence.get("requirements", ())}
    for priority, group in (("mandatory", "Mandatory"), ("optional", "Optional")):
        entries = assessment.get(priority) or ()
        if not entries:
            st.caption(f"{group} criterion assessments are unavailable.")
        for item in entries:
            criterion = item["criterion"]
            title = f"{group} · {markdown(criterion.get('label'))} · {status_label(item.get('status'))}"
            with st.expander(title):
                if criterion.get("scope"):
                    st.caption(f"Scope · {markdown(criterion['scope'])}")
                if criterion.get("minimum_months") is not None:
                    st.caption(f"Minimum {criterion['minimum_months']} months")
                if item.get("supported_months") is not None:
                    st.caption(f"Supported duration {item['supported_months']} months")
                for identifier, status in item.get("options", ()):
                    st.caption(f"{markdown(identifier)} · {status_label(status)}")
                if criterion.get("assessment_limitation"):
                    st.caption(markdown(criterion["assessment_limitation"]))
                records = [evidence_by_id[key] for key in criterion.get("evidence_ids", ()) if key in evidence_by_id]
                if not records and criterion.get("kind") != "overall_experience":
                    st.caption("Source-linked evidence is unavailable.")
                for record in records:
                    _observations(row, record.get("observations", ()))
                    _duration(row, record.get("duration"))
                    for limitation in record.get("limitations", ()):
                        st.caption(markdown(limitation))
                if criterion.get("kind") == "overall_experience":
                    _duration(row, evidence.get("overall_experience"))
    with st.expander("Overall experience and evidence limitations"):
        if not evidence.get("overall_experience"):
            st.caption("Overall duration evidence is unavailable.")
        _duration(row, evidence.get("overall_experience"))
        for limitation in evidence.get("limitations", ()):
            st.caption(markdown(limitation))


def interview_plan(row, plan):
    st.subheader("Interview plan")
    st.markdown(f"**Generated {plan['actual_count']} of {plan['target_count']} questions**")
    _summary("Focus", plan.get("topics") or ())
    labels = plan.get("criterion_labels", {})
    _summary("Mandatory criteria covered", [labels.get(key, key) for key in plan.get("covered_mandatory", ())] or ["None"])
    _summary("Mandatory criteria uncovered", [labels.get(key, key) for key in plan.get("uncovered_mandatory", ())] or ["None"])
    for index, question in enumerate(plan["questions"], 1):
        with st.container(border=True):
            kind = plain(question.get("kind"), 40).replace("_", " ").capitalize()
            if question.get("kind") == "general":
                kind = "Hypothetical follow-up"
            st.caption(f"Question {index} · {markdown(kind)}")
            st.text(plain(question["text"]), width="stretch")
            for source in question.get("sources", ()):
                _citation(row, source)
    for limitation in plan.get("limitations", ()):
        st.caption(markdown(limitation))
