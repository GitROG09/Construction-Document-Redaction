"""Fast, suggestion-first Streamlit reviewer for redaction sessions."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Sequence

import streamlit as st

from spec_redaction.models.enums import ActionType
from spec_redaction.pipeline import RedactionPipeline
from spec_redaction.review.session import ReviewSession, ReviewSessionError
from review_app.grouping import build_groups, group_tier


ACTION_LABELS = {
    "keep": "Keep",
    "remove": "Redact",
    "pseudonymize": "Pseudonymize",
    "generalize": "Generalize",
    "flag": "Ask LLM to decide",
}
ACTION_VALUES = list(ACTION_LABELS)


def _record_download_usage(
    cost_record: Dict[str, Any], ledger: Any, state_key: str
) -> None:
    if st.session_state.get(state_key):
        return
    try:
        ledger.append_run(**cost_record)
        st.session_state[state_key] = True
        st.session_state[f"{state_key}_error"] = None
    except (OSError, ValueError) as exc:
        st.session_state[f"{state_key}_error"] = str(exc)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--session", required=True)
    parser.add_argument("--config-dir", default="configs")
    return parser.parse_known_args(sys.argv[1:])[0]


def _value(value: Any) -> str:
    return value.value if hasattr(value, "value") else str(value)


def _load(path: str):
    session = ReviewSession.load(path)
    return session, session.load_metadata(), session.load_clusters(), session.load_decisions()


def _decision(cluster: Any, action: str, pseudonym: str = "", reason: str = "") -> Dict[str, Any]:
    return {
        "cluster_id": cluster.cluster_id,
        "action": action,
        "decision_maker": "human",
        "pseudonym": pseudonym.strip() or None,
        "scope": "all",
        "applies_to_pages": list(cluster.pages),
        "applies_to_contexts": [],
        "timestamp": datetime.now().astimezone().isoformat(),
        "reason": reason.strip() or "Human review decision",
        "overridden": action != _value(cluster.proposed_action),
    }


def _occurrences(cluster: Any, key: str, limit: int = 3) -> None:
    if not cluster.occurrences:
        return
    st.markdown("**Examples**")
    for occurrence in cluster.occurrences[:limit]:
        text = " ".join(span.text for span in occurrence)
        pages = sorted({span.page_number for span in occurrence})
        st.caption(f"`{text}` — page(s) {pages}")
    if len(cluster.occurrences) > limit:
        if st.toggle(
            f"Show all {len(cluster.occurrences)} occurrences",
            key=f"occurrences_{key}",
        ):
            for occurrence in cluster.occurrences[limit:]:
                text = " ".join(span.text for span in occurrence)
                pages = sorted({span.page_number for span in occurrence})
                st.caption(f"`{text}` — page(s) {pages}")


def _group_decision(
    group: Sequence[Any],
    action: str,
    pseudonym: str,
    reason: str,
) -> Dict[str, Dict[str, Any]]:
    return {
        cluster.cluster_id: _decision(cluster, action, pseudonym, reason)
        for cluster in group
    }


def _occurrence_location_keys(cluster: Any) -> set[tuple[int, int, int]]:
    """Return one location key per occurrence, rather than one per word span."""
    keys = set()
    for occurrence in cluster.occurrences:
        if occurrence:
            first = occurrence[0]
            last = occurrence[-1]
            keys.add((first.page_number, first.start_char, last.end_char))
    if not keys:
        keys.update(
            (span.page_number, span.start_char, span.end_char)
            for span in cluster.spans
        )
    return keys


def _render_group(
    session: ReviewSession,
    group: Sequence[Any],
    decisions: Dict[str, Dict[str, Any]],
    section: str,
) -> None:
    representative = group[0]
    group_id = representative.cluster_id
    member_saved = {
        cluster.cluster_id: decisions.get(cluster.cluster_id, {})
        for cluster in group
    }
    overridden = (
        section == "auto"
        and any(
            saved.get("decision_maker") == "human"
            for saved in member_saved.values()
        )
    )
    badge = "Human override" if overridden else (
        "Auto-approved" if section == "auto" else "Review"
    )
    distinct_locations = {
        location
        for cluster in group
        for location in _occurrence_location_keys(cluster)
    }
    title = (
        f"{badge} · {representative.canonical_text} · "
        f"{representative.entity_type.value} · "
        f"{len(distinct_locations)} location(s) · "
        f"{len(group)} detection(s)"
    )
    with st.expander(title, expanded=False):
        if len(group) > 1:
            st.info(
                "This card groups overlapping detections for convenience. "
                "Each detection below has its own decision."
            )

        apply_all_options = ["individual"] + ACTION_VALUES
        apply_all = st.radio(
            "Apply one decision to every detection below",
            apply_all_options,
            format_func=lambda value: (
                "Decide individually"
                if value == "individual"
                else ACTION_LABELS[value]
            ),
            horizontal=True,
            key=f"apply_all_{section}_{group_id}",
        )
        member_actions = {}
        member_pseudonyms = {}
        member_reasons = {}

        for index, cluster in enumerate(group):
            cid = cluster.cluster_id
            saved = member_saved[cid]
            suggestion = (
                _value(cluster.llm_action)
                if cluster.llm_action
                else _value(cluster.proposed_action)
            )
            if suggestion not in ACTION_VALUES:
                suggestion = "flag"
            current = saved.get("action", suggestion)
            st.markdown(
                f"**Detection {index + 1}: `{cluster.entity_type.value}`** · "
                f"{len(_occurrence_location_keys(cluster))} "
                f"location(s) · pages {cluster.pages}"
            )
            if cluster.resolution_reason:
                st.caption(cluster.resolution_reason)
            details = st.columns([3, 2])
            with details[0]:
                _occurrences(cluster, f"{section}_{cid}")
            with details[1]:
                st.caption(
                    f"Policy: {ACTION_LABELS.get(_value(cluster.policy_action), 'Unavailable')}  \n"
                    f"Suggested: {ACTION_LABELS[suggestion]}  \n"
                    f"Confidence: {cluster.confidence:.2f}"
                )
                if cluster.action_conflict:
                    st.warning("Policy/LLM conflict")
            action = st.radio(
                "Decision",
                ACTION_VALUES,
                index=ACTION_VALUES.index(current)
                if current in ACTION_VALUES
                else ACTION_VALUES.index(suggestion),
                format_func=lambda value: ACTION_LABELS[value],
                horizontal=True,
                key=f"action_{section}_{cid}",
            )
            member_actions[cid] = apply_all if apply_all != "individual" else action
            if action == ActionType.PSEUDONYMIZE.value:
                member_pseudonyms[cid] = st.text_input(
                    "Pseudonym (optional)",
                    value=saved.get("pseudonym") or "",
                    key=f"pseudo_{section}_{cid}",
                )
            member_reasons[cid] = st.text_input(
                "Note (optional; recommended for overrides)",
                value=saved.get("reason") or (
                    "Human override of auto-kept item" if section == "auto" else ""
                ),
                key=f"reason_{section}_{cid}",
            )
            if index < len(group) - 1:
                st.divider()

        if len(set(member_actions.values())) > 1:
            st.caption(
                "Detections have different decisions. Where their rectangles overlap, "
                "the most protective action wins."
            )
        button_label = "Save override" if section == "auto" else "Save and continue"
        if st.button(button_label, key=f"save_{section}_{group_id}"):
            session.save_decisions({
                cluster.cluster_id: _decision(
                    cluster,
                    member_actions[cluster.cluster_id],
                    member_pseudonyms.get(cluster.cluster_id, ""),
                    member_reasons.get(cluster.cluster_id, ""),
                )
                for cluster in group
            })
            st.rerun()


def _pending_groups(groups, decisions):
    return [
        group for group in groups
        if group_tier(group) != "auto"
        and not all(cluster.cluster_id in decisions for cluster in group)
    ]


def main() -> None:
    args = _arguments()
    st.set_page_config(page_title="Specification Redaction Review", layout="wide")
    try:
        session, metadata, clusters, decisions = _load(args.session)
    except ReviewSessionError as exc:
        st.error(str(exc))
        st.stop()

    groups = build_groups(clusters)
    pending_groups = _pending_groups(groups, decisions)
    required_groups = [group for group in pending_groups if group_tier(group) == "review"]
    quick_groups = [group for group in pending_groups if group_tier(group) == "quick-confirm"]
    auto_groups = [group for group in groups if group_tier(group) == "auto"]

    st.title("Specification Redaction Review")
    st.caption(f"{metadata['session_id']} · {metadata['input_path']}")
    summary = st.columns(4)
    summary[0].metric("Needs decision", len(required_groups))
    summary[1].metric("Quick check", len(quick_groups))
    summary[2].metric("Auto-approved", len(auto_groups))
    summary[3].metric("Saved", len(decisions))

    with st.sidebar:
        st.header("Review controls")
        show_quick = st.checkbox("Show quick checks", value=True)
        show_auto = st.checkbox("Show auto-approved", value=True)
        entity_filter = st.multiselect(
            "Entity type",
            sorted({cluster.entity_type.value for cluster in clusters}),
        )

    def allowed(group):
        return not entity_filter or any(
            cluster.entity_type.value in entity_filter for cluster in group
        )

    if required_groups:
        st.subheader(f"Needs your decision ({len(required_groups)})")
        for group in required_groups:
            if allowed(group):
                _render_group(session, group, decisions, "required")
    else:
        st.success("No required-review items remain.")

    if show_quick:
        st.subheader(f"Quick check ({len(quick_groups)})")
        if quick_groups:
            st.caption("The suggested action is preselected. Approve all if correct.")
            if st.button("Approve all quick checks"):
                session.save_decisions({
                    cluster.cluster_id: _decision(
                        cluster,
                        _value(cluster.proposed_action),
                        reason="Quick check approved by reviewer",
                    )
                    for group in quick_groups
                    for cluster in group
                })
                st.rerun()
            for group in quick_groups:
                if allowed(group):
                    _render_group(session, group, decisions, "quick")
        else:
            st.caption("No quick checks pending.")

    if show_auto:
        st.subheader(f"Auto-approved ({len(auto_groups)})")
        st.caption("Policy and LLM agreed with high confidence. Open an item to override it.")
        for group in auto_groups:
            if allowed(group):
                _render_group(session, group, decisions, "auto")

    st.divider()
    st.subheader("Finalize")
    if pending_groups:
        st.warning(f"{len(pending_groups)} grouped item(s) still need a decision.")
    else:
        st.success("All grouped items have a decision.")
    if st.button(
        "Finalize redaction",
        type="primary",
        disabled=bool(pending_groups) or bool(
            st.session_state.get("finalized_pdf_path")
        ),
    ):
        with st.spinner("Applying decisions and verifying output..."):
            pipeline = RedactionPipeline(config_dir=args.config_dir, use_cache=True)
            result = pipeline.finalize_session(
                args.session,
                verbose=True,
                defer_cost_recording=True,
            )
        if result.get("success"):
            st.success(f"Finalized: {result['output_pdf']}")
            st.session_state["finalized_pdf_path"] = result["output_pdf"]
            st.session_state["finalized_cost_record"] = result["llm_cost_record"]
            st.session_state["finalized_cost_ledger"] = pipeline.usage_ledger
            st.session_state["finalized_cost_recorded"] = False
        else:
            st.error(result.get("error", "Finalization failed."))
            application = result.get("application", {})
            redaction = application.get("redaction", {})
            if redaction.get("skipped"):
                st.warning(
                    "Finalization is blocked because one or more sensitive "
                    "words did not receive a redaction annotation."
                )
                st.dataframe(redaction["skipped"], use_container_width=True)
            if result.get("verification", {}).get("issues"):
                st.json(result["verification"]["issues"])

    finalized_pdf = st.session_state.get("finalized_pdf_path")
    if finalized_pdf and Path(finalized_pdf).is_file():
        st.download_button(
            "Download finalized redacted PDF",
            data=Path(finalized_pdf).read_bytes(),
            file_name=Path(finalized_pdf).name,
            mime="application/pdf",
            key="download_finalized_pdf",
            on_click=_record_download_usage,
            args=(
                st.session_state["finalized_cost_record"],
                st.session_state["finalized_cost_ledger"],
                "finalized_cost_recorded",
            ),
        )
        if st.session_state.get("finalized_cost_recorded"):
            st.success("PDF downloaded; LLM usage and cost were recorded.")
        elif st.session_state.get("finalized_cost_recorded_error"):
            st.error(
                "The PDF is available, but usage was not recorded. Close "
                "usage.csv in Excel or another application, then click Download "
                "again to retry. "
                f"Details: {st.session_state['finalized_cost_recorded_error']}"
            )


if __name__ == "__main__":
    main()
