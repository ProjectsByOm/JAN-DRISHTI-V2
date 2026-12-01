"""Root-cause intelligence, preventive action center, and intervention tracker views."""

from __future__ import annotations

import json
from typing import Any, Sequence

import pandas as pd
import streamlit as st
from google.genai.errors import APIError

from src.ai_engine import (
    MODEL,
    analyze_complaint,
    analyze_pattern,
    redact_sensitive_text,
    synthesize_systemic_briefing,
    transcribe_consented_audio,
)
from src.dashboard_utils import filter_records_by_location_and_query, summarize_intervention_metrics
from src.export_utils import to_safe_csv_bytes
from src.intervention_tracker import (
    CAUSE_REVIEW_STATUSES,
    DECISIONS,
    INTERVENTION_STATUSES,
    get_feedback,
    list_ai_audit,
    list_feedback,
    record_ai_audit,
    save_feedback,
)
from src.pattern_analysis import representative_examples
from src.pipeline import validate_uploaded_csv_size
from src.ui.theme import empty_state, metric_card, section_header

CATEGORY_ACTIONS: dict[str, str] = {
    "Water": "Schedule a locality-level supply and pressure inspection; record the inspection result and verify whether the same issue recurs.",
    "Electricity": "Review outage and voltage logs for the locality, then schedule a peak-hour feeder or transformer inspection if records support it.",
    "Road": "Verify the reported road segment or encroachment in the field and add a dated repair and post-repair inspection to the maintenance queue.",
    "Drainage": "Inspect the affected drain segment, document blockage or overflow evidence, and schedule follow-up cleaning based on observed conditions.",
    "Streetlight": "Check the reported streetlight locations after dark, record failed units, and schedule repairs with a follow-up night inspection.",
    "Solid Waste": "Audit collection-vehicle route logs and black-spot clearance schedules for the ward, then verify daily sweeping and lifting for 7 days.",
    "Revenue": "Review pending Khata or revenue application queues for bottleneck stages and issue a dated disposal verification checklist.",
    "Other": "Review the linked complaints as a group, identify the responsible service workflow, and assign a documented follow-up review.",
}

_CATEGORY_KEYWORD_MAP: tuple[tuple[tuple[str, ...], str], ...] = (
    (("streetlight", "street light", "lighting", "lamp"), "Streetlight"),
    (("garbage", "solid waste", "sweeping", "waste", "dump"), "Solid Waste"),
    (("water", "drinking water", "pipeline", "tanker"), "Water"),
    (("electric", "voltage", "feeder", "transformer", "power"), "Electricity"),
    (("drain", "sewer", "waterlogging", "sanitation"), "Drainage"),
    (("road", "pothole", "footpath", "encroachment", "engg"), "Road"),
    (("khata", "revenue", "bifurcation", "amalgamation"), "Revenue"),
)


def _snapshot_key(version: object, object_id: str) -> str:
    return f"{hash(version)}:{object_id}"


def _show_pattern_analysis(result: dict[str, Any]) -> None:
    st.markdown("##### AI hypothesis · officer review required")
    st.write(result.get("pattern_summary", ""))
    st.markdown("**Likely systemic failure / possible causes**")
    st.write(result.get("possible_causes", ""))
    st.markdown("**Supporting evidence**")
    st.write(result.get("evidence", ""))
    st.markdown("**Preventive intervention**")
    st.write(result.get("recommended_action", ""))
    st.caption(f"Confidence: {result.get('confidence', 'Low')} · Hypothesis only; validate before acting.")


def _render_ai_fields(
    heading: str,
    fields: Sequence[tuple[str, str]],
    result: dict[str, Any],
    footer_note: str,
) -> None:
    st.markdown(f"##### {heading}")
    for label, key in fields:
        st.markdown(f"**{label}**")
        st.write(result.get(key, ""))
    st.caption(f"Confidence: {result.get('confidence', 'Low')} · {footer_note}")


def _show_complaint_analysis(result: dict[str, Any]) -> None:
    _render_ai_fields(
        "Individual complaint assessment",
        [
            ("Suspected root cause", "root_cause"),
            ("Supporting evidence", "evidence"),
            ("Affected public service", "affected_service"),
            ("Recurring issue possibility", "recurring_pattern"),
            ("Recommended preventive action", "recommended_action"),
        ],
        result,
        "Hypothesis only; verify against records.",
    )


def _show_gemini_error(error: Exception) -> None:
    message = str(error).lower()
    if "api key is missing" in message:
        st.error("Gemini is not configured. Add GEMINI_API_KEY to the local .env file or Streamlit secrets.")
    elif isinstance(error, json.JSONDecodeError):
        st.error("Gemini returned a response the dashboard could not parse. Retry the assessment.")
    elif isinstance(error, APIError):
        st.error("Gemini is temporarily unavailable or rejected the request. Retry in a moment.")
    else:
        st.error("Gemini could not complete a valid assessment. Retry the request or check the app logs.")


def _location_search_controls(
    frame: pd.DataFrame,
    *,
    key_prefix: str,
    search_columns: tuple[str, ...],
    search_placeholder: str,
) -> pd.DataFrame:
    """Render shared State -> District -> Text search controls for fast record lookup."""
    state_key = f"{key_prefix}_state"
    district_key = f"{key_prefix}_district"
    search_key = f"{key_prefix}_search"

    states = sorted({str(val).strip() for val in frame.get("state", pd.Series(dtype=str)).dropna() if str(val).strip()})
    state_options = ["All states", *states]
    if st.session_state.get(state_key) not in state_options:
        st.session_state[state_key] = "All states"

    col_state, col_district, col_search = st.columns([1.0, 1.0, 1.3], gap="small")
    with col_state:
        chosen_state = st.selectbox("Filter by state", state_options, key=state_key)

    state_scoped = filter_records_by_location_and_query(frame, state=chosen_state)
    districts = sorted({str(val).strip() for val in state_scoped.get("district", pd.Series(dtype=str)).dropna() if str(val).strip()})
    district_options = ["All districts", *districts]
    if st.session_state.get(district_key) not in district_options:
        st.session_state[district_key] = "All districts"

    with col_district:
        chosen_district = st.selectbox("Filter by district", district_options, key=district_key)
    with col_search:
        query = st.text_input(
            "Search ID, category, locality, or text",
            placeholder=search_placeholder,
            key=search_key,
        )

    return filter_records_by_location_and_query(
        state_scoped,
        district=chosen_district,
        query=query,
        search_columns=search_columns,
    )


def _render_officer_feedback_form(
    *,
    form_key: str,
    pattern_id: str,
    recommended_action: str,
    existing: dict[str, object] | None,
    default_cause_hypothesis: str = "",
    submit_label: str = "Save officer response",
    success_message: str = "Officer response saved locally.",
) -> None:
    """Render and persist an officer review/follow-up form for a recurring pattern."""
    with st.form(form_key):
        cause_reviews = sorted(CAUSE_REVIEW_STATUSES)
        current_cause_review = str(existing.get("cause_review", "Not reviewed")) if existing else "Not reviewed"
        cause_review = st.selectbox(
            "Review the AI root-cause hypothesis",
            cause_reviews,
            index=cause_reviews.index(current_cause_review) if current_cause_review in cause_reviews else 0,
        )
        cause_hypothesis = st.text_area(
            "Root-cause hypothesis to retain (optional)",
            value=str(existing.get("cause_hypothesis", default_cause_hypothesis) or "") if existing else default_cause_hypothesis,
            max_chars=1200,
        )
        decisions = sorted(DECISIONS)
        current_decision = str(existing.get("decision", decisions[0])) if existing else decisions[0]
        decision = st.selectbox(
            "Officer decision",
            decisions,
            index=decisions.index(current_decision) if current_decision in decisions else 0,
        )
        revised_default = str(existing.get("officer_action", "") or "") if existing and existing.get("decision") == "Edited" else ""
        revised_action = st.text_area("Revised intervention (required if edited)", value=revised_default, max_chars=1000)
        rationale = st.text_area("Review note (optional; no personal details)", value=str(existing.get("rationale", "") or "") if existing else "", max_chars=1000)
        owner = st.text_input("Action owner or team", value=str(existing.get("owner", "") or "") if existing else "", max_chars=120)
        due_date = st.text_input("Due date (YYYY-MM-DD, optional)", value=str(existing.get("due_date", "") or "") if existing else "")
        statuses = sorted(INTERVENTION_STATUSES)
        current_status = str(existing.get("status", "Proposed")) if existing else "Proposed"
        status = st.selectbox(
            "Implementation status",
            statuses,
            index=statuses.index(current_status) if current_status in statuses else 0,
        )
        outcome_notes = st.text_area("Implementation / follow-up outcome (optional; no personal details)", value=str(existing.get("outcome_notes", "") or "") if existing else "", max_chars=1000)
        count_known = st.checkbox(
            "Follow-up repeat complaint count is known",
            value=existing.get("follow_up_repeat_count") is not None if existing else False,
            key=f"{form_key}-count-known",
        )
        follow_up_repeat_count = st.number_input(
            "Repeat complaints in follow-up window",
            min_value=0,
            step=1,
            value=int(existing.get("follow_up_repeat_count") or 0) if existing else 0,
            disabled=not count_known,
            key=f"{form_key}-repeat-count",
        )
        submitted = st.form_submit_button(submit_label, type="primary")

    if submitted:
        try:
            save_feedback(
                pattern_id,
                decision,
                recommended_action,
                revised_action,
                rationale,
                owner=owner,
                due_date=due_date,
                status=status,
                outcome_notes=outcome_notes,
                follow_up_repeat_count=int(follow_up_repeat_count) if count_known else None,
                cause_hypothesis=cause_hypothesis,
                cause_review=cause_review,
            )
        except ValueError as error:
            st.error(str(error))
        else:
            st.success(success_message)
            st.rerun()


def _render_individual_complaint_view(complaints: pd.DataFrame, version: object) -> None:
    if complaints.empty:
        empty_state("No complaints match the current filters.")
        return

    matched = _location_search_controls(
        complaints,
        key_prefix="rc_complaint",
        search_columns=("complaint_id", "category", "department", "locality", "description_clean"),
        search_placeholder="e.g. BBMP-212, pothole, water...",
    )
    if matched.empty:
        empty_state("No complaints match that state, district, or search filter.")
        return

    complaint_lookup = {str(row["complaint_id"]): row for row in matched.to_dict(orient="records")}
    complaint_ids = list(complaint_lookup)
    selected_id = st.selectbox(
        f"Select a complaint ({len(complaint_ids):,} matching)",
        complaint_ids,
        format_func=lambda value: (
            f"{value} · {complaint_lookup[value]['district']}, {complaint_lookup[value]['state']} · "
            f"{complaint_lookup[value]['category']} · {str(complaint_lookup[value]['description_clean'])[:48]}"
        ),
        key="individual_complaint_selector",
    )
    complaint = complaint_lookup[selected_id]
    with st.container(border=True):
        st.markdown(f"**{complaint['department']} · {complaint['category']}**")
        st.caption(f"{complaint['district']}, {complaint['state']} · {complaint['locality']} · {complaint['registered_at']}")
        st.text(redact_sensitive_text(str(complaint["description_clean"])))
        with st.expander("Audit redacted text sent to Gemini", expanded=False):
            st.caption("Only the screened text below plus department and category are sent if you confirm analysis.")
            st.code(redact_sensitive_text(str(complaint["description_clean"]))[:1500], language="text")
        analysis_key = _snapshot_key(version, f"complaint:{selected_id}")
        ai_consent = st.checkbox(
            "I confirm I’m authorized to send this redacted complaint excerpt and its department/category to Google Gemini for analysis.",
            key=f"ai-consent-{analysis_key}",
        )
        if st.button("Analyze complaint with Gemini", type="primary", disabled=not ai_consent, key=f"analyze-complaint-{analysis_key}"):
            try:
                with st.spinner("Reviewing complaint evidence with Gemini…"):
                    result = analyze_complaint(complaint)
            except (APIError, ValueError, json.JSONDecodeError) as error:
                _show_gemini_error(error)
            else:
                st.session_state.setdefault("complaint_analyses", {})[analysis_key] = result
                record_ai_audit(
                    target_type="complaint",
                    target_id=selected_id,
                    model_name=MODEL,
                    confidence=str(result.get("confidence", "Low")),
                    redacted_excerpt=redact_sensitive_text(str(complaint["description_clean"]))[:300],
                    output_summary=str(result.get("root_cause", ""))[:400],
                    consent_confirmed=True,
                )
        cached = st.session_state.get("complaint_analyses", {}).get(analysis_key)
        if cached:
            st.divider()
            _show_complaint_analysis(cached)


def _render_recurring_pattern_view(
    complaints: pd.DataFrame,
    patterns: pd.DataFrame,
    memberships: pd.DataFrame,
    version: object,
) -> None:
    if patterns.empty:
        empty_state("No recurring patterns remain after applying the current filters.")
        return

    sorted_patterns = patterns.sort_values(["priority_score", "total_complaints"], ascending=[False, False])
    matched = _location_search_controls(
        sorted_patterns,
        key_prefix="rc_pattern",
        search_columns=("pattern_id", "category", "department", "locality"),
        search_placeholder="e.g. PAT-, Streetlight, Bhopal...",
    )
    if matched.empty:
        empty_state("No recurring patterns match that state, district, or search filter.")
        return

    lookup = {str(row["pattern_id"]): row for row in matched.to_dict(orient="records")}
    pattern_ids = list(lookup)
    selected_id = st.selectbox(
        f"Select a recurring pattern ({len(pattern_ids):,} matching)",
        pattern_ids,
        format_func=lambda value: (
            f"{lookup[value]['district']}, {lookup[value].get('state', 'Unknown')} · "
            f"{lookup[value]['category']} / {lookup[value]['locality']} · {lookup[value]['total_complaints']} complaints"
        ),
        key="pattern_ai_selector",
    )
    pattern = lookup[selected_id]
    examples = representative_examples(selected_id, memberships, complaints)
    analysis_key = _snapshot_key(version, f"pattern:{selected_id}")

    with st.container(border=True):
        info, evidence = st.columns([0.95, 1.05], gap="large")
        with info:
            st.markdown(f"**{pattern['department']} · {pattern['category']}**")
            st.caption(f"{pattern['district']}, {pattern.get('state', 'Unknown')} · {pattern['locality']}")
            st.write(f"{int(pattern['total_complaints']):,} complaints · {int(pattern['open_count']):,} open · {int(pattern['reopened_count']):,} reopened")
            sla_days = pattern.get("sla_days")
            sla_flag = pattern.get("sla_flag")
            sla_note = f" · Ref SLA {int(sla_days)}d ({sla_flag})" if sla_days else ""
            st.caption(f"Observed {pattern['first_seen']} to {pattern['last_seen']} · similarity {pattern['similarity_score']:.2f}{sla_note}")
        with evidence:
            st.markdown("**Representative evidence**")
            if examples:
                for excerpt in examples:
                    st.text(redact_sensitive_text(excerpt))
            else:
                st.caption("No complaint excerpts match the current filters.")

        with st.expander("Audit redacted excerpts sent to Gemini", expanded=False):
            st.caption("Emails, phone numbers, 8+ digit IDs, URLs, and exact location labels are masked before sending.")
            if examples:
                for idx, excerpt in enumerate(examples[:3], start=1):
                    st.text(f"[{idx}] {redact_sensitive_text(excerpt)[:500]}")
            else:
                st.caption("No excerpts available.")

        ai_consent = st.checkbox(
            "I confirm I’m authorized to send these screened excerpts and aggregate counts to Google Gemini for analysis.",
            key=f"ai-consent-{analysis_key}",
        )
        if st.button("Analyze recurring pattern with Gemini", type="primary", disabled=not ai_consent, key=f"analyze-pattern-{analysis_key}"):
            try:
                with st.spinner("Assessing the pattern and its evidence with Gemini…"):
                    result = analyze_pattern(pattern, examples=examples)
            except (APIError, ValueError, json.JSONDecodeError) as error:
                _show_gemini_error(error)
            else:
                st.session_state.setdefault("pattern_analyses", {})[analysis_key] = result
                record_ai_audit(
                    target_type="pattern",
                    target_id=selected_id,
                    model_name=MODEL,
                    confidence=str(result.get("confidence", "Low")),
                    redacted_excerpt=redact_sensitive_text(examples[0])[:300] if examples else "Aggregate metadata only",
                    output_summary=str(result.get("pattern_summary", ""))[:400],
                    consent_confirmed=True,
                )

        cached = st.session_state.get("pattern_analyses", {}).get(analysis_key)
        if cached:
            st.divider()
            _show_pattern_analysis(cached)
            feedback = get_feedback(selected_id)
            if feedback:
                st.markdown("**Latest officer response**")
                st.write(f"Decision: {feedback['decision']}")
                if feedback.get("cause_hypothesis"):
                    st.write(f"Root-cause review: {feedback.get('cause_review', 'Not reviewed')} · {feedback['cause_hypothesis']}")
                if feedback.get("officer_action"):
                    st.write(f"Recorded action: {feedback['officer_action']}")
                if feedback.get("rationale"):
                    st.caption(f"Rationale: {feedback['rationale']}")
                st.caption(f"Saved {feedback['updated_at']} (UTC)")
            _render_officer_feedback_form(
                form_key=f"officer-response-{selected_id}",
                pattern_id=selected_id,
                recommended_action=str(cached["recommended_action"]),
                existing=feedback,
                default_cause_hypothesis=str(cached.get("possible_causes", "")),
            )


def _render_consented_voice_view() -> None:
    """Render consented speech-to-text grievance intake and optional Gemini assessment."""
    with st.container(border=True):
        st.markdown("**Consented Voice Grievance Intake (Hindi / English)**")
        st.caption(
            "Speech-to-text runs strictly when explicit complainant consent is confirmed. "
            "Personal names, phone numbers, and exact addresses are masked during transcription."
        )
        consent = st.checkbox(
            "I confirm the complainant gave explicit consent for speech-to-text transcription and redacted AI screening.",
            key="voice-intake-consent",
        )
        col_dept, col_cat = st.columns(2, gap="small")
        with col_dept:
            dept = st.text_input("Department (optional)", value="General", max_chars=80, key="voice-dept")
        with col_cat:
            cat = st.text_input("Category (optional)", value="Other", max_chars=80, key="voice-cat")

        audio_file = st.file_uploader(
            "Upload consented audio clip (.wav, .mp3, .ogg, .m4a — max 10 MB)",
            type=["wav", "mp3", "ogg", "m4a"],
            key="voice-audio-uploader",
        )
        mime_map = {"wav": "audio/wav", "mp3": "audio/mpeg", "ogg": "audio/ogg", "m4a": "audio/mp4"}
        if st.button(
            "Transcribe & analyze consented audio",
            type="primary",
            disabled=not (consent and audio_file is not None),
            key="voice-transcribe-btn",
        ):
            try:
                audio_bytes = audio_file.getvalue()
                validate_uploaded_csv_size(len(audio_bytes), max_bytes=10 * 1024 * 1024)
                ext = audio_file.name.rsplit(".", 1)[-1].lower() if "." in audio_file.name else "wav"
                with st.spinner("Transcribing consented grievance audio with Gemini…"):
                    transcript = transcribe_consented_audio(
                        audio_bytes,
                        mime_type=mime_map.get(ext, "audio/wav"),
                        consent_confirmed=consent,
                    )
                    analysis = analyze_complaint(
                        {"description_clean": transcript, "department": dept, "category": cat}
                    )
            except (APIError, ValueError, json.JSONDecodeError) as error:
                _show_gemini_error(error)
            else:
                st.session_state["voice_transcript_result"] = {"transcript": transcript, "analysis": analysis}
                record_ai_audit(
                    target_type="voice_intake",
                    target_id=audio_file.name[:64],
                    model_name=MODEL,
                    confidence=str(analysis.get("confidence", "Low")),
                    redacted_excerpt=transcript[:300],
                    output_summary=str(analysis.get("root_cause", ""))[:400],
                    consent_confirmed=True,
                )

        cached = st.session_state.get("voice_transcript_result")
        if cached:
            st.divider()
            st.markdown("**Screened Hindi/English transcript**")
            st.text(cached["transcript"])
            _show_complaint_analysis(cached["analysis"])


def _show_systemic_briefing(result: dict[str, Any]) -> None:
    _render_ai_fields(
        "Cross-pattern systemic briefing · officer review required",
        [
            ("Executive summary", "executive_summary"),
            ("Cross-pattern bottlenecks", "cross_pattern_bottlenecks"),
            ("30-day repeat-prevention plan", "repeat_prevention_plan"),
            ("SLA escalation priorities", "sla_escalation_priorities"),
            ("Follow-up verification metric", "verification_metric"),
        ],
        result,
        "Aggregate hypothesis only; validate with departmental owners.",
    )


def _render_systemic_briefing_view(patterns: pd.DataFrame, version: object) -> None:
    """Render an on-demand cross-pattern systemic briefing for the active filter scope."""
    if patterns.empty:
        empty_state("No recurring patterns match the current filters for a systemic briefing.")
        return

    top_patterns = patterns.sort_values(["priority_score", "total_complaints"], ascending=[False, False]).head(8)
    states = sorted({str(value) for value in top_patterns.get("state", pd.Series(dtype=str)).dropna() if str(value) != "Unknown"})
    scope_label = ", ".join(states[:3]) if states else "Filtered India scope"
    if len(states) > 3:
        scope_label = f"{scope_label} (+{len(states) - 3} more)"

    with st.container(border=True):
        st.markdown("**Cross-Pattern Systemic Briefing (Top 8 Priority Clusters)**")
        st.caption(
            f"Aggregates {len(top_patterns)} highest-priority clusters across {scope_label} "
            "without sending exact district/locality names or citizen complaint text."
        )
        preview_cols = [
            col for col in ("department", "category", "total_complaints", "open_count", "reopened_rate", "sla_days", "sla_flag")
            if col in top_patterns.columns
        ]
        st.dataframe(top_patterns[preview_cols], width="stretch", hide_index=True)

        with st.expander("Audit redacted aggregate payload sent to Gemini", expanded=False):
            st.caption("Only aggregate counts, department/category taxonomy, and reference SLA flags are transmitted.")
            st.json(top_patterns[preview_cols].to_dict(orient="records"))

        briefing_key = _snapshot_key(version, f"systemic:{scope_label}:{len(patterns)}")
        ai_consent = st.checkbox(
            "I confirm I’m authorized to send these anonymized aggregate cluster counts and SLA metrics to Google Gemini.",
            key=f"ai-consent-{briefing_key}",
        )
        if st.button("Generate systemic briefing with Gemini", type="primary", disabled=not ai_consent, key=f"run-systemic-{briefing_key}"):
            try:
                with st.spinner("Synthesizing cross-pattern systemic briefing with Gemini…"):
                    result = synthesize_systemic_briefing(top_patterns.to_dict(orient="records"), scope_label=scope_label)
            except (APIError, ValueError, json.JSONDecodeError) as error:
                _show_gemini_error(error)
            else:
                st.session_state.setdefault("systemic_briefings", {})[briefing_key] = result
                record_ai_audit(
                    target_type="systemic_briefing",
                    target_id=f"TOP-{len(top_patterns)}:{scope_label}"[:64],
                    model_name=MODEL,
                    confidence=str(result.get("confidence", "Low")),
                    redacted_excerpt=f"Aggregate briefing across {len(top_patterns)} top patterns in {scope_label}"[:300],
                    output_summary=str(result.get("executive_summary", ""))[:400],
                    consent_confirmed=True,
                )

        cached = st.session_state.get("systemic_briefings", {}).get(briefing_key)
        if cached:
            st.divider()
            _show_systemic_briefing(cached)


def render_root_cause(
    complaints: pd.DataFrame,
    patterns: pd.DataFrame,
    memberships: pd.DataFrame,
    version: object,
) -> None:
    """Render the Root-cause intelligence page."""
    section_header(
        "ROOT-CAUSE INTELLIGENCE",
        "Review evidence with AI assistance",
        "Filter by state, district, or keyword to find a complaint or pattern quickly. Gemini runs only when requested.",
    )
    mode = st.radio(
        "Review mode",
        ["Individual complaint", "Recurring pattern", "Systemic briefing (AI)", "Consented voice intake"],
        horizontal=True,
        label_visibility="collapsed",
        key="root_cause_mode",
    )
    if mode == "Individual complaint":
        _render_individual_complaint_view(complaints, version)
    elif mode == "Recurring pattern":
        _render_recurring_pattern_view(complaints, patterns, memberships, version)
    elif mode == "Systemic briefing (AI)":
        _render_systemic_briefing_view(patterns, version)
    else:
        _render_consented_voice_view()

    with st.expander("Model Output Audit Trail", expanded=False):
        audit_rows = list_ai_audit(limit=50)
        if not audit_rows:
            st.caption("No Gemini assessments have been requested yet in this database.")
        else:
            audit_df = pd.DataFrame(audit_rows)[
                ["logged_at", "target_type", "target_id", "model_name", "confidence", "redacted_excerpt", "output_summary"]
            ].rename(
                columns={
                    "logged_at": "Timestamp (UTC)",
                    "target_type": "Type",
                    "target_id": "Target ID",
                    "model_name": "Model",
                    "confidence": "Confidence",
                    "redacted_excerpt": "Screened Input Excerpt",
                    "output_summary": "Model Output Summary",
                }
            )
            st.dataframe(audit_df, width="stretch", hide_index=True)
            st.download_button(
                "Export AI audit log as CSV",
                to_safe_csv_bytes(audit_df),
                file_name="jan-drishti-ai-audit-log.csv",
                mime="text/csv",
            )


def recommendation_action(category: object) -> str:
    """Return the category-based draft preventive action using exact or keyword match."""
    raw = str(category or "").strip()
    if raw in CATEGORY_ACTIONS:
        return CATEGORY_ACTIONS[raw]
    lowered = raw.casefold()
    for keywords, action_key in _CATEGORY_KEYWORD_MAP:
        if any(keyword in lowered for keyword in keywords):
            return CATEGORY_ACTIONS[action_key]
    return CATEGORY_ACTIONS["Other"]


def _jump_to_root_cause(pattern_id: str) -> None:
    st.session_state["workspace_page"] = "Root-cause intelligence"
    st.session_state["root_cause_mode"] = "Recurring pattern"
    st.session_state["rc_pattern_state"] = "All states"
    st.session_state["rc_pattern_district"] = "All districts"
    st.session_state["rc_pattern_search"] = ""
    st.session_state["pattern_ai_selector"] = pattern_id


def render_action_center(patterns: pd.DataFrame, version: object) -> None:
    """Render the Preventive action center page."""
    section_header(
        "PREVENTIVE ACTION CENTER",
        "Turn repeat signals into follow-up",
        "Draft operational actions are category-based prompts. AI hypotheses appear only after an officer requests analysis.",
    )
    if patterns.empty:
        empty_state("No repeated patterns match the selected filters, so there are no action proposals to export.")
        return

    rows = []
    analysis_cache = st.session_state.get("pattern_analyses", {})
    for pattern in patterns.sort_values("priority_score", ascending=False).to_dict(orient="records"):
        pattern_id = str(pattern["pattern_id"])
        cache_key = _snapshot_key(version, f"pattern:{pattern_id}")
        analysis = analysis_cache.get(cache_key, {})
        score = float(pattern.get("priority_score", 0) or 0)
        priority = "High review priority" if score >= 60 else "Elevated attention" if score >= 40 else "Monitor"
        evidence = (
            f"{int(pattern['total_complaints'])} similar complaints; "
            f"{int(pattern['open_count'])} open; {int(pattern['reopened_count'])} reopened "
            f"({float(pattern['reopened_rate']):.1f}%); observed {pattern['first_seen']} to {pattern['last_seen']}"
        )
        rows.append(
            {
                "Pattern ID": pattern_id,
                "Issue": f"{pattern['category']} · {pattern['locality']}",
                "State": pattern.get("state", "Unknown"),
                "District": pattern["district"],
                "Department": pattern["department"],
                "Review priority": priority,
                "Attention index": score,
                "Ref SLA (days)": pattern.get("sla_days", 10),
                "SLA status": pattern.get("sla_flag", "Within reference window"),
                "Service rule": pattern.get("rule_reference", "Default Departmental Grievance Redressal Standard"),
                "Cause hypothesis (AI, if requested)": analysis.get("possible_causes", "Not assessed"),
                "Suggested preventive follow-up": analysis.get("recommended_action") or recommendation_action(pattern["category"]),
                "Supporting evidence": evidence,
                "Action source": "Gemini hypothesis" if analysis else "Category-based draft",
            }
        )

    recommendations = pd.DataFrame(rows)
    selected = st.selectbox(
        "Inspect a proposed follow-up",
        recommendations["Pattern ID"].tolist(),
        format_func=lambda value: (
            f"{recommendations.loc[recommendations['Pattern ID'].eq(value), 'Issue'].iloc[0]} · "
            f"{recommendations.loc[recommendations['Pattern ID'].eq(value), 'District'].iloc[0]}, "
            f"{recommendations.loc[recommendations['Pattern ID'].eq(value), 'State'].iloc[0]}"
        ),
        key="action_pattern_selector",
    )
    item = recommendations.loc[recommendations["Pattern ID"].eq(selected)].iloc[0]

    with st.container(border=True):
        st.markdown(f"#### {item['Issue']}")
        st.caption(
            f"{item['Department']} · {item['District']}, {item['State']} · {item['Review priority']} · "
            f"attention index {item['Attention index']:.1f} · Ref SLA {int(item['Ref SLA (days)'])}d ({item['SLA status']})"
        )
        st.caption(f"Reference rule: {item['Service rule']}")
        st.markdown("**Supporting evidence**")
        st.write(item["Supporting evidence"])
        st.markdown("**Cause hypothesis**")
        st.write(item["Cause hypothesis (AI, if requested)"])
        st.markdown("**Suggested preventive follow-up**")
        st.write(item["Suggested preventive follow-up"])
        st.caption(f"Source: {item['Action source']}. Draft for officer review; not an automated instruction.")
        if item["Action source"] != "Gemini hypothesis":
            st.caption("Showing a category-based draft because no Gemini assessment has been run for this pattern yet.")
            st.button(
                "Analyze this pattern in Root-cause intelligence ->",
                type="primary",
                key="jump-root-cause",
                on_click=_jump_to_root_cause,
                args=(str(selected),),
            )

    st.download_button(
        "Export preventive action proposals as CSV",
        to_safe_csv_bytes(recommendations),
        file_name="jan-drishti-preventive-actions.csv",
        mime="text/csv",
        width="content",
    )
    st.caption("Attention index is a transparent ordering aid based on relative volume, reopen rate, open share, and recency. It is not a risk score.")


def _render_tracker_kpis(summary: dict[str, Any]) -> None:
    """Render P1 follow-through KPI cards for the Intervention tracker."""
    closure_display = f"{summary['action_closure_rate']:.1f}%" if summary["action_closure_rate"] is not None else "—"
    cause_display = f"{summary['cause_acceptance_rate']:.1f}%" if summary["cause_acceptance_rate"] is not None else "—"
    decision_display = f"{summary['decision_acceptance_rate']:.1f}%" if summary["decision_acceptance_rate"] is not None else "—"
    repeat_display = f"{summary['avg_follow_up_repeats']:.1f}" if summary["avg_follow_up_repeats"] is not None else "—"

    metric_cols = st.columns(6, gap="small")
    with metric_cols[0]:
        metric_card("Tracked interventions", f"{summary['tracked_count']:,}", "Officer-reviewed pattern records", "cyan")
    with metric_cols[1]:
        metric_card("Action closure rate", closure_display, f"{summary['closed_count']} completed or closed", "teal")
    with metric_cols[2]:
        metric_card("Root-cause acceptance", cause_display, f"{summary['supported_causes_count']} supported of {summary['reviewed_causes_count']} reviewed", "teal")
    with metric_cols[3]:
        metric_card("Action plan acceptance", decision_display, f"{summary['accepted_decisions_count']} accepted or edited", "cyan")
    with metric_cols[4]:
        metric_card("Avg follow-up repeats", repeat_display, f"Across {summary['known_follow_up_count']} measured reviews", "teal")
    with metric_cols[5]:
        metric_card("Overdue actions", f"{summary['overdue_count']:,}", "Active records past due date", "critical" if summary["overdue_count"] else "warning")


def render_intervention_tracker(patterns: pd.DataFrame) -> None:
    """Render the Intervention tracker KPIs, table, and follow-up editor."""
    section_header(
        "INTERVENTION TRACKER",
        "Follow actions through to review",
        "Each pattern stores its latest officer decision and follow-through record in the local SQLite database.",
    )
    records = list_feedback()
    if not records:
        empty_state("No officer decisions have been recorded yet. Review a pattern in Root-cause intelligence to create a tracked action.")
        if st.button("Load sample officer review (demo)", key="seed-sample-intervention"):
            sample_pid = (
                str(patterns.sort_values("priority_score", ascending=False).iloc[0]["pattern_id"])
                if not patterns.empty
                else "PAT-DEMO-181"
            )
            save_feedback(
                sample_pid,
                "Accepted",
                "Inspect recurring streetlight/feeder faults in the affected ward and schedule preventive maintenance.",
                owner="Municipal Electrical Wing",
                due_date=pd.Timestamp.now().date().isoformat(),
                status="Completed",
                outcome_notes="Faulty timer relay replaced and verified during night inspection.",
                follow_up_repeat_count=0,
                cause_hypothesis="Recurring dusk-to-dawn relay failure across shared feeder line.",
                cause_review="Supported",
            )
            st.rerun()
        return

    frame = pd.DataFrame(records)
    if not patterns.empty:
        context_columns = [
            column for column in ("pattern_id", "state", "district", "department", "category", "total_complaints")
            if column in patterns.columns
        ]
        frame = frame.merge(patterns[context_columns].drop_duplicates("pattern_id"), on="pattern_id", how="left")

    _render_tracker_kpis(summarize_intervention_metrics(records))

    display_columns = [
        "pattern_id", "state", "district", "department", "category", "decision",
        "cause_review", "cause_hypothesis", "owner", "due_date", "status",
        "follow_up_repeat_count", "outcome_notes", "updated_at",
    ]
    display_columns = [column for column in display_columns if column in frame.columns]
    display = frame[display_columns].rename(
        columns={
            "pattern_id": "Pattern ID",
            "state": "State",
            "district": "District",
            "department": "Department",
            "category": "Category",
            "decision": "Officer decision",
            "cause_review": "Cause review",
            "cause_hypothesis": "Reviewed cause hypothesis",
            "owner": "Action owner",
            "due_date": "Due date",
            "status": "Action status",
            "follow_up_repeat_count": "Repeat complaints at follow-up",
            "outcome_notes": "Outcome / follow-up note",
            "updated_at": "Last updated (UTC)",
        }
    )
    st.dataframe(display, width="stretch", hide_index=True)

    record_lookup = {str(record["pattern_id"]): record for record in records}
    selected_pattern = st.selectbox(
        "Update intervention follow-up",
        list(record_lookup),
        format_func=lambda value: f"{value} · {record_lookup[value].get('status', 'Proposed')} · {record_lookup[value].get('owner') or 'No owner'}",
        key="tracked-intervention-selector",
    )
    selected_record = record_lookup[selected_pattern]
    _render_officer_feedback_form(
        form_key=f"update-tracked-intervention-{selected_pattern}",
        pattern_id=selected_pattern,
        recommended_action=str(selected_record.get("recommended_action", "")),
        existing=selected_record,
        submit_label="Save intervention follow-up",
        success_message="Intervention follow-up updated.",
    )
    st.download_button(
        "Export intervention tracker as CSV",
        to_safe_csv_bytes(display),
        file_name="jan-drishti-intervention-tracker.csv",
        mime="text/csv",
    )
    st.caption("The local database is not encrypted or shared across hosted instances. Use a persistent volume for a hackathon demo; use approved managed storage for any real pilot.")
