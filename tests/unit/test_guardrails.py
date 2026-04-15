import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from app.services.guardrails import Guardrails

def test_blocks_diagnosis_query():
    g = Guardrails()
    blocked, reason = g.check_input("Can you diagnose my symptoms?")
    assert blocked is True

def test_allows_policy_query():
    g = Guardrails()
    blocked, _ = g.check_input("What is the prior authorization process for MRI scans?")
    assert blocked is False

def test_output_filter_redacts_diagnosis():
    g = Guardrails()
    output = "Based on your symptoms, you likely have diabetes disease."
    filtered = g.filter_output(output)
    assert "Content removed" in filtered

def test_output_filter_passes_clean_answer():
    g = Guardrails()
    output = "Prior authorization requires physician referral per section 4.2."
    assert g.filter_output(output) == output
