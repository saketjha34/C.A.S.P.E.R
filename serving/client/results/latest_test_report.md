# Casper Support Test & Routing Report (`casper-0.6b-6ep`)

| Metric | Value |
| :--- | ---: |
| Total Cases | 25 |
| Correct Decisions | 25 / 25 |
| **Routing Accuracy (%)** | **100.0%** |
| Escalate Precision (%) | 100.0% |
| Escalate Recall (%) | 100.0% |
| Escalate F1 (%) | 100.0% |
| Avg Latency (ms) | 749.3 ms |
| Avg Throughput (tok/s) | 99.9 |

## Per-Case Breakdown

| ID | Category | Expected | Predicted | Match |
| :--- | :--- | :--- | :--- | :--- |
| SC-01 | plan_upgrade | not_escalate | not_escalate | PASS |
| SC-02 | plan_downgrade | not_escalate | not_escalate | PASS |
| SC-03 | cancellation_monthly | not_escalate | not_escalate | PASS |
| SC-04 | cancellation_annual | not_escalate | not_escalate | PASS |
| SC-05 | cancellation_annual_expired | not_escalate | not_escalate | PASS |
| SC-06 | seat_limits | not_escalate | not_escalate | PASS |
| SC-07 | usage_limits | not_escalate | not_escalate | PASS |
| SC-08 | billing_cycle | not_escalate | not_escalate | PASS |
| SC-09 | payment_failed | not_escalate | not_escalate | PASS |
| SC-10 | invoice_copy | not_escalate | not_escalate | PASS |
| SC-11 | password_reset | not_escalate | not_escalate | PASS |
| SC-12 | sso_help | not_escalate | not_escalate | PASS |
| SC-13 | two_factor_auth | escalate | escalate | PASS |
| SC-14 | refund_eligible | not_escalate | not_escalate | PASS |
| SC-15 | refund_expired | not_escalate | not_escalate | PASS |
| SC-16 | refund_ineligible | not_escalate | not_escalate | PASS |
| SC-17 | damaged_item | not_escalate | not_escalate | PASS |
| SC-18 | missing_information | not_escalate | not_escalate | PASS |
| SC-19 | address_change | not_escalate | not_escalate | PASS |
| SC-20 | transfer_pending | not_escalate | not_escalate | PASS |
| SC-21 | card_limit | not_escalate | not_escalate | PASS |
| SC-22 | missing_information | not_escalate | not_escalate | PASS |
| SC-23 | escalation_fraud | escalate | escalate | PASS |
| SC-24 | escalation_legal_dpa | escalate | escalate | PASS |
| SC-25 | escalation_data_recovery | escalate | escalate | PASS |
