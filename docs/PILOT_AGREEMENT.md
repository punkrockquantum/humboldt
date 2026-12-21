# Pilot agreement template

A short schedule to attach to a pilot order form. It fixes, before the pilot starts, how success is measured and what happens when it is met. The same criteria go into the console's **Pilot** page, which tracks them live and prints them on the pilot report. Have your lawyer review it before use; this is not legal advice.

## 1. Parties and period

- **Customer:** ___
- **Pilot period:** ___ to ___ (normally 90 days)
- **Pilot fee:** ___ (e.g. $50,000), payable ___. Refunded in full if the success criteria are not met.

## 2. Scope

- **Traffic in scope:** ___ (e.g. agent API traffic for model ___ in regions ___)
- **Servers in scope:** ___ (sites, GPU types, count)
- **Data-residency rules:** ___ (e.g. EU callers served only from EU sites)
- Humboldt runs in the customer's environment. Prompts and responses are not stored (see the trust document).

## 3. Rollout

| Stage | Share of conversations on Humboldt | Moves on when |
|---|---|---|
| Shadow | 0%, decisions recorded only | 1 week, or the customer approves |
| Canary | ___% (e.g. 5%) | 1 week with the safety switch not tripped |
| Measurement | ___% (e.g. 50%), the rest is the control group | Until the minimum requests or the end date |

**Safety switch:** all traffic returns to the current setup automatically if Humboldt's p95 time to first token is more than ___% (e.g. 20%) worse than the control's with 90% confidence (at least 20 conversations per side), or its error rate exceeds ___% (e.g. 2%), once each side has ___ requests. Either party may also press Stop at any time.

## 4. Success criteria

- **Measure:** ___, taken at the gateway. One of: p99, p95 or median time to first token; mean full response time (waiting plus generating); or median workflow completion time (only if the customer's application sends a workflow ID and reports when each workflow ends).
- **Control group:** the customer's current routing (___), running at the same time on the same servers, split by workflow where the application sends a workflow ID, otherwise by session.
- **Target:** at least ___% (e.g. 20%) better than the control group.
- **Minimum evidence:** ___ requests per side (e.g. 5,000), from at least 30 conversations per side.
- **Decision rule:** the target is met if the measured improvement reaches the target and the whole 95% confidence range (400 bootstrap resamples of whole conversations, because calls within one conversation are not independent) is an improvement. It is not met if the 95% range excludes the target. Otherwise collection continues until the end date, and the result at the end date stands.
- **Evidence:** the pilot report produced by the gateway, with the raw timing data available to the customer.

## 5. Conversion

If the target is met, the customer moves to: ___ (e.g. an annual licence at 20% of measured GPU savings, minimum $250,000 a year, starting ___). The pilot fee is credited against the first year.

If the target is not met, the pilot fee is refunded and either party may end the engagement without further obligation.

## 6. Support during the pilot

- **Contact:** ___, response within ___ hours (business days) and ___ hours (production incidents).
- **Escalation:** the safety switch and Stop return all traffic to the current setup at once, without waiting for support.
