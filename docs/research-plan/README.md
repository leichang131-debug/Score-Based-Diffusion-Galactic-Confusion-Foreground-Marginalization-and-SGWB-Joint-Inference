# Research plans

## Active research plan

The [Route A/B v1.9.5 plan](route-ab/route-ab-implementation-plan-v1.9.5.pdf) defines the ten-parameter TDC II study. The [item 05 sampling confirmations](../../results/research/route-b/v191-step05-acc-confirmations/README.md) apply to a fixed two-day pair with 60 real coordinates. The full two-day input has 4,740 real coordinates.

**Item 06.5a.** The cumulative plan preserves the v1.9.4 requirements for the [52-center numerical replay](../../results/research/route-b/v193-step065a-formal-execution/README.md), joint whitening bounds, computational cost, model calibration and tail precision. The [initial full-band screen](../../results/research/route-b/v193-step065a/README.md) missed the stratified moment requirements. The new diagnostics do not authorize 06.5b. Development B and confirmations A and B remain sealed.

**Acceleration and production.** Sections 95–111 define exact template reuse, blocked proposals, delayed acceptance, resource tests and independent validation. Both spectral shapes remain free in the joint posterior. The [replay](route-ab/v1.9.5-audit/README.md) separates local timing from projected savings. February 2027 is a planning target. Admission depends on evidence in each domain.

Item 07 tests independent inference gains. Item 08 separates time and bandwidth expansion before testing all three 90-day configurations. LC5.9 production sampling and the original P6.6.6 long chains remain paused.

[LaTeX source](route-ab/route-ab-implementation-plan-v1.9.5.tex) · [Evidence register](route-ab/v1.9.5-evidence.md) · [Diagnostic replay](route-ab/v1.9.5-audit/README.md) · [Build verification](route-ab/v1.9.5-verification.json) · [Index and archived plans through v1.9.4](route-ab/README.md)

## Current baseline

[Full-covariance Taiji baseline plan](full-covariance-baseline.md) defines the Figure 8 campaign and its runtime deliverables.

## Earlier Route B implementation plan (2026-10-20)

[Route B: score-based likelihood correction and A800 implementation plan](route-b-implementation-plan/route-b-research-and-server-implementation-plan.pdf) turns the teacher-provided methodology notes, meeting direction, fixed TaijiSGWB baseline, current reproduction evidence and server resource snapshot into gated experiments. See [source, provenance and verification](route-b-implementation-plan/README.md).

The PDF is in Chinese for research discussion; repository navigation and metadata are in English. This is a plan, not evidence that Route B or server deployment has been completed.

## Archived framework (2026-10-07)

The original PDF and standalone TeX source preserve the Chinese-language research framework and implementation plan, version 1.0 dated October 7, 2026. Their content is unchanged. `manifest.json` records the original archived hashes.

The October Route B plan documents the earlier parameter schedule and likelihood-correction design.
