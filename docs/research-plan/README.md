# Research plans

## Active research plan

Use the [v1.9.6.1 errata and calibration supplement](route-ab/route-ab-implementation-plan-v1.9.6.1.pdf) with the main plan. It corrects the ICC columns, separates fourth- and sixth-order diagnostics, and specifies how synthetic calibration, tail computation and the long-window solver can proceed in parallel. See the [evidence and admission decisions](route-ab/v1.9.6.1-evidence.md).

The [Route A/B v1.9.6 plan](route-ab/route-ab-implementation-plan-v1.9.6.pdf) defines the ten-parameter TDC II study. The [item 05 sampling confirmations](../../results/research/route-b/v191-step05-acc-confirmations/README.md) apply to a fixed two-day pair with 60 real coordinates. The full two-day input has 4,740 real coordinates.

**Item 06.5a.** The [numerical handoff](../../results/research/route-b/v195-step065a-a800-handoff/README.md) covers all 52 development centers on the rebuilt reference. The original failures stand. The [fifth synthetic screen](../../results/research/route-b/v196-first-parallel/d2-round5/README.md) did not qualify a model. Round 6 is a proposal. Sections 112–121 require separate model admission, a fully costed independent design, and fresh moment and likelihood checks. Development B and confirmations A and B remain sealed.

**Acceleration and production.** Sections 122–133 apply the original numerical and scientific requirements to successive time and frequency domains. All ten parameters remain free. The [offline calculator](route-ab/v1.9.6-audit/schedule.html) tests the February 2027 schedule against workload and throughput assumptions. The five intermediate domains, measured capacity and independent controls determine whether 90-day production can start.

Item 07 tests independent inference gains. Item 08 separates time and bandwidth expansion before testing all three 90-day configurations. LC5.9 production sampling and the original P6.6.6 long chains remain paused.

[LaTeX source](route-ab/route-ab-implementation-plan-v1.9.6.tex) · [Evidence register](route-ab/v1.9.6-evidence.md) · [Diagnostic replay](route-ab/v1.9.6-audit/README.md) · [Build verification](route-ab/v1.9.6-verification.json) · [Index and archived plans through v1.9.5](route-ab/README.md)

## Current baseline

[Full-covariance Taiji baseline plan](full-covariance-baseline.md) defines the Figure 8 campaign and its runtime deliverables.

## Earlier Route B implementation plan (2026-10-20)

[Route B: score-based likelihood correction and A800 implementation plan](route-b-implementation-plan/route-b-research-and-server-implementation-plan.pdf) turns the teacher-provided methodology notes, meeting direction, fixed TaijiSGWB baseline, current reproduction evidence and server resource snapshot into gated experiments. See [source, provenance and verification](route-b-implementation-plan/README.md).

The PDF is in Chinese for research discussion; repository navigation and metadata are in English. This is a plan, not evidence that Route B or server deployment has been completed.

## Archived framework (2026-10-07)

The original PDF and standalone TeX source preserve the Chinese-language research framework and implementation plan, version 1.0 dated October 7, 2026. Their content is unchanged. `manifest.json` records the original archived hashes.

The October Route B plan documents the earlier parameter schedule and likelihood-correction design.
