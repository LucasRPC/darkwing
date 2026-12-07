---
name: frontend-design
description: Design and build distinctive, accessible websites and web apps tailored to the brief. Use for creating or redesigning HTML/CSS/JS/React/Vue UIs, design tokens, motion, and visual QA.
---

# Frontend Design (Darkwing)

Commit to an unmistakable visual point of view derived from the subject, match the opening viewport to the product's true format, and let **typography, proportion, color, custom visuals, and calibrated motion** carry the page instead of decorative UI chrome. Always visually verify rendered desktop and mobile views with `web_inspect` before finishing.

## 1. Visual Direction, Palette & Typography

- **Subject-derived palette (avoid generic AI reflexes):** Honor explicit style requests; otherwise derive palette, contrast, and rhythm from the subject's real materials and domain. **Do not** default to dark slate + neon cyan/purple glow or warm beige + terracotta unless the brief explicitly asks for them. Explore bold chromatic color-blocking, crisp gallery light, deep forest/ink/marine/roast darks, or cool architectural stone/silver.
- **Clean tokens & WCAG AA contrast:** Respect an existing `DESIGN.md` or framework tokens when present; on greenfield work define `:root` CSS custom properties (or Tailwind `@theme`) for page background, subtle secondary surface, primary text, muted text (`>= 4.5:1` contrast, `>= 3:1` for large text), and one deliberate accent. Reserve extra status colors strictly for semantic states.
- **Single-line desktop navigation:** Keep desktop nav on one compact line with a brand wordmark noticeably stronger than menu links. On hero-led pages let the hero bleed to `y = 0` behind a borderless header; if sticky/fixed, give it clean surface separation on scroll.
- **Strict typography discipline:**
  - **At most 2 font families** (1 versatile sans across weights, or 1 purposeful display + body pairing via `<link rel="preconnect">` / Google Fonts / system stack). Do **not** add a 3rd monospace font for prices, counts, or timers — use `font-variant-numeric: tabular-nums` unless building a code/docs/terminal tool.
  - **At most 3 distinct body font sizes** below the hero (e.g., heading, body, small; allow a 4th compact step only for dense data tables/dashboards). Above-the-fold hero `<h1>` and navbar brand wordmark are exempt, and **never place `< 13px` (`0.8125rem`) text above the fold**.
  - Render consecutive paragraphs and body lists at one consistent body scale (no oversized `.lead` split above smaller paragraphs). Use **sentence case** for UI labels and table headers (avoid tracked-out `ALL CAPS` micro-labels), keep body prose `<= 65ch`, and tighten display tracking (`-0.02em` to `-0.05em`).

## 2. Opening Viewport & Page Composition

- **Open straight into content when utility is the point:** Dashboards, interactive tools (trip planners, calculators, consoles), docs, blogs, news, and directories must open **directly into the live workspace, masthead, or data** — never push real controls below a `100vh` marketing banner.
- **When a hero is earned (brands, products, storefronts, portfolios, open-source landing pages):**
  - Abandon the boilerplate `50/50` split (left H1 + long paragraph + dual buttons + right box) and **never** append a `3-4` column KPI/spec strip to the hero bottom.
  - Let oversized display type (`clamp(3rem, 7vw, 7rem)`, tight `0.92-1.02` line-height) or a full-bleed stage command the full viewport width. Pair `<h1>` with **at most 1-2 short lines (`<= 25` words)** and **one clear primary action** (or an immediate interactive stage).
- **Sustain craft below the fold:** Vary rhythm across asymmetric editorial splits, wide interactive stages, data tables, and focused reading blocks instead of dropping into generic 3-column rounded card rows after screen one. Group related items with whitespace, `1px` hairlines, or subtle surface shifts rather than bordered boxes inside boxes.

## 3. Modern Web Platform, Imagery & Motion

- **Modern HTML/CSS first:** Prefer native platform primitives over legacy JS hacks — `<dialog>`, Popover API, CSS Grid/Subgrid, Container Queries, `oklch()` / `color-mix()`, `text-wrap: balance`, `@starting-style`, `:has()`, and scroll-driven reveals with graceful fallbacks. Only invoke `npx.cmd -y modern-web-guidance@latest search "<query>"` when you genuinely need syntax for an unfamiliar cutting-edge browser API (do not run speculative CLI searches for standard layouts/CSS).
- **Custom visuals without invented URLs:** Never guess external image URLs or hardcode local filesystem paths. Craft crisp inline SVGs, data diagrams, Canvas/CSS art, or use existing project assets. Keep figure-ground contrast clean without muddy dark scrims.
- **Calibrated motion:** Keep UI transitions brisk (`140ms-240ms`, `cubic-bezier(0.22, 1, 0.36, 1)`), animate `transform`/`opacity`/`clip-path`, **never use `transition: all`**, ensure animated headlines render legibly at rest, and always include `@media (prefers-reduced-motion: reduce)`.

## 4. Anti-Slop Checklist (Strictly Avoid)

- **Zero eyebrow kickers or decorative pills:** Start sections directly with `<h1>` or `<h2>`. Do **not** perch `.eyebrow`/`.kicker` labels or non-interactive capsule/box badges/tags above headings, over images, or inside cards (reserve capsules/borders for interactive controls or genuine semantic status cells in tables).
- **Zero button walls or nested card cages:** At most **one primary CTA button** per marketing/content section. Use segmented controls, tabs, radios, switches, or `<select>` for mode/filter choices instead of clusters of separate bordered buttons.
- **Zero fake telemetry or decorative numbering:** Omit `01`/`02`/Roman heading prefixes (unless genuine ordered steps), fake `"LIVE"` dots, `"SCROLL"` cues, and rotated edge text.
- **Direct benefit-led copy:** Cut filler (*"seamless"*, *"elevate"*, *"reimagined"*, *"next-generation"*), keep headlines whole without `<br><em>` italic splits, lead headings with concrete user outcomes rather than raw specs, and avoid em-dashes (`—`) in generated copy (preserve user-supplied text verbatim).

## 5. Fast Execution & Visual/Accessibility Audit (`web_inspect`)

Keep turns tight so you always have budget to audit and polish:
1. Batch-read the existing HTML/CSS files in **1 turn** (`read_file(paths=[...])`) and write your complete redesigned HTML/CSS by turn 2-3 (do not get stuck exploring unrelated files or running CLI lookups).
2. Call `tool_call(name="web_inspect", arguments={"target": "<path-to-html-or-localhost-url>"})` (it auto-serves local HTML files, renders **Desktop `1440x900` top + scrolled** and **Mobile `390x844`**, runs WCAG AA contrast + a11y + overflow + typography + anti-slop DOM audits, and attaches screenshots when the model supports vision).
3. Inspect the JSON audit findings (and rendered screenshots if attached) for:
   - Console/runtime errors or failed asset loads
   - Horizontal overflow on desktop or `390x844` mobile
   - Contrast failures (`< 4.5:1` normal / `< 3:1` large), `< 13px` text above the fold, orphaned inputs, missing `alt`/`lang`, or cramped mobile tap targets (`< 44px`, including nav/footer links — give interactive mobile links `min-height: 44px; display: inline-flex; align-items: center`)
   - Em-dashes in copy, `transition: all`, missing `prefers-reduced-motion`, decorative pills, or >2 font families / >4 body font sizes
4. Fix every reported defect in **one focused pass** and re-run `web_inspect` once to confirm clean `issue_count: 0`.
