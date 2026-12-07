---
name: extract-design-md
description: Extract, author, or lint a machine-readable DESIGN.md design system (YAML tokens + visual rationale) from frontend source code or an existing project.
---

# Extract & Lint DESIGN.md

Create or audit a project-root `DESIGN.md` file following Google's DESIGN.md specification: **YAML frontmatter design tokens** (normative exact values) paired with **Markdown rationale sections** (why those values exist and how to apply them).

## 1. Inspect Source Tokens First

Read the project's actual styling sources before writing tokens:
- `package.json` (framework, Tailwind, CSS-in-JS, component libraries)
- Global stylesheets (`styles.css`, `globals.css`, `index.css`, `:root` CSS custom properties, Tailwind `@theme` or `tailwind.config.*`)
- Entry HTML (`index.html`) for loaded font families and document structure
- Core UI components for buttons, inputs, surfaces, radii, elevation, and motion

Never invent unobserved tokens; mark genuinely absent dimensions as omitted.

## 2. Canonical `DESIGN.md` Structure

Put machine-readable tokens in YAML frontmatter (using `{colors.*}` / `{typography.*}` / `{rounded.*}` / `{spacing.*}` references for component sub-tokens), followed by `##` sections in canonical order:

```markdown
---
name: Project Design System
colors:
  background: "#..."
  surface: "#..."
  surface-container: "#..."
  primary: "#..."
  on-primary: "#..."
  on-surface: "#..."
  on-surface-variant: "#..."
  outline: "#..."
typography:
  display-lg:
    fontFamily: ...
    fontSize: 4rem
    fontWeight: "700"
    lineHeight: 1.0
    letterSpacing: -0.03em
  body-md:
    fontFamily: ...
    fontSize: 1rem
    fontWeight: "400"
    lineHeight: 1.6
rounded:
  sm: 4px
  md: 8px
  lg: 14px
spacing:
  unit: 8px
  section: 64px
motion:
  fast:
    duration: 180ms
    timingFunction: cubic-bezier(0.22, 1, 0.36, 1)
components:
  button-primary:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.on-primary}"
    rounded: "{rounded.md}"
    padding: 12px 20px
---

## Overview
## Colors
## Typography
## Layout & Spacing
## Elevation & Depth
## Shapes
## Motion & Micro-interaction
## Voice & Content Strategy
## Components
## Do's and Don'ts
```

## 3. Validate Deterministically

If Node/npx is available, lint `DESIGN.md` to verify zero broken token references and passing WCAG AA (`4.5:1`) contrast ratios:
- Windows: `npx.cmd -y -p @google/design.md designmd lint DESIGN.md`
- macOS/Linux: `npx -y -p @google/design.md designmd lint DESIGN.md`

Optional token export: `npx.cmd -y -p @google/design.md designmd export --format css-tailwind DESIGN.md`.
