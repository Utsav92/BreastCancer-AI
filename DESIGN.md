---
name: BreastCancer AI
description: A local research ledger with inspectable evidence and measured experiments.
colors:
  primary: "#a0ddc7"
  primary-hover: "#b7edd8"
  on-primary: "#142d24"
  canvas: "#101416"
  rail: "#121719"
  panel: "#171d20"
  divider: "#2a3337"
  text: "#e5ebed"
  muted: "#9caeb5"
  selected: "#22342e"
  status-mint-bg: "#22382f"
  status-mint-text: "#a9dfc8"
  status-amber-bg: "#3a3123"
  status-amber-text: "#e0c49b"
typography:
  headline:
    fontFamily: "Manrope Variable, Segoe UI, sans-serif"
    fontSize: "29px"
    fontWeight: 600
    lineHeight: 1.25
    letterSpacing: "-0.035em"
  title:
    fontFamily: "Manrope Variable, Segoe UI, sans-serif"
    fontSize: "15px"
    fontWeight: 600
    letterSpacing: "-0.015em"
  body:
    fontFamily: "Segoe UI, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: "12px"
    fontWeight: 400
  label:
    fontFamily: "Segoe UI, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: "11px"
  compact-label:
    fontFamily: "Segoe UI, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: "10px"
rounded:
  tag: "5px"
  control: "6px"
  inset: "7px"
  panel: "9px"
spacing:
  compact: "8px"
  control: "12px"
  mobile: "16px"
  panel: "20px"
  grid: "22px"
components:
  button-primary:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.on-primary}"
    rounded: "{rounded.control}"
    padding: "10px 13px"
  button-primary-hover:
    backgroundColor: "{colors.primary-hover}"
  button-secondary:
    backgroundColor: "#1a2226"
    textColor: "#d6e0e4"
    rounded: "{rounded.control}"
    padding: "10px 13px"
  input:
    backgroundColor: "#121b1f"
    textColor: "#d8e5eb"
    rounded: "{rounded.control}"
    padding: "10px 12px"
  panel:
    backgroundColor: "{colors.panel}"
    rounded: "{rounded.panel}"
  navigation-selected:
    backgroundColor: "{colors.selected}"
    textColor: "{colors.primary}"
    rounded: "{rounded.control}"
    padding: "11px 12px"
  status-mint:
    backgroundColor: "{colors.status-mint-bg}"
    textColor: "{colors.status-mint-text}"
    rounded: "{rounded.tag}"
    padding: "4px 8px"
---

# Design System: BreastCancer AI

## Overview

**Creative North Star: "The Local Research Ledger"**

The local research ledger turns a laboratory notebook into a dark operating console. Charcoal instrument panels hold cool white measurements, while pale mint identifies available actions and selected evidence. The interface is dense because researchers compare records, sample provenance, and measured outcomes in the same working session.

The visual hierarchy gives real source images, tables, and limitations equal credibility. Manrope headings distinguish the workspace from its system-sans instruments; restrained borders and tonal surfaces organize it without decorative elevation.

**Key Characteristics:**
- Charcoal surfaces with pale mint actions and cool white text.
- Compact, legible measurements and explicitly subordinate metadata.
- Flat instrument panels, quiet dividers, and authentic research imagery.

## Colors

The palette is a charcoal neutral field with a pale mint action accent and a restrained amber state vocabulary; exact normative values are in the frontmatter.

### Primary

- **Pale Mint** (`primary`): primary actions, active navigation, model score emphasis, and available states. Its lighter hover sibling makes button response visible.
- **Deep Mint Ink** (`on-primary`): readable text over the filled primary action.

### Secondary

- **Muted Amber** (`status-amber-text`, `status-amber-bg`): acquisition requirements and exploratory experiment conditions. This is a semantic status color, not an additional action accent.

### Neutral

- **Charcoal Canvas** (`canvas`): workspace background.
- **Near-black Rail** (`rail`): sidebar and topbar.
- **Instrument Charcoal** (`panel`): recurring panel and overview surfaces.
- **Quiet Slate** (`divider`): panel boundaries, grid dividers, and structural rules.
- **Cool White** (`text`): root text foreground.
- **Muted Blue-gray** (`muted`): supporting context and metadata.
- **Selected Green Charcoal** (`selected`): active navigation; the status mint pair expresses availability on compact badges.

**The Instrument Accent Rule.** Use pale mint for primary actions, selection, and available states; retain amber for acquisition or exploratory states. Status always carries words as well as color.

## Typography

**Display Font:** self-hosted Manrope Variable, with Segoe UI and sans-serif fallbacks. It is imported from `@fontsource-variable/manrope` in the frontend entry point and applied to headings and brand.

**Body Font:** Segoe UI, followed by the platform sans-serif stack.

**Character:** the heading face is clean and deliberate; controls, data, and longer research notes remain quiet instruments. Tabular numerals align numerical comparisons.

### Hierarchy

- **Headline:** the page title uses the frontmatter headline role. It grows to (32px) above the large-screen breakpoint and becomes (26px) on mobile.
- **Title:** panel headings use the title role; mobile panel headings use (14px). General third-level headings are (14px), while workflow step titles use the body size with stronger weight.
- **Body:** primary controls, navigation, dataset entries, model names, and experiment cells use the body size. Buttons use weight (600); dataset names use weight (500). Research paragraphs commonly use line-height (1.7–1.8); limitations prose is capped at (65ch).
- **Label:** notes and supporting panel text use the label role with line-height (1.6). Compact column labels, badges, and source-image overlays use the compact-label role. Column headings use weight (500) and subtle tracking.
- **Measurements:** overview values use (27px), weight (600), and line-height (1); compact widths reduce them to (25px), then (24px). Inline metric cells use tabular numerals.

**The Readable Ledger Rule.** Keep primary controls and data at the shipped 12px role. Use 10–11px for subordinate metadata and column labels, preserving a separate heading hierarchy.

## Layout

The desktop shell reserves a fixed left rail (244px) and gives the remaining width to the workspace. A topbar (71px) separates global context from content. Main content has horizontal padding (34px), top padding (31px), and a maximum width (1770px).

Panels align on practical data grids with gaps around (20–22px). The overview pairs a flexible ledger with a source-image column (320px), growing to (360px) at the large-screen breakpoint. The metric strip begins with four columns. Repeated panel interiors use padding around (20px); borders and table rows carry alignment instead of empty decorative space.

At (1250px) and below, the rail narrows to (218px), main gutters become (23px), and the ledger omits its modality column. At (980px) and below, the rail becomes an icon strip (72px), principal comparison grids stack, the metric strip becomes two columns, and the ledger restores the modality column. Accessible navigation labels remain available when visible labels disappear.

At (640px) and below, navigation moves into a horizontal scrolling header, main gutters become (16px), most grids stack, and the ledger omits modality again. Dataset rows retain primary text sizing and expand vertically. Experiment tables retain a minimum width (850px) inside horizontal scroll containers. The body supports a minimum viewport width (360px).

## Elevation & Depth

Depth comes from the dark canvas, slightly lighter panels, green-tinted selected surfaces, and hairline dividers. Source-image wells use near-black backgrounds so public ultrasound images remain the focal material. Panels and controls have no box shadows.

**The Tonal Panel Rule.** Separate instruments with surface tone and thin borders. The shipped system has no box-shadow vocabulary.

## Shapes

The geometry is restrained and rectangular: panels use the panel radius, controls use the control radius, and tags use the compact tag radius. Insets and visualization wells use small rounded corners. Thin (1px) borders define instruments. Circles are reserved for avatars, small status dots, and active markers. Images are contained inside their wells rather than cropped into decorative shapes.

## Components

### Buttons

Compact instrument controls with a clear primary action. Primary buttons use Pale Mint and Deep Mint Ink; secondary buttons use a dark slate fill and visible border. Padding is specified in the frontmatter and the shipped minimum height is (40px). Primary hover becomes lighter mint; secondary hover becomes lighter slate. Disabled controls use opacity (0.45) and the not-allowed cursor. Text actions use mint without a filled enclosure.

All buttons and links receive a mint focus outline (2px) with offset (4px). This is a keyboard state, not a shadow.

### Chips

Compact, gently rounded status labels pair words with a small current-color dot. Mint communicates availability; amber identifies acquisition or exploratory state; neutral slate supports general metadata. The standard type is the compact-label role, with padding from the frontmatter. They are status indicators rather than filter controls.

### Cards / Containers

Instrument panels combine the panel surface, divider border, and panel radius. Headers place a title and optional explanatory subtitle opposite a relevant action. Content padding is generally near the panel spacing token, with table or image regions fitted to their content. Panels use tonal separation without elevation effects.

### Inputs / Fields

Dark fields have a slate border (1px), control radius, padding from the frontmatter, and body-size text. Labels sit above controls with a gap (9px). Native select behavior and numeric inputs remain intact. Keyboard focus uses the shared mint outline. Mobile toolbars stack their fields for full-width access.

### Navigation

Module navigation pairs Phosphor SVG icons with body-size labels. Default items are muted; hover adds a lighter charcoal surface; active items use the selected surface, mint text, and an optional small marker. Items have a minimum height (43px), increasing to (44px) in the compact rail. Each module button carries an accessible name and the current module uses `aria-current="page"`.

### Dataset and experiment ledgers

Rows use thin dividers and quiet shaded header bands. Dataset cells keep names, source links, local counts, and acquisition state aligned. Numeric results use tabular figures. Experiment rows tint on hover and use a green surface when selected; measured results remain tied to task and dataset context.

### Source-image instruments

Public-source images use `object-fit: contain` inside dark bordered wells, with small overlays for source annotation or scale. Sample metadata stays outside or beneath the image rather than becoming a decorative image caption. Source images, reference masks, and actual model output retain distinct headings and provenance.

Loading spinners turn once per second with linear timing. The reduced-motion media query suppresses animation and automatic smooth scrolling. No general entrance-animation or transition vocabulary is established.

## Do's and Don'ts

### Do:

- **Do** pair measured values with dataset, task, run, and validation context.
- **Do** preserve visible focus outlines and accessible names when navigation collapses to icons.
- **Do** use real source images with containment so the full image stays inspectable.
- **Do** let wide experiment tables scroll on small screens.

### Don't:

- **Don't** turn unavailable evidence into a successful-looking metric or image.
- **Don't** use color as the only explanation of status.
- **Don't** introduce decorative shadows into the flat panel hierarchy.
- **Don't** promote the remaining tiny auxiliary text or uppercase navigation captions into new display patterns.
