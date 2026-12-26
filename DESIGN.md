# Design system: Modern Professional Enterprise

Source of truth for values: `src/brisk/dashboard/design-tokens.css` (CSS variables) and `src/brisk/dashboard/.streamlit/config.toml` (Streamlit theme). Never hard-code hex, px or font values elsewhere; Plotly colours are read from the tokens file.

## Colour
- Page `#f8f9fa`, cards `#ffffff`, border `#e9ecef`, stronger border `#d1d5db`, track `#f1f3f5`, gray bars `#e5e7eb`.
- Brand blue `#3b82f6` (hover `#2563eb`, tint `#eff6ff`). Text `#212529`, secondary `#868e96`.
- Status: success `#10b981`, warning `#f59e0b`, danger `#ef4444`.

## Type
Inter for UI, JetBrains Mono for logs. Headings 14px semibold, body 13px, logs 12px, metric titles 10px uppercase, metric values 30px semibold.

## Shape and effects
Cards 8px radius, buttons and inputs 6px. Card shadow `0 1px 3px rgba(0,0,0,.1)`, input shadow `0 1px 2px rgba(0,0,0,.05)`. 200ms transitions. 24px gutters.

## Layout
256px white sidebar (brand, Lucide-style nav, AI settings, profile card), header (title, data-status badge, range control, Export), 4-column metric cards with blue sparklines, analytics row (2/3 grouped bars + 1/3 alerts and donut), tables in cards, monospace event stream.

## Charts
Dashed grids (4px), gray = earlier, blue = now, red dashed line = elevated threshold (75). Donut: 12px stroke, centre value, uppercase caption.
