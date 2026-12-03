# media

Static assets (images, diagrams, GIFs) used by the `qb1` documentation: `README.md` and files under
`docs/`.

## Conventions

- **Naming:** lowercase `kebab-case`, descriptive of the content, e.g. `control-stack.svg`,
  `world-model-planning.gif`.
- **Formats:** `.svg` for diagrams, `.png` for screenshots and raster figures, short `.gif` / `.mp4` for
  demos.
- **Size:** keep each file under 1 MB. Host heavier material (robot videos, raw captures) elsewhere and
  link to it.
- **Theme:** assets should stay legible on both light and dark GitHub themes.
- **Licensing:** only commit assets you may distribute under the repository licence. The Stalium AI logo
  is a trademark of Stalium AI and is not covered by the Apache-2.0 licence of the code.

## Referencing from docs

Use repository-relative paths so images render on GitHub:

```markdown
<!-- from README.md -->
![control stack](media/control-stack.svg)

<!-- from a file in docs/source/ -->
![control stack](../../media/control-stack.svg)
```

## Assets

- `readme/banner.png`: the banner at the top of the root `README.md` (Stalium AI logo).
- `stalium-logo.png`: the Stalium AI logo, original framing.
