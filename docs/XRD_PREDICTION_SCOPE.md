# XRD Prediction Scope

> 读者定位：本文件说明 `predict_xrd_peaks` 支持哪些物相、如何校验 CIF、哪些结果不能外推，
> 不是启动教程。部署与调用示例见 [操作指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md)，图型分析
> 边界见 [材料分析契约](MATERIALS_ANALYSIS_CONTRACT.md)。

`predict_xrd_peaks` does not infer a crystal from a chemical formula.

The previous implementation reused a fixed cubic `a=5.64 Å` cell and two
placeholder sites for every formula. That produced false precision, including
identical unphysical peak positions for SiO₂, NaCl and LiCoO₂.

The current implementation uses a local CIF phase catalog. A compact public
baseline is bundled with the source tree so a clean clone can run the XRD demo;
an operator-provided catalog under `data/` takes precedence when present:

```text
agent/resources/xrd/phase_catalog.json   # bundled fallback
agent/resources/xrd/cif/nacl_rock_salt.cif
agent/resources/xrd/cif/si_diamond.cif
agent/resources/xrd/cif/sio2_alpha_quartz.cif
```

The same three files may also be installed under `data/structures/` for
deployment-specific overrides; that runtime directory is intentionally ignored
by Git.

Each available entry records formula, phase, aliases, space group, conditions,
source identifier, CIF path and SHA-256. The tool verifies the checksum before
passing the CIF to pymatgen.

| Formula | Phase | Cell | Notes |
| --- | --- | --- | --- |
| NaCl | `rock-salt` | Fm-3m, a=5.6402 Å | unambiguous default |
| Si | `diamond` | Fd-3m, a=5.431 Å | unambiguous default |
| SiO₂ | `alpha-quartz` | P3₂21, a=4.9134 Å, c=5.4052 Å | must specify `alpha-quartz` |

For SiO₂, formula-only requests return `phase_selection_required`. Amorphous
silica normally produces a broad scattering halo rather than sharp Bragg
peaks. Cristobalite and tridymite are listed as recognized but not yet
implemented; they are not approximated using quartz or a generic cubic cell.

NaCl and silicon use complete symmetry-expanded conventional cells, so
systematic absences and HKL labels are correct. α-quartz calculations use the
published ambient lattice and oxygen/Si coordinates in its local CIF.

The output is ideal kinematic Cu-Kα powder diffraction with intensities
normalized to 100 for the strongest reflection. It does not model texture,
preferred orientation, strain, crystallite size, instrument broadening,
amorphous fractions or solid solutions, and it cannot replace a measured
pattern or Rietveld refinement.

Other formulas currently return `unsupported_phase_library` until a verified
crystal structure or CIF is supplied. A future CIF-backed path may calculate
those materials without falling back to a placeholder lattice.

## Optional Materials Project source

Local CIF is always the default. Materials Project is never queried
implicitly. An explicit request must provide both:

```text
source = "materials_project"
material_id = "mp-..."
```

The adapter requires:

```text
MATERIALS_PROJECT_API_KEY=<key>
```

The adapter uses Materials Project REST v2 through the project's normal HTTP
transport; it does not require the optional `mp-api` package. If the key is
absent, the tool returns `materials_project_not_configured` and makes no network
request. A returned MP structure is marked `dft_relaxed`, not experimental.

## Studio XRD page

`/studio` contains a dedicated XRD entry that:

- reads the local phase catalog;
- selects an explicit polymorph;
- displays `a/b/c`, angles, volume, density and space group;
- plots normalized Bragg sticks versus 2θ;
- lists 2θ, d-spacing, relative intensity, HKL and multiplicity;
- exports the peak table as CSV;
- enables the Materials Project source only when the API and client are ready.

The page uses the existing `tool.run` queue and SSE path. It does not alter
image, PDF, batch or ordinary chat routing. Text requests such as
`SiO2 alpha-quartz XRD` use a deterministic XRD branch only when the request
contains an XRD term and a chemical formula.
