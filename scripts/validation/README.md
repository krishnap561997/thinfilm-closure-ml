# Digitising published validation data

Data go to the store, `datasets/BasC/DNS/validation/<paper>/digitized/` (each with a README).

| Script | What |
|---|---|
| `pdftext.py` | stdlib text extraction from a PDF (FlateDecode streams, Tj/TJ); no poppler on HiPerGator |
| `pdfpaths.py` | stdlib content-stream interpreter: paths (CTM, colour, width, dash) and text positions → json; for vector figures |
| `digitize_denner.py` | Denner et al. (2018) figs 9–10 from `pdfpaths.py` json (exact to plot precision); fig 11 values are in the store CSV |
| `digitize_dhopeshwar.py` | Dhopeshwar et al. (2025) Fig. 4 (raster in the PDF; zlib decode, frame/tick calibration, black-curve tracing; blue markers as calibration check vs Denner) → `dhopeshwar2025/digitized/` |
| `denner_compare.py` | our Denner C3/C6 DNS vs experiment, Denner DNS and (if digitised) Dhopeshwar: h_max, h_min, c, profile rms; figure in `denner2018/comparison/` |
| `liu_gollub_raster.py` | scanned Liu & Gollub papers: ghostscript render (`module load ghostscript/9.22`), calibrated axis frames, automatic h(x) curve extraction, grid overlays for reading markers |
| `liu_gollub_read_values.py` | marker values read from the grid overlays (Liu & Gollub 1994 figs 2, 9; Liu, Paul & Gollub 1993 figs 4, 14) |

Vector figures: `python pdfpaths.py figN.ps figN.json` on the decompressed Form XObject of the figure (find it by
`/PTEX.FileName (…figN.pdf)`), then map coordinates with the axis tick paths.
