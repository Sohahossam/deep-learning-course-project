# Deep Learning for Coastal Visibility and Wave Forecasting

Upload the source ZIP directly to Overleaf. Select main.tex and pdfLaTeX, then recompile from scratch. The student paper follows the supplied course PDF example. The official editable class was unavailable. Sections 1–6 end on page 7. The remaining pages contain declarations, references and appendices.

For a local build in the source directory, use TeX Live with the standard recommended and extra LaTeX packages, Times and Latin Modern fonts.

    pdflatex main
    bibtex main
    pdflatex main
    pdflatex main
    pdflatex main

Use springer.tex as the root for the named Springer LNCS version or anonymous.tex for a blind course PDF. Change the job name in all five commands when switching versions. Share only the compiled blind PDF for anonymous review. The source identifies the authors. The Springer class and style are distributed under the terms in LLNCS.md.

The figures and tables are ready to compile. Regeneration scripts, records and model weights are in the separate full code archive.
