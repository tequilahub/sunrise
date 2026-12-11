# graphical – circuit drawing

Draws tequila and sunrise circuits as publication-quality figures using [qpic](https://github.com/qpic/qpic) (LaTeX/TikZ under the hood).

- `draw(circuit, ...)` – render a circuit; it can show it in **spin** or **spatial-orbital** view, with symbolic or numeric angles, and group gates into named blocks.
- Each fermionic gate has its own symbol: triangles for the spins of excitations, hexagons for pairs, circles for `UR`, squares labelled $\phi$ for `Phase`, crossed spin triangles for `FSwap` and a box labelled $\mathcal{F}$ for `GenericFermionicOperation` (a box labelled G is a gate that is not fermionic).
- Controlled gates (`control=`, `anti_control=`) are joined by their line to their controls: dots, or half dots for single spins in the orbital view, see [controlled gates](../fermionic_operations/README.md).
- `qpic_to_pdf`, `qpic_to_png` – convert an existing `.qpic` file, with `qpic_visualization.qpic_to_matplotlib` as fallback when qpic is missing.

<p align="center"><img src="../fermionic_operations/example_circuit.png" width="320" alt="SPA circuit"/></p>

```python
import sunrise as sun

U = sun.FCircuit.from_edges(n_orb=4, edges=[(0, 1), (2, 3)])
sun.draw(U, filename="spa")  # -> spa.png (also shown inline in Jupyter)
```

The figures need `qpic` and LaTeX (`pdflatex`), plus ImageMagick (`convert`) for PNG. Without them, FCircuits are drawn with matplotlib (simpler figures, same gates and colors) and tequila circuits are printed as text.

**Gallery:** [spin view](../../../examples/circuit_visualizer/basic_features/basic_spin_view.pdf) · [spatial view](../../../examples/circuit_visualizer/basic_features/basic_spatial_view.pdf) · [numeric angles](../../../examples/circuit_visualizer/basic_features/basic_numeric.pdf) · [controlled gates](../../../examples/circuit_visualizer/controlled_gates/controlled_orbital_view.pdf) · [more examples](../../../examples/circuit_visualizer)
