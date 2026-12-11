import tequila as tq
from openfermion import FermionOperator

import sunrise as sn
from sunrise.graphical.qpic_visualization import qpic_to_matplotlib


def test_draw_without_qpic(tmp_path):
    U = sn.gates.FermionicExcitation([(0, 2), (1, 3)], "a")
    U.initial_state = tq.gates.X([0, 1])
    U += sn.gates.UC(0, 1, "b")
    U += sn.gates.UR(1, 2, 0.5)
    U += sn.gates.FermionicExcitation([(1, 2)], "d", reordered=True)
    U += sn.gates.FSwap(0, 2) + sn.gates.FSwap(0, 1) + sn.gates.PairFSwap(0, 1)
    G = FermionOperator("0^ 2") + FermionOperator("2^ 0")
    U += sn.gates.GenericFermionicOperation(G, "e")
    # spin orbital 7 (orbital 3 down) occupied and 4 (orbital 2 up) empty
    U += sn.gates.UX([(0, 2)], "f").add_controls(7, anti_control=4)
    # spin orbital 1 (orbital 0 down) is on the wire of the target 0
    U += sn.gates.UX([(0, 2)], "g", control=1)
    # a Phase holds the generic letter; the control 1 down is on the orbital of its target
    U += sn.gates.Phase(2, "h", control=3)
    U.export_to("circuit.qpic", filepath=str(tmp_path))
    qpic = (tmp_path / "circuit.qpic").read_text()
    # FSwap(0, 2): a crossed up triangle on orbitals 0 and 1, FSwap(0, 1): up and down on orbital 0,
    # the cross lowered from the middle of the bounding box to the centroid of the triangle
    up = "P:fill=white:shape=3 \\raisebox{-1.7pt}{\\scriptsize$\\times$}"
    down = "P:fill=white:shape=-3 \\raisebox{1.7pt}{\\scriptsize$\\times$}"
    assert f" a0 {up}  a1 {up} " in qpic
    assert f" a0 {up}  a0 {down} " in qpic
    # PairFSwap(0, 1): one gate, a cross on each orbital as the qubit SWAP
    cross = "\\draw[thick](-4pt,-4pt)--(4pt,4pt);\\draw[thick](-4pt,4pt)--(4pt,-4pt);"
    assert (
        f'a0 P:fill=white:shape=0:operator="{cross}" a1 P:fill=white:shape=0:operator="{cross}"'
        in qpic
    )
    # orbital view: the half dot of the spin with the condition, top for spin up and bottom
    # for spin down, black occupied, white empty
    op = 'P:fill=white:shape=0:operator="\\draw'
    assert f'a2 {op}[fill=white](-3pt,0pt)arc(180:0:3pt)--cycle;"' in qpic
    assert f'a3 {op}[fill=black](-3pt,0pt)arc(180:360:3pt)--cycle;"' in qpic
    # a control on the other spin of a target's orbital: its half dot hangs under the target
    # touching the edge of the triangle, 5.2 pt below the wire, and of the square, 6 pt
    assert f'a0 {op}[fill=black](-3pt,-5.19615pt)arc(180:360:3pt)--cycle;"' in qpic
    assert f'a1 {op}[fill=black](-3pt,-6pt)arc(180:360:3pt)--cycle;"' in qpic
    assert " a1 P:fill=unia:shape=4 \\textcolor{black}{$\\mathcal{F}$}" in qpic
    # spin view: a dot, here on the wire between the targets 0 and 2
    U.export_qpic("spin", filepath=str(tmp_path), show_spatial_orbitals=False)
    spin = (tmp_path / "spin.qpic").read_text()
    assert " a1 P:fill=black:shape=2:size=6 {}" in spin
    # with interleaved wires for up-then-down gates too: 1 and 2 are 1 up and 2 up
    assert " a2 P:fill=unia!80!white:shape=3 \\textcolor{black}{}  a4 " in spin
    for ftype in ("png", "pdf"):
        qpic_to_matplotlib("circuit", str(tmp_path), ftype)
        assert (tmp_path / f"circuit.{ftype}").stat().st_size > 0
