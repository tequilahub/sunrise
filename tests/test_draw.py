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
    U.export_to("circuit.qpic", filepath=str(tmp_path))
    qpic = (tmp_path / "circuit.qpic").read_text()
    # FSwap(0, 2): a crossed up triangle on orbitals 0 and 1, FSwap(0, 1): up and down on orbital 0
    assert (
        " a0 P:fill=white:shape=3 $\\times$  a1 P:fill=white:shape=3 $\\times$ " in qpic
    )
    assert (
        " a0 P:fill=white:shape=3 $\\times$  a0 P:fill=white:shape=-3 $\\times$ "
        in qpic
    )
    assert "{$\\mathcal{F}$}" in qpic
    for ftype in ("png", "pdf"):
        qpic_to_matplotlib("circuit", str(tmp_path), ftype)
        assert (tmp_path / f"circuit.{ftype}").stat().st_size > 0
