"""Build publication-grade native .drawio architecture and mechanism diagrams
for Neurocomputing Revision R2 using relative paths only.
"""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parent


class DrawioBuilder:
    """Minimal deterministic mxGraph XML builder with parent-child container support."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.cells: list[str] = []
        self._next_id = 2

    def new_id(self) -> str:
        cid = str(self._next_id)
        self._next_id += 1
        return cid

    def add_vertex(
        self,
        value: str,
        x: float,
        y: float,
        w: float,
        h: float,
        style: str,
        parent: str = '1',
    ) -> str:
        cid = self.new_id()
        val_esc = escape(value, {'"': '&quot;'})
        self.cells.append(
            f'<mxCell id="{cid}" value="{val_esc}" style="{style}" vertex="1" parent="{parent}">'
            f'<mxGeometry x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" as="geometry"/>'
            f'</mxCell>'
        )
        return cid

    def add_edge(
        self,
        source: str,
        target: str,
        style: str,
        value: str = '',
        points: list[tuple[float, float]] | None = None,
        parent: str = '1',
    ) -> str:
        cid = self.new_id()
        val_esc = escape(value, {'"': '&quot;'})
        pts_xml = ''
        if points:
            pts = ''.join(f'<mxPoint x="{px:g}" y="{py:g}"/>' for px, py in points)
            pts_xml = f'<Array as="points">{pts}</Array>'
        self.cells.append(
            f'<mxCell id="{cid}" value="{val_esc}" style="{style}" edge="1" parent="{parent}" '
            f'source="{source}" target="{target}">'
            f'<mxGeometry relative="1" as="geometry">{pts_xml}</mxGeometry>'
            f'</mxCell>'
        )
        return cid

    def to_xml(self) -> str:
        body = ''.join(self.cells)
        return (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<mxfile host="Electron" agent="neurocomputing-figure-builder" version="24.7.17">\n'
            '  <diagram id="page-1" name="Page-1">\n'
            f'    <mxGraphModel dx="1100" dy="700" grid="1" gridSize="4" guides="1" tooltips="1" '
            f'connect="1" arrows="1" fold="1" page="1" pageScale="1" '
            f'pageWidth="{self.width}" pageHeight="{self.height}" math="0" shadow="0" background="#FFFFFF">\n'
            '      <root><mxCell id="0"/><mxCell id="1" parent="0"/>'
            f'{body}'
            '</root>\n'
            '    </mxGraphModel>\n'
            '  </diagram>\n'
            '</mxfile>\n'
        )


ZONE_STYLE = (
    'rounded=1;arcSize=4;html=1;whiteSpace=wrap;container=1;pointerEvents=0;'
    'dashed=1;dashPattern=6 4;strokeWidth=1.3;shadow=0;fontFamily=Arial;'
    'fontSize=15.5;fontStyle=1;fontColor=#1E293B;verticalAlign=top;align=left;'
    'spacingLeft=12;spacingTop=8;'
)
BOX_BASE = (
    'rounded=1;arcSize=8;html=1;whiteSpace=wrap;strokeWidth=1.4;shadow=0;'
    'fontFamily=Arial;fontColor=#1E293B;verticalAlign=middle;align=center;'
)
CIRCLE_OP = (
    'ellipse;html=1;whiteSpace=wrap;aspect=fixed;strokeWidth=1.5;shadow=0;'
    'fontFamily=Arial;fontStyle=1;verticalAlign=middle;align=center;'
)
PILL_STYLE = (
    'rounded=1;arcSize=50;html=1;whiteSpace=wrap;strokeWidth=1.2;shadow=0;'
    'fontFamily=Arial;verticalAlign=middle;align=center;'
)
TEXT_CLEAN = (
    'text;html=1;whiteSpace=wrap;fillColor=none;strokeColor=none;shadow=0;'
    'fontFamily=Arial;fontColor=#1E293B;'
)
EDGE_ORTHO = (
    'edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;jettySize=auto;html=1;'
    'jumpStyle=arc;jumpSize=7;shadow=0;fontFamily=Arial;fontSize=12;fontColor=#1E293B;'
    'endArrow=classic;endFill=1;endSize=6;'
)
EDGE_STRAIGHT = (
    'edgeStyle=none;html=1;shadow=0;fontFamily=Arial;fontSize=11.5;fontColor=#1E293B;'
    'endArrow=classic;endFill=1;endSize=5;'
)

BLUE_F, BLUE_S = '#EBF4FC', '#0072B2'
AMBER_F, AMBER_S = '#FFF4DE', '#C47D00'
VERM_F, VERM_S = '#FFF1EB', '#D55E00'
GREEN_F, GREEN_S = '#E8F7F0', '#009E73'
PURP_F, PURP_S = '#F6EDF4', '#A65D88'
SLATE_F, SLATE_S = '#F1F5F9', '#64748B'


def build_08_nbfnet_arch() -> None:
    b = DrawioBuilder(960, 412)

    zA = b.add_vertex('A. Session Graph', 14, 54, 228, 314, ZONE_STYLE + 'fillColor=#F3F8FD;strokeColor=#9CBAD8;')
    zB = b.add_vertex('B. Query Boundary', 258, 54, 190, 314, ZONE_STYLE + 'fillColor=#FEF9EE;strokeColor=#D9BD8A;')
    zC = b.add_vertex('C. Gated Propagation', 464, 54, 288, 314, ZONE_STYLE + 'fillColor=#F6F2FB;strokeColor=#B7A4D8;')
    zD = b.add_vertex('D. Readout & Eval', 768, 54, 178, 314, ZONE_STYLE + 'fillColor=#EDF8F3;strokeColor=#90CBB3;')

    n_q = b.add_vertex(
        "<b>Query</b><br/><font style='font-size:12px'>384-d</font>",
        16, 40, 68, 40,
        BOX_BASE + f'fillColor={VERM_F};strokeColor={VERM_S};fontSize=13;',
        parent=zA,
    )
    b.add_vertex('', 112, 34, 104, 34, BOX_BASE + 'fillColor=#F8FAFC;strokeColor=#94A3B8;strokeWidth=1.0;', parent=zA)
    b.add_vertex('', 107, 39, 104, 34, BOX_BASE + 'fillColor=#F8FAFC;strokeColor=#94A3B8;strokeWidth=1.0;', parent=zA)
    n_sess = b.add_vertex(
        "<b>Sessions</b><br/><font style='font-size:11.5px'>no timestamps</font>",
        102, 44, 104, 36,
        BOX_BASE + f'fillColor={BLUE_F};strokeColor={BLUE_S};fontSize=13;',
        parent=zA,
    )
    n_e5 = b.add_vertex(
        "<b>Frozen E5-small-v2</b><br/><font style='font-size:12px'>cosine <i>s<sub>v</sub></i> &amp; proj. <i>q</i> (384&rarr;16)</font>",
        16, 98, 200, 44,
        BOX_BASE + f'fillColor={PURP_F};strokeColor={PURP_S};fontSize=13;',
        parent=zA,
    )
    n_sg = b.add_vertex(
        '',
        16, 158, 200, 144,
        'rounded=1;arcSize=6;html=1;whiteSpace=wrap;container=1;pointerEvents=0;'
        'fillColor=#FFFFFF;strokeColor=#B4CAE0;strokeWidth=1.2;shadow=0;',
        parent=zA,
    )
    b.add_vertex(
        '<b>Session Graph (3 Relations)</b>',
        6, 3, 188, 20,
        TEXT_CLEAN + 'fontSize=12;align=center;verticalAlign=top;',
        parent=n_sg,
    )
    g1 = b.add_vertex('<i>v</i><sub>1</sub>', 16, 28, 26, 26, CIRCLE_OP + f'fillColor={BLUE_F};strokeColor={BLUE_S};fontSize=12;', parent=n_sg)
    g2 = b.add_vertex('<i>v</i><sub>2</sub>', 86, 26, 28, 28, CIRCLE_OP + f'fillColor={BLUE_S};strokeColor={BLUE_S};fontColor=#FFFFFF;fontSize=12.5;', parent=n_sg)
    g3 = b.add_vertex('<i>v</i><sub>3</sub>', 158, 28, 26, 26, CIRCLE_OP + f'fillColor={BLUE_F};strokeColor={BLUE_S};fontSize=12;', parent=n_sg)
    g4 = b.add_vertex('<i>v</i><sub>4</sub>', 48, 80, 26, 26, CIRCLE_OP + f'fillColor={BLUE_F};strokeColor={BLUE_S};fontSize=12;', parent=n_sg)
    g5 = b.add_vertex('<i>v</i><sub>5</sub>', 124, 80, 26, 26, CIRCLE_OP + f'fillColor={BLUE_F};strokeColor={BLUE_S};fontSize=12;', parent=n_sg)
    b.add_vertex(
        "<font color='#0072B2'><b>&mdash;</b></font> Sem. (Top-4, 1/4) &nbsp; <font color='#64748B'><b>- -</b></font> Prev/Next (1)",
        4, 117, 192, 22,
        TEXT_CLEAN + 'fontSize=11;align=center;verticalAlign=middle;',
        parent=n_sg,
    )
    e_temp = EDGE_STRAIGHT + 'strokeColor=#64748B;strokeWidth=1.4;dashed=1;dashPattern=4 3;startArrow=classic;startFill=1;startSize=4;endSize=4;'
    e_sem = EDGE_STRAIGHT + 'strokeColor=#0072B2;strokeWidth=1.5;endSize=4;'
    b.add_edge(g1, g2, e_temp, parent=n_sg)
    b.add_edge(g2, g3, e_temp, parent=n_sg)
    b.add_edge(g2, g4, e_sem, parent=n_sg)
    b.add_edge(g2, g5, e_sem, parent=n_sg)
    b.add_edge(g1, g4, e_sem, parent=n_sg)
    b.add_edge(g3, g5, e_sem, parent=n_sg)
    b.add_edge(g4, g5, e_sem, parent=n_sg)

    b.add_edge(n_q, n_e5, EDGE_ORTHO + f'strokeColor={VERM_S};strokeWidth=1.6;exitX=0.5;exitY=1;entryX=0.17;entryY=0;')
    b.add_edge(n_sess, n_e5, EDGE_ORTHO + f'strokeColor={BLUE_S};strokeWidth=1.6;exitX=0.5;exitY=1;entryX=0.69;entryY=0;')
    b.add_edge(n_e5, n_sg, EDGE_ORTHO + f'strokeColor={BLUE_S};strokeWidth=1.6;exitX=0.5;exitY=1;entryX=0.5;entryY=0;')

    n_xv1 = b.add_vertex(
        "<b><i>x</i><sub><i>v</i>,1</sub></b><br/><font style='font-size:12px'><i>z</i>(<i>s<sub>v</sub></i>)</font>",
        14, 96, 76, 48,
        BOX_BASE + f'fillColor={AMBER_F};strokeColor={AMBER_S};fontSize=13.5;',
        parent=zB,
    )
    n_xv2 = b.add_vertex(
        "<b><i>x</i><sub><i>v</i>,2</sub></b><br/><font style='font-size:11.5px'><i>n</i>&middot;sm(<i>s</i>/0.05)<sub><i>v</i></sub></font>",
        96, 96, 80, 48,
        BOX_BASE + 'fillColor=#FDFBE3;strokeColor=#9C942B;fontSize=13.5;',
        parent=zB,
    )
    n_bv = b.add_vertex(
        "<b>Boundary <i>b<sub>v</sub></i> (32-ch)</b><br/><font style='font-size:11.5px'>tanh(<i>Bx<sub>v</sub></i> + <i>b</i> + <i>x</i><sub><i>v</i>,2</sub>(<i>Qq</i> + <i>q</i><sub>0</sub>))</font>",
        12, 174, 166, 52,
        BOX_BASE + f'fillColor={AMBER_F};strokeColor={AMBER_S};fontSize=13;',
        parent=zB,
    )
    n_h0 = b.add_vertex(
        '<b>Init State</b> &nbsp; <i>h<sub>v</sub></i><sup>(0)</sup> = <i>b<sub>v</sub></i>',
        22, 250, 146, 42,
        BOX_BASE + 'fillColor=#FDFBE3;strokeColor=#9C942B;fontSize=13;',
        parent=zB,
    )
    b.add_edge(n_xv2, n_bv, EDGE_ORTHO + f'strokeColor={BLUE_S};strokeWidth=1.6;exitX=0.2;exitY=1;entryX=0.6;entryY=0;')
    b.add_edge(n_bv, n_h0, EDGE_ORTHO + f'strokeColor={BLUE_S};strokeWidth=1.7;exitX=0.5;exitY=1;entryX=0.5;entryY=0;')
    b.add_edge(n_e5, n_xv1, EDGE_ORTHO + f'strokeColor={BLUE_S};strokeWidth=1.8;exitX=1;exitY=0.5;entryX=0;entryY=0.5;')

    b.add_vertex(
        "<b>&times; <i>T</i> (1 vs. 3)</b><br/><font style='font-size:10.5px'>5,473 total params</font>",
        178, 5, 104, 30,
        PILL_STYLE + 'fillColor=#EAE2F8;strokeColor=#7C5CBF;fontSize=11.5;fontColor=#3B2D66;',
        parent=zC,
    )
    n_cat = b.add_vertex(
        '<b>C</b>',
        26, 60, 28, 28,
        CIRCLE_OP + f'fillColor=#FFFFFF;strokeColor={BLUE_S};fontSize=14;fontColor={BLUE_S};',
        parent=zC,
    )
    n_upd = b.add_vertex(
        "<b>Shared Update</b><br/><font style='font-size:11.5px'>LN(tanh(<i>U</i>[<i>b<sub>v</sub></i>, <i>h<sub>v</sub></i><sup>(<i>t</i>&minus;1)</sup>, <i>m<sub>v</sub></i><sup>(<i>t</i>)</sup>]+<i>u</i><sub>0</sub>))</font>",
        66, 46, 146, 56,
        BOX_BASE + f'fillColor={AMBER_F};strokeColor={AMBER_S};fontSize=13;',
        parent=zC,
    )
    n_ht = b.add_vertex(
        '<b>State</b><br/><i>h<sub>v</sub></i><sup>(<i>t</i>)</sup>',
        224, 52, 52, 44,
        BOX_BASE + f'fillColor={BLUE_F};strokeColor={BLUE_S};fontSize=13;',
        parent=zC,
    )
    n_del = b.add_vertex(
        '<b>Deletion control:</b> <i>m<sub>v</sub></i><sup>(<i>t</i>)</sup> = 0',
        64, 108, 148, 26,
        PILL_STYLE + f'dashed=1;dashPattern=4 3;fillColor={VERM_F};strokeColor={VERM_S};fontSize=11.5;fontColor={VERM_S};',
        parent=zC,
    )
    n_sumr = b.add_vertex(
        '&Sigma;<sub><i>r</i></sub>',
        154, 152, 28, 28,
        CIRCLE_OP + f'fillColor=#FFFFFF;strokeColor={BLUE_S};fontSize=15;fontColor={BLUE_S};',
        parent=zC,
    )
    b.add_vertex('', 26, 186, 114, 48, BOX_BASE + 'fillColor=#F0F7FD;strokeColor=#7CAED4;strokeWidth=1.0;', parent=zC)
    b.add_vertex('', 22, 190, 114, 48, BOX_BASE + 'fillColor=#F0F7FD;strokeColor=#7CAED4;strokeWidth=1.0;', parent=zC)
    n_rel = b.add_vertex(
        "<b>3 Relations <i>A<sub>r</sub></i></b><br/><font style='font-size:12px'>&Sigma;<sub><i>u</i></sub> <i>A</i><sub><i>r,vu</i></sub> <i>h<sub>u</sub></i><sup>(<i>t</i>&minus;1)</sup></font>",
        18, 194, 114, 48,
        BOX_BASE + f'fillColor={BLUE_F};strokeColor={BLUE_S};fontSize=13;',
        parent=zC,
    )
    n_odot = b.add_vertex(
        '&odot;',
        152, 202, 32, 32,
        CIRCLE_OP + f'fillColor=#FFFFFF;strokeColor={BLUE_S};fontSize=18;fontColor={BLUE_S};',
        parent=zC,
    )
    n_qgate = b.add_vertex(
        "<b>Query Gate</b><br/><font style='font-size:11.5px'>&sigma;(<i>R<sub>r</sub>q</i> + <i>r</i><sub>0</sub><sup>(<i>r</i>)</sup>)</font>",
        196, 194, 76, 48,
        BOX_BASE + f'fillColor={VERM_F};strokeColor={VERM_S};fontSize=12.5;',
        parent=zC,
    )

    b.add_edge(n_cat, n_upd, EDGE_ORTHO + f'strokeColor={BLUE_S};strokeWidth=1.7;exitX=1;exitY=0.5;entryX=0;entryY=0.5;')
    b.add_edge(n_upd, n_ht, EDGE_ORTHO + f'strokeColor={BLUE_S};strokeWidth=1.7;exitX=1;exitY=0.5;entryX=0;entryY=0.5;')
    b.add_edge(n_rel, n_odot, EDGE_ORTHO + f'strokeColor={BLUE_S};strokeWidth=1.7;exitX=1;exitY=0.5;entryX=0;entryY=0.5;')
    b.add_edge(n_qgate, n_odot, EDGE_ORTHO + f'strokeColor={VERM_S};strokeWidth=1.6;dashed=1;dashPattern=5 3;exitX=0;exitY=0.5;entryX=1;entryY=0.5;')
    b.add_edge(n_odot, n_sumr, EDGE_ORTHO + f'strokeColor={BLUE_S};strokeWidth=1.8;exitX=0.5;exitY=0;entryX=0.5;entryY=1;')
    b.add_edge(
        n_sumr, n_cat,
        EDGE_ORTHO + f'strokeColor={BLUE_S};strokeWidth=1.8;labelBackgroundColor=#F6F2FB;exitX=0;exitY=0.5;entryX=0.5;entryY=1;',
        value='<i>m<sub>v</sub></i><sup>(<i>t</i>)</sup>',
        points=[(504, 220)],
    )
    b.add_edge(
        n_del, n_sumr,
        EDGE_ORTHO + f'strokeColor={VERM_S};strokeWidth=1.4;dashed=1;dashPattern=4 3;exitX=0.70;exitY=1;entryX=0.5;entryY=0;',
    )
    b.add_edge(
        n_ht, n_rel,
        EDGE_ORTHO + f'strokeColor={BLUE_S};strokeWidth=1.6;exitX=0.5;exitY=1;entryX=0.45;entryY=1;',
        points=[(714, 160), (743, 160), (743, 326), (533, 326)],
    )
    b.add_edge(
        n_ht, n_cat,
        EDGE_ORTHO + f'strokeColor={BLUE_S};strokeWidth=1.5;exitX=0.5;exitY=1;entryX=0;entryY=0.5;',
        points=[(714, 160), (743, 160), (743, 326), (472, 326), (472, 128)],
    )
    b.add_vertex(
        '<i>t</i> &larr; <i>t</i> + 1',
        130, 276, 62, 18,
        TEXT_CLEAN + 'fontSize=11.5;align=center;fontColor=#0072B2;labelBackgroundColor=#F6F2FB;',
        parent=zC,
    )
    b.add_edge(
        n_bv, n_cat,
        EDGE_ORTHO + f'strokeColor={AMBER_S};strokeWidth=1.5;dashed=1;dashPattern=5 3;exitX=1;exitY=0.5;entryX=0.5;entryY=0;',
        points=[(456, 254), (456, 94), (504, 94)],
    )
    b.add_edge(
        n_h0, n_rel,
        EDGE_ORTHO + f'strokeColor={BLUE_S};strokeWidth=1.6;exitX=1;exitY=0.5;entryX=0;entryY=0.5;',
        points=[(452, 325), (452, 272)],
    )

    n_lin = b.add_vertex(
        "<b>Linear Readout</b><br/><font style='font-size:12px'><i>w</i><sup>T</sup><i>h<sub>v</sub></i><sup>(<i>t</i>)</sup> + <i>w</i><sub>0</sub></font>",
        14, 52, 136, 44,
        BOX_BASE + f'fillColor={AMBER_F};strokeColor={AMBER_S};fontSize=13;',
        parent=zD,
    )
    n_plus = b.add_vertex(
        '&oplus;',
        66, 118, 32, 32,
        CIRCLE_OP + f'fillColor=#FFFFFF;strokeColor={GREEN_S};fontSize=18;fontColor={GREEN_S};',
        parent=zD,
    )
    n_d13 = b.add_vertex(
        "<b>Depth Comparison</b><br/><font style='font-size:12px'>1-Update vs. 3-Update</font>",
        14, 174, 152, 48,
        BOX_BASE + f'fillColor={BLUE_F};strokeColor={BLUE_S};fontSize=13;',
        parent=zD,
    )
    n_eval = b.add_vertex(
        "<b>List CE &amp; Rule W</b><br/><font style='font-size:12px'>Full MRR + Paired Credits</font>",
        14, 244, 152, 48,
        BOX_BASE + f'fillColor={GREEN_F};strokeColor={GREEN_S};fontSize=13;',
        parent=zD,
    )

    b.add_edge(n_ht, n_lin, EDGE_ORTHO + f'strokeColor={GREEN_S};strokeWidth=1.8;exitX=1;exitY=0.5;entryX=0;entryY=0.5;')
    b.add_edge(n_lin, n_plus, EDGE_ORTHO + f'strokeColor={GREEN_S};strokeWidth=1.7;exitX=0.5;exitY=1;entryX=0.5;entryY=0;')
    b.add_edge(n_plus, n_d13, EDGE_ORTHO + f'strokeColor={GREEN_S};strokeWidth=1.7;exitX=0.5;exitY=1;entryX=0.5;entryY=0;')
    b.add_edge(n_d13, n_eval, EDGE_ORTHO + f'strokeColor={GREEN_S};strokeWidth=1.7;exitX=0.5;exitY=1;entryX=0.5;entryY=0;')

    b.add_edge(
        n_xv1, n_plus,
        EDGE_ORTHO + f'strokeColor={AMBER_S};strokeWidth=1.7;labelBackgroundColor=#FFFFFF;exitX=0.5;exitY=0;entryX=1;entryY=0.5;',
        value='<b>Skip residual:</b> <i>x</i><sub><i>v</i>,1</sub> = <i>z</i>(<i>s<sub>v</sub></i>)',
        points=[(310, 26), (936, 26), (936, 188)],
    )
    b.add_edge(
        n_e5, n_bv,
        EDGE_ORTHO + f'strokeColor={VERM_S};strokeWidth=1.5;dashed=1;dashPattern=5 3;exitX=0;exitY=0.6;entryX=0;entryY=0.5;',
        points=[(22, 178), (22, 388), (250, 388), (250, 254)],
    )
    b.add_edge(
        n_e5, n_qgate,
        EDGE_ORTHO + f'strokeColor={VERM_S};strokeWidth=1.5;dashed=1;dashPattern=5 3;labelBackgroundColor=#FFFFFF;exitX=0;exitY=0.6;entryX=0.5;entryY=1;',
        value='Query projection <i>q</i> &isin; &Ropf;<sup>16</sup>',
        points=[(22, 178), (22, 388), (697, 388)],
    )

    out_path = OUT / '08_nbfnet_arch.drawio'
    out_path.write_text(b.to_xml(), encoding='utf-8')
    print(f'Wrote {out_path.name}')


def build_S1_study_framework() -> None:
    b = DrawioBuilder(940, 390)

    t1 = b.add_vertex('Track 1: Learned Session Retriever (\u00a73)', 14, 14, 912, 108, ZONE_STYLE + 'fillColor=#F3F8FD;strokeColor=#9CBAD8;')
    th = b.add_vertex('Unified Theoretical Guarantees (\u00a75\u2013\u00a76)', 54, 138, 832, 114, ZONE_STYLE + 'fillColor=#EDF8F3;strokeColor=#90CBB3;')
    t2 = b.add_vertex('Track 2: Fixed-Walk Retrieval (\u00a74, \u00a77\u2013\u00a78)', 14, 268, 912, 108, ZONE_STYLE + 'fillColor=#FEF9EE;strokeColor=#D9BD8A;')

    t1_cards = [
        ("<b>Session Graph</b><br/><font style='font-size:12px'>Frozen E5 + Sem./Temp.</font>", AMBER_F, AMBER_S),
        ("<b>NBFNet &amp; GATv2</b><br/><font style='font-size:12px'>1 vs. 3 updates (5&times;3 fits)</font>", AMBER_F, AMBER_S),
        ("<b>Rule W Common-Tilt</b><br/><font style='font-size:12px'>min(<i>c</i> + &mu;<i>h</i>), Thm 5</font>", AMBER_F, AMBER_S),
        ("<b>No Strict Reversal</b><br/><font style='font-size:12px'>LoCoMo +4&rarr;+4; Ext. 0&rarr;&minus;1</font>", BLUE_F, BLUE_S),
    ]
    t1_ids = []
    for i, (lbl, fc, sc) in enumerate(t1_cards):
        cid = b.add_vertex(lbl, 20 + i * 226, 38, 196, 56, BOX_BASE + f'fillColor={fc};strokeColor={sc};fontSize=13;', parent=t1)
        t1_ids.append(cid)
    for i in range(3):
        b.add_edge(t1_ids[i], t1_ids[i + 1], EDGE_ORTHO + f'strokeColor={BLUE_S};strokeWidth=1.8;exitX=1;exitY=0.5;entryX=0;entryY=0.5;')

    th_cards = [
        ("<b>Thm 1\u20132: Expressivity &amp; Tree</b><br/><font style='font-size:12px'>Aut &rArr; 1-WL &rArr; Walk(<i>L</i>)</font>", '#FFFFFF', GREEN_S),
        ("<b>Thm 3 &amp; Cor 1: Pair Bounds</b><br/><font style='font-size:12px'>Adjoint &amp; Grouped slack</font>", '#FFFFFF', GREEN_S),
        ("<b>Thm 4\u20135: Assignment &amp; Tilt</b><br/><font style='font-size:12px'>Hop order; O(<i>M</i> log <i>M</i>)</font>", '#FFFFFF', GREEN_S),
    ]
    th_ids = []
    for i, (lbl, fc, sc) in enumerate(th_cards):
        cid = b.add_vertex(lbl, 24 + i * 270, 40, 244, 58, BOX_BASE + f'fillColor={fc};strokeColor={sc};fontSize=13;', parent=th)
        th_ids.append(cid)

    t2_cards = [
        ("<b>Event &amp; Turn Graphs</b><br/><font style='font-size:12px'>Bipartite / Co-occurrence</font>", AMBER_F, AMBER_S),
        ("<b>Fixed Diffusion</b><br/><font style='font-size:12px'>One, Graph-P, Sym, PPR</font>", AMBER_F, AMBER_S),
        ("<b>Admissible Matching</b><br/><font style='font-size:12px'>D vs. H; Fixed &amp; Open MILP</font>", AMBER_F, AMBER_S),
        ("<b>Strong Turn Reversal</b><br/><font style='font-size:12px'>&minus;24.0 &rarr; +44.5; Ties +69</font>", VERM_F, VERM_S),
    ]
    t2_ids = []
    for i, (lbl, fc, sc) in enumerate(t2_cards):
        cid = b.add_vertex(lbl, 20 + i * 226, 38, 196, 56, BOX_BASE + f'fillColor={fc};strokeColor={sc};fontSize=13;', parent=t2)
        t2_ids.append(cid)
    for i in range(3):
        b.add_edge(t2_ids[i], t2_ids[i + 1], EDGE_ORTHO + f'strokeColor={VERM_S};strokeWidth=1.8;exitX=1;exitY=0.5;entryX=0;entryY=0.5;')

    dash_g = EDGE_ORTHO + f'strokeColor={GREEN_S};strokeWidth=1.6;dashed=1;dashPattern=5 3;'
    b.add_edge(th_ids[0], t2_ids[1], dash_g + 'exitX=0.72;exitY=1;entryX=0.78;entryY=0;')
    b.add_edge(th_ids[1], t2_ids[2], dash_g + 'exitX=0.5;exitY=1;entryX=0.45;entryY=0;')
    b.add_edge(th_ids[2], t2_ids[2], dash_g + 'exitX=0.5;exitY=1;entryX=0.82;entryY=0;')
    b.add_edge(th_ids[2], t1_ids[2], dash_g + 'exitX=0.5;exitY=0;entryX=0.75;entryY=1;')
    b.add_edge(th_ids[0], t1_ids[1], dash_g + 'exitX=0.72;exitY=0;entryX=0.75;entryY=1;')

    out_path = OUT / 'S1_study_framework.drawio'
    out_path.write_text(b.to_xml(), encoding='utf-8')
    print(f'Wrote {out_path.name}')


def build_S3_negative_matching_mechanism() -> None:
    b = DrawioBuilder(940, 380)

    s1 = b.add_vertex('1. Admissible Bipartite Graph', 14, 14, 278, 352, ZONE_STYLE + 'fillColor=#F3F8FD;strokeColor=#9CBAD8;')
    s2 = b.add_vertex('2. Objective Shift (194 Swaps)', 310, 14, 304, 352, ZONE_STYLE + 'fillColor=#FEF9EE;strokeColor=#D9BD8A;')
    s3 = b.add_vertex('3. 1-Hop Ties & Bounds', 632, 14, 294, 352, ZONE_STYLE + 'fillColor=#EDF8F3;strokeColor=#90CBB3;')

    b.add_vertex(
        "<b>Local + Walk Calipers</b><br/><font style='font-size:12px'>5 local covariates + &Delta;<i>z</i><sub>1</sub>, &Delta;<i>z</i><sub>3</sub> &le; 0.50 SD</font>",
        14, 42, 250, 46,
        BOX_BASE + f'fillColor=#FFFFFF;strokeColor={BLUE_S};fontSize=13;',
        parent=s1,
    )
    n_bp = b.add_vertex(
        '',
        14, 98, 250, 186,
        'rounded=1;arcSize=6;html=1;whiteSpace=wrap;container=1;pointerEvents=0;'
        'fillColor=#FFFFFF;strokeColor=#B4CAE0;strokeWidth=1.2;shadow=0;',
        parent=s1,
    )
    b.add_vertex('<b>Queries (843/1,536)</b>', 8, 5, 148, 20, TEXT_CLEAN + 'fontSize=12;align=left;', parent=n_bp)
    b.add_vertex('<b>Negatives</b>', 158, 5, 84, 20, TEXT_CLEAN + 'fontSize=12;align=right;', parent=n_bp)
    q1 = b.add_vertex('<i>q</i><sub>1</sub>', 24, 34, 28, 28, CIRCLE_OP + f'fillColor={BLUE_F};strokeColor={BLUE_S};fontSize=12.5;', parent=n_bp)
    q2 = b.add_vertex('<i>q</i><sub>2</sub>', 24, 78, 28, 28, CIRCLE_OP + f'fillColor={BLUE_F};strokeColor={BLUE_S};fontSize=12.5;', parent=n_bp)
    q3 = b.add_vertex('<i>q</i><sub>3</sub>', 24, 122, 28, 28, CIRCLE_OP + f'fillColor={BLUE_F};strokeColor={BLUE_S};fontSize=12.5;', parent=n_bp)

    ng1 = b.add_vertex('<i>n</i><sub>1</sub>', 198, 26, 28, 28, CIRCLE_OP + f'fillColor={AMBER_F};strokeColor={AMBER_S};fontSize=12.5;', parent=n_bp)
    ng2 = b.add_vertex('<i>n</i><sub>2</sub>', 198, 62, 28, 28, CIRCLE_OP + f'fillColor={AMBER_F};strokeColor={AMBER_S};fontSize=12.5;', parent=n_bp)
    ng3 = b.add_vertex('<i>n</i><sub>3</sub>', 198, 98, 28, 28, CIRCLE_OP + f'fillColor={VERM_F};strokeColor={VERM_S};fontSize=12.5;', parent=n_bp)
    ng4 = b.add_vertex('<i>n</i><sub>4</sub>', 198, 134, 28, 28, CIRCLE_OP + f'fillColor={SLATE_F};strokeColor={SLATE_S};fontSize=12.5;', parent=n_bp)

    e_adm = EDGE_STRAIGHT + 'strokeColor=#CBD5E1;strokeWidth=1.2;endArrow=none;'
    e_d = EDGE_STRAIGHT + f'strokeColor={BLUE_S};strokeWidth=2.0;endSize=4;'
    e_h = EDGE_STRAIGHT + f'strokeColor={VERM_S};strokeWidth=2.0;dashed=1;dashPattern=5 3;endSize=4;'
    b.add_edge(q1, ng2, e_adm, parent=n_bp)
    b.add_edge(q2, ng1, e_adm, parent=n_bp)
    b.add_edge(q3, ng4, e_adm, parent=n_bp)
    b.add_edge(q1, ng1, e_d, parent=n_bp)
    b.add_edge(q2, ng2, e_d, parent=n_bp)
    b.add_edge(q2, ng3, e_h, parent=n_bp)
    b.add_edge(q3, ng3, e_d, parent=n_bp)
    b.add_vertex(
        "<font color='#0072B2'><b>&mdash;</b></font> D &nbsp;<font color='#D55E00'><b>- -</b></font> H swap &nbsp;<font color='#64748B'>2,008 / 2,105 edges</font>",
        4, 160, 242, 22,
        TEXT_CLEAN + 'fontSize=11.5;align=center;',
        parent=n_bp,
    )
    n_k757 = b.add_vertex(
        '<b>Max Bipartite Match: <i>K</i> = 757 pairs</b>',
        14, 296, 250, 40,
        PILL_STYLE + f'fillColor={BLUE_F};strokeColor={BLUE_S};fontSize=13;',
        parent=s1,
    )

    # Box 2 fixed: capacity-constrained turn rules D and H without common-tilt mu notation
    n_ruleD = b.add_vertex(
        '<b>Distance Rule D (min. cost)</b><br/>'
        "<font style='font-size:12px'>min &Sigma; <i>c<sub>ib</sub></i> (no reuse) &rarr; <font color='#0072B2'><b>One &minus; G = &minus;24.0</b></font></font><br/>"
        "<font style='font-size:11.5px' color='#475569'>Graph-P wins 216 of 401 shared ties</font>",
        16, 48, 272, 84,
        BOX_BASE + f'fillColor=#FFFFFF;strokeColor={BLUE_S};fontSize=13.5;',
        parent=s2,
    )
    n_swap = b.add_vertex(
        '<b>194 Swaps &rarr; +68.5 Net Shift</b>',
        28, 158, 248, 38,
        PILL_STYLE + f'fillColor={VERM_F};strokeColor={VERM_S};fontSize=13;fontColor={VERM_S};',
        parent=s2,
    )
    n_ruleH = b.add_vertex(
        '<b>Balance Rule H (mean-targeted)</b><br/>'
        "<font style='font-size:12px'>mean-targeted (no reuse) &rarr; <font color='#D55E00'><b>One &minus; G = +44.5</b></font></font><br/>"
        "<font style='font-size:11.5px' color='#475569'>Graph-P wins drop to 147 (One stays 0.5)</font>",
        16, 222, 272, 84,
        BOX_BASE + f'fillColor=#FFFFFF;strokeColor={VERM_S};fontSize=13.5;',
        parent=s2,
    )
    b.add_edge(n_ruleD, n_swap, EDGE_ORTHO + f'strokeColor={VERM_S};strokeWidth=1.7;exitX=0.5;exitY=1;entryX=0.5;entryY=0;')
    b.add_edge(n_swap, n_ruleH, EDGE_ORTHO + f'strokeColor={VERM_S};strokeWidth=1.7;exitX=0.5;exitY=1;entryX=0.5;entryY=0;')

    n_strata = b.add_vertex(
        '',
        14, 42, 266, 178,
        'rounded=1;arcSize=6;html=1;whiteSpace=wrap;container=1;pointerEvents=0;'
        'fillColor=#FFFFFF;strokeColor=#90CBB3;strokeWidth=1.2;shadow=0;',
        parent=s3,
    )
    b.add_vertex('<b>1-Hop Tie Stratification</b>', 10, 6, 246, 20, TEXT_CLEAN + 'fontSize=13;align=left;', parent=n_strata)
    b.add_vertex('<b>Both 1-hop tied</b> (<i>n</i>=401, 139 swaps)', 10, 32, 246, 18, TEXT_CLEAN + 'fontSize=12;align=left;', parent=n_strata)
    b.add_vertex('', 10, 52, 242, 20, 'rounded=1;arcSize=15;html=1;fillColor=#F1F5F9;strokeColor=#CBD5E1;shadow=0;', parent=n_strata)
    b.add_vertex(
        '<b>+69.0</b>', 10, 52, 238, 20,
        'rounded=1;arcSize=15;html=1;fillColor=#D55E00;strokeColor=#B04B00;fontColor=#FFFFFF;fontFamily=Arial;fontSize=12;shadow=0;',
        parent=n_strata,
    )
    b.add_vertex('<b>Neither tied</b> (<i>n</i>=349, 48 swaps): <b>0.0</b>', 10, 84, 246, 18, TEXT_CLEAN + 'fontSize=12;align=left;', parent=n_strata)
    b.add_vertex('', 10, 104, 242, 16, 'rounded=1;arcSize=15;html=1;fillColor=#F1F5F9;strokeColor=#CBD5E1;shadow=0;', parent=n_strata)
    b.add_vertex('', 10, 104, 4, 16, 'rounded=0;html=1;fillColor=#64748B;strokeColor=none;shadow=0;', parent=n_strata)
    b.add_vertex('<b>One-sided ties</b> (<i>n</i>=7, 7 swaps): <b>&minus;0.5</b>', 10, 130, 246, 18, TEXT_CLEAN + 'fontSize=12;align=left;', parent=n_strata)
    b.add_vertex('', 10, 150, 242, 16, 'rounded=1;arcSize=15;html=1;fillColor=#F1F5F9;strokeColor=#CBD5E1;shadow=0;', parent=n_strata)
    b.add_vertex('', 10, 150, 6, 16, 'rounded=0;html=1;fillColor=#0072B2;strokeColor=none;shadow=0;', parent=n_strata)

    b.add_vertex(
        "<b>Edit Radius</b><br/><font style='font-size:12px'>&ge; 45 swaps<br/>(5.94%) to flip H</font>",
        14, 238, 126, 98,
        BOX_BASE + f'fillColor={BLUE_F};strokeColor={BLUE_S};fontSize=13;',
        parent=s3,
    )
    b.add_vertex(
        "<b>MILP Limits</b><br/><font style='font-size:12px'>Tight &gt; 0;<br/>flips at 4% slack<br/>(Fixed &minus;3 / Open &minus;6)</font>",
        154, 238, 126, 98,
        BOX_BASE + f'fillColor={GREEN_F};strokeColor={GREEN_S};fontSize=13;',
        parent=s3,
    )

    b.add_edge(n_k757, s2, EDGE_ORTHO + f'strokeColor={BLUE_S};strokeWidth=2.0;exitX=1;exitY=0.5;entryX=0;entryY=0.5;', points=[(298, 330), (298, 190)])
    b.add_edge(n_swap, n_strata, EDGE_ORTHO + f'strokeColor={GREEN_S};strokeWidth=2.0;exitX=1;exitY=0.5;entryX=0;entryY=0.5;')

    out_path = OUT / 'S3_negative_matching_mechanism.drawio'
    out_path.write_text(b.to_xml(), encoding='utf-8')
    print(f'Wrote {out_path.name}')


if __name__ == '__main__':
    build_08_nbfnet_arch()
    build_S1_study_framework()
    build_S3_negative_matching_mechanism()
