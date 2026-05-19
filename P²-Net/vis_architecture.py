"""P²-Net architecture overview diagram for TIP paper."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Arc
import numpy as np

OUT = 'vis_output'


def draw_box(ax, xy, w, h, text, color, fc='white', fontsize=9, bold=False, extra_text=None):
    """Draw a rounded box with text."""
    box = FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.1",
                         facecolor=fc, edgecolor=color, linewidth=1.8)
    ax.add_patch(box)
    weight = 'bold' if bold else 'normal'
    ax.text(xy[0] + w / 2, xy[1] + h / 2 + (0.03 if extra_text else 0), text,
            ha='center', va='center', fontsize=fontsize, fontweight=weight, color='#222')
    if extra_text:
        ax.text(xy[0] + w / 2, xy[1] + h / 2 - 0.06, extra_text,
                ha='center', va='center', fontsize=fontsize - 2, color='#666', style='italic')


def arrow(ax, x1, y1, x2, y2, color='#555', lw=1.2, style='simple'):
    """Draw arrow from (x1,y1) to (x2,y2)."""
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw,
                                connectionstyle='arc3,rad=0'))


def curved_arrow(ax, x1, y1, x2, y2, rad=0, color='#555', lw=1.2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw,
                                connectionstyle=f'arc3,rad={rad}'))


def label_line(ax, x, y, text, color, fontsize=7, rotation=0):
    ax.text(x, y, text, color=color, fontsize=fontsize, fontweight='bold',
            ha='center', va='center', rotation=rotation,
            bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none', alpha=0.85))


def main():
    fig, ax = plt.subplots(1, 1, figsize=(18, 10))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 10)
    ax.axis('off')
    ax.set_aspect('equal')

    # ── Colors ──
    C_PAPER = '#2E86AB'    # blue-green (paper flow)
    C_TOKEN = '#A23B72'    # purple (token flow)
    C_OFFSET = '#F18F01'   # orange (offset flow)
    C_STAGE = '#444444'    # dark gray (stage boxes)
    C_INPUT = '#555'
    C_OUTPUT = '#555'

    # Layout constants
    LEFT = 0.4
    # Row Y positions
    Y_INPUT = 8.5
    Y_PAPER = 6.5
    Y_TOKEN = 4.0
    Y_OFFSET = 2.0
    Y_OUTPUT = 0.5

    # Column X centers
    CX0 = LEFT
    CX1 = LEFT + 2.2
    CX2 = LEFT + 4.4
    CX3 = LEFT + 6.6
    CX4 = LEFT + 8.8
    CX5 = LEFT + 11.0
    CX6 = LEFT + 13.3
    CX7 = LEFT + 15.5

    BOX_W = 1.6
    BOX_H = 0.7

    # ═══════════════════════════════════════════════════════════
    # Input Image
    # ═══════════════════════════════════════════════════════════
    ix, iw, ih = CX0, BOX_W + 0.2, 0.65
    draw_box(ax, (ix, Y_INPUT), iw, ih, 'Input Image', C_INPUT, fc='#f5f5f5', bold=True,
             extra_text='(B,3,H,W)')

    # ═══════════════════════════════════════════════════════════
    # Stage 1: PaperGen
    # ═══════════════════════════════════════════════════════════
    s1x, s1y = CX1, Y_PAPER
    draw_box(ax, (s1x, s1y), BOX_W, BOX_H, 'Stage 1', C_STAGE, fc='#fafafa', bold=True)
    ax.text(s1x + BOX_W / 2, s1y + BOX_H + 0.12, 'PaperGen', ha='center', fontsize=9,
            fontweight='bold', color=C_PAPER)
    ax.text(s1x + BOX_W / 2, s1y - 0.22, '(B,3,H,W)', ha='center', fontsize=7, color=C_PAPER)

    # Papers node
    px, py = CX2, Y_PAPER
    draw_box(ax, (px, py), BOX_W * 1.1, BOX_H, 'Papers', C_PAPER, fc='#E8F4F8', bold=True,
             extra_text='(B,3,H,W)')

    # ── Paper flow: papers pass to Stage2, Stage6, Stage7, SegHead ──
    # Stage1 → Papers
    arrow(ax, s1x + BOX_W, s1y + BOX_H / 2, px, py + BOX_H / 2, color=C_PAPER, lw=1.5)

    # Papers → SegHead (down)
    shx, shy = CX2, Y_OUTPUT
    draw_box(ax, (shx, shy), BOX_W * 1.1, BOX_H, 'SegHead', C_STAGE, fc='#fafafa', bold=True,
             extra_text='4-layer ConvNet')
    ax.text(shx + BOX_W * 1.1 / 2, shy - 0.35, '(B,C,H,W)', ha='center', fontsize=7, color=C_OUTPUT)
    arrow(ax, px + BOX_W * 1.1 / 2, py, shx + BOX_W * 1.1 / 2, shy + BOX_H, color=C_PAPER, lw=1.2)

    # SegHead output
    seg_out_x, seg_out_y = shx + BOX_W * 1.1 + 0.3, shy + BOX_H / 2
    ax.text(seg_out_x + 0.1, seg_out_y + 0.05, 'Seg Logits', fontsize=8, fontweight='bold', color=C_OUTPUT)
    arrow(ax, shx + BOX_W * 1.1, shy + BOX_H / 2, seg_out_x, seg_out_y, color=C_OUTPUT, lw=1.2)

    # ═══════════════════════════════════════════════════════════
    # Token path: Stage2 → Stage3 → Stage4 → Stage5
    # ═══════════════════════════════════════════════════════════
    # Stage2: Encoding
    s2x, s2y = CX1, Y_TOKEN
    draw_box(ax, (s2x, s2y), BOX_W, BOX_H, 'Stage 2', C_STAGE, fc='#fafafa', bold=True)
    ax.text(s2x + BOX_W / 2, s2y + BOX_H + 0.12, 'Encoding', ha='center', fontsize=9,
            fontweight='bold', color=C_TOKEN)

    # Papers → Stage2
    arrow(ax, px + BOX_W * 1.1 / 2, py, CX1 + BOX_W / 2, s2y + BOX_H, color=C_TOKEN, lw=1.5)
    label_line(ax, CX1 + BOX_W / 2 + 0.8, Y_TOKEN + 1.3, 'Tokens', C_TOKEN, fontsize=7)
    ax.text(CX1 + BOX_W / 2, s2y - 0.22, '(B,N,384)', ha='center', fontsize=7, color=C_TOKEN)

    # Stage3: Front Transformer
    s3x, s3y = CX2 + 0.1, Y_TOKEN
    draw_box(ax, (s3x, s3y), BOX_W, BOX_H, 'Stage 3', C_STAGE, fc='#fafafa', bold=True)
    ax.text(s3x + BOX_W / 2, s3y + BOX_H + 0.12, 'Front TF', ha='center', fontsize=9,
            fontweight='bold', color=C_TOKEN)
    arrow(ax, s2x + BOX_W, s2y + BOX_H / 2, s3x, s3y + BOX_H / 2, color=C_TOKEN, lw=1.5)

    # Stage4: Cross-Attention
    s4x, s4y = CX3 + 0.2, Y_TOKEN
    draw_box(ax, (s4x, s4y), BOX_W, BOX_H, 'Stage 4', C_STAGE, fc='#fafafa', bold=True)
    ax.text(s4x + BOX_W / 2, s4y + BOX_H + 0.12, 'CrossAttn', ha='center', fontsize=9,
            fontweight='bold', color=C_TOKEN)
    arrow(ax, s3x + BOX_W, s3y + BOX_H / 2, s4x, s4y + BOX_H / 2, color=C_TOKEN, lw=1.5)

    # Papers → Stage4 (cross-attention needs papers)
    curved_arrow(ax, px + BOX_W * 1.1 / 2, py - 0.05, s4x + BOX_W / 2, s4y + BOX_H + 0.05,
                 rad=-0.4, color=C_PAPER, lw=1.0)
    label_line(ax, s4x + BOX_W / 2 + 0.7, Y_TOKEN + 1.6, 'paper↔token', C_PAPER, fontsize=6)

    # Stage5: Rear Transformer
    s5x, s5y = CX4 + 0.3, Y_TOKEN
    draw_box(ax, (s5x, s5y), BOX_W, BOX_H, 'Stage 5', C_STAGE, fc='#fafafa', bold=True)
    ax.text(s5x + BOX_W / 2, s5y + BOX_H + 0.12, 'Rear TF', ha='center', fontsize=9,
            fontweight='bold', color=C_TOKEN)
    arrow(ax, s4x + BOX_W, s4y + BOX_H / 2, s5x, s5y + BOX_H / 2, color=C_TOKEN, lw=1.5)

    # ═══════════════════════════════════════════════════════════
    # Stage6: Offset Decoder
    # ═══════════════════════════════════════════════════════════
    s6x, s6y = CX5 + 0.4, Y_OFFSET + 0.5
    draw_box(ax, (s6x, s6y), BOX_W + 0.2, BOX_H + 0.1, 'Stage 6', C_STAGE, fc='#fafafa', bold=True)
    ax.text(s6x + (BOX_W + 0.2) / 2, s6y + BOX_H + 0.1 + 0.14, 'Offset Decoder', ha='center',
            fontsize=9, fontweight='bold', color=C_OFFSET)

    # Stage5 → Stage6 (tokens → offset decoder)
    arrow(ax, s5x + BOX_W, s5y + BOX_H / 2, s6x, s6y + BOX_H / 2, color=C_OFFSET, lw=1.5)
    label_line(ax, s5x + BOX_W + 0.6, Y_TOKEN - 0.5, 'tokens', C_TOKEN, fontsize=7)

    # Papers → Stage6
    curved_arrow(ax, px + BOX_W * 1.1 / 2, py - 0.05, s6x + BOX_W / 2, s6y + BOX_H + 0.05,
                 rad=-0.35, color=C_PAPER, lw=1.0)
    label_line(ax, s6x + BOX_W / 2 + 1.0, Y_OFFSET + 2.0, 'papers', C_PAPER, fontsize=7)

    # Offset output
    off_x, off_y = CX6 + 0.3, Y_OFFSET + 0.5
    draw_box(ax, (off_x, off_y), BOX_W, BOX_H + 0.1, 'Offset Field', C_OFFSET, fc='#FFF3E0', bold=True,
             extra_text='(B,3,2,H,W)')
    arrow(ax, s6x + BOX_W + 0.2, s6y + BOX_H / 2, off_x, off_y + BOX_H / 2, color=C_OFFSET, lw=1.5)

    # ═══════════════════════════════════════════════════════════
    # Stage7: Anomaly Map
    # ═══════════════════════════════════════════════════════════
    s7x, s7y = CX7 + 0.2, Y_OFFSET + 0.5
    draw_box(ax, (s7x, s7y), BOX_W, BOX_H + 0.1, 'Stage 7', C_STAGE, fc='#fafafa', bold=True)
    ax.text(s7x + BOX_W / 2, s7y + BOX_H + 0.1 + 0.14, 'Anomaly Map', ha='center', fontsize=9,
            fontweight='bold', color=C_OFFSET)

    # Offset → Stage7
    arrow(ax, off_x + BOX_W, off_y + BOX_H / 2, s7x, s7y + BOX_H / 2, color=C_OFFSET, lw=1.5)

    # Papers → Stage7
    curved_arrow(ax, px + BOX_W * 1.1 / 2, py - 0.05, s7x + BOX_W / 2, s7y + BOX_H + 0.15,
                 rad=-0.25, color=C_PAPER, lw=1.0)

    # Anomaly output
    anom_out_x = s7x + BOX_W + 0.2
    anom_out_y = s7y + BOX_H / 2
    ax.text(anom_out_x + 0.4, anom_out_y - 0.45, 'Anomaly', fontsize=8, fontweight='bold', color=C_OUTPUT)
    arrow(ax, s7x + BOX_W, s7y + BOX_H / 2, anom_out_x + 0.3, anom_out_y - 0.1, color=C_OUTPUT, lw=1.2)

    # Offset output
    ax.text(anom_out_x + 0.4, anom_out_y + 0.55, 'Offset', fontsize=8, fontweight='bold', color=C_OUTPUT)
    arrow(ax, off_x + BOX_W, off_y + BOX_H / 2, anom_out_x + 0.3, off_y + BOX_H / 2 + 0.5,
          color=C_OUTPUT, lw=1.2, style='simple')

    # ═══════════════════════════════════════════════════════════
    # Legend
    # ═══════════════════════════════════════════════════════════
    ly = 9.5
    lx = 12.5
    # Paper flow
    ax.plot([lx, lx + 0.6], [ly, ly], color=C_PAPER, lw=2.5)
    ax.text(lx + 0.7, ly, 'Paper Flow', fontsize=8, color=C_PAPER, fontweight='bold', va='center')
    # Token flow
    ax.plot([lx, lx + 0.6], [ly - 0.3, ly - 0.3], color=C_TOKEN, lw=2.5)
    ax.text(lx + 0.7, ly - 0.3, 'Token Flow', fontsize=8, color=C_TOKEN, fontweight='bold', va='center')
    # Offset flow
    ax.plot([lx, lx + 0.6], [ly - 0.6, ly - 0.6], color=C_OFFSET, lw=2.5)
    ax.text(lx + 0.7, ly - 0.6, 'Offset/Anomaly Flow', fontsize=8, color=C_OFFSET, fontweight='bold', va='center')

    # ═══════════════════════════════════════════════════════════
    # Stage summaries on the left
    # ═══════════════════════════════════════════════════════════
    stages_info = [
        ('Token Path', 0),
        ('4-layer Self-Attn', 1),
        ('Window Cross-Attn', 2),
        ('2-layer Self-Attn', 3),
    ]
    for name, idx in stages_info:
        y = Y_TOKEN + 0.35 - idx * 0.22
        ax.text(16.2, y, name, fontsize=6.5, color='#888', ha='left', va='center')

    fig.suptitle('P²-Net Architecture Overview', fontsize=16, fontweight='bold', y=0.98)

    save_path = f'{OUT}/fig0_architecture.png'
    plt.savefig(save_path, dpi=250, bbox_inches='tight', pad_inches=0.1,
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"  saved: {save_path}")


if __name__ == '__main__':
    main()
