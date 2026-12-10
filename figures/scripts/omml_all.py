#!/usr/bin/env python3
"""Generate and cache every OMML snippet needed by the V2_clean patch."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import omml

DISPLAY = {
    '2-1': r'\mathrm{AUROC}_{\mathrm{img}} = P(s_a > s_n) + \frac{1}{2}P(s_a = s_n)',
    '2-2': r'\mathrm{AP} = \sum_{k} (R_k - R_{k-1}) P_k',
    '2-3': (r'\mathrm{PRO}(t) = \frac{1}{R}\sum_{r=1}^{R}\frac{|P_t \cap R_r|}{|R_r|},'
            r' \quad \mathrm{AU\text{-}PRO@0.30} = \frac{1}{0.30}\int_{0}^{0.30}'
            r'\mathrm{PRO}(\mathrm{FPR})\,\mathrm{d}\mathrm{FPR}'),
    '4-1': (r'(x_o, y_o) = \left(\frac{(x + L + 0.5)W}{W_r} - 0.5,\;'
            r'\frac{(y + T + 0.5)H}{H_r} - 0.5\right)'),
    '4-2': (r'B^* = \arg\min_{B \subset F,\, |B|=k_{\mathrm{core}}} \max_{f \in F}'
            r'\min_{b \in B} \|f - b\|_2'),
    '4-3': (r'd_i = \min_{b \in B_c} \sum_{j=1}^{1024} (z_{i,j} - b_j)^2,'
            r' \quad s(x) = \max_{1 \le i \le 784} d_i'),
    '4-4': r'\tilde{M}(x, y) = \frac{M(x, y) - \min M}{\max M - \min M}',
}

INLINE = {
    '1e-6': r'1\times10^{-6}',
    '1e-3': r'1\times10^{-3}',
    'f_area': r'f=(224/256)^2=49/64',
    'Smax_norm': r'S_{\max}^{\mathrm{norm}}',
    'Smin_anom': r'S_{\min}^{\mathrm{anom}}',
    'Margin_def': r'\mathrm{Margin} = S_{\min}^{\mathrm{anom}} - S_{\max}^{\mathrm{norm}}',
    'Margin_gt0': r'\mathrm{Margin} > 0',
    'FPR_def': (r'\mathrm{FPR@TPR=1.0} = |\{i \in I_{\mathrm{norm}} \mid'
                r' s_i \ge S_{\min}^{\mathrm{anom}}\}| / |I_{\mathrm{norm}}|'),
    'Inorm': r'|I_{\mathrm{norm}}|',
    'R': r'R',
    'Rr': r'R_r',
    'fpr_range': r'0 \le \mathrm{FPR} \le 0.30',
    'Wr_Hr': r'(W_r, H_r)',
    'L_T': r'(L, T)',
    'x_y': r'(x, y)',
    'W_H': r'W \times H',
    'xo_yo': r'(x_o, y_o)',
    'span612': r'224\times700/256=612.5',
    'Ntrain': r'N_{\mathrm{train}}',
    '784N': r'784 \times N_{\mathrm{train}}',
    'F': r'F',
    'p10': r'p=10\%',
    'kcore': r'k_{\mathrm{core}}=\lfloor p \cdot |F| \rfloor',
    'Bstar_sub': r'B^* \subset F',
    'Bc': r'B_c',
    'k1': r'k=1',
    'di': r'd_i',
    'sx': r's(x)',
    'sigma4': r'\sigma=4.0',
    'M_R': r'M \in \mathbb{R}^{224\times224}',
    'Mtilde': r'\tilde{M}(x, y)',
    'Tmax': r'T_{\max}',
    'Tp95': r'T_{\mathrm{p95}}',
    'margin_expr': r'S_{\min}^{\mathrm{anom}} - S_{\max}^{\mathrm{norm}}',
    'fpr_interval': r'\mathrm{FPR} \in [0, 0.30]',
    'MC_MA': r'M_C = M_A',
}


def main():
    for tag, latex in DISPLAY.items():
        xml = omml.get(latex)
        omml.element(latex)
        print(f'D {tag:5} {omml.plain_text(xml)[:70]}')
    for key, latex in INLINE.items():
        xml = omml.get(latex)
        print(f'I {key:12} {omml.plain_text(xml)[:50]}')
    print('cached:', len(omml.CACHE_PATH.read_text(encoding='utf-8')))


if __name__ == '__main__':
    main()
