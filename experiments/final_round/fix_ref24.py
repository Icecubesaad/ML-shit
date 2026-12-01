from pathlib import Path
p = Path("scripts/94_build_full_paper.py")
L = p.read_text(encoding="utf-8").split("\n")
for i, l in enumerate(L):
    if l.strip().startswith('"Tschandl, P.; Rinner, C.; Apalla, Z.;'):
        L[i] = ('    "Tschandl, P.; Rinner, C.; Apalla, Z.; Argenziano, G.; Codella, N.; '
                'Halpern, A.; Janda, M.; Lallas, A.; Longo, C.; Malvehy, J.; et al. '
                'Human-computer collaboration for skin cancer recognition. Nat. Med. 2020, 26, 1229-1234.",')
        break
p.write_text("\n".join(L), encoding="utf-8")
print("fixed ref 24")
