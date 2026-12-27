#!/usr/bin/env python3
"""5' donor (GT), 3' acceptor (AG+PPT) ve branch point PWM tarayicisi."""

from __future__ import annotations

import argparse
import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

# Insan 5' donor 9-mer olasilik matrisi: [-3,-2,-1 | +1(G),+2(T),+3,+4,+5,+6]
_DONOR_PROBS = [
    {"A": 0.34, "C": 0.35, "G": 0.19, "T": 0.12},  # -3 (C/A)
    {"A": 0.62, "C": 0.11, "G": 0.12, "T": 0.15},  # -2 (A)
    {"A": 0.10, "C": 0.03, "G": 0.80, "T": 0.07},  # -1 (G)
    {"A": 0.005, "C": 0.005, "G": 0.985, "T": 0.005},  # +1 (G)
    {"A": 0.005, "C": 0.005, "G": 0.005, "T": 0.985},  # +2 (T)
    {"A": 0.59, "C": 0.03, "G": 0.35, "T": 0.03},  # +3 (A/G)
    {"A": 0.70, "C": 0.08, "G": 0.11, "T": 0.11},  # +4 (A)
    {"A": 0.08, "C": 0.06, "G": 0.80, "T": 0.06},  # +5 (G)
    {"A": 0.16, "C": 0.15, "G": 0.19, "T": 0.50},  # +6 (T)
]

# Insan 3' acceptor 23-mer olasilik matrisi: 20 intronik PPT/AG [-20..-1] + 3 ekzonik [+1..+3]
_PPT_POS = {"A": 0.11, "C": 0.37, "G": 0.11, "T": 0.41}
_ACCEPTOR_PROBS = (
    [_PPT_POS] * 15
    + [
        {"A": 0.12, "C": 0.38, "G": 0.10, "T": 0.40},  # -5
        {"A": 0.25, "C": 0.27, "G": 0.22, "T": 0.26},  # -4
        {"A": 0.04, "C": 0.74, "G": 0.02, "T": 0.20},  # -3 (C/T)
        {"A": 0.985, "C": 0.005, "G": 0.005, "T": 0.005},  # -2 (A)
        {"A": 0.005, "C": 0.005, "G": 0.985, "T": 0.005},  # -1 (G)
        {"A": 0.24, "C": 0.14, "G": 0.51, "T": 0.11},  # +1 (G)
        {"A": 0.26, "C": 0.24, "G": 0.25, "T": 0.25},  # +2
        {"A": 0.24, "C": 0.26, "G": 0.25, "T": 0.25},  # +3
    ]
)

_PYR = {"C", "T"}


@dataclass
class SiteHit:
    pos: int  # 0 tabanli pencere baslangici
    kind: str  # donor | acceptor
    motif: str
    score: float


@dataclass
class VariantImpact:
    locus: str
    pos: int  # 1 tabanli
    ref: str
    alt: str
    site_type: str
    wt_score: float
    mut_score: float
    delta_score: float
    best_cryptic_pos: int | None
    cryptic_gain: float
    classification: str
    note: str


def _pwm_score(kmer: str, probs: list[dict[str, float]]) -> float:
    score = 0.0
    for base, col in zip(kmer.upper(), probs):
        p = col.get(base, 0.005)
        score += math.log2(p / 0.25)
    return round(score, 3)


def score_donor(nine_mer: str) -> float:
    if len(nine_mer) != 9:
        raise ValueError("donor PWM 9 nt bekler (3 ekzon + 6 intron)")
    return _pwm_score(nine_mer, _DONOR_PROBS)


def score_acceptor(seq23: str) -> float:
    if len(seq23) != 23:
        raise ValueError("acceptor PWM 23 nt bekler (20 intron + 3 ekzon)")
    return _pwm_score(seq23, _ACCEPTOR_PROBS)


def scan_donors(seq: str, min_score: float = 0.0) -> list[SiteHit]:
    s = seq.upper()
    hits = []
    for i in range(len(s) - 8):
        sc = score_donor(s[i : i + 9])
        if sc >= min_score:
            hits.append(SiteHit(i, "donor", s[i : i + 9], sc))
    return hits


def scan_acceptors(seq: str, min_score: float = 0.0) -> list[SiteHit]:
    s = seq.upper()
    hits = []
    for i in range(len(s) - 22):
        sc = score_acceptor(s[i : i + 23])
        if sc >= min_score:
            hits.append(SiteHit(i, "acceptor", s[i : i + 23], sc))
    return hits


def find_branch_points(seq: str, ag_pos: int) -> list[tuple[int, str]]:
    """3' AG dinukleotidinden 18-40 nt yukaridaki YUNAY dallanma motiflerini arar."""
    s = seq.upper()
    lo = max(0, ag_pos - 40)
    hi = max(0, ag_pos - 18)
    found: list[tuple[int, str]] = []
    for i in range(lo, min(hi - 4, len(s) - 4)):
        k = s[i : i + 5]
        if k[0] in _PYR and k[1] == "T" and k[3] == "A" and k[4] in _PYR:
            found.append((i + 1, k))
    return found


def donor_profile(seq: str) -> list[float]:
    s = seq.upper()
    return [score_donor(s[i : i + 9]) for i in range(len(s) - 8)]


def read_fasta(path: Path | str) -> dict[str, str]:
    records: dict[str, list[str]] = {}
    name = ""
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        ln = raw.strip()
        if not ln:
            continue
        if ln.startswith(">"):
            name = ln[1:].split()[0]
            records[name] = []
        elif name:
            records[name].append(ln.upper())
    return {k: "".join(v) for k, v in records.items()}


def read_variants_tsv(path: Path | str) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def evaluate_variant(
    locus: str,
    wt_seq: str,
    pos_1based: int,
    ref: str,
    alt: str,
    site_type: str,
    canonical_idx: int,
) -> VariantImpact:
    """Kanonik kirpilma skorundaki degisimi ve pencere ici kriptik site kazanimini olcer."""
    idx = pos_1based - 1
    ref_u, alt_u = ref.upper(), alt.upper()
    if wt_seq[idx : idx + len(ref_u)] != ref_u:
        raise ValueError(f"{locus}:{pos_1based} referans uyusmuyor (beklenen {ref_u}, bulunan {wt_seq[idx:idx+len(ref_u)]})")
    mut_seq = wt_seq[:idx] + alt_u + wt_seq[idx + len(ref_u) :]

    if site_type == "donor":
        wt_sc = score_donor(wt_seq[canonical_idx : canonical_idx + 9])
        mut_sc = score_donor(mut_seq[canonical_idx : canonical_idx + 9])
        wt_di = wt_seq[canonical_idx + 3 : canonical_idx + 5]
        mut_di = mut_seq[canonical_idx + 3 : canonical_idx + 5]
        w_len = 9
        scorer = score_donor
        weak_label = "donor_weakening"
    else:
        wt_sc = score_acceptor(wt_seq[canonical_idx : canonical_idx + 23])
        mut_sc = score_acceptor(mut_seq[canonical_idx : canonical_idx + 23])
        wt_di = wt_seq[canonical_idx + 18 : canonical_idx + 20]
        mut_di = mut_seq[canonical_idx + 18 : canonical_idx + 20]
        w_len = 23
        scorer = score_acceptor
        weak_label = "acceptor_weakening"

    delta = round(mut_sc - wt_sc, 3)

    # mutasyonun ustunden gecen tum kanonik disi pencerelerde kriptik site artisini kontrol et
    best_c_pos: int | None = None
    best_gain = 0.0
    max_s = min(len(wt_seq), len(mut_seq)) - w_len
    scan_lo = max(0, idx - w_len + 1)
    scan_hi = min(max_s, idx)
    for st in range(scan_lo, scan_hi + 1):
        if st == canonical_idx:
            continue
        w_k = wt_seq[st : st + w_len]
        m_k = mut_seq[st : st + w_len]
        g = scorer(m_k) - scorer(w_k)
        # yeni olusan motifin gercekten makul bir skor (+1.0 uzeri) uretmesi gerekir
        if scorer(m_k) >= 1.0 and g > best_gain:
            best_gain = round(g, 3)
            best_c_pos = st + 1

    if wt_di in {"GT", "AG"} and mut_di != wt_di:
        cls = "canonical_splice_loss"
        note = f"{wt_di}->{mut_di} kanonik dinukleotid bozuldu"
    elif best_gain >= 2.5 and best_c_pos is not None:
        cls = "cryptic_site_gain"
        note = f"pos {best_c_pos} civari yeni {site_type} (+{best_gain:.2f})"
    elif delta <= -1.5:
        cls = weak_label
        note = f"kanonik {site_type} zayifladi ({delta:+.2f})"
    else:
        cls = "minimal_splice_effect"
        note = "belirgin kirpilma kaybi/kazanimi yok"

    return VariantImpact(
        locus=locus, pos=pos_1based, ref=ref_u, alt=alt_u, site_type=site_type,
        wt_score=wt_sc, mut_score=mut_sc, delta_score=delta,
        best_cryptic_pos=best_c_pos, cryptic_gain=best_gain,
        classification=cls, note=note,
    )


def generate_demo(out_dir: Path | str) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Her kayitta ekzon/intron baglami; canonical_idx 0-tabanli pencere baslangici
    # donor: GT = canonical_idx+3..+5 (27..29), acceptor: AG = canonical_idx+18..+20 (33..35)
    loci = {
        "CFTR_EX10_D": ("donor", 24, "ACTTGTTAATGCAGATGAAACAGCAAGTAAGTACCACAGGATTTCCATTGCATTTTCCAGAGGT"),
        "DMD_EX44_D": ("donor", 24, "TTTCCAGGCTGCTCTCTGAGACAGAGGTAAGTCCTTTAGACTAGTCAGATCTTAAGGACCATTC"),
        "LMNA_EX11_D": ("donor", 24, "GGCGGGTGGACAGGCAAGTGAACAGGCTGGTGAGTGAGCTCGCCACTGTAGCTTCTAGCTTGAG"),
        "BRCA1_EX19_A": ("acceptor", 15, "ACTTGCTTCTCCTTTTCCTTTCTCCCTTCTAGGGCTACTTTCATTTTAACCTGGATTCTACCAA"),
        "SMN1_EX7_A": ("acceptor", 15, "ATAGTTACTTATTTTCTCTTTCTTTCTTCCAGGGTTTTAGACAAAATCAAAAAGAAGGAAGGTG"),
    }

    def _ensure_dinuc(s: str, offset: int, dinuc: str) -> str:
        lst = list(s)
        lst[offset], lst[offset + 1] = dinuc[0], dinuc[1]
        return "".join(lst)

    for nm in ("CFTR_EX10_D", "DMD_EX44_D", "LMNA_EX11_D"):
        kind, ci, sq = loci[nm]
        loci[nm] = (kind, ci, _ensure_dinuc(sq, ci + 3, "GT"))
    for nm in ("BRCA1_EX19_A", "SMN1_EX7_A"):
        kind, ci, sq = loci[nm]
        loci[nm] = (kind, ci, _ensure_dinuc(sq, ci + 18, "AG"))

    fa_path = out / "junctions.fa"
    fa_lines = []
    for name, (_, _, seq) in loci.items():
        fa_lines.extend([f">{name}", seq])
    fa_path.write_text("\n".join(fa_lines) + "\n", encoding="utf-8")

    # LMNA_EX11_D: pos 15 C->T (CAGGCAAGT -> CAGGTAAGT) kriptik donor olusturur
    tsv_rows = [
        ("CFTR_EX10_D", 28, "A", "donor", 24),
        ("CFTR_EX10_D", 32, "A", "donor", 24),
        ("CFTR_EX10_D", 14, "C", "donor", 24),      # gercek degisim (G>C, minimal etki)
        ("DMD_EX44_D", 29, "G", "donor", 24),
        ("DMD_EX44_D", 27, "A", "donor", 24),
        ("LMNA_EX11_D", 15, "T", "donor", 24),
        ("BRCA1_EX19_A", 35, "A", "acceptor", 15),
        ("BRCA1_EX19_A", 22, "A", "acceptor", 15),
        ("SMN1_EX7_A", 34, "G", "acceptor", 15),
        ("SMN1_EX7_A", 23, "C", "acceptor", 15),    # PPT T>C (pirimidin->pirimidin, minimal etki)
    ]
    tsv_path = out / "splice_variants.tsv"
    with tsv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["locus", "pos", "ref", "alt", "site_type", "canonical_idx"])
        for locus, pos, alt, stype, ci in tsv_rows:
            ref = loci[locus][2][pos - 1]
            w.writerow([locus, pos, ref, alt, stype, ci])

    return fa_path, tsv_path


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="splicemap", description="Kirpilma bolgesi (donor/acceptor) PWM ve varyant araci")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("demo", help="Ornek junction FASTA ve varyant TSV uret")
    d.add_argument("--output-dir", default=".")

    a = sub.add_parser("analyze", help="Splice varyant etkilerini ve profil grafigini hesapla")
    a.add_argument("--fasta", required=True)
    a.add_argument("--variants", required=True)
    a.add_argument("--out-tsv", default="splice_results.tsv")
    a.add_argument("--plot", default="splice_profile.png")
    a.add_argument("--plot-locus", default="LMNA_EX11_D")
    args = p.parse_args(argv)

    if args.command == "demo":
        fp, tp = generate_demo(args.output_dir)
        print(f"demo yazildi -> {fp}, {tp}")
        return 0

    loci = read_fasta(args.fasta)
    rows = read_variants_tsv(args.variants)
    impacts: list[VariantImpact] = []
    for row in rows:
        impacts.append(
            evaluate_variant(
                row["locus"],
                loci[row["locus"]],
                int(row["pos"]),
                row["ref"],
                row["alt"],
                row["site_type"],
                int(row["canonical_idx"]),
            )
        )

    out_tsv = Path(args.out_tsv)
    with out_tsv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow([
            "locus", "pos", "ref", "alt", "site_type",
            "wt_score", "mut_score", "delta_score",
            "best_cryptic_pos", "cryptic_gain", "classification", "note",
        ])
        for im in impacts:
            w.writerow([
                im.locus, im.pos, im.ref, im.alt, im.site_type,
                im.wt_score, im.mut_score, im.delta_score,
                im.best_cryptic_pos or "", im.cryptic_gain, im.classification, im.note,
            ])

    for im in impacts:
        print(f"{im.locus}:{im.pos} {im.ref}>{im.alt} -> {im.classification} (d={im.delta_score:+.2f}, crypt=+{im.cryptic_gain:.2f})")

    if args.plot and args.plot_locus in loci:
        from plot_splice import plot_donor_track

        target_row = next((r for r in rows if r["locus"] == args.plot_locus), None)
        if target_row:
            wt = loci[args.plot_locus]
            p_idx = int(target_row["pos"]) - 1
            mut = wt[:p_idx] + target_row["alt"].upper() + wt[p_idx + len(target_row["ref"]) :]
            plot_donor_track(
                args.plot_locus, wt, mut,
                canonical_idx=int(target_row["canonical_idx"]),
                mut_pos_1based=int(target_row["pos"]),
                out_path=args.plot,
            )
            print(f"grafik -> {args.plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
