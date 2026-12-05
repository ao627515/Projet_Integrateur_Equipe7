"""Met en forme reports/rapport_evaluation.md en Word (.docx), sans modifier son contenu.

Le .docx est écrit HORS du dépôt Git (les .docx et .pdf ne sont jamais versionnés).

    uv run python scripts/export_rapport_docx.py            # .docx seul
    uv run python scripts/export_rapport_docx.py --pdf      # .docx + .pdf et nombre de pages

La typographie est portée par les STYLES Word (Normal, Title, Heading 1 à 3, Caption,
List Bullet, plus trois styles du projet pour les tableaux, les figures et les listes
numérotées), pas par des réglages paragraphe par paragraphe.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Emu, Pt, RGBColor

from src.common.paths import PROJECT_ROOT, REPORTS_DIR

RACINE = PROJECT_ROOT
SOURCE = REPORTS_DIR / "rapport_evaluation.md"
SORTIE = PROJECT_ROOT.parent / "livrables_rapport" / "rapport_evaluation.docx"
EN_TETE = "Assistant Code du travail burkinabè - Évaluation"

LARGEUR_UTILE_CM = 21.0 - 2 * 2.5
LARGEUR_FIGURE_MAX_CM = 15.0

# Légendes des figures (le Markdown ne donne que le chemin du fichier).
LEGENDES = {
    "fig_test_comparaison_modeles.png": "Succès@5 et Rappel@5 sur aveugle et répartition sur la grille à 6 cas (test.json)",
    "fig_bootstrap_gains_test.png": "Écarts sur aveugle et IC 95 % par bootstrap apparié tiré par familles",
    "fig_test_refus_cascade.png": "Refus hors champ et faux refus (filtre amont seul et cascade complète) et matrice 3 × 3 de la cascade",
    "fig_analyse_erreurs_test_selected.png": "Analyse des erreurs de recherche de la chaîne retenue",
}

MAJUSCULES_SANS_ACCENT = str.maketrans(
    {"É": "E", "È": "E", "Ê": "E", "Ë": "E", "À": "A", "Â": "A", "Ä": "A", "Ç": "C",
     "Î": "I", "Ï": "I", "Ô": "O", "Ö": "O", "Ù": "U", "Û": "U", "Ü": "U"}
)


def regles_texte(texte: str) -> str:
    """Majuscules sans accent, pas de tiret cadratin, espace insécable avant %."""
    texte = texte.translate(MAJUSCULES_SANS_ACCENT)
    if "—" in texte:
        raise ValueError(f"Tiret cadratin trouvé dans le rapport : {texte[:80]!r}")
    texte = re.sub(r" %", " %", texte)
    return texte


def ajouter_texte_formate(paragraphe, texte: str, gras_force: bool = False) -> None:
    """Ajoute le texte Markdown en runs : **gras**, *italique*, `code` (affiché en texte normal)."""
    texte = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", texte)
    gras = False
    italique = False
    code = False
    morceau = ""
    i = 0

    def vider() -> None:
        nonlocal morceau
        if morceau:
            run = paragraphe.add_run(regles_texte(morceau))
            if gras or gras_force:
                run.bold = True
            if italique:
                run.italic = True
            morceau = ""

    while i < len(texte):
        if texte[i] == "`":
            code = not code
            i += 1
        elif not code and texte.startswith("**", i):
            vider()
            gras = not gras
            i += 2
        elif not code and texte[i] == "*":
            vider()
            italique = not italique
            i += 1
        else:
            morceau += texte[i]
            i += 1
    vider()


def regler_police(style, nom: str, taille: float, gras: bool | None = None, italique: bool | None = None) -> None:
    """Police du style, y compris pour les jeux de caractères asiatiques et complexes."""
    style.font.name = nom
    style.font.size = Pt(taille)
    if gras is not None:
        style.font.bold = gras
    if italique is not None:
        style.font.italic = italique
    rpr = style.element.get_or_add_rPr()
    polices = rpr.find(qn("w:rFonts"))
    if polices is None:
        polices = OxmlElement("w:rFonts")
        rpr.append(polices)
    for attribut in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if polices.get(qn(attribut)) is not None:
            del polices.attrib[qn(attribut)]
    for attribut in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        polices.set(qn(attribut), nom)


def regler_paragraphe(style, alignement, interligne: float, avant: float, apres: float) -> None:
    format_ = style.paragraph_format
    format_.alignment = alignement
    format_.line_spacing = interligne
    format_.space_before = Pt(avant)
    format_.space_after = Pt(apres)
    format_.first_line_indent = Cm(0)


def style_paragraphe(document, nom: str, base: str = "Normal"):
    styles = document.styles
    if nom in [s.name for s in styles]:
        return styles[nom]
    style = styles.add_style(nom, WD_STYLE_TYPE.PARAGRAPH)
    style.base_style = styles[base]
    style.quick_style = True
    return style


def configurer_styles(document) -> None:
    styles = document.styles

    normal = styles["Normal"]
    regler_police(normal, "Times New Roman", 12)
    regler_paragraphe(normal, WD_ALIGN_PARAGRAPH.JUSTIFY, 1.5, 0, 8)

    titres = [("Title", 16), ("Heading 1", 14), ("Heading 2", 13), ("Heading 3", 12)]
    for nom, taille in titres:
        style = styles[nom]
        regler_police(style, "Arial", taille, gras=True, italique=False)
        style.font.color.rgb = RGBColor(0, 0, 0)
        regler_paragraphe(style, WD_ALIGN_PARAGRAPH.LEFT, 1.15, 12, 6)
        style.paragraph_format.keep_with_next = True
    # Le style Title du modèle par défaut porte une bordure basse : on la retire.
    ppr_titre = styles["Title"].element.get_or_add_pPr()
    for bordure in ppr_titre.findall(qn("w:pBdr")):
        ppr_titre.remove(bordure)
    styles["Title"].paragraph_format.space_before = Pt(0)

    legende = styles["Caption"]
    regler_police(legende, "Arial", 11, gras=True, italique=True)
    legende.font.color.rgb = RGBColor(0, 0, 0)
    regler_paragraphe(legende, WD_ALIGN_PARAGRAPH.LEFT, 1.0, 4, 8)

    puce = styles["List Bullet"]
    regler_paragraphe(puce, WD_ALIGN_PARAGRAPH.JUSTIFY, 1.5, 0, 8)
    puce2 = styles["List Bullet 2"]
    regler_paragraphe(puce2, WD_ALIGN_PARAGRAPH.JUSTIFY, 1.5, 0, 8)

    numero = style_paragraphe(document, "Liste numérotée")
    regler_paragraphe(numero, WD_ALIGN_PARAGRAPH.JUSTIFY, 1.5, 0, 8)
    numero.paragraph_format.left_indent = Cm(0.63)
    numero.paragraph_format.first_line_indent = Cm(-0.63)

    texte_tableau = style_paragraphe(document, "Texte tableau")
    regler_police(texte_tableau, "Times New Roman", 11)
    regler_paragraphe(texte_tableau, WD_ALIGN_PARAGRAPH.LEFT, 1.0, 0, 0)
    # Chaque ligne reste solidaire de la suivante : un tableau n'est pas coupé entre deux pages.
    texte_tableau.paragraph_format.keep_with_next = True

    entete_tableau = style_paragraphe(document, "En-tête tableau", base="Texte tableau")
    regler_police(entete_tableau, "Times New Roman", 11, gras=True)

    figure = style_paragraphe(document, "Figure")
    regler_paragraphe(figure, WD_ALIGN_PARAGRAPH.CENTER, 1.0, 6, 0)
    figure.paragraph_format.keep_with_next = True

    for nom in ("Header", "Footer"):
        style = styles[nom]
        regler_police(style, "Times New Roman", 9)
        style.font.color.rgb = RGBColor(0x59, 0x59, 0x59)
        regler_paragraphe(style, WD_ALIGN_PARAGRAPH.CENTER, 1.0, 0, 0)


def configurer_page(document, en_tete_texte: str = EN_TETE) -> None:
    section = document.sections[0]
    section.orientation = WD_ORIENT.PORTRAIT
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    for cote in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(section, cote, Cm(2.5))

    entete = section.header.paragraphs[0]
    entete.style = document.styles["Header"]
    entete.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    entete.add_run(en_tete_texte)

    pied = section.footer.paragraphs[0]
    pied.style = document.styles["Footer"]
    run = pied.add_run()
    for type_, texte in (("begin", None), (None, "PAGE"), ("end", None)):
        if type_ is not None:
            champ = OxmlElement("w:fldChar")
            champ.set(qn("w:fldCharType"), type_)
            run._r.append(champ)
        else:
            instruction = OxmlElement("w:instrText")
            instruction.set(qn("xml:space"), "preserve")
            instruction.text = texte
            run._r.append(instruction)


def cellules(ligne: str) -> list[str]:
    return [c.strip() for c in ligne.strip().strip("|").split("|")]


def ajouter_tableau(document, lignes: list[str]) -> None:
    entete = cellules(lignes[0])
    alignements = []
    for marqueur in cellules(lignes[1]):
        if marqueur.startswith(":") and marqueur.endswith(":"):
            alignements.append(WD_ALIGN_PARAGRAPH.CENTER)
        elif marqueur.endswith(":"):
            alignements.append(WD_ALIGN_PARAGRAPH.RIGHT)
        else:
            alignements.append(WD_ALIGN_PARAGRAPH.LEFT)
    corps = [cellules(l) for l in lignes[2:]]

    tableau = document.add_table(rows=1 + len(corps), cols=len(entete))
    tableau.style = document.styles["Table Grid"]
    tableau.alignment = WD_TABLE_ALIGNMENT.CENTER
    tableau.autofit = False

    # Largeur des colonnes proportionnelle à la longueur du texte, sur toute la largeur utile.
    longueurs = []
    for j in range(len(entete)):
        textes = [entete[j]] + [ligne[j] for ligne in corps]
        longueurs.append(max(8, max(len(t.replace("`", "").replace("*", "")) for t in textes)))
    total = sum(longueurs)
    largeurs = [Cm(LARGEUR_UTILE_CM * l / total) for l in longueurs]

    for i, ligne in enumerate([entete] + corps):
        for j, texte in enumerate(ligne):
            cellule = tableau.cell(i, j)
            cellule.width = largeurs[j]
            paragraphe = cellule.paragraphs[0]
            if i == 0:
                paragraphe.style = document.styles["En-tête tableau"]
            else:
                paragraphe.style = document.styles["Texte tableau"]
            paragraphe.alignment = alignements[j]
            ajouter_texte_formate(paragraphe, texte)

    # Ligne d'en-tête répétée si le tableau passe sur deux pages.
    trpr = tableau.rows[0]._tr.get_or_add_trPr()
    repeter = OxmlElement("w:tblHeader")
    repeter.set(qn("w:val"), "true")
    trpr.append(repeter)
    # Espace après le tableau.
    document.add_paragraph().paragraph_format.space_after = Pt(0)


def ajouter_figure(document, chemin: Path, numero: int) -> None:
    from docx.image.image import Image

    image = Image.from_file(str(chemin))
    largeur_naturelle = Emu(int(image.px_width / image.horz_dpi * 914400))
    largeur = min(largeur_naturelle, Cm(LARGEUR_FIGURE_MAX_CM))
    paragraphe = document.add_paragraph(style=document.styles["Figure"])
    paragraphe.add_run().add_picture(str(chemin), width=largeur)
    legende = document.add_paragraph(style=document.styles["Caption"])
    ajouter_texte_formate(legende, f"Figure {numero} : {LEGENDES.get(chemin.name, chemin.stem)}")


RE_FIGURE_SEULE = re.compile(r"^\*Figure associée : `([^`]+\.png)`\.?\*$")
RE_FIGURE_DANS_TEXTE = re.compile(r"`(reports/figures/[^`]+\.png)`")
RE_PUCE = re.compile(r"^(\s*)- (.*)$")
RE_NUMERO = re.compile(r"^(\s*)(\d+)\. (.*)$")


def convertir(source: Path, sortie: Path) -> Path:
    document = Document()
    configurer_styles(document)
    configurer_page(document)

    lignes = source.read_text(encoding="utf-8").splitlines()
    numero_figure = 0
    figures_en_attente: list[Path] = []
    paragraphe_courant: list[str] = []

    def vider_paragraphe() -> None:
        if paragraphe_courant:
            texte = " ".join(paragraphe_courant)
            ajouter_texte_formate(document.add_paragraph(style=document.styles["Normal"]), texte)
            paragraphe_courant.clear()

    def vider_figures() -> None:
        nonlocal numero_figure
        for chemin in figures_en_attente:
            numero_figure += 1
            ajouter_figure(document, chemin, numero_figure)
        figures_en_attente.clear()

    i = 0
    while i < len(lignes):
        ligne = lignes[i]
        brute = ligne.strip()

        if brute == "":
            vider_paragraphe()
            i += 1
            continue

        if brute.startswith("#"):
            vider_paragraphe()
            vider_figures()
            niveau = len(brute) - len(brute.lstrip("#"))
            texte = brute[niveau:].strip()
            if niveau == 1:
                style = document.styles["Title"]
            else:
                style = document.styles[f"Heading {min(niveau - 1, 3)}"]
            ajouter_texte_formate(document.add_paragraph(style=style), texte)
            i += 1
            continue

        if brute == "---":
            vider_paragraphe()
            vider_figures()
            i += 1
            continue

        if brute.startswith("|"):
            vider_paragraphe()
            bloc = []
            while i < len(lignes) and lignes[i].strip().startswith("|"):
                bloc.append(lignes[i])
                i += 1
            ajouter_tableau(document, bloc)
            continue

        figure_seule = RE_FIGURE_SEULE.match(brute)
        if figure_seule:
            vider_paragraphe()
            numero_figure += 1
            ajouter_figure(document, RACINE / figure_seule.group(1), numero_figure)
            i += 1
            continue

        for chemin in RE_FIGURE_DANS_TEXTE.findall(brute):
            figures_en_attente.append(RACINE / chemin)

        puce = RE_PUCE.match(ligne)
        numero = RE_NUMERO.match(ligne)
        if puce:
            vider_paragraphe()
            if len(puce.group(1)) >= 2:
                style = document.styles["List Bullet 2"]
            else:
                style = document.styles["List Bullet"]
            ajouter_texte_formate(document.add_paragraph(style=style), puce.group(2))
        elif numero:
            vider_paragraphe()
            paragraphe = document.add_paragraph(style=document.styles["Liste numérotée"])
            ajouter_texte_formate(paragraphe, f"{numero.group(2)}.\t{numero.group(3)}")
        else:
            paragraphe_courant.append(brute)
        i += 1

    vider_paragraphe()
    vider_figures()

    document.core_properties.title = "Rapport d'évaluation sur le jeu de test"
    document.core_properties.author = "Assistant Code du travail 2026"
    sortie.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(sortie))
    return sortie


def convertir_pdf(docx: Path) -> Path:
    """LibreOffice si présent, sinon Microsoft Word (Windows) via PowerShell."""
    pdf = docx.with_suffix(".pdf")
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice:
        subprocess.run(
            [soffice, "--headless", "--convert-to", "pdf", "--outdir", str(docx.parent), str(docx)],
            check=True,
        )
        return pdf
    script = (
        "$w = New-Object -ComObject Word.Application; $w.Visible = $false; "
        f"$d = $w.Documents.Open('{docx}', $false, $true); "
        f"$d.SaveAs([ref] '{pdf}', [ref] 17); $d.Close($false); $w.Quit()"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True)
    return pdf


def compter_pages(pdf: Path) -> int:
    import pymupdf

    with pymupdf.open(str(pdf)) as fichier:
        return fichier.page_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", "--entree", dest="source", type=Path, default=SOURCE)
    parser.add_argument("--sortie", type=Path, default=SORTIE)
    parser.add_argument("--pdf", action="store_true", help="convertit aussi en PDF et compte les pages")
    args = parser.parse_args()

    try:
        docx = convertir(args.source, args.sortie.resolve())
        print(f"Word : {docx}")
        if args.pdf:
            pdf = convertir_pdf(docx)
            print(f"PDF : {pdf} | {compter_pages(pdf)} pages")
    except (FileNotFoundError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Erreur d'export : {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
