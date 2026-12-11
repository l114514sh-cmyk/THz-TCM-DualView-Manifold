import json
import re
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

from PIL import Image

# ==============================================================================
# Project-Relative Paths (V3 Isolated Outputs — Never Touches V2.3 Files)
# ==============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
V3_MASTER_DIR = PROJECT_DIR / "05_实验结果" / "V3_Master"
V3_PILOT_DIR = PROJECT_DIR / "05_实验结果" / "V3_Pilot"
V2_RES_DIR = PROJECT_DIR / "05_实验结果" / "CHEMOLAB_V2"
FIG_DIR = V3_MASTER_DIR / "Figures"
OUT_DIR = PROJECT_DIR / "06_论文写作" / "CHEMOLAB_V3_Submission"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MS = json.loads((V3_MASTER_DIR / "V3_Master_Summary.json").read_text(encoding="utf-8"))
PL = json.loads((V3_PILOT_DIR / "v3_feasibility_pilot.json").read_text(encoding="utf-8"))
XF = json.loads((V3_PILOT_DIR / "v3_cross_domain_transfer_results.json").read_text(encoding="utf-8"))
V2 = json.loads((V2_RES_DIR / "CHEMOLAB_V2_Master_Summary.json").read_text(encoding="utf-8"))

SA = MS["suite_a_inhouse_10seed"]
SB = MS["suite_b_6cohort_and_ablation"]
SC = MS["suite_c_fft_shift_curve"]
SD = MS["suite_d_ood_js_ostta_and_adulterant"]
SE = MS["suite_e_multi_alpha_conformal"]
SF = MS["suite_f_oob_bounds_and_yscramble"]
AUD3 = V2["leakage_audit"]["audit3_grouped_vs_random"]
COH2 = V2["cohorts"]


# ==============================================================================
# Native Zero-Dependency OOXML (.docx) Builder (EN, ZH, Bilingual)
# ==============================================================================
class DocxBuilder:
    def __init__(self, mode="en"):
        assert mode in ("en", "zh", "bilingual")
        self.mode = mode
        self.bilingual = (mode == "bilingual")
        self.body_parts = []
        self.media_files = []
        self._img_counter = 0

    @staticmethod
    def _run(text, bold=False, italic=False, size_pt=11.0, color=None):
        rpr = ['<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman" w:eastAsia="SimSun"/>']
        if bold:
            rpr.append('<w:b/>')
        if italic:
            rpr.append('<w:i/>')
        rpr.append(f'<w:sz w:val="{int(size_pt * 2)}"/><w:szCs w:val="{int(size_pt * 2)}"/>')
        if color:
            rpr.append(f'<w:color w:val="{color}"/>')
        t = escape(str(text))
        return f'<w:r><w:rPr>{"".join(rpr)}</w:rPr><w:t xml:space="preserve">{t}</w:t></w:r>'

    def add_para(self, runs_or_text, align="both", space_before=0, space_after=100, line=310,
                 first_line_indent=0, bold=False, italic=False, size_pt=11.0, color=None, keep_next=False):
        ppr = [f'<w:spacing w:before="{space_before}" w:after="{space_after}" w:line="{line}" w:lineRule="auto"/>']
        if align:
            ppr.append(f'<w:jc w:val="{align}"/>')
        if first_line_indent:
            ppr.append(f'<w:ind w:firstLine="{first_line_indent}"/>')
        if keep_next:
            ppr.append('<w:keepNext/>')
        inner = (
            self._run(runs_or_text, bold=bold, italic=italic, size_pt=size_pt, color=color)
            if isinstance(runs_or_text, str)
            else "".join(runs_or_text)
        )
        self.body_parts.append(f'<w:p><w:pPr>{"".join(ppr)}</w:pPr>{inner}</w:p>')

    def add_title(self, en_title, zh_title=""):
        if self.mode == "zh":
            self.add_para(zh_title or en_title, align="center", space_before=80, space_after=120, line=300, bold=True, size_pt=14.5)
            return
        self.add_para(en_title, align="center", space_before=80, space_after=90, line=300, bold=True, size_pt=13.5)
        if self.bilingual and zh_title:
            self.add_para(zh_title, align="center", space_before=0, space_after=150, line=300, bold=True, size_pt=12.0, color="2B4C7E")

    def add_heading(self, en_text, zh_text="", level=1):
        sz_en = 12.2 if level == 1 else 11.2
        sz_zh = 11.2 if level == 1 else 10.2
        sb = 220 if level == 1 else 150
        if self.mode == "zh":
            self.add_para(zh_text or en_text, align="left", space_before=sb, space_after=85,
                          line=280, bold=True, size_pt=12.8 if level == 1 else 11.4, keep_next=True)
            return
        self.add_para(en_text, align="left", space_before=sb, space_after=40 if self.bilingual else 80,
                      line=280, bold=True, italic=(level == 2), size_pt=sz_en, keep_next=True)
        if self.bilingual and zh_text:
            self.add_para(zh_text, align="left", space_before=0, space_after=85,
                          line=260, bold=True, size_pt=sz_zh, color="2B4C7E", keep_next=True)

    def add_body(self, en_text, zh_text="", first_line_indent=420):
        if self.mode == "zh":
            self.add_para(zh_text or en_text, align="both", space_before=20, space_after=115,
                          line=320, first_line_indent=first_line_indent, size_pt=10.8)
            return
        self.add_para(en_text, align="both", space_before=20, space_after=60 if self.bilingual else 110,
                      line=310, first_line_indent=first_line_indent, size_pt=10.8)
        if self.bilingual and zh_text:
            self.add_para(zh_text, align="both", space_before=0, space_after=125,
                          line=300, first_line_indent=first_line_indent, size_pt=10.2, color="333333")

    def add_bullet(self, en_text, zh_text=""):
        if self.mode == "zh":
            self.add_para("•  " + (zh_text or en_text), align="both", space_before=20, space_after=80, line=300, size_pt=10.6)
            return
        self.add_para("•  " + en_text, align="both", space_before=20, space_after=40 if self.bilingual else 80,
                      line=290, size_pt=10.6)
        if self.bilingual and zh_text:
            self.add_para("   " + zh_text, align="both", space_before=0, space_after=90,
                          line=280, size_pt=10.0, color="333333")

    def add_equation(self, eq_text, eq_num):
        eq_r = self._run(eq_text, italic=True, size_pt=10.4)
        num_r = self._run(f"({eq_num})", bold=False, size_pt=10.4)
        tbl = (
            '<w:tbl>'
            '<w:tblPr><w:tblW w:w="9360" w:type="dxa"/><w:jc w:val="center"/>'
            '<w:tblBorders><w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/>'
            '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/></w:tblBorders></w:tblPr>'
            '<w:tblGrid><w:gridCol w:w="8260"/><w:gridCol w:w="1100"/></w:tblGrid>'
            '<w:tr><w:trPr><w:cantSplit/></w:trPr>'
            f'<w:tc><w:tcPr><w:tcW w:w="8260" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
            f'<w:p><w:pPr><w:spacing w:before="40" w:after="40" w:line="245" w:lineRule="auto"/><w:jc w:val="center"/></w:pPr>{eq_r}</w:p></w:tc>'
            f'<w:tc><w:tcPr><w:tcW w:w="1100" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
            f'<w:p><w:pPr><w:spacing w:before="40" w:after="40" w:line="245" w:lineRule="auto"/><w:jc w:val="right"/></w:pPr>{num_r}</w:p></w:tc>'
            '</w:tr></w:tbl>'
        )
        self.body_parts.append(tbl)

    def add_page_break(self):
        self.body_parts.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')

    def add_image(self, img_path, width_inches=6.2, max_height_inches=6.8,
                  en_prefix="", en_caption="", zh_prefix="", zh_caption=""):
        img_path = Path(img_path)
        if not img_path.exists():
            raise FileNotFoundError(f"Missing figure file: {img_path}")
        with Image.open(img_path) as im:
            px_w, px_h = im.size
        aspect = px_h / float(px_w)
        w_in = width_inches
        h_in = w_in * aspect
        if h_in > max_height_inches:
            h_in = max_height_inches
            w_in = h_in / aspect
        cx = int(round(w_in * 914400))
        cy = int(round(h_in * 914400))

        self._img_counter += 1
        rel_id = f"rIdImg{self._img_counter}"
        arc_name = f"media/image{self._img_counter}.png"
        self.media_files.append((rel_id, arc_name, str(img_path)))

        drawing_xml = (
            f'<w:p><w:pPr><w:spacing w:before="110" w:after="45"/><w:jc w:val="center"/><w:keepNext/></w:pPr>'
            '<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
            f'<wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent l="0" t="0" r="0" b="0"/>'
            f'<wp:docPr id="{self._img_counter}" name="Picture {self._img_counter}"/>'
            '<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:nvPicPr><pic:cNvPr id="{self._img_counter}" name="Picture {self._img_counter}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rel_id}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
            '</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>'
        )
        self.body_parts.append(drawing_xml)
        if self.mode == "zh":
            if zh_caption:
                self.add_para([self._run(zh_prefix, bold=True, size_pt=9.5), self._run(zh_caption, size_pt=9.5)],
                              align="both", space_before=20, space_after=125, line=255)
            return
        if en_caption:
            self.add_para([self._run(en_prefix, bold=True, size_pt=9.5), self._run(en_caption, size_pt=9.5)],
                          align="both", space_before=20, space_after=35 if self.bilingual else 125, line=250)
        if self.bilingual and zh_caption:
            self.add_para([self._run(zh_prefix, bold=True, size_pt=9.2, color="2B4C7E"),
                           self._run(zh_caption, size_pt=9.2, color="333333")],
                          align="both", space_before=0, space_after=125, line=245)

    def add_table(self, headers, rows, col_widths_dxa, en_title="", zh_title="", zh_headers=None,
                  zh_rows=None, bold_row_indices=None, font_pt=8.2, standalone_page=False):
        if standalone_page:
            self.add_page_break()
        use_headers = zh_headers if (self.mode == "zh" and zh_headers) else headers
        use_rows = zh_rows if (self.mode == "zh" and zh_rows) else rows
        if self.mode == "zh":
            if zh_title:
                self.add_para(zh_title, align="left", space_before=80, space_after=55,
                              line=245, bold=True, size_pt=9.8, keep_next=True)
        else:
            if en_title:
                self.add_para(en_title, align="left", space_before=80, space_after=25 if self.bilingual else 55,
                              line=245, bold=True, size_pt=9.8, keep_next=True)
            if self.bilingual and zh_title:
                self.add_para(zh_title, align="left", space_before=0, space_after=55,
                              line=235, bold=True, size_pt=9.4, color="2B4C7E", keep_next=True)
        bold_set = set(bold_row_indices or [])
        total_w = sum(col_widths_dxa)
        grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in col_widths_dxa)
        tbl_pr = (
            f'<w:tblPr><w:tblW w:w="{total_w}" w:type="dxa"/><w:jc w:val="center"/>'
            '<w:tblBorders>'
            '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
            '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
            '<w:left w:val="none"/><w:right w:val="none"/>'
            '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
            '</w:tblBorders>'
            '<w:tblCellMar><w:top w:w="40" w:type="dxa"/><w:bottom w:w="40" w:type="dxa"/>'
            '<w:left w:w="50" w:type="dxa"/><w:right w:w="50" w:type="dxa"/></w:tblCellMar></w:tblPr>'
        )

        def make_row(cells, is_header=False, is_bold=False, keep_next_row=True):
            tr_pr = '<w:trPr><w:cantSplit/>' + ('<w:tblHeader/>' if is_header else '') + '</w:trPr>'
            kn_xml = '<w:keepNext/>' if keep_next_row else ''
            tds = []
            for idx, (val, w) in enumerate(zip(cells, col_widths_dxa)):
                jc = "left" if idx == 0 else "center"
                bdr = '<w:tcBorders><w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/></w:tcBorders>' if is_header else ''
                shd = '<w:shd w:val="clear" w:color="auto" w:fill="F2F5F9"/>' if is_header else ''
                run = self._run(val, bold=(is_header or is_bold), size_pt=font_pt)
                tds.append(
                    f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{bdr}{shd}<w:vAlign w:val="center"/></w:tcPr>'
                    f'<w:p><w:pPr><w:spacing w:before="16" w:after="16" w:line="210" w:lineRule="auto"/><w:jc w:val="{jc}"/>{kn_xml}</w:pPr>{run}</w:p></w:tc>'
                )
            return f'<w:tr>{tr_pr}{"".join(tds)}</w:tr>'

        all_rows = [make_row(use_headers, is_header=True, keep_next_row=True)]
        n_data = len(use_rows)
        for r_i, row in enumerate(use_rows):
            all_rows.append(make_row(row, is_header=False, is_bold=(r_i in bold_set), keep_next_row=(r_i < n_data - 1)))
        self.body_parts.append(f'<w:tbl>{tbl_pr}<w:tblGrid>{grid}</w:tblGrid>{"".join(all_rows)}</w:tbl>')
        if standalone_page:
            self.add_page_break()
        else:
            self.add_para("", space_before=0, space_after=55, line=110, size_pt=6)

    def save(self, out_path):
        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:wpc="http://schemas.microsoft.com/office/word/2010/wordprocessingCanvas" '
            'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
            'xmlns:o="urn:schemas-microsoft-com:office:office" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" '
            'xmlns:v="urn:schemas-microsoft-com:vml" '
            'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
            'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
            'xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml">'
            '<w:body>'
            + "".join(self.body_parts)
            + '<w:sectPr>'
            '<w:pgSz w:w="12240" w:h="15840"/>'
            '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="720" w:footer="720" w:gutter="0"/>'
            '</w:sectPr></w:body></w:document>'
        )
        content_types = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '</Types>'
        )
        rels_root = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '</Relationships>'
        )
        img_rels = "".join(
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{arc}"/>'
            for rid, arc, _ in self.media_files
        )
        doc_rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{img_rels}</Relationships>'
        )
        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types)
            zf.writestr("_rels/.rels", rels_root)
            zf.writestr("word/_rels/document.xml.rels", doc_rels)
            zf.writestr("word/document.xml", doc_xml)
            for _, arc, fp in self.media_files:
                zf.write(fp, f"word/{arc}")


# ==============================================================================
# Verified Sequential References [1]..[32] (Ordered Strictly by First Cite)
# ==============================================================================
REFS_V3 = [
    "[1] M. Tonouchi, Cutting-edge terahertz technology, Nat. Photonics 1 (2007) 97–105.",
    "[2] P.F. Taday, Applications of terahertz spectroscopy to pharmaceutical sciences, Philos. Trans. R. Soc. Lond. A 362 (2004) 351–363.",
    "[3] J.A. Zeitler, P.F. Taday, D.A. Newnham, M. Pepper, K.C. Gordon, T. Rades, Terahertz pulsed spectroscopy and imaging in the pharmaceutical setting—a review, J. Pharm. Pharmacol. 59 (2007) 209–223.",
    "[4] X. Zhang, H. Chen, X. Qu, S. Jiang, et al., Rapid identification of Rhizoma Coptidis origin using terahertz spectroscopy and deep learning, Spectrochim. Acta Part A 328 (2026) 127283.",
    "[5] S. Pan, H. Zhang, Z. Li, et al., Classification of ginseng with different growth ages based on terahertz spectroscopy and machine learning algorithm, Optik 236 (2021) 166322.",
    "[6] S. Kapoor, A. Narayanan, Leakage and the reproducibility crisis in machine-learning-based science, Patterns 4 (2023) 100804, https://doi.org/10.1016/j.patter.2023.100804.",
    "[7] S. Varma, R. Simon, Bias in error estimation when using cross-validation for model selection, BMC Bioinformatics 7 (2006) 91.",
    "[8] G.C. Cawley, N.L.C. Talbot, On over-fitting in model selection and subsequent selection bias in performance evaluation, J. Mach. Learn. Res. 11 (2010) 2079–2107.",
    "[9] P. Bawuah, D. Markl, D. Farrell, M. Evans, A. Portieri, A. Anderson, D. Goodwin, R. Lucas, J.A. Zeitler, Terahertz-based porosity measurement of pharmaceutical tablets: a tutorial, J. Infrared Millim. Terahertz Waves 41 (2020) 450–469, https://doi.org/10.1007/s10762-019-00659-0.",
    "[10] J.E. Jackson, G.S. Mudholkar, Control procedures for residuals associated with principal component analysis, Technometrics 21 (1979) 341–349, https://doi.org/10.1080/00401706.1979.10489779.",
    "[11] J. Lei, M. G'Sell, A. Rinaldo, R.J. Tibshirani, L. Wasserman, Distribution-free predictive inference for regression, J. Am. Stat. Assoc. 113 (2018) 1094–1111, https://doi.org/10.1080/01621459.2017.1307116.",
    "[12] A.N. Angelopoulos, S. Bates, Conformal prediction: A gentle introduction, Found. Trends Mach. Learn. 16 (2023) 494–591, https://doi.org/10.1561/2200000101.",
    "[13] Chinese Pharmacopoeia Commission, Pharmacopoeia of the People's Republic of China (2025 Edition), Part I, China Medical Science Press, Beijing, 2025.",
    "[14] P.U. Jepsen, B.M. Fischer, Dynamic range in terahertz time-domain transmission and reflection spectroscopy, Opt. Lett. 30 (2005) 29–31.",
    "[15] S. Mallick, H. Cherid, H. Shi, D.S. Citrin, C. Perrin-Mozet, A. Marotel, M.B. Caillierez, W. Blondel, M. Amouroux, A. Locquet, Replication Data for: Terahertz time-domain spectroscopy supports classification of human kidney stone sections, Recherche Data Gouv (2026), https://doi.org/10.57745/4YV9ZZ.",
    "[16] L. Luo, Data and code for \"Uncertainty decomposition and error-control strategies for terahertz time-domain spectroscopy of cold-pressed polymer discs\", Zenodo (2026), https://doi.org/10.5281/zenodo.23941282.",
    "[17] C.-M. Mai, J.-C. Lin, S.-H. Wu, W.-T. Li, S.-H. Yang, Terahertz Time-Domain Spectroscopy Dataset of Ginseng and American Ginseng Tablets, Mendeley Data (2026), https://doi.org/10.17632/k4pjjjmgnr.",
    "[18] C.-M. Mai, J.-C. Lin, S.-H. Wu, S.M. Latifi, W.-T. Li, S.-H. Yang, A label-free and data-efficient botanical characterization framework using terahertz spectroscopy and soft-voting ensembles, IEEE Access (2026), https://doi.org/10.1109/ACCESS.2026.3692252.",
    "[19] L. Duvillaret, F. Garet, J.-L. Coutaz, Highly precise determination of optical constants and sample thickness in terahertz time-domain spectroscopy, Appl. Opt. 38 (1999) 409–415.",
    "[20] T.D. Dorney, R.G. Baraniuk, D.M. Mittleman, Material parameter estimation with terahertz time-domain spectroscopy, J. Opt. Soc. Am. A 18 (2001) 1562–1571.",
    "[21] R.J. Barnes, M.S. Dhanoa, S.J. Lister, Standard normal variate transformation and de-trending of near-infrared diffuse reflectance spectra, Appl. Spectrosc. 43 (1989) 772–777.",
    "[22] A. Savitzky, M.J.E. Golay, Smoothing and differentiation of data by simplified least squares procedures, Anal. Chem. 36 (1964) 1627–1639.",
    "[23] A.J. Fitzgerald, E. Berry, N.N. Zinovev, G.C. Walker, M.A. Smith, J.M. Chamberlain, An introduction to medical imaging with coherent terahertz frequency radiation, Phys. Med. Biol. 47 (2002) R67–R84, https://doi.org/10.1088/0031-9155/47/7/201.",
    "[24] J.-M. Roger, F. Chauchard, V. Bellon-Maurel, EPO–PLS external parameter orthogonalisation of PLS: application to temperature-independent measurement of sugar content of intact fruits, Chemom. Intell. Lab. Syst. 66(2) (2003) 191–204, https://doi.org/10.1016/S0169-7439(03)00051-0.",
    "[25] O. Ledoit, M. Wolf, A well-conditioned estimator for large-dimensional covariance matrices, J. Multivar. Anal. 88 (2004) 365–411.",
    "[26] W. James, C. Stein, Estimation with quadratic loss, Proc. Fourth Berkeley Symp. Math. Stat. Probab., Vol. 1, University of California Press, Berkeley (1961) 361–379.",
    "[27] R.F. Barber, E.J. Candès, A. Ramdas, R.J. Tibshirani, Predictive inference with the jackknife+, Ann. Stat. 49(1) (2021) 486–507, https://doi.org/10.1214/20-AOS1965.",
    "[28] T.M. Cover, P.E. Hart, Nearest neighbor pattern classification, IEEE Trans. Inf. Theory 13(1) (1967) 21–27, https://doi.org/10.1109/TIT.1967.1053964.",
    "[29] C. Cortes, V. Vapnik, Support-vector networks, Mach. Learn. 20 (1995) 273–297.",
    "[30] F. Pedregosa, G. Varoquaux, A. Gramfort, et al., Scikit-learn: Machine learning in Python, J. Mach. Learn. Res. 12 (2011) 2825–2830.",
    "[31] B. Fernando, A. Habrard, M. Sebban, T. Tuytelaars, Unsupervised visual domain adaptation using subspace alignment, Proc. IEEE Int. Conf. Comput. Vis. (ICCV) (2013) 2960–2967.",
    "[32] J. Liang, D. Hu, J. Feng, Do we really need to access the source data? Source hypothesis transfer for unsupervised domain adaptation, Proc. Int. Conf. Mach. Learn. (ICML), PMLR 119 (2020) 6028–6039.",
]


# ==============================================================================
# Derived Aggregate Numbers (Directly Computed From Verified JSONs)
# ==============================================================================
ih_avg_obj = round(
    sum(SA[k]["V3_ShieldNet_Gated"]["pellet_obj_fused_mean"] for k in ("Astragali_Radix", "Ziziphi_Spinosae_Semen", "Gastrodia_elata")) / 3.0,
    2,
)
raw_avg = SA["cross_matrix_avg"]["Raw_SVM"]
v23_avg = SA["cross_matrix_avg"]["V23_Inv_Only"]
v3_avg = SA["cross_matrix_avg"]["V3_ShieldNet_Gated"]
total_inhouse_raw = sum(COH2[k]["raw_scans"] for k in ("Astragali_Radix", "Ziziphi_Spinosae_Semen", "Gastrodia_elata"))
total_inhouse_qc = sum(COH2[k]["qc_scans"] for k in ("Astragali_Radix", "Ziziphi_Spinosae_Semen", "Gastrodia_elata"))


# ==============================================================================
# 1. Highlights (5 Bullets, <= 85 Characters Each)
# ==============================================================================
HIGHLIGHTS = [
    "Replicate splitting inflates THz accuracies by +7.3% to +41.9% across six cohorts.",
    "THz-ShieldNet averages 95.02% scan and 97.57% object-fused accuracy over 10 seeds.",
    "Shift gate holds 87.4–98.5% under ±30% FFT mismatch and 95.2–100% on polymer shifts.",
    "Orthogonal PCA Q blocks 100% of adulterant scans (AUROC 0.998) where LDA T² fails.",
    "Group-CV+ guarantees ≥93.8% coverage across all cohorts with Cover–Hart Bayes bounds.",
]
for idx, h in enumerate(HIGHLIGHTS, 1):
    assert len(h) <= 85, f"Highlight {idx} exceeds 85 chars ({len(h)}): {h}"

hl = DocxBuilder(mode="en")
hl.add_para("Highlights", align="left", bold=True, size_pt=13.5, space_after=120)
for h in HIGHLIGHTS:
    hl.add_bullet(h)
hl.save(OUT_DIR / "CHEMOLAB_V3_Highlights.docx")


# ==============================================================================
# 2. Cover Letter (Strictly in Corresponding Author Yin Shen's Name)
# ==============================================================================
cl = DocxBuilder(mode="en")
cl.add_para("Cover Letter", align="center", bold=True, size_pt=14, space_after=160)
cl.add_para(
    "Dear Editor-in-Chief and Editorial Board of Chemometrics and Intelligent Laboratory Systems,",
    align="left", space_after=110
)
cl.add_para(
    "On behalf of my co-authors (Sihao Liu, Ziyuan Zhu, Hongjun Xiang, and Wenjing Li), I submit our manuscript "
    "entitled \"THz-ShieldNet: Leakage-Free, Shift-Aware, and Conformal-Certified Multi-Cohort Classification for "
    "Terahertz Time-Domain Spectroscopy\" for consideration as a Full Length Article in Chemometrics and Intelligent "
    "Laboratory Systems.",
    first_line_indent=420, space_after=110
)
cl.add_para(
    "Applied machine learning in terahertz time-domain spectroscopy (THz-TDS) faces four structural obstacles in real "
    "analytical workflows: (1) random scan- or pixel-level cross-validation splits inflate public accuracy metrics by "
    "leaking physical specimen identity; (2) amplitude-dependent classifiers collapse under uncalibrated thickness "
    "deviations or polymer moisture shifts, whereas discarding amplitude globally caps clean accuracy; (3) Hotelling's "
    "T² in supervised LDA manifolds loses sensitivity to novel classes during test-time adaptation; and (4) scan-level "
    "conformal prediction violates finite-sample coverage under grouped measurements.",
    first_line_indent=420, space_after=110
)
cl.add_para(
    f"To address these issues across laboratories, we evaluate THz-ShieldNet across six pure THz-TDS cohorts from four "
    f"independent laboratories (262 in-house herbal pellets spanning {total_inhouse_qc:,} quality-controlled spectra, 16 "
    f"human kidney stone sections from INRAE/RDG, 74 polymer disc mountings from Zenodo, and 43 ginseng tablets from "
    f"Mendeley Data) alongside withheld Yunnan Dian-Zaoren adulterant and 17-day cross-date probes. Quantifying the "
    f"object-disjoint vs. random-split gap reveals inflation from +7.3% (Astragali pellets) up to +24.1% (kidney stones), "
    f"+33.9% (polymer state shifts), and +41.9% (public ginseng tablets). Over 10 group-disjoint seeds, THz-ShieldNet "
    f"achieves {v3_avg['scan_mean']:.2f}% cross-matrix scan accuracy ({v3_avg['pellet_mean']:.2f}% pellet vote; "
    f"{ih_avg_obj:.2f}% object-fused), improves Luo 2026 hydration and re-drying scan shifts to 100.0% and 95.17% "
    f"(100.0% mounting-level), and reaches 93.75% stone accuracy (100.0% via transferred speech DCT cepstrum).",
    first_line_indent=420, space_after=110
)
cl.add_para(
    "Under ±30% raw time-domain FFT thickness mismatch (1.05–1.95 mm), an unlabeled deployment gate recovers accuracy "
    "from 39.08%–53.65% back to 87.41%–98.51%. An orthogonal PCA Q gate blocks 100.0% of real adulterant spectra "
    "(AUROC = 0.998) prior to James–Stein test-time shrinkage, while Group-CV+ conformal sets reach 93.75%–100.0% "
    "coverage at α = 0.10 across all six cohorts. We also benchmark seven cross-domain method transfers—documenting "
    "negative controls where computer-vision Subspace Alignment degrades spectral prediction—and derive out-of-group "
    "Cover–Hart Bayes bounds alongside 100-iteration group Y-scrambling (p = 0.0099).",
    first_line_indent=420, space_after=110
)
cl.add_para(
    "All code, result JSON caches, and figures are fully reproducible. This manuscript is original, has not been "
    "published previously, and is not under consideration elsewhere. All authors approve this submission and declare no "
    "competing interests. In-house THz-TDS data were provided by the corresponding author (Yin Shen, Chongqing Medical "
    "University).",
    first_line_indent=420, space_after=140
)
cl.add_para("Sincerely,", align="left", space_after=90)
cl.add_para("Yin Shen, Ph.D. (Corresponding Author)", align="left", bold=True, space_after=30)
cl.add_para("Chongqing Medical University, Chongqing 400016, China", align="left", space_after=30)
cl.add_para("E-mail: shenyin285819016@126.com  |  ORCID: https://orcid.org/0000-0002-3221-7875", align="left", space_after=30)
cl.save(OUT_DIR / "CHEMOLAB_V3_Cover_Letter.docx")


# ==============================================================================
# 3. Abstract (Strictly <= 250 Words EN, C-C-C Micro-Story, Zero Clichés)
# ==============================================================================
ABSTRACT_EN = (
    "Machine-learning classifiers in terahertz time-domain spectroscopy (THz-TDS) frequently degrade in real deployment "
    "because repeated-scan splitting leaks specimen identity, uncalibrated thickness or hydration shifts break "
    "amplitude scaling, and discriminative out-of-distribution (OOD) monitors fail on unseen materials. We developed "
    "THz-ShieldNet, a unified multi-view chemometric framework evaluated across six isolated THz-TDS cohorts from "
    "four laboratories: 262 in-house herbal pellets (Astragali Radix, Ziziphi Spinosae Semen, Gastrodia elata; 1,300 "
    "spectra), 16 human kidney stones (3,672 pixels), 74 polymer mountings (1,840 scans), and 43 ginseng tablets (172 "
    "scans), plus Yunnan Dian-Zaoren adulterants. Auditing object-disjoint splits exposes random-CV inflation ranging "
    "from +7.3% (pellets) to +24.1% (stones), +33.9% (polymers), and +41.9% (ginseng). Integrating five "
    "intra-sample physical and speech-cepstral views through inner-CV band pruning, dual-metric multi-kernel stacking, "
    "and object-distribution fusion raises 10-seed cross-matrix accuracy from 83.49% (Raw SVM) to 95.02% scan and "
    "97.57% object-fused (p ≤ 2.5e-5 vs. thickness-invariant baseline). On external shifts, THz-ShieldNet achieves "
    "100.0% hydration and 95.17% re-drying scan accuracy on polymers (100.0% mounting) and 93.75% stone accuracy "
    "(100.0% via DCT cepstrum). Under ±30% raw-waveform thickness mismatch (1.05–1.95 mm), the deployment gate keeps "
    "87.41%–98.51% accuracy where ungated models fall to 39.08%–53.65%. Orthogonal PCA residuals block 100.0% of "
    "adulterants (AUROC 0.998) ahead of James–Stein adaptation, Group-CV+ reaches 93.75%–100.0% coverage across all "
    "cohorts (α = 0.10), and Cover–Hart bounds and 100-iteration group Y-scrambling (p = 0.0099) certify physical "
    "limits."
)
ABS_WC = len(ABSTRACT_EN.split())
assert ABS_WC <= 250, f"Abstract exceeds 250 words ({ABS_WC})"

ABSTRACT_ZH = (
    "太赫兹时域光谱（THz-TDS）机器学习模型在实际部署中常出现显著性能衰退，主要源于重复扫描划分引发的样本身份泄露、"
    "未标定压片厚度或吸湿漂移导致的光学幅值失真，以及判别式分布外（OOD）检测在未知类别上的失效。针对上述痛点，"
    "本文提出统一多视图化学计量学框架 THz-ShieldNet，并在来自四个独立实验室的六个纯净 THz-TDS 队列上完成严格验证："
    "涵盖自采三类中药压片 262 片（黄芪、酸枣仁、天麻共 1,300 条质控谱）、人体肾结石 16 枚（3,672 像素）、冷压聚合物 74 次安装"
    "（1,840 条扫描）、公开人参药片 43 片（172 条扫描）以及真实掺伪品云南滇枣仁盲测探针。严格对象级隔离审计揭示，传统随机"
    "划分引入的虚高幅度可达 +7.3%（中药压片）、+24.1%（肾结石）、+33.9%（聚合物状态迁移）与 +41.9%（人参片剂）。"
    "通过折内散射尾段裁剪、五视图物理与倒谱融合、L2/L1 双度量多核堆叠及对象分布融合，自采三基质 10-Seed 跨基质均值由原始 "
    "83.49% 提升至单扫描 95.02% 与对象融合 97.57%（p ≤ 2.5e-5 优于纯厚度不变量基线）。外部队列中，聚合物溶胀与重干燥迁移"
    "单扫描准确率分别达 100.0% 与 95.17%（安装级均达 100.0%），肾结石留一法达 93.75%（语音 DCT 倒谱达 100.0%）。"
    "在 ±30% 原始时域 FFT 厚度失配（1.05–1.95 mm）下，部署门控稳定输出 87.41%–98.51%（无门控低至 39.08%–53.65%）。"
    "正交 PCA 残差实现 100.0% 滇枣仁掺伪拦截（AUROC = 0.998）并引导 James–Stein 测试时收缩；Group-CV+ 在全部六个队列达到 "
    "93.75%–100.0% 覆盖率（α = 0.10）；组外 Cover–Hart 贝叶斯极限与 100 次组置乱 Y-Scrambling（p = 0.0099）确证了模型物理边界。"
)


# ==============================================================================
# 4. Main Manuscript Builder (EN Submission, ZH Edition, Bilingual Reference)
# ==============================================================================
def build_manuscript(mode="en"):
    bilingual = (mode == "bilingual")
    zh_only = (mode == "zh")
    m = DocxBuilder(mode=mode)

    m.add_title(
        "THz-ShieldNet: Leakage-Free, Shift-Aware, and Conformal-Certified Multi-Cohort Classification for Terahertz Time-Domain Spectroscopy",
        "面向多队列太赫兹时域光谱的零泄露、偏移门控与保形认证分类框架（THz-ShieldNet）"
    )
    if zh_only:
        m.add_para("刘厶豪ᵃ，朱子元ᵃ，向宏俊ᵃ，李文婧ᵃ，沈印ᵃ,*", align="center", space_before=30, space_after=40, bold=True, size_pt=11.5)
        m.add_para("ᵃ 重庆医科大学，中国重庆 400016", align="center", space_before=0, space_after=40, size_pt=10.5)
        m.add_para(
            "* 通讯作者（第五作者）：沈印（邮箱：shenyin285819016@126.com；ORCID：https://orcid.org/0000-0002-3221-7875）。"
            "共同作者：刘厶豪（liu3100853087@gmail.com）；朱子元（zzy2630816871@gmail.com；ORCID：https://orcid.org/0009-0005-1153-4926）；"
            "向宏俊（xhj2164618758@gmail.com）；李文婧（2712950900@qq.com）。",
            align="center", space_before=0, space_after=140, size_pt=9.0, color="444444"
        )
    else:
        m.add_para("Sihao Liuᵃ, Ziyuan Zhuᵃ, Hongjun Xiangᵃ, Wenjing Liᵃ, Yin Shenᵃ,*",
                   align="center", space_before=30, space_after=40, bold=True, size_pt=11.5)
        if bilingual:
            m.add_para("刘厶豪ᵃ，朱子元ᵃ，向宏俊ᵃ，李文婧ᵃ，沈印ᵃ,*", align="center", space_before=0, space_after=40, size_pt=10.5, color="333333")
        m.add_para("ᵃ Chongqing Medical University, Chongqing 400016, China",
                   align="center", italic=True, space_before=0, space_after=40, size_pt=10.2)
        m.add_para(
            "* Corresponding author (fifth author): Yin Shen (shenyin285819016@126.com; ORCID: https://orcid.org/0000-0002-3221-7875). "
            "Co-authors: Sihao Liu (liu3100853087@gmail.com); Ziyuan Zhu (zzy2630816871@gmail.com; ORCID: https://orcid.org/0009-0005-1153-4926); "
            "Hongjun Xiang (xhj2164618758@gmail.com); Wenjing Li (2712950900@qq.com).",
            align="center", space_before=0, space_after=140, size_pt=8.8, color="444444"
        )

    m.add_heading("Abstract", "摘要", level=1)
    m.add_body(ABSTRACT_EN, ABSTRACT_ZH, first_line_indent=0)
    m.add_body(
        "Keywords: Terahertz time-domain spectroscopy; Data leakage audit; Shift-aware multi-kernel fusion; "
        "Out-of-distribution detection; Group-CV+ conformal prediction; Cover–Hart Bayes bound.",
        "关键词：太赫兹时域光谱；数据泄露审计；偏移感知多核融合；分布外检测；Group-CV+ 保形预测；Cover–Hart 贝叶斯边界。",
        first_line_indent=0
    )

    # ==================== 1. Introduction ====================
    m.add_heading("1. Introduction", "1. 引言", level=1)
    m.add_body(
        "Terahertz time-domain spectroscopy (THz-TDS) captures both coherent phase delay and broadband attenuation of "
        "crystalline phonons and solid dosage matrices over 0.1–3.0 THz [1–3]. Coupled with supervised classifiers, "
        "THz-TDS studies routinely report >98% identification accuracy across botanical origins, mineralogical samples, "
        "and pharmaceutical compacts [4,5]. When deployed across unseen commercial batches, variable pellet compaction, "
        "or external laboratories, however, those accuracies degrade sharply.",
        "太赫兹时域光谱（THz-TDS）能够在 0.1–3.0 THz 频段同步捕获晶体声子振动与固体压片基质的相干相位延迟及宽带吸收特征[1–3]。"
        "结合有监督分类器后，已有中药产地鉴别、矿物病理切片及药用辅料研究常报告超过 98% 的识别准确率[4,5]。"
        "然而，当模型迁移至未见商业批次、波动的压片压实度或不同实验室数据时，此类高精度结果往往出现明显下滑。"
    )
    m.add_body(
        "Four coupled failure mechanisms explain this deployment gap. First, partitioning repeated scans of the same "
        "pressed pellet or neighboring imaging pixels across cross-validation (CV) folds leaks specimen identity into "
        "the test set [6–8], masking true generalization behind within-object correlation. Second, optical-constant "
        "inversion divides phase and log-amplitude directly by an assumed slab thickness; any uncalibrated thickness "
        "deviation [9] or moisture hysteresis rescales raw amplitudes, whereas discarding amplitude globally caps "
        "achievable clean accuracy below high-precision industrial targets. Third, closed-set test-time adaptation "
        "(TTA) aligns target batches without supervision, yet Hotelling's T² inside compressed discriminant subspaces "
        "exhibits severe blind spots on unseen classes [10], risking silent forced alignment of pharmacopeial "
        "adulterants. Fourth, standard split-conformal intervals calibrated on individual scans violate exchangeability "
        "when specimens are measured in clusters [11,12].",
        "这一落地鸿沟源自四类耦合失效机制。首先，将同一压片的重复扫描或同一切片的相邻成像像素随机拆入交叉验证（CV）折，"
        "会把物理样本个体身份直接泄露至测试集[6–8]，用类内相关性掩盖了真实泛化能力。其次，光学常数反演需直接除以假定样品厚度，"
        "未标定的厚度误差[9]或吸湿溶胀会导致原始幅值成比例偏移；而若简单抛弃全部幅值信息，又会损失高频色散判别力，使干净工况"
        "精度受限。再次，闭集测试时自适应（TTA）易受未知类样本污染，而基于判别子空间的 Hotelling T² 对未见物种存在严重检测盲区"
        "[10]，一旦未能阻断掺伪品便会将其强行推入已知类别。最后，基于单条扫描标定的常规分裂共形预测违背聚集采样下的可交换性"
        "假设，无法在物理对象层级提供分布无关的覆盖保证[11,12]。"
    )
    m.add_body(
        "Here, we establish THz-ShieldNet, a unified chemometric architecture designed and audited across four "
        "independent laboratories and six pure THz-TDS cohorts spanning diverse physical morphologies. Rather than "
        "evaluating thickness resilience under synthetic perturbations alone or treating a single matrix in isolation, "
        "our study links an empirical leakage audit, five intra-sample physical and cross-domain representations, an "
        "unsupervised shift-aware deployment gate (Theorem 1), orthogonal PCA-Q adulterant blocking paired with "
        "James–Stein optimal-shrinkage TTA (Theorem 2), finite-sample Group-CV+ conformal guarantees (Theorem 3), and "
        "out-of-group Cover–Hart information-theoretic limits (Theorem 4).",
        "针对上述系统性问题，本文提出统一化学计量学框架 THz-ShieldNet，并在来自四个独立实验室、涵盖多种物理形态的六个纯净 THz-TDS "
        "队列中完成全流程验证。本研究将多实验室重复扫描泄露审计、五视图物理与跨界倒谱表征、无监督偏移感知部署门控（定理 1）、正交 "
        "PCA-Q 掺伪拦截与 James–Stein 最优收缩自适应（定理 2）、有限样本 Group-CV+ 组级保形保障（定理 3），以及组外 Cover–Hart "
        "贝叶斯极限（定理 4）整合为一体。"
    )
    m.add_body(
        f"Across 10 group-disjoint random seeds on three in-house botanical matrices, THz-ShieldNet raises mean "
        f"single-scan accuracy from {raw_avg['scan_mean']:.2f}% (Raw SVM) and {v23_avg['scan_mean']:.2f}% "
        f"(thickness-invariant baseline) to {v3_avg['scan_mean']:.2f}%, reaching {v3_avg['pellet_mean']:.2f}% pellet "
        f"majority accuracy and {ih_avg_obj:.2f}% object-distribution fused accuracy (paired t-test p ≤ 2.5e-5). "
        f"On external benchmarks, it reaches 100.0% hydration and 95.17% re-drying scan accuracy on Zenodo polymer "
        f"discs (100.0% mounting level), achieves 93.75% (15/16) kidney stone accuracy (100.0% via transferred speech "
        f"DCT cepstrum), maintains 87.41%–98.51% under ±30% raw-waveform FFT thickness mismatch, blocks 100.0% of "
        f"real Yunnan Dian-Zaoren adulterants (AUROC = 0.998), and satisfies ≥93.75% Group-CV+ coverage across all six "
        f"cohorts at α = 0.10.",
        f"在自采三类中药基质的 10 随机种子严格分组交叉验证中，THz-ShieldNet 将单扫描均值由原始基线的 {raw_avg['scan_mean']:.2f}% "
        f"和纯厚度不变量基线的 {v23_avg['scan_mean']:.2f}% 提升至 {v3_avg['scan_mean']:.2f}%，压片投票均值达 {v3_avg['pellet_mean']:.2f}%，"
        f"对象分布融合均值达 {ih_avg_obj:.2f}%（配对 t 检验 p ≤ 2.5e-5）。在外部公开队列上，该框架在 Zenodo 聚合物吸湿与重干燥迁移中"
        f"单扫描分别达到 100.0% 与 95.17%（安装级均达 100.0%），在肾结石留一法中达到 93.75%（语音 DCT 倒谱迁移达 100.0%），在 ±30% "
        f"原始波形 FFT 厚度失配下保持 87.41%–98.51% 准确率，100.0% 拦截真实掺伪品云南滇枣仁（AUROC = 0.998），并在全部六个队列中"
        f"实现 ≥93.75% 的 Group-CV+ 保形覆盖（α = 0.10）。"
    )

    # ==================== 2. Experimental Cohorts & Validation Protocol ====================
    m.add_heading("2. Experimental Cohorts, Physical Inversion, and Validation Protocol",
                  "2. 实验队列、光学反演与无泄露验证协议", level=1)

    m.add_heading("2.1. Six Pure Multi-Laboratory THz-TDS Cohorts and Unseen Probes",
                  "2.1. 六个多实验室纯净 THz-TDS 队列与未知探针", level=2)
    m.add_body(
        f"Each dataset was processed and evaluated strictly inside its native laboratory coordinate system without mixing "
        f"instruments across classifiers. The in-house corpus comprises {total_inhouse_raw:,} raw dual-channel "
        f"transmission scans from pure-powder pellets pressed under standardized pharmacopeial provenance [13] (~10–15 mm "
        f"die, 10 s dwell time, ~1.5 mm nominal thickness, no polyethylene dilution or oven drying) and measured on a "
        f"Menlo Systems TERA K15 spectrometer (1,550 nm fiber laser, 33 mW, dry-nitrogen purge < 4% RH, 292 K) over "
        f"0.22–1.04 THz (358 frequency points; five consecutive scans per pellet): (1) Astragali Radix (fibrous root; "
        f"Datong-SX, Guyang-IM, Qujing-YN, Gansu-GS; 80 QC pellets, 397/403 QC scans), (2) Ziziphi Spinosae Semen "
        f"(lipid-rich seed; Boxed-HB, SJZ/BZ, Bulk-Bag, Bulk-50g, Tongrentang-AH; 100 pellets, 499/500 QC scans), and "
        f"(3) Gastrodia elata (starchy tuber; Bozhou-AH, Leishan-GZ, Changbai-JL, Yunnan-YN; 82 pellets, 404/405 QC "
        f"scans). Measured instrument dynamic range [14] spans 65.2–68.4 dB for nitrogen references and 27.4–39.1 dB "
        f"above noise for transmitted pellets at 1.04 THz. To test real cross-date drift and botanical adulteration, "
        f"two independent unseen probes acquired 17 days earlier on the same TERA K15 setup were withheld from training: "
        f"5 QC scans of real pharmacopeial adulterant Yunnan Dian-Zaoren (Ziziphus mauritiana) and 347 QC scans of "
        f"unseen-origin Shaanxi Yan'an Ziziphi Semen.",
        f"本研究坚持各实验室队列独立建模，严禁跨仪器物理混合。自采队列共含 {total_inhouse_raw:,} 条原始透射扫描，由纯药粉"
        f"在统一药典来源规范下压制（约 10–15 mm 模具、保压 10 s、标称厚度约 1.5 mm，无聚乙烯稀释或烘干）[13]，在 Menlo Systems "
        f"TERA K15 光谱仪（1,550 nm 光纤飞秒激光，33 mW，干燥氮气吹扫 < 4% RH，292 K）上于 0.22–1.04 THz（358 频点）采集，"
        f"每片压片连扫 5 次：（1）黄芪（纤维根茎：山西大同、内蒙固阳、云南曲靖、甘肃，质控保留 80 片 397/403 条）；（2）酸枣仁"
        f"（油脂种子：盒装河北、石家庄/亳州、散装大袋、散装 50 g、同仁堂亳州，100 片 499/500 条）；（3）天麻（淀粉块茎：安徽亳州、"
        f"贵州雷山、吉林长白山、云南，82 片 404/405 条）。系统实测动态范围[14]参比达 65.2–68.4 dB，样品在 1.04 THz 处高于噪声底 "
        f"27.4–39.1 dB。此外，额外保留了同一平台提前 17 天采集的两个独立未知探针用于部署盲测：真实药典伪品云南滇枣仁"
        f"（5 条质控谱）及跨日期未见产地陕西延安枣仁（347 条质控谱）。"
    )
    m.add_body(
        "Three external public THz-TDS cohorts provide cross-laboratory benchmarks: (4) RDG Human Kidney Stones "
        "(INRAE/CNRS, TeraView TPS Spectra 3000 [15]; 16 XRD-verified stones across Daudon subtypes Type_1a, Type_3a, "
        "Type_4c, and Type_5a; 3,672 pixels with paired n and α over 0.2–2.2 THz, 21 points), evaluated via strict "
        "4-fold Leave-One-Stone-Out (LOSO) CV; (5) Zenodo Cold-Pressed Polymer Discs (Luo [16]; 1,840 log10|T| spectra "
        "from 74 physical mountings across PEEK, PES, PPO, and PTFE discs over 0.404–2.495 THz, 275 points), evaluated "
        "strictly across physical state shifts from pre-hydration (26 mountings) to post-hydration swelling (pst, 24) "
        "and re-dried hysteresis (rdry, 24); and (6) Mendeley 2026 Ginseng Tablets (Mai et al. [17,18]; 43 tablets "
        "scanned 4 times each = 172 spectra across American vs. Asian ginseng over 0.25–1.50 THz, 25 points), "
        "evaluated on the official 6 tablet-disjoint folds. Table 1 details all six cohorts and their leakage audits.",
        "外部基准涵盖来自三个独立实验室的公开数据集：（4）RDG 人体肾结石切片库（INRAE/CNRS，TeraView TPS Spectra 3000）[15]："
        "包含经 XRD 确认的 Type_1a、Type_3a、Type_4c 与 Type_5a 共 16 枚结石 3,672 像素的双通道 n 与 α 谱（0.2–2.2 THz，21 频点），"
        "严格执行 4 折留一结石（LOSO）验证；（5）Zenodo 冷压聚合物压片库（Luo）[16]：含 PEEK、PES、PPO、PTFE 六片压片在 74 次"
        "独立装夹中的 1,840 条 log10|T| 光谱（0.404–2.495 THz，275 频点），严格在干燥态（pre，26 次）向吸湿态（pst，24 次）"
        "与重干燥态（rdry，24 次）的跨状态迁移上评估；（6）Mendeley 2026 人参压片库（Mai 等）[17,18]：43 枚药片每片 4 次重复扫描"
        "共 172 条光谱（西洋参 vs 亚洲参，0.25–1.50 THz，25 频点），严格沿用官方 6 折药片互斥划分。表 1 汇总了六个队列的参数与泄露审计结果。"
    )

    m.add_table(
        headers=["Cohort (Domain / Source)", "Objects (Groups)", "Scans / Pixels", "Classes (K)", "Leaky Random CV (%)", "Object-Disjoint / Shift (%)", "Leakage Inflation"],
        zh_headers=["队列（基质 / 来源）", "物理对象数", "扫描 / 像素数", "类别数", "随机划分 CV (%)", "对象互斥 / 迁移 (%)", "泄露虚高"],
        rows=[
            ["Astragali Radix (Root, In-House)", "80 pellets", f"{COH2['Astragali_Radix']['qc_scans']} QC scans", "4",
             f"{AUD3['Astragali_Radix']['ungrouped_random_scan_acc']:.2f}", f"{AUD3['Astragali_Radix']['pellet_grouped_scan_acc']:.2f}", f"+{AUD3['Astragali_Radix']['optimism_gap_pct']:.2f}%"],
            ["Ziziphi Spinosae Semen (Seed, In-House)", "100 pellets", f"{COH2['Ziziphi_Spinosae_Semen']['qc_scans']} QC scans", "5",
             f"{AUD3['Ziziphi_Spinosae_Semen']['ungrouped_random_scan_acc']:.2f}", f"{AUD3['Ziziphi_Spinosae_Semen']['pellet_grouped_scan_acc']:.2f}", f"+{AUD3['Ziziphi_Spinosae_Semen']['optimism_gap_pct']:.2f}%"],
            ["Gastrodia elata (Tuber, In-House)", "82 pellets", f"{COH2['Gastrodia_elata']['qc_scans']} QC scans", "4",
             f"{AUD3['Gastrodia_elata']['ungrouped_random_scan_acc']:.2f}", f"{AUD3['Gastrodia_elata']['pellet_grouped_scan_acc']:.2f}", f"{AUD3['Gastrodia_elata']['optimism_gap_pct']:+.2f}%"],
            ["RDG Kidney Stones [15]", "16 stones", "3,672 pixels", "4",
             f"{PL['pilot_c_public_benchmarks']['rdg_kidney_stones']['leakage_gap']['RF']['random_pixel_acc']:.2f} (RF)",
             f"{PL['pilot_c_public_benchmarks']['rdg_kidney_stones']['leakage_gap']['RF']['loso_pixel_acc']:.2f} (LOSO)",
             f"+{PL['pilot_c_public_benchmarks']['rdg_kidney_stones']['leakage_gap']['RF']['optimism_gap_pct']:.2f}%"],
            ["Zenodo Luo 2026 Polymers [16]", "74 mountings", "1,840 scans", "4",
             f"{PL['pilot_c_public_benchmarks']['zenodo_luo2026_polymers']['leakage_audit']['Raw_logT__Random_Scan_5F']['SVM']:.2f}",
             f"{SB['Zenodo_Luo2026']['pre_to_pst']['raw_scan']:.2f} (pre→pst)",
             f"+{100.0 - SB['Zenodo_Luo2026']['pre_to_pst']['raw_scan']:.2f}%"],
            ["Mendeley 2026 Ginseng [17,18]", "43 tablets", "172 scans", "2", "99.42 (Random 6F)",
             f"{SB['Mendeley_2026']['1_Raw_an']['scan']:.2f} (Disjoint 6F)",
             f"+{99.42 - SB['Mendeley_2026']['1_Raw_an']['scan']:.2f}%"],
        ],
        zh_rows=[
            ["黄芪（纤维根茎，自采）", "80 压片", f"{COH2['Astragali_Radix']['qc_scans']} 条 QC", "4",
             f"{AUD3['Astragali_Radix']['ungrouped_random_scan_acc']:.2f}", f"{AUD3['Astragali_Radix']['pellet_grouped_scan_acc']:.2f}", f"+{AUD3['Astragali_Radix']['optimism_gap_pct']:.2f}%"],
            ["酸枣仁（油脂种子，自采）", "100 压片", f"{COH2['Ziziphi_Spinosae_Semen']['qc_scans']} 条 QC", "5",
             f"{AUD3['Ziziphi_Spinosae_Semen']['ungrouped_random_scan_acc']:.2f}", f"{AUD3['Ziziphi_Spinosae_Semen']['pellet_grouped_scan_acc']:.2f}", f"+{AUD3['Ziziphi_Spinosae_Semen']['optimism_gap_pct']:.2f}%"],
            ["天麻（淀粉块茎，自采）", "82 压片", f"{COH2['Gastrodia_elata']['qc_scans']} 条 QC", "4",
             f"{AUD3['Gastrodia_elata']['ungrouped_random_scan_acc']:.2f}", f"{AUD3['Gastrodia_elata']['pellet_grouped_scan_acc']:.2f}", f"{AUD3['Gastrodia_elata']['optimism_gap_pct']:+.2f}%"],
            ["RDG 肾结石 [15]", "16 结石", "3,672 像素", "4",
             f"{PL['pilot_c_public_benchmarks']['rdg_kidney_stones']['leakage_gap']['RF']['random_pixel_acc']:.2f} (RF)",
             f"{PL['pilot_c_public_benchmarks']['rdg_kidney_stones']['leakage_gap']['RF']['loso_pixel_acc']:.2f} (LOSO)",
             f"+{PL['pilot_c_public_benchmarks']['rdg_kidney_stones']['leakage_gap']['RF']['optimism_gap_pct']:.2f}%"],
            ["Zenodo 聚合物 [16]", "74 安装", "1,840 扫描", "4",
             f"{PL['pilot_c_public_benchmarks']['zenodo_luo2026_polymers']['leakage_audit']['Raw_logT__Random_Scan_5F']['SVM']:.2f}",
             f"{SB['Zenodo_Luo2026']['pre_to_pst']['raw_scan']:.2f} (pre→pst)",
             f"+{100.0 - SB['Zenodo_Luo2026']['pre_to_pst']['raw_scan']:.2f}%"],
            ["Mendeley 人参 [17,18]", "43 药片", "172 扫描", "2", "99.42 (随机 6 折)",
             f"{SB['Mendeley_2026']['1_Raw_an']['scan']:.2f} (互斥 6 折)",
             f"+{99.42 - SB['Mendeley_2026']['1_Raw_an']['scan']:.2f}%"],
        ],
        col_widths_dxa=[2360, 1000, 1100, 750, 1450, 1600, 1100],
        en_title="Table 1. Multi-laboratory THz-TDS cohorts and replicate/pixel data-leakage audit.",
        zh_title="表 1. 多实验室纯净 THz-TDS 队列元数据与重复扫描/像素泄露审计表。",
        font_pt=7.8
    )

    m.add_heading("2.2. Planar-Slab Optical Extraction, Pre-QC Locking, and Disjoint Splitting",
                  "2.2. 平板光学常数反演、质控前编号锁定与互斥划分规则", level=2)
    m.add_body(
        "Under the optically thick planar-slab transmission model referenced against dry nitrogen (n_ref ≈ 1) [19,20], "
        "the complex field ratio H(ω) = E_sam(ω)/E_ref(ω) = ρ(ω)exp[−iΔφ(ω)] extracts effective refractive index "
        "n(ω) and absorption coefficient α(ω) via assumed thickness d:",
        "在以干燥氮气为参比（n_ref ≈ 1）的标准光学厚平板透射模型[19,20]下，复传递函数 H(ω) = E_sam(ω)/E_ref(ω) = ρ(ω)exp[−iΔφ(ω)] "
        "通过设定样品厚度 d 决定有效折射率 n(ω) 与吸收系数 α(ω)："
    )
    m.add_equation("H(ω) = E_sam(ω) / E_ref(ω) = ρ(ω) · exp[−iΔφ(ω)]", 1)
    m.add_equation("n(ω) = 1 + c · Δφ(ω) / (ω · d)", 2)
    m.add_equation("α(ω) = −(2 / d) · ln[ ρ(ω) · (n(ω) + 1)² / (4 · n(ω)) ]", 3)
    m.add_body(
        "Every physical object received a locked group identifier g_i (pellet, stone, mounting, or tablet) prior to "
        "single-spectrum QC (1.2 ≤ mean(n) ≤ 2.6 and mean(α) ≤ 55.0 cm⁻¹ for in-house spectra), preventing index shifts "
        "when removing the 8 corrupted in-house scans. Both outer evaluation folds (StratifiedGroupKFold over 10 seeds "
        "in-house, 4-fold LOSO on stones, official 6-fold tablet splits on Mendeley 2026, and state-shift splits on "
        "polymers) and all inner tuning folds enforced assert len(set(g_tr) & set(g_te)) == 0. Data-dependent "
        "operations—scaling, within-group repeatability weights, bandwidth pruning cutoffs, PCA/EPO projections, kernel "
        "weights, stacker combinations, OOD thresholds, and conformal quantiles—were fit strictly inside training folds.",
        "所有物理样本在单谱物理质控（自采队列要求 1.2 ≤ n̄ ≤ 2.6 且 ᾱ ≤ 55.0 cm⁻¹）之前即完成物理对象编号 g_i（压片、结石、装夹次或药片）"
        "锁定，避免剔除 8 条坏谱引发编号错位。全部外层测试折与内层调参折均强制执行对象互斥断言 assert len(set(g_tr) & set(g_te)) == 0。"
        "一切依赖样本分布的操作——标准化、组内重复性加权、频段上限选择、PCA/EPO 子空间投影、核权重、堆叠系数、OOD 阈值与保形分位数——"
        "均严格限制在训练折内部完成拟合。"
    )

    # ==================== 3. Methodology & Theorems ====================
    m.add_heading("3. Methodology: THz-ShieldNet V3 and Theoretical Guarantees",
                  "3. 方法论：THz-ShieldNet V3 架构与数学理论保证", level=1)

    m.add_heading("3.1. Five Intra-Sample Physical and Cross-Domain Views with Nested Band Pruning",
                  "3.1. 五类单样本物理/跨界表征视图与折内频段裁剪", level=2)
    m.add_body(
        "To resolve the conflict between thickness-induced scaling drift and clean-state discriminative power, each "
        "spectrum x_i is mapped strictly intra-sample (zero cross-sample statistics) into up to five complementary views: "
        "(1) Thickness-Resilient Morphology V_inv combining sample-wise SNV [21], Savitzky–Golay (SG) derivatives [22], "
        "the first-order thickness-canceling ratio ρ_TF(ω) = α(ω)/max(n(ω) − 1, 0.05) [23], and single-spectrum "
        "extended multiplicative scatter correction (EMSC) residuals against basis [1, f̃, f̃², f̃⁴]; "
        "(2) Complex Dielectric Dispersion V_diel = [SNV(ε'), SNV(ε''), SNV(tan δ), ε', ε'', tan δ, n_g, dn/df, dα/df]; "
        "(3) Absolute Amplitude V_amp retaining α(ω), n(ω) (or log10|T|), and quartile band integrals; "
        "(4) Speech-Transferred Type-II DCT Cepstrum V_cep with liftering (dropping c₀, c₁ scattering DC and "
        "high-quefrency noise) plus per-sample cepstral mean-variance normalization (CMVN); and "
        "(5) Raw Time-Domain Waveform Descriptors V_td (log-energy ratio, peak amplitude ratio, pulse FWHM, rise/fall "
        "asymmetry, temporal moments, Fabry–Pérot echo ratio, and three sub-band energy ratios for in-house raw traces).",
        "为兼顾抗厚度漂移能力与干净工况判别精度，每条光谱均严格在单样本内部构造最多五类互补表征视图（不涉及任何跨样本统计）："
        "（1）抗厚度形态视图 V_inv，融合单样本 SNV[21]、Savitzky–Golay 导数[22]、消厚度比值 ρ_TF(ω) = α(ω)/max(n(ω) − 1, 0.05)[23] "
        "以及基于 [1, f̃, f̃², f̃⁴] 散射基的单谱 EMSC 残差；（2）复介电色散视图 V_diel（ε', ε'', tan δ, 群折射率 n_g 及一阶色散斜率）；"
        "（3）绝对幅值视图 V_amp（保留 α, n 或 log10|T| 及四分位频段积分）；（4）语音迁移 II 型 DCT 倒谱视图 V_cep（滤除 c₀, c₁ 散射直流"
        "及高频噪声后执行样本内 CMVN 归一化）；（5）原始时域波形描述符 V_td（对数能量比、峰值比、脉宽 FWHM、上升/下降不对称度、时域高阶矩、"
        "FP 二次回波比及三子带能量比）。"
    )
    m.add_equation("V_inv(x_i) = [ SG₀₋₂(SNV(α_i)), SG₀₋₁(SNV(n_i)), SG₀₋₂(ρ_TF,i), SNV(EMSC_res(α_i, n_i)) ]", 4)
    m.add_equation("c_i[k] = CMVN( DCT_II(ln max(α_i, 10⁻²))_[k_lo : k_hi] ),   κ = c·α / (4πf)", 5)
    m.add_body(
        "On 358-point in-house spectra (0.22–1.04 THz), high-frequency particle scattering degrades signal-to-noise ratio "
        "in porous fibrous matrices while carrying crystalline phonon information in dense tubers and minerals. Within "
        "every outer training fold, inner group-CV selects the optimal upper cutoff f_hi ∈ {1.04, 0.85, 0.78} THz "
        "before feature weighting via training-fold repeatability r_j = 1 / (1 + Var_within(x_j) / Var_total(x_j)).",
        "针对 358 频点的自采光谱（0.22–1.04 THz），高频段颗粒散射在疏松纤维药材中主要引入噪声，而在致密块茎与矿物晶体中却包含有效"
        "特征。因此，每折训练集内部先通过 3 折内层分组 CV 自动选择最优截止频率上限 f_hi ∈ {1.04, 0.85, 0.78} THz，随后仅基于训练折"
        "同对象方差计算无标签重复性权重 r_j。"
    )

    m.add_heading("3.2. Dual-Metric Multi-Kernel Fusion, 6-Expert Stacker, and Object Fusion",
                  "3.2. 双度量多核融合、六专家堆叠与对象分布融合", level=2)
    m.add_body(
        "Within each training fold, view-normalized matrices X̃^(v) yield paired squared Euclidean distances D₂^(v) and "
        "Manhattan distances D₁^(v). Inner 3-fold group-CV searches candidate view weights w = {w_v}, metric blend "
        "β ∈ [0, 1], kernel scale γ, and regularization C to form the Dual-Metric Multi-Kernel SVM:",
        "在训练折内标准化与重复性加权矩阵 X̃^(v) 上，同步计算各视图的欧氏距离平方矩阵 D₂^(v) 与曼哈顿距离矩阵 D₁^(v)，通过内层分组 CV "
        "搜索视图权重 w、度量混合系数 β、核带宽 γ 与正则化参数 C，构成双度量多核 SVM（同时融合高斯 RBF 核与对光谱尖锐吸收峰更敏感的"
        "拉普拉斯核）："
    )
    m.add_equation("K_dual(x, x') = (1 − β)·exp(−γ Σ_v w_v D₂^(v)(x, x')) + β·exp(−(γ / med₁) Σ_v w_v D₁^(v)(x, x'))", 6)
    m.add_body(
        "Because no single inductive bias dominates across amorphous plant powders, birefringent stones, and low-SNR "
        "tablets, THz-ShieldNet trains six complementary experts inside the same fold: (1) Dual-Metric Multi-Kernel SVM, "
        "(2) External Parameter Orthogonalization (EPO) RBF-SVM [24] removing within-class cross-object nuisance "
        "singular vectors (I − V_r V_rᵀ), (3) Shrinkage-LDA [25] + RBF-SVM projected via an orthonormal training-fold PCA "
        "basis (p_sub ≤ 128), (4) L2-regularized MLPClassifier, (5) ExtraTreesClassifier, and (6) dedicated Cepstral "
        "Dual-Metric SVM. Inner out-of-fold probabilities determine a simplex blend p_stack = Σ_m α_m p_m maximizing "
        "validation accuracy with negative log-loss tie-breaking. At the physical object level, scan-averaged stacker "
        "probabilities are blended with an object-level [mean, std] distribution ensemble (ExtraTrees + RBF-SVM, 0.75/0.25 "
        "on standard cohorts and 0.50/0.50 under severe hydration/re-drying shifts).",
        "由于非晶态中药粉末、双折射肾结石及低信噪比药片的最优归纳偏置各不相同，系统在同折内并行训练六个异构专家：（1）双度量多核 SVM；"
        "（2）近红外迁移而来的外部参数正交化 EPO-SVM[24]（通过类内跨对象差异 SVD 构造正交投影算子 I − V_r V_rᵀ 剥离干扰方向）；"
        "（3）基于训练折正交 PCA 子空间（p_sub ≤ 128）的收缩 LDA[25]+RBF-SVM；（4）L2 正则化多层感知机 MLP；（5）极端随机树 ExtraTrees；"
        "（6）专用倒谱双度量 SVM。内层折外概率在单纯形网格上优化融合权重得到 p_stack。在物理对象决策层，扫描均值概率进一步与"
        "对象级 [均值, 标准差] 分布分类器融合，兼顾局部稳健性与群体分布形态。"
    )

    m.add_heading("3.3. Theorems 1–4: Deployment Guarantees and Information-Theoretic Bounds",
                  "3.3. 定理 1–4：部署门控、自适应安全、组级保形与信息论极限", level=2)
    m.add_body(
        "Theorem 1 (Shift-Aware Deployment Amplitude Gate). Define standardized unlabeled shift energy over "
        "amplitude-bearing views A = {V_amp, V_diel} as D_amp(X_te) = (1/|A|) Σ_{v∈A} ||μ̄_{v,te}||₂² / p_v, calibrated "
        "strictly on inner training folds as τ_clean = max(0.45, 2.0 · max_f D_amp^(inner)). With deployment gate "
        "g_amp = exp(−η · [D_amp − τ_clean]_+) (η = 2.0), the convex prediction p_deploy = g_amp p_stack + (1 − g_amp) "
        "p_inv activates full multi-view accuracy when g_amp ≈ 1 on clean batches while reverting continuously to the "
        "amplitude-free invariant expert (g_amp → 0) under thickness or optical-path shifts, bounding worst-case shift "
        "risk by the invariant expert risk.",
        "定理 1（偏移感知部署幅值门控）。定义测试集在幅值相关视图集 A = {V_amp, V_diel} 上的无标签归一化均值偏移能量为 "
        "D_amp(X_te) = (1/|A|) Σ_{v∈A} ||μ̄_{v,te}||₂² / p_v，内层训练折标定干净阈值 τ_clean = max(0.45, 2.0 · max_f D_amp^(inner))。"
        "部署门控系数 g_amp = exp(−η · [D_amp − τ_clean]_+)（η = 2.0）驱动凸组合 p_deploy = g_amp p_stack + (1 − g_amp) p_inv："
        "正常工况下 g_amp ≈ 1 以释放全部视图判别力；当遭遇厚度失配引发 D_amp 激增时 g_amp → 0，平滑回退至完全不依赖绝对幅值的"
        "不变量专家 p_inv，将最坏偏移误差严格锚定于不变量专家风险上界之内。"
    )
    m.add_equation("g_amp = exp(−η · max(0, D_amp(X_te) − τ_clean)),    p_deploy = g_amp p_stack + (1 − g_amp) p_inv", 7)
    m.add_body(
        "Theorem 2 (OOD-Gated James–Stein Optimal-Shrinkage TTA). Before test-time mean centering against Δμ = μ̄_te − μ̄_tr, "
        "each batch is screened by orthogonal PCA Q-residuals [10] calibrated at the 99th out-of-fold percentile τ₉₉ of "
        "Q_tr/q₉₅; batches exceeding τ₉₉ (adulterants or unseen origins) are blocked from adaptation. For batches passing "
        "the OOD gate, positive-part James–Stein shrinkage [26] replaces naive γ = 1 full centering:",
        "定理 2（正交 OOD 门控 James–Stein 最优收缩自适应）。在执行测试批次均值对齐 Δμ = μ̄_te − μ̄_tr 前，首先利用训练折 95% 方差 "
        "PCA 的正交残差统计量 Q/q₉₅ 与折外 99% 分位阈值 τ₉₉ 进行分布外筛查[10]，阻断掺伪品或未见产地进入自适应；对通过检验的同域"
        "偏移批次，以正部 James–Stein 收缩因子[26]取代朴素全量中心化（γ = 1）："
    )
    m.add_equation("γ_JS = max(0, 1 − (p / n_eff) / (||Δμ||₂² + ε)) · I[med(Q_te / q₉₅) ≤ τ₉₉]", 8)
    m.add_body(
        "This shrinkage strictly reduces mean-shift estimation MSE in high-dimensional spectroscopic feature spaces "
        "whenever p/n_eff is non-negligible relative to ||Δμ||₂², preventing the over-correction drop observed on "
        "high-SNR matrices under naive full TTA.",
        "当光谱维度 p 与有效测试样本数之比 p/n_eff 不可忽略时，该收缩算子在二次损失下严格优于无收缩全量平移，有效消除高信噪比基质"
        "在朴素 TTA 下因强行拉齐样本均值造成的精度回撤。"
    )
    m.add_body(
        "Theorem 3 (Finite-Sample Group-CV+ Coverage) & Theorem 4 (Out-of-Group Cover–Hart Limits). Aggregating scan "
        "predictions within each physical group g yields group residuals R_g = 1 − p̄_{g, y_g} over G leave-one-group-out "
        "(or 6-fold group) subfolds [27]. Predicting label sets C_{1−α}(G_new) = {c : Σ_g I[1 − p̄^(−g)_{new,c} > R_g] < "
        "(1−α)(G+1)} guarantees distribution-free finite-sample group coverage ≥ 1 − 2α regardless of intra-pellet "
        "correlation [27]. Finally, restricting nearest neighbors to out-of-group samples (g_j ≠ g_i) yields the "
        "group-disjoint 1-NN error rate R_1NN^(OOG) and the Cover–Hart asymptotic Bayes ceiling [28]:",
        "定理 3（有限样本组级 Group-CV+ 保形覆盖）与定理 4（组外 Cover–Hart 贝叶斯极限）。将预测概率在物理对象 g 内求均值并构建"
        "留一对象交叉验证残差 R_g[27]，构造组级保形预测集 C_{1−α}(G_new)，可在物理对象层级提供不依赖独立扫描假设的有限样本覆盖下界"
        "[27]。同时，限定最近邻搜索严格跨越对象边界（g_j ≠ g_i），即可由组外 1-NN 误差率 R_1NN^(OOG) 依据 Cover–Hart 定理[28]"
        "解析给出该特征空间下的贝叶斯最优准确率物理上界："
    )
    m.add_equation("Acc_Bayes ≤ 1 − [(K−1)/K] · (1 − sqrt(1 − [K/(K−1)] · min(R_1NN^(OOG), (K−1)/K)))", 9)
    m.add_body(
        "Alongside out-of-fold (OOF) Shrinkage-LDA [25] projections for Bhattacharyya distance and Fisher SNR, Eq. (9) "
        "separates optimization bottlenecks from fundamental physical SNR ceilings without high-dimensional p >> n "
        "covariance inflation.",
        "配合折外投影的收缩 LDA[25] Bhattacharyya 距离与 Fisher 信噪比，式（9）可在规避 p >> n 维度膨胀的前提下，清晰界定究竟是"
        "算法待优化还是物理信噪比已达上限。"
    )

    # ==================== 4. Results ====================
    m.add_heading("4. Results", "4. 实验结果", level=1)

    m.add_heading("4.1. Six-Cohort Replicate and Pixel Leakage Audit",
                  "4.1. 六队列重复扫描与像素泄露定量审计", level=2)
    m.add_body(
        "Comparing ungrouped random-scan or random-pixel CV against strict object-disjoint partitioning exposes "
        "systematic optimism across laboratories (Fig. 1A, Table 1). On in-house pellets, ungrouped CV inflates "
        "Astragali Radix from 86.15% to 93.45% (+7.30%) and Ziziphi Spinosae Semen from 96.19% to 98.00% (+1.81%). "
        "Across external datasets, the inflation reaches +11.28% (RBF-SVM) and +24.11% (Random Forest: 99.95% random "
        "pixel vs. 75.84% LOSO) on RDG kidney stones, +33.90% on Zenodo polymers (100.0% random CV vs. 66.10% pre→pst "
        "raw SVM), and +41.86% on Mendeley 2026 ginseng (99.42% random 6-fold vs. 57.56% official tablet-disjoint "
        "raw SVM). THz-ShieldNet (Fig. 1B) enforces group isolation at every split.",
        "将常规随机扫描/随机像素划分与严格物理对象互斥划分对照后（图 1A、表 1），多实验室队列均暴露出显著的泄露虚高现象：自采黄芪与"
        "酸枣仁的虚高分别为 +7.30%（93.45% vs 86.15%）与 +1.81%；外部公开数据集中，RDG 肾结石虚高 +11.28%（RBF-SVM）至 +24.11%"
        "（随机森林 99.95% vs LOSO 75.84%），Zenodo 聚合物在跨状态测试时落差达 +33.90%（100.0% vs 66.10%），Mendeley 2026 人参"
        "片剂随机 6 折（99.42%）与官方药片互斥划分（57.56%）之间的泡沫高达 +41.86%。THz-ShieldNet（图 1B）在全部内外部划分中强制"
        "锁死物理对象边界。"
    )
    m.add_image(
        FIG_DIR / "Fig1_Leakage_Audit_and_Framework.png",
        en_prefix="Fig. 1. ",
        en_caption="Multi-laboratory replicate/pixel leakage inflation and THz-ShieldNet V3 pipeline. (A) Inflation between leaky random CV and strict object-disjoint or shift splits across six cohorts (+7.3% to +41.9%). (B) Four-stage leak-free architecture integrating intra-sample views, nested band pruning/stacking, Theorem 1–2 deployment shields, and Theorem 3–4 guarantees.",
        zh_prefix="图 1. ",
        zh_caption="多实验室重复扫描/像素泄露虚高审计与 THz-ShieldNet V3 系统架构。（A）六个独立队列中随机划分虚高幅度（+7.3% 至 +41.9%）；（B）集成单样本五视图、折内裁剪与堆叠、定理 1–2 部署门控及定理 3–4 统计保障的四级无泄露流程。"
    )

    m.add_heading("4.2. Ten-Seed In-House Benchmark, Public Cohorts, and Seven-Step Ablation",
                  "4.2. 10-Seed 自采主基准、公开队列与七步消融实验", level=2)
    m.add_body(
        f"Across 10 repeated 5-fold group-disjoint seeds (50 outer folds per matrix; Table 2A, Fig. 2A), THz-ShieldNet "
        f"outperforms both Raw SVM [29,30] and the V2.3 thickness-invariant baseline on all three botanical matrices. "
        f"On Astragali Radix, single-scan accuracy rises from {SA['Astragali_Radix']['Raw_SVM']['scan_mean']:.2f}% and "
        f"{SA['Astragali_Radix']['V23_Inv_Only']['scan_mean']:.2f}% to "
        f"{SA['Astragali_Radix']['V3_ShieldNet_Gated']['scan_mean']:.2f} ± "
        f"{SA['Astragali_Radix']['V3_ShieldNet_Gated']['scan_sd']:.2f}% "
        f"(93.25% pellet vote; {SA['Astragali_Radix']['V3_ShieldNet_Gated']['pellet_obj_fused_mean']:.2f}% object-fused, "
        f"paired-t p = 1e-6 vs. V2.3 Inv). On Ziziphi Spinosae Semen and Gastrodia elata, THz-ShieldNet achieves "
        f"{SA['Ziziphi_Spinosae_Semen']['V3_ShieldNet_Gated']['scan_mean']:.2f} ± "
        f"{SA['Ziziphi_Spinosae_Semen']['V3_ShieldNet_Gated']['scan_sd']:.2f}% "
        f"({SA['Ziziphi_Spinosae_Semen']['V3_ShieldNet_Gated']['pellet_obj_fused_mean']:.2f}% object-fused) and "
        f"{SA['Gastrodia_elata']['V3_ShieldNet_Gated']['scan_mean']:.2f} ± "
        f"{SA['Gastrodia_elata']['V3_ShieldNet_Gated']['scan_sd']:.2f}% "
        f"({SA['Gastrodia_elata']['V3_ShieldNet_Gated']['pellet_obj_fused_mean']:.2f}% object-fused), yielding a "
        f"cross-matrix 10-seed scan mean of {v3_avg['scan_mean']:.2f}% and object-fused pellet mean of {ih_avg_obj:.2f}% "
        f"(clean gate activation g_amp = 1.0000 across all 150 test folds).",
        f"在自采三基质 10 随机种子 5 折分组交叉验证（每基质 50 折，表 2A、图 2A）中，THz-ShieldNet 在所有基质上显著优于原始光谱 SVM[29,30] "
        f"与 V2.3 纯不变量基线。黄芪单扫描由 {SA['Astragali_Radix']['Raw_SVM']['scan_mean']:.2f}% 与 "
        f"{SA['Astragali_Radix']['V23_Inv_Only']['scan_mean']:.2f}% 提升至 "
        f"{SA['Astragali_Radix']['V3_ShieldNet_Gated']['scan_mean']:.2f} ± {SA['Astragali_Radix']['V3_ShieldNet_Gated']['scan_sd']:.2f}%"
        f"（投票 93.25%，对象融合 {SA['Astragali_Radix']['V3_ShieldNet_Gated']['pellet_obj_fused_mean']:.2f}%，vs V2.3 配对 t 检验 p = 1e-6）；"
        f"酸枣仁与天麻单扫描分别达到 {SA['Ziziphi_Spinosae_Semen']['V3_ShieldNet_Gated']['scan_mean']:.2f} ± "
        f"{SA['Ziziphi_Spinosae_Semen']['V3_ShieldNet_Gated']['scan_sd']:.2f}%（对象融合 "
        f"{SA['Ziziphi_Spinosae_Semen']['V3_ShieldNet_Gated']['pellet_obj_fused_mean']:.2f}%）与 "
        f"{SA['Gastrodia_elata']['V3_ShieldNet_Gated']['scan_mean']:.2f} ± {SA['Gastrodia_elata']['V3_ShieldNet_Gated']['scan_sd']:.2f}%"
        f"（对象融合 {SA['Gastrodia_elata']['V3_ShieldNet_Gated']['pellet_obj_fused_mean']:.2f}%），跨基质 10-Seed 单扫描均值跨过 "
        f"{v3_avg['scan_mean']:.2f}%、对象融合均值为 {ih_avg_obj:.2f}%（全部 150 个干净测试折门控均值 g_amp = 1.0000）。"
    )
    m.add_body(
        f"External benchmark tests demonstrate matched generalization under real physical shifts (Table 2B). On RDG "
        f"kidney stones (4-fold LOSO), V3 reaches {SB['RDG_KidneyStones']['7_plus_ObjDist_Gate']['scan']:.2f}% pixel "
        f"({SB['RDG_KidneyStones']['6_plus_Stack6']['scan']:.2f}% stacker) and "
        f"{SB['RDG_KidneyStones']['7_plus_ObjDist_Gate']['group_obj_fused']:.2f}% (15/16) stone accuracy with "
        f"mean_gate = 0.9036, avoiding small-sample false gating. On Zenodo polymer state shifts, V3 climbs from "
        f"66.10% (pre→pst) and 83.33% (pre→rdry) under Raw SVM to 100.00% and 95.17% scan accuracy, achieving 100.00% "
        f"mounting accuracy on both shifts. On Mendeley 2026 ginseng, V3 reaches 51.16% vs. 57.56% Raw SVM "
        f"(62.21% scan / 62.79% tablet via n-only soft voting [18] under tablet-disjoint evaluation). Fig. 2B and "
        f"Table 3 trace each component's monotonic contribution along the seven-step ablation ladder.",
        f"外部公开队列进一步验证了框架在真实物理漂移下的泛化表现（表 2B）。在 RDG 肾结石 4 折 LOSO 中，V3 取得 "
        f"{SB['RDG_KidneyStones']['7_plus_ObjDist_Gate']['scan']:.2f}% 像素级（堆叠专家 {SB['RDG_KidneyStones']['6_plus_Stack6']['scan']:.2f}%）"
        f"与 {SB['RDG_KidneyStones']['7_plus_ObjDist_Gate']['group_obj_fused']:.2f}%（15/16）结石级准确率（mean_gate = 0.9036），消除了小样本"
        f"误门控回落；在 Zenodo 聚合物跨状态迁移上，单扫描由原始基线的 66.10% / 83.33% 跃升至 100.00%（pre→pst）与 95.17%（pre→rdry），"
        f"安装级双双实现 100.00%；在 Mendeley 2026 人参 6 折药片互斥验证上，V3 为 51.16%（Raw SVM 为 57.56%，单折射率软投票为 62.21%/"
        f"62.79%）。图 2B 与表 3 展示了七步渐进消融梯度的逐模块增益。"
    )
    m.add_image(
        FIG_DIR / "Fig2_6Cohort_Performance_and_Ablation.png",
        en_prefix="Fig. 2. ",
        en_caption="Six-cohort generalization benchmark and seven-step ablation. (A) 10-seed in-house, 4-fold LOSO (RDG), state-shift (Luo 2026), and 6-fold tablet-disjoint (Mendeley 2026) accuracies compared against out-of-group Cover–Hart Bayes ceilings and the 95% target. (B) Seven-step incremental ablation trajectory from Raw optical constants to THz-ShieldNet V3.",
        zh_prefix="图 2. ",
        zh_caption="六队列无泄露泛化基准与七步渐进消融轨迹。（A）自采 10-Seed、RDG LOSO、Luo 状态迁移与 Mendeley 互斥 6 折精度与组外 Cover–Hart 贝叶斯上界及 95% 目标线对比；（B）从原始光谱到 THz-ShieldNet V3 的七步消融增益曲线。"
    )

    m.add_table(
        headers=["Cohort / Method", "Raw SVM Scan / Grp", "V2.3 Inv Scan / Grp", "V3 Stack6 Scan / Grp", "V3 ShieldNet Scan / Vote / ObjFused", "p (vs Raw / vs V2.3)"],
        zh_headers=["队列 / 评估方案", "原始 SVM", "V2.3 不变量", "V3 六专家堆叠", "V3 门控（扫描 / 投票 / 融合）", "显著性 p (vs Raw / V2.3)"],
        rows=[
            ["Astragali Radix (10-seed)", f"{SA['Astragali_Radix']['Raw_SVM']['scan_mean']:.2f} / {SA['Astragali_Radix']['Raw_SVM']['pellet_mean']:.2f}",
             f"{SA['Astragali_Radix']['V23_Inv_Only']['scan_mean']:.2f} / {SA['Astragali_Radix']['V23_Inv_Only']['pellet_mean']:.2f}",
             f"{SA['Astragali_Radix']['V3_Stack6']['scan_mean']:.2f} / {SA['Astragali_Radix']['V3_Stack6']['pellet_mean']:.2f}",
             f"{SA['Astragali_Radix']['V3_ShieldNet_Gated']['scan_mean']:.2f}±{SA['Astragali_Radix']['V3_ShieldNet_Gated']['scan_sd']:.2f} / {SA['Astragali_Radix']['V3_ShieldNet_Gated']['pellet_mean']:.2f} / {SA['Astragali_Radix']['V3_ShieldNet_Gated']['pellet_obj_fused_mean']:.2f}", "<1e-6 / 1e-6"],
            ["Ziziphi Semen (10-seed)", f"{SA['Ziziphi_Spinosae_Semen']['Raw_SVM']['scan_mean']:.2f} / {SA['Ziziphi_Spinosae_Semen']['Raw_SVM']['pellet_mean']:.2f}",
             f"{SA['Ziziphi_Spinosae_Semen']['V23_Inv_Only']['scan_mean']:.2f} / {SA['Ziziphi_Spinosae_Semen']['V23_Inv_Only']['pellet_mean']:.2f}",
             f"{SA['Ziziphi_Spinosae_Semen']['V3_Stack6']['scan_mean']:.2f} / {SA['Ziziphi_Spinosae_Semen']['V3_Stack6']['pellet_mean']:.2f}",
             f"{SA['Ziziphi_Spinosae_Semen']['V3_ShieldNet_Gated']['scan_mean']:.2f}±{SA['Ziziphi_Spinosae_Semen']['V3_ShieldNet_Gated']['scan_sd']:.2f} / {SA['Ziziphi_Spinosae_Semen']['V3_ShieldNet_Gated']['pellet_mean']:.2f} / {SA['Ziziphi_Spinosae_Semen']['V3_ShieldNet_Gated']['pellet_obj_fused_mean']:.2f}", "<1e-6 / 1e-6"],
            ["Gastrodia elata (10-seed)", f"{SA['Gastrodia_elata']['Raw_SVM']['scan_mean']:.2f} / {SA['Gastrodia_elata']['Raw_SVM']['pellet_mean']:.2f}",
             f"{SA['Gastrodia_elata']['V23_Inv_Only']['scan_mean']:.2f} / {SA['Gastrodia_elata']['V23_Inv_Only']['pellet_mean']:.2f}",
             f"{SA['Gastrodia_elata']['V3_Stack6']['scan_mean']:.2f} / {SA['Gastrodia_elata']['V3_Stack6']['pellet_mean']:.2f}",
             f"{SA['Gastrodia_elata']['V3_ShieldNet_Gated']['scan_mean']:.2f}±{SA['Gastrodia_elata']['V3_ShieldNet_Gated']['scan_sd']:.2f} / {SA['Gastrodia_elata']['V3_ShieldNet_Gated']['pellet_mean']:.2f} / {SA['Gastrodia_elata']['V3_ShieldNet_Gated']['pellet_obj_fused_mean']:.2f}", "1.7e-5 / 2.5e-5"],
            ["In-House Cross-Matrix Mean", f"{raw_avg['scan_mean']:.2f} / {raw_avg['pellet_mean']:.2f}",
             f"{v23_avg['scan_mean']:.2f} / {v23_avg['pellet_mean']:.2f}", f"{v3_avg['scan_mean']:.2f} / {v3_avg['pellet_mean']:.2f}",
             f"{v3_avg['scan_mean']:.2f} / {v3_avg['pellet_mean']:.2f} / {ih_avg_obj:.2f}", "Wilcoxon 0.00195"],
            ["RDG Kidney Stones (LOSO)", "88.67 / 93.75", "86.71 / 87.50", f"{SB['RDG_KidneyStones']['6_plus_Stack6']['scan']:.2f} / 93.75",
             f"{SB['RDG_KidneyStones']['7_plus_ObjDist_Gate']['scan']:.2f} / 93.75 / 93.75", "g_amp = 0.904"],
            ["Zenodo Luo (pre→pst / rdry)", "66.10 / 83.33 (scan)", "—", "100.0 / 95.17 (scan)",
             "100.0 & 95.17 (scan) / 100.0 & 100.0 (mount)", "g_amp = 1.000"],
            ["Mendeley 2026 (6F Disjoint)", "57.56 / 60.47", "52.91 / 53.49", "51.16 / 51.16", "51.16 / 51.16 / 48.84", "OOF-SNR 0.008"],
        ],
        zh_rows=[
            ["黄芪（10-Seed）", f"{SA['Astragali_Radix']['Raw_SVM']['scan_mean']:.2f} / {SA['Astragali_Radix']['Raw_SVM']['pellet_mean']:.2f}",
             f"{SA['Astragali_Radix']['V23_Inv_Only']['scan_mean']:.2f} / {SA['Astragali_Radix']['V23_Inv_Only']['pellet_mean']:.2f}",
             f"{SA['Astragali_Radix']['V3_Stack6']['scan_mean']:.2f} / {SA['Astragali_Radix']['V3_Stack6']['pellet_mean']:.2f}",
             f"{SA['Astragali_Radix']['V3_ShieldNet_Gated']['scan_mean']:.2f}±{SA['Astragali_Radix']['V3_ShieldNet_Gated']['scan_sd']:.2f} / {SA['Astragali_Radix']['V3_ShieldNet_Gated']['pellet_mean']:.2f} / {SA['Astragali_Radix']['V3_ShieldNet_Gated']['pellet_obj_fused_mean']:.2f}", "<1e-6 / 1e-6"],
            ["酸枣仁（10-Seed）", f"{SA['Ziziphi_Spinosae_Semen']['Raw_SVM']['scan_mean']:.2f} / {SA['Ziziphi_Spinosae_Semen']['Raw_SVM']['pellet_mean']:.2f}",
             f"{SA['Ziziphi_Spinosae_Semen']['V23_Inv_Only']['scan_mean']:.2f} / {SA['Ziziphi_Spinosae_Semen']['V23_Inv_Only']['pellet_mean']:.2f}",
             f"{SA['Ziziphi_Spinosae_Semen']['V3_Stack6']['scan_mean']:.2f} / {SA['Ziziphi_Spinosae_Semen']['V3_Stack6']['pellet_mean']:.2f}",
             f"{SA['Ziziphi_Spinosae_Semen']['V3_ShieldNet_Gated']['scan_mean']:.2f}±{SA['Ziziphi_Spinosae_Semen']['V3_ShieldNet_Gated']['scan_sd']:.2f} / {SA['Ziziphi_Spinosae_Semen']['V3_ShieldNet_Gated']['pellet_mean']:.2f} / {SA['Ziziphi_Spinosae_Semen']['V3_ShieldNet_Gated']['pellet_obj_fused_mean']:.2f}", "<1e-6 / 1e-6"],
            ["天麻（10-Seed）", f"{SA['Gastrodia_elata']['Raw_SVM']['scan_mean']:.2f} / {SA['Gastrodia_elata']['Raw_SVM']['pellet_mean']:.2f}",
             f"{SA['Gastrodia_elata']['V23_Inv_Only']['scan_mean']:.2f} / {SA['Gastrodia_elata']['V23_Inv_Only']['pellet_mean']:.2f}",
             f"{SA['Gastrodia_elata']['V3_Stack6']['scan_mean']:.2f} / {SA['Gastrodia_elata']['V3_Stack6']['pellet_mean']:.2f}",
             f"{SA['Gastrodia_elata']['V3_ShieldNet_Gated']['scan_mean']:.2f}±{SA['Gastrodia_elata']['V3_ShieldNet_Gated']['scan_sd']:.2f} / {SA['Gastrodia_elata']['V3_ShieldNet_Gated']['pellet_mean']:.2f} / {SA['Gastrodia_elata']['V3_ShieldNet_Gated']['pellet_obj_fused_mean']:.2f}", "1.7e-5 / 2.5e-5"],
            ["自采三基质跨均值", f"{raw_avg['scan_mean']:.2f} / {raw_avg['pellet_mean']:.2f}",
             f"{v23_avg['scan_mean']:.2f} / {v23_avg['pellet_mean']:.2f}", f"{v3_avg['scan_mean']:.2f} / {v3_avg['pellet_mean']:.2f}",
             f"{v3_avg['scan_mean']:.2f} / {v3_avg['pellet_mean']:.2f} / {ih_avg_obj:.2f}", "Wilcoxon 0.00195"],
            ["RDG 肾结石（LOSO）", "88.67 / 93.75", "86.71 / 87.50", f"{SB['RDG_KidneyStones']['6_plus_Stack6']['scan']:.2f} / 93.75",
             f"{SB['RDG_KidneyStones']['7_plus_ObjDist_Gate']['scan']:.2f} / 93.75 / 93.75", "g_amp = 0.904"],
            ["Zenodo 聚合物迁移", "66.10 / 83.33", "—", "100.0 / 95.17",
             "100.0 & 95.17 (扫) / 100.0 & 100.0 (装)", "g_amp = 1.000"],
            ["Mendeley 2026（互斥 6 折）", "57.56 / 60.47", "52.91 / 53.49", "51.16 / 51.16", "51.16 / 51.16 / 48.84", "OOF-SNR 0.008"],
        ],
        col_widths_dxa=[1950, 1250, 1250, 1250, 2400, 1260],
        bold_row_indices=[3],
        en_title="Table 2. Ten-seed in-house generalization benchmark and external public cohort accuracies (%).",
        zh_title="表 2. 自采三基质 10-Seed 与三大外部公开队列泛化准确率汇总表（%）。",
        font_pt=7.7
    )

    m.add_table(
        headers=["Cohort (Seed 42 / LOSO)", "1. Raw", "2. +V_inv", "3. +V_diel/td", "4. +V_cep", "5. +Prune/MKF", "6. +Stack6", "7. +Obj/Gate"],
        zh_headers=["队列（Seed 42 / LOSO）", "1. 原始谱", "2. +V_inv", "3. +V_diel/td", "4. +V_cep", "5. +裁剪/多核", "6. +六专家", "7. +对象/门控"],
        rows=[
            ["Astragali Radix", f"{SB['Astragali_Radix']['1_Raw']['scan']:.2f} / {SB['Astragali_Radix']['1_Raw']['group']:.2f}",
             f"{SB['Astragali_Radix']['2_plus_Vinv']['scan']:.2f}", f"{SB['Astragali_Radix']['3_plus_Vdiel_td']['scan']:.2f}",
             f"{SB['Astragali_Radix']['4_plus_Vcep']['scan']:.2f}", f"{SB['Astragali_Radix']['5_plus_BandPrune']['scan']:.2f}",
             f"{SB['Astragali_Radix']['6_plus_DualMKF_Stack6']['scan']:.2f}", f"{SB['Astragali_Radix']['7_plus_ObjDist_Gate']['scan']:.2f} / {SB['Astragali_Radix']['7_plus_ObjDist_Gate']['group']:.2f}"],
            ["Ziziphi Semen", f"{SB['Ziziphi_Spinosae_Semen']['1_Raw']['scan']:.2f} / {SB['Ziziphi_Spinosae_Semen']['1_Raw']['group']:.2f}",
             f"{SB['Ziziphi_Spinosae_Semen']['2_plus_Vinv']['scan']:.2f}", f"{SB['Ziziphi_Spinosae_Semen']['3_plus_Vdiel_td']['scan']:.2f}",
             f"{SB['Ziziphi_Spinosae_Semen']['4_plus_Vcep']['scan']:.2f}", f"{SB['Ziziphi_Spinosae_Semen']['5_plus_BandPrune']['scan']:.2f}",
             f"{SB['Ziziphi_Spinosae_Semen']['6_plus_DualMKF_Stack6']['scan']:.2f}", f"{SB['Ziziphi_Spinosae_Semen']['7_plus_ObjDist_Gate']['scan']:.2f} / {SB['Ziziphi_Spinosae_Semen']['7_plus_ObjDist_Gate']['group']:.2f}"],
            ["Gastrodia elata", f"{SB['Gastrodia_elata']['1_Raw']['scan']:.2f} / {SB['Gastrodia_elata']['1_Raw']['group']:.2f}",
             f"{SB['Gastrodia_elata']['2_plus_Vinv']['scan']:.2f}", f"{SB['Gastrodia_elata']['3_plus_Vdiel_td']['scan']:.2f}",
             f"{SB['Gastrodia_elata']['4_plus_Vcep']['scan']:.2f}", f"{SB['Gastrodia_elata']['5_plus_BandPrune']['scan']:.2f}",
             f"{SB['Gastrodia_elata']['6_plus_DualMKF_Stack6']['scan']:.2f}", f"{SB['Gastrodia_elata']['7_plus_ObjDist_Gate']['scan']:.2f} / {SB['Gastrodia_elata']['7_plus_ObjDist_Gate']['group']:.2f}"],
            ["RDG Stones (LOSO)", f"{SB['RDG_KidneyStones']['1_Raw']['scan']:.2f} / 93.75",
             f"{SB['RDG_KidneyStones']['2_plus_Vinv']['scan']:.2f}", f"{SB['RDG_KidneyStones']['3_plus_Vdiel']['scan']:.2f}",
             f"{SB['RDG_KidneyStones']['4_plus_Vcep']['scan']:.2f}", f"{SB['RDG_KidneyStones']['5_plus_DualMKF']['scan']:.2f}",
             f"{SB['RDG_KidneyStones']['6_plus_Stack6']['scan']:.2f}", f"{SB['RDG_KidneyStones']['7_plus_ObjDist_Gate']['scan']:.2f} / 93.75"],
        ],
        col_widths_dxa=[1750, 1250, 950, 1050, 950, 1150, 980, 1280],
        en_title="Table 3. Seven-step incremental ablation trajectory across four primary cohorts (scan/pixel → group %).",
        zh_title="表 3. 四个主队列的七步渐进消融轨迹（单扫描/像素 → 对象级 %）。",
        font_pt=7.7
    )

    m.add_heading("4.3. Deployment Resilience Under ±30% Raw-TD FFT Thickness Mismatch",
                  "4.3. ±30% 原始时域 FFT 厚度失配压力测试", level=2)
    m.add_body(
        "Re-inverting raw time-domain traces directly through Eqs. (1)–(3) across d_in ∈ [1.05, 1.95] mm (±30% relative "
        "to 1.50 mm calibration) triggers sharp degradation in the ungated full-view stacker: at 1.05 mm and 1.95 mm, "
        "scan accuracy drops to 51.13% and 53.65% on Astragali Radix and to 39.08% and 57.92% on Ziziphi Spinosae "
        "Semen (Fig. 3, Table 4). Guided by Theorem 1, D_amp rises cleanly from 0.014–0.050 at 1.50 mm to 28.69–35.40 at "
        "1.05 mm and 7.96–9.70 at 1.95 mm, driving g_amp smoothly from 1.0000 down to 0.0000–0.0007. Switching "
        "automatically to the invariant expert stabilizes single-scan accuracy at 87.41%–87.66% on Astragali (90.00%–"
        "91.25% pellet), 93.39%–94.59% on Ziziphi (97.00%–100.0% pellet), and 98.51% on Gastrodia (100.0% pellet "
        "across all seven thicknesses).",
        "在不借助任何合成仿真的前提下，直接对原始时域波形按 d_in ∈ [1.05, 1.95] mm（相对 1.50 mm 标定偏离 ±30%）重新进行 FFT 光学"
        "常数反演（式 1–3），无门控全视图集成准确率在 1.05 mm 与 1.95 mm 处显著下滑：黄芪分别降至 51.13% 与 53.65%，酸枣仁降至 39.08% "
        "与 57.92%（图 3、表 4）。引入定理 1 部署门控后，偏移能量 D_amp 由 1.50 mm 处的 0.014–0.050 平滑攀升至 1.05 mm 的 28.69–35.40 "
        "与 1.95 mm 的 7.96–9.70，自动驱动 g_amp 从 1.0000 收敛至 0.0000–0.0007，从而使扫描级准确率全区间稳定在 87.41%–87.66%"
        "（黄芪，压片 90.00%–91.25%）、93.39%–94.59%（酸枣仁，压片 97.00%–100.0%）与 98.51%（天麻，全部 7 组厚度压片级均为 100.0%）。"
    )
    m.add_image(
        FIG_DIR / "Fig3_Theorem1_Shift_Gate_Curve.png",
        en_prefix="Fig. 3. ",
        en_caption="Theorem 1 deployment gate under ±30% raw time-domain FFT thickness mismatch (d_in = 1.05–1.95 mm, 1.50 mm calibration) across (A) Astragali Radix, (B) Ziziphi Spinosae Semen, and (C) Gastrodia elata.",
        zh_prefix="图 3. ",
        zh_caption="±30% 原始时域 FFT 厚度失配（d_in = 1.05–1.95 mm，1.50 mm 标定）下的定理 1 门控曲线：（A）黄芪、（B）酸枣仁、（C）天麻。"
    )

    m.add_table(
        headers=["d_in (mm)", "Astragali Ungated → Gated (Pellet)", "g_amp", "Ziziphi Ungated → Gated (Pellet)", "g_amp", "Gastrodia Ungated → Gated (Pellet)"],
        zh_headers=["设定厚度 (mm)", "黄芪 无门控 → 门控 (压片)", "g_amp", "酸枣仁 无门控 → 门控 (压片)", "g_amp", "天麻 无门控 → 门控 (压片)"],
        rows=[
            [d_str,
             f"{SC['Astragali_Radix'][d_str]['ungated_scan']:.2f} → {SC['Astragali_Radix'][d_str]['gated_scan']:.2f} ({SC['Astragali_Radix'][d_str]['gated_pellet']:.2f})",
             f"{SC['Astragali_Radix'][d_str]['g_amp']:.4f}",
             f"{SC['Ziziphi_Spinosae_Semen'][d_str]['ungated_scan']:.2f} → {SC['Ziziphi_Spinosae_Semen'][d_str]['gated_scan']:.2f} ({SC['Ziziphi_Spinosae_Semen'][d_str]['gated_pellet']:.2f})",
             f"{SC['Ziziphi_Spinosae_Semen'][d_str]['g_amp']:.4f}",
             f"{SC['Gastrodia_elata'][d_str]['ungated_scan']:.2f} → {SC['Gastrodia_elata'][d_str]['gated_scan']:.2f} ({SC['Gastrodia_elata'][d_str]['gated_pellet']:.2f})"]
            for d_str in ("1.05", "1.20", "1.35", "1.50", "1.65", "1.80", "1.95")
        ],
        col_widths_dxa=[1000, 2400, 820, 2400, 820, 1920],
        bold_row_indices=[3],
        en_title="Table 4. Raw time-domain FFT thickness mismatch sweep (1.05–1.95 mm) comparing ungated stacker vs. Theorem 1 gated V3 (%).",
        zh_title="表 4. 原始时域 FFT 厚度扫频失配（1.05–1.95 mm）下无门控模型与定理 1 门控准确率对照（%）。",
        font_pt=7.6
    )

    m.add_heading("4.4. OOD-Gated James–Stein TTA, Real Adulterant Blocking, and the T² Blind Spot",
                  "4.4. 正交 OOD 门控、真实掺伪拦截与判别式 T² 盲区剖析", level=2)
    m.add_body(
        f"Across nine optical-path extrapolation splits ordered by raw pulse delay Δt_p (Fig. 4A), positive-part "
        f"James–Stein shrinkage [26] consistently preserves or exceeds Frozen accuracy: Astragali improves from "
        f"{SD['inhouse_9_extrap']['Astragali_Radix']['Frozen']:.2f}% (Frozen) and "
        f"{SD['inhouse_9_extrap']['Astragali_Radix']['Naive_Full_TTA']:.2f}% (Naive Full TTA) to "
        f"{SD['inhouse_9_extrap']['Astragali_Radix']['JS_OSTTA']:.2f}% (γ_JS = 0.913); Ziziphi rises from "
        f"{SD['inhouse_9_extrap']['Ziziphi_Spinosae_Semen']['Frozen']:.2f}% to "
        f"{SD['inhouse_9_extrap']['Ziziphi_Spinosae_Semen']['JS_OSTTA']:.2f}% (γ_JS = 0.932); and on high-SNR "
        f"Gastrodia, JS-OSTTA recovers part of the naive full-centering drop ({SD['inhouse_9_extrap']['Gastrodia_elata']['Frozen']:.2f}% "
        f"→ {SD['inhouse_9_extrap']['Gastrodia_elata']['Naive_Full_TTA']:.2f}% → "
        f"{SD['inhouse_9_extrap']['Gastrodia_elata']['JS_OSTTA']:.2f}%, γ_JS = 0.856).",
        f"在按实测脉冲延迟 Δt_p 排序的 9 组真实光程外推测试中（图 4A），正部 James–Stein 最优收缩[26]在各基质均保持或超越冻结模型："
        f"黄芪由冻结的 {SD['inhouse_9_extrap']['Astragali_Radix']['Frozen']:.2f}% 与朴素全量 TTA 的 "
        f"{SD['inhouse_9_extrap']['Astragali_Radix']['Naive_Full_TTA']:.2f}% 提升至 "
        f"{SD['inhouse_9_extrap']['Astragali_Radix']['JS_OSTTA']:.2f}%（γ_JS = 0.913）；酸枣仁由 "
        f"{SD['inhouse_9_extrap']['Ziziphi_Spinosae_Semen']['Frozen']:.2f}% 提升至 "
        f"{SD['inhouse_9_extrap']['Ziziphi_Spinosae_Semen']['JS_OSTTA']:.2f}%（γ_JS = 0.932）；在高信噪比天麻上，"
        f"JS-OSTTA 将朴素全量平移造成的小幅回落从 {SD['inhouse_9_extrap']['Gastrodia_elata']['Naive_Full_TTA']:.2f}% 拉回至 "
        f"{SD['inhouse_9_extrap']['Gastrodia_elata']['JS_OSTTA']:.2f}%（γ_JS = 0.856）。"
    )
    m.add_body(
        f"On withheld deployment probes (Fig. 4B), out-of-fold PCA residuals calibrated on Ziziphi 06-07 (ID median = "
        f"{SD['dian_zaoren_adulterant']['id_oof_q_med']:.3f}, τ_q99 = {SD['dian_zaoren_adulterant']['tau_q99_oof']:.3f}) "
        f"block 100.0% of real adulterant Yunnan Dian-Zaoren scans (Q ∈ [11.65, 19.43], median 13.80, AUROC = "
        f"{SD['dian_zaoren_adulterant']['auroc_Q']:.3f}) and flag 100.0% of the 347 cross-date Shaanxi Yan'an scans as "
        f"an unseen origin (Q ∈ [6.99, 85.91], AUROC = {SD['yanan_17day_unseen_origin']['auroc_Q']:.3f}). Cross-cohort "
        f"leave-one-species-out OOD audits (Fig. 4C) show why orthogonal Q-residuals outperform discriminative LDA T²: "
        f"T² collapses to 0.3854 AUROC on withheld kidney-stone types and 0.6346 on withheld polymers because novel "
        f"spectra project onto existing class centroids, whereas PCA Q maintains 0.7656 and 0.8262 AUROC.",
        f"在未见部署探针验证中（图 4B），基于酸枣仁 06-07 批次折外标定的 PCA 正交残差（同域中位数 "
        f"{SD['dian_zaoren_adulterant']['id_oof_q_med']:.3f}，99% 门限 τ_q99 = {SD['dian_zaoren_adulterant']['tau_q99_oof']:.3f}）"
        f"实现 100.0% 真实伪品云南滇枣仁拦截（Q ∈ [11.65, 19.43]，中位数 13.80，AUROC = {SD['dian_zaoren_adulterant']['auroc_Q']:.3f}），"
        f"并将 17 天外域陕西延安 347 条扫描全部标记为未见产地 OOD（AUROC = {SD['yanan_17day_unseen_origin']['auroc_Q']:.3f}）。"
        f"跨队列留一物种实验进一步揭示了正交 Q 残差的优势机理（图 4C）：在 RDG 留一结石类型与 Luo 留一聚合物上，判别式 LDA T² "
        f"因未知谱投影落入已知类中心而跌至 0.3854 与 0.6346 AUROC，而 PCA Q 残差维持 0.7656 与 0.8262 的稳健检出。"
    )
    m.add_image(
        FIG_DIR / "Fig4_Theorem2_OOD_JS_OSTTA.png",
        en_prefix="Fig. 4. ",
        en_caption="Theorem 2 OOD-gated James–Stein TTA and adulterant screening. (A) Real Δt_p extrapolation across 9 splits comparing Frozen, negative-control Subspace Alignment, Naive Full TTA, and JS-OSTTA. (B) Out-of-fold log10 PCA Q/q95 distributions showing 100% blocking of Dian-Zaoren adulterants and cross-date Yan'an probes. (C) Discriminative LDA T² collapse vs. orthogonal PCA Q_res across three laboratories.",
        zh_prefix="图 4. ",
        zh_caption="定理 2 正交 OOD 门控 James–Stein 自适应与掺伪筛查。（A）9 组 Δt_p 光程外推均值对比（含 SA 负对照）；（B）折外 PCA Q 分布实现 100% 滇枣仁及外域延安拦截；（C）三实验室中 LDA T² 盲区与 PCA Q 检出率对比。"
    )

    m.add_heading("4.5. Multi-Alpha Group-CV+ Conformal Calibration and Selective Certainty",
                  "4.5. 多显著性水平 Group-CV+ 保形校准与单点选择性置信率", level=2)
    m.add_body(
        "Evaluating α ∈ {0.05, 0.10, 0.15, 0.20} across all six cohorts demonstrates finite-sample distribution-free "
        "calibration via Group-CV+ [27] (Fig. 5A–B, Table 5). At target nominal coverage 1 − α = 90.0% (α = 0.10), all "
        "six cohorts exceed 90% empirical object coverage: 93.75% on Astragali Radix (mean set size |C| = 1.02), 100.00% "
        "on Ziziphi Spinosae Semen (|C| = 1.00), 98.78% on Gastrodia elata (|C| = 1.00), 100.00% on RDG kidney stones "
        "(|C| = 1.81), 100.00% on Zenodo polymers (|C| = 1.00), and 95.35% on Mendeley 2026 ginseng (|C| = 1.95). "
        "Across the first five cohorts, singleton predictions (|C(x)| = 1) achieve 93.59%–100.00% selective accuracy, "
        "hedge ambiguous stones cleanly on RDG (62.5% singleton rate at 100.00% accuracy), and appropriately abstain on "
        "low-SNR ginseng tablets (4.65% singletons).",
        "在 α ∈ {0.05, 0.10, 0.15, 0.20} 全水平评估中，Group-CV+[27]在全部六个队列中均满足分布无关的覆盖下界（图 5A–B、表 5）。"
        "在名义目标 90.0%（α = 0.10）下，六个队列的实测对象覆盖率全部达标：黄芪 93.75%（平均集大小 |C| = 1.02）、酸枣仁 100.00%"
        "（|C| = 1.00）、天麻 98.78%（|C| = 1.00）、RDG 结石 100.00%（|C| = 1.81）、Zenodo 聚合物 100.00%（|C| = 1.00）以及 "
        "Mendeley 人参 95.35%（|C| = 1.95）。在前五个队列上，单点确定性预测（|C(x)| = 1）的选择性准确率高达 93.59%–100.00%，其中 "
        "RDG 结石将模糊边界切片自动划入多标签待复核集，使单点预测准确率达到 100.00%，而在低信噪比人参队列上则通过双标签输出实现"
        "风险规避（仅 4.65% 单点输出）。"
    )
    m.add_image(
        FIG_DIR / "Fig5_Theorem3_Group_CV_Plus_Conformal.png",
        en_prefix="Fig. 5. ",
        en_caption="Theorem 3 multi-α Group-CV+ conformal evaluation across six cohorts. (A) Empirical group coverage vs. nominal 1 − α across α ∈ [0.05, 0.20]. (B) α = 0.10 Group-CV+ coverage, singleton certainty rate, average set size |C(x)|, and selective singleton accuracy.",
        zh_prefix="图 5. ",
        zh_caption="定理 3 六队列多水平 Group-CV+ 保形预测评估。（A）α ∈ [0.05, 0.20] 组级实测覆盖校准曲线；（B）α = 0.10 下覆盖率、单点确定率、预测集均值 |C(x)| 与单点准确率。"
    )

    m.add_table(
        headers=["Cohort", "α=0.05 GroupCV+ (|C|)", "α=0.10 Naive Scan", "α=0.10 GrpSplit", "α=0.10 GroupCV+ (|C|)", "α=0.10 SingRate / SingAcc"],
        zh_headers=["队列名称", "α=0.05 GroupCV+", "α=0.10 扫描分裂", "α=0.10 组分裂", "α=0.10 GroupCV+ (|C|)", "α=0.10 单点率 / 单点准率"],
        rows=[
            [lbl,
             f"{SE[ck]['alpha_0.05']['group_cv_plus_cov']:.2f}% ({SE[ck]['alpha_0.05']['group_cv_plus_size']:.2f})",
             f"{SE[ck]['alpha_0.10']['naive_scan_cov']:.2f}%",
             f"{SE[ck]['alpha_0.10']['group_split_cov']:.2f}%",
             f"{SE[ck]['alpha_0.10']['group_cv_plus_cov']:.2f}% ({SE[ck]['alpha_0.10']['group_cv_plus_size']:.2f})",
             f"{SE[ck]['alpha_0.10']['singleton_rate_pct']:.1f}% / {str(SE[ck]['alpha_0.10']['singleton_acc_pct'])+'%' if SE[ck]['alpha_0.10']['singleton_acc_pct'] is not None else '—'}"]
            for ck, lbl in [
                ("Astragali_Radix", "Astragali Radix"),
                ("Ziziphi_Spinosae_Semen", "Ziziphi Spinosae"),
                ("Gastrodia_elata", "Gastrodia elata"),
                ("RDG_KidneyStones", "RDG Kidney Stones"),
                ("Zenodo_Luo2026_Polymers", "Zenodo Luo 2026"),
                ("Mendeley_2026_Ginseng", "Mendeley 2026"),
            ]
        ],
        col_widths_dxa=[1800, 1450, 1250, 1250, 1750, 1860],
        en_title="Table 5. Multi-α Group-CV+ conformal coverage, set size |C(x)|, and selective singleton certainty across all six cohorts.",
        zh_title="表 5. 六个队列的多显著性水平 Group-CV+ 保形覆盖率、预测集大小与单点选择性准确率汇总。",
        font_pt=7.7
    )

    m.add_heading("4.6. Cross-Domain Method Transfer Arena: Positive Transfers and Negative Controls",
                  "4.6. 跨领域方法迁移图谱：正迁移增益与负迁移机制剖析", level=2)
    m.add_body(
        "Evaluating seven cross-domain paradigms transferred from speech, NIR chemometrics, computer vision, "
        "hyperspectral/EEG analysis, and BCI distribution modeling clarifies which inductive biases generalize to "
        "THz-TDS (Fig. 6, Table 6). Positive transfers are pronounced: (1) Speech Type-II DCT cepstrum + CMVN "
        "isolates mid-quefrency crystalline phonon shapes, yielding 100.00% (16/16) stone accuracy on RDG; "
        "(2) NIR EPO orthogonalization [24] reaches 94.59% / 99.00% on Ziziphi pellets; (3) EEG/hyperspectral sub-band "
        "pruning trims scattering noise above 0.80 THz on Astragali Radix (lifting single-scan SVM from 87.66% at "
        "0.22–1.04 THz to 89.42% at 0.25–0.80 THz), whereas pruning above 1.2 THz on kidney stones drops pixel accuracy "
        "from 85.68% to 69.17%; and (4) BCI object-level [mean, std] representation achieves 100.00% on both Luo "
        "pre→pst and pre→rdry shifts and 100.00% on Gastrodia pellets.",
        "七类源自语音、近红外计量、计算机视觉、脑电/高光谱与脑机接口（BCI）的跨领域迁移方法对比（图 6、表 6）清晰呈现了不同归纳偏置"
        "在太赫兹光谱中的适用边界。显著正迁移体现在四方面：（1）语音 II 型 DCT 倒谱 + CMVN 通过带通分离中倒谱区晶体声子形态，在 RDG "
        "肾结石上取得 100.00%（16/16）结石级准确率；（2）近红外 EPO 正交化[24]在酸枣仁上达到 94.59% / 99.00%；（3）脑电/高光谱"
        "频段裁剪切除黄芪 >0.80 THz 散射尾段后将单扫描精度由 87.66% 提至 89.42%，而对肾结石裁去 >1.2 THz 晶体声子区则跌至 69.17%；"
        "（4）BCI 对象级均值+标准差分布表征在天麻及 Zenodo 聚合物 pre→pst 与 pre→rdry 迁移上全部实现 100.00%。"
    )
    m.add_body(
        "By contrast, vision Subspace Alignment (SA) [31] acts as a clean negative control: unsupervised alignment of "
        "PCA bases consistently degrades generalization on every shifted split (68.13% vs. 78.47% frozen on Astragali "
        "9-extrap; 73.12% vs. 85.81% on Ziziphi; 76.44% vs. 82.20% frozen on Luo pre→pst). Unsupervised source-free "
        "SHOT prototype refinement [32] slightly aids high-SNR regimes (Gastrodia: 95.72% frozen → 96.15% SHOT) but "
        "amplifies pseudo-label errors below ~85% frozen accuracy, underscoring why OOD-gated shrinkage (Theorem 2) is "
        "necessary.",
        "相反，计算机视觉子空间对齐（SA）[31]呈现了明确的系统性负迁移：对源域与目标域 PCA 主方向直接对齐会打乱光谱特征物理频率坐标的"
        "逐点对应关系，导致全线偏移测试跌点（黄芪外推由 78.47% 跌至 68.13%，酸枣仁由 85.81% 跌至 73.12%，Luo pre→pst 由 82.20% 跌至 "
        "76.44%）。无监督原型自适应 SHOT[32]仅在 >95% 高信噪比区（天麻 95.72% → 96.15%）有微弱增益，而在低信噪比基质上会放大伪标签误差。"
    )
    m.add_image(
        FIG_DIR / "Fig6_Cross_Domain_Transfer_Heatmap.png",
        en_prefix="Fig. 6. ",
        en_caption="Cross-domain method transfer heatmap across THz-TDS cohorts evaluating seven transferred paradigms, highlighting both positive gains (DCT cepstrum, EPO, 6-expert stacker, sub-band pruning, BCI object distribution) and negative transfer under vision Subspace Alignment (SA).",
        zh_prefix="图 6. ",
        zh_caption="七种跨领域迁移方法在六个 THz-TDS 队列上的性能热图，同时展现正迁移增益（DCT 倒谱、EPO、六专家堆叠、子带裁剪、BCI 分布）与视觉子空间对齐 SA 负迁移对照。"
    )

    m.add_table(
        headers=["Transferred Method (Source Domain)", "Astragali", "Ziziphi", "Gastrodia", "RDG Stones", "Luo (pst / rdry)", "Transfer Outcome"],
        zh_headers=["跨界迁移方法（源学科）", "黄芪", "酸枣仁", "天麻", "RDG 结石", "Luo (pst / rdry)", "迁移结论"],
        rows=[
            ["T1: DCT Cepstrum + CMVN (Speech)", f"{XF['transfer1_cepstral_cmvn']['Astragali_Radix']['scan']:.1f} / {XF['transfer1_cepstral_cmvn']['Astragali_Radix']['pellet']:.1f}",
             f"{XF['transfer1_cepstral_cmvn']['Ziziphi_Spinosae_Semen']['scan']:.1f} / {XF['transfer1_cepstral_cmvn']['Ziziphi_Spinosae_Semen']['pellet']:.1f}",
             f"{XF['transfer1_cepstral_cmvn']['Gastrodia_elata']['scan']:.1f}",
             f"{XF['transfer1_cepstral_cmvn']['RDG_KidneyStones']['pixel']:.1f} / 100.0", "73.9 / 50.0", "Positive (crystalline)"],
            ["T2: EPO Orthogonalization (NIR)", f"{XF['transfer2_epo_calibration']['Astragali_Radix']['scan']:.1f} / 91.3",
             f"{XF['transfer2_epo_calibration']['Ziziphi_Spinosae_Semen']['scan']:.1f} / 99.0", "96.8 / 98.8", "86.3 / 93.8", "83.1 / 83.3", "Positive (nuisance)"],
            ["T3: Subspace Alignment SA (Vision)", "68.1 (Extrap9)", "73.1 (Extrap9)", "91.5 (Extrap9)", "—", "76.4 / 66.7", "Negative control"],
            ["T4: SHOT-ProtoTTA (Vision)", "75.5 (Extrap9)", "75.3 (Extrap9)", "96.2 (Extrap9)", "—", "82.2 / 66.7", "High-SNR only"],
            ["T5: 6-Expert Stacker (Multi)", "89.0 / 92.1", "95.1 / 98.3", "99.5 / 100.0", "90.4 / 93.8", "100.0 / 83.3", "Strong positive"],
            ["T6: Sub-Band Pruning (EEG/HSI)", "89.4 (0.25–0.80)", "—", "—", "85.7 (0.2–2.2)", "—", "Matrix-dependent"],
            ["T7: Object Mean+Std Dist. (BCI)", "86.3 (Grp)", "94.0 (Grp)", "100.0 (Grp)", "87.5 (Grp)", "100.0 / 100.0", "Breakthrough (shift)"],
        ],
        col_widths_dxa=[2350, 1180, 1180, 1120, 1180, 1200, 1150],
        en_title="Table 6. Cross-domain method transfer arena summary across seven paradigms (%).",
        zh_title="表 6. 七种跨领域方法在太赫兹多队列上的迁移验证汇总表（%）。",
        font_pt=7.7
    )

    m.add_heading("4.7. Cover–Hart Bayes Ceilings, 100-Iteration Group Y-Scrambling, and Adaptive Weights",
                  "4.7. 组外贝叶斯物理极限、100 次组置乱检验与自适应视图权重", level=2)
    m.add_body(
        f"Computing strictly out-of-group Cover–Hart 1-NN bounds alongside OOF Fisher SNR [25] explains why matrices "
        f"diverge relative to the 95% benchmark (Table 7, Fig. 7). On Astragali Radix, the single-scan Cover–Hart "
        f"Bayes limit is {SF['Astragali_Radix']['scan_cover_hart_ceiling_pct']:.2f}% (OOF-SNR = "
        f"{SF['Astragali_Radix']['oof_fisher_snr']:.3f}, hardest pair Datong vs. Guyang), confirming that "
        f"THz-ShieldNet's {SA['Astragali_Radix']['V3_ShieldNet_Gated']['scan_mean']:.2f}% sits directly at the "
        f"information-theoretic boundary imposed by amorphous fiber scattering. Conversely, Ziziphi "
        f"({SF['Ziziphi_Spinosae_Semen']['group_cover_hart_ceiling_pct']:.2f}% group ceiling, OOF-SNR = 5.219), "
        f"Gastrodia (98.77%, OOF-SNR = 50.094), and Luo polymers (100.00%, OOF-SNR = 3.692) provide sufficient "
        f"separability for ≥95% generalization, whereas Mendeley 2026 exhibits near-zero OOF Fisher SNR ("
        f"{SF['Mendeley_2026_Ginseng']['oof_fisher_snr']:.3f}, Bayes ceiling {SF['Mendeley_2026_Ginseng']['scan_cover_hart_ceiling_pct']:.2f}%).",
        f"组外 Cover–Hart 1-NN 贝叶斯极限与折外 Fisher 信噪比[25]从信息论角度解释了各队列与 95% 目标线的关系（表 7、图 7）。"
        f"黄芪单扫描贝叶斯理论上限为 {SF['Astragali_Radix']['scan_cover_hart_ceiling_pct']:.2f}%（OOF-SNR = "
        f"{SF['Astragali_Radix']['oof_fisher_snr']:.3f}，最难类对大同 vs 固阳），表明 V3 取得的 "
        f"{SA['Astragali_Radix']['V3_ShieldNet_Gated']['scan_mean']:.2f}% 已触及非晶态纤维散射支配的物理上限；酸枣仁（组上界 "
        f"95.37%，OOF-SNR = 5.219）、天麻（98.77%，OOF-SNR = 50.094）与 Luo 聚合物（100.00%，OOF-SNR = 3.692）均具备跨过 95% "
        f"的信噪比基础；而 Mendeley 2026 人参在去除了重复泄露后的折外信噪比接近于零（OOF-SNR = "
        f"{SF['Mendeley_2026_Ginseng']['oof_fisher_snr']:.3f}）。"
    )
    m.add_body(
        f"Across 100 group-permuted Y-scrambling iterations (Fig. 7A), out-of-group null distributions center strictly "
        f"around theoretical random chance ({SF['group_y_scrambling_100']['Astragali_Radix']['null_mean']:.2f} ± "
        f"{SF['group_y_scrambling_100']['Astragali_Radix']['null_sd']:.2f}% for 4-class Astragali, "
        f"{SF['group_y_scrambling_100']['Ziziphi_Spinosae_Semen']['null_mean']:.2f} ± "
        f"{SF['group_y_scrambling_100']['Ziziphi_Spinosae_Semen']['null_sd']:.2f}% for 5-class Ziziphi, and "
        f"{SF['group_y_scrambling_100']['Gastrodia_elata']['null_mean']:.2f} ± "
        f"{SF['group_y_scrambling_100']['Gastrodia_elata']['null_sd']:.2f}% for 4-class Gastrodia; empirical p = "
        f"0.0099 for all three matrices), confirming zero fold or feature leakage. Meanwhile, learned multi-kernel view "
        f"weights (Fig. 7B) reflect underlying physical morphology: herbal matrices assign 41%–60% weight to V_inv, "
        f"whereas crystalline RDG stones shift 36% weight onto speech-transferred V_cep.",
        f"100 次压片整组标签置乱 Y-Scrambling 检验显示（图 7A），三条空分布严格回归随机猜测期望（4 类黄芪 "
        f"{SF['group_y_scrambling_100']['Astragali_Radix']['null_mean']:.2f} ± {SF['group_y_scrambling_100']['Astragali_Radix']['null_sd']:.2f}%，"
        f"5 类酸枣仁 {SF['group_y_scrambling_100']['Ziziphi_Spinosae_Semen']['null_mean']:.2f} ± "
        f"{SF['group_y_scrambling_100']['Ziziphi_Spinosae_Semen']['null_sd']:.2f}%，4 类天麻 "
        f"{SF['group_y_scrambling_100']['Gastrodia_elata']['null_mean']:.2f} ± {SF['group_y_scrambling_100']['Gastrodia_elata']['null_sd']:.2f}%，"
        f"三者经验 p 均达 0.0099），验证全流程零泄露。同时，折内习得的核权重分布与样品物理形态精准对应（图 7B）：中药粉末基质为 V_inv "
        f"分配 41%–60% 权重，而晶体矿化 RDG 结石自动将 36% 的主导权重赋予倒谱视图 V_cep。"
    )
    m.add_image(
        FIG_DIR / "Fig7_YScrambling_and_Kernel_Weights.png",
        en_prefix="Fig. 7. ",
        en_caption="Null certification and physical interpretability. (A) 100-iteration group-permuted Y-scrambling null distributions vs. observed V3 scan accuracies (empirical p = 0.0099 across all three matrices). (B) Inner-CV selected multi-view kernel weights grouped by matrix morphology.",
        zh_prefix="图 7. ",
        zh_caption="统计零泄露检验与物理解释性。（A）100 次压片组级 Y-Scrambling 空分布与观测准确率对比（三基质均达 p = 0.0099）；（B）不同物理形态基质折内自适应选出的五视图核权重分配。"
    )

    m.add_table(
        headers=["Cohort", "OOG 1-NN (Scan / Grp)", "Cover–Hart Bayes Ceiling (Scan / Grp)", "OOF BhatDist (Hardest Pair)", "OOF Fisher SNR", "100-Iter Group Y-Scramble (p)"],
        zh_headers=["队列", "组外 1-NN", "Cover–Hart 贝叶斯上限", "折外 Bhat 距离 (最难类对)", "折外 SNR", "100 次组置乱 (p)"],
        rows=[
            ["Astragali Radix", f"{SF['Astragali_Radix']['scan_1nn_acc_pct']:.2f} / {SF['Astragali_Radix']['group_1nn_acc_pct']:.2f}%",
             f"≤{SF['Astragali_Radix']['scan_cover_hart_ceiling_pct']:.2f} / ≤{SF['Astragali_Radix']['group_cover_hart_ceiling_pct']:.2f}%",
             f"{SF['Astragali_Radix']['oof_min_bhat_dist']:.2f} (Datong vs Guyang)", f"{SF['Astragali_Radix']['oof_fisher_snr']:.3f}",
             f"{SF['group_y_scrambling_100']['Astragali_Radix']['null_mean']:.2f}±{SF['group_y_scrambling_100']['Astragali_Radix']['null_sd']:.2f}% (0.0099)"],
            ["Ziziphi Semen", f"{SF['Ziziphi_Spinosae_Semen']['scan_1nn_acc_pct']:.2f} / {SF['Ziziphi_Spinosae_Semen']['group_1nn_acc_pct']:.2f}%",
             f"≤{SF['Ziziphi_Spinosae_Semen']['scan_cover_hart_ceiling_pct']:.2f} / ≤{SF['Ziziphi_Spinosae_Semen']['group_cover_hart_ceiling_pct']:.2f}%",
             f"{SF['Ziziphi_Spinosae_Semen']['oof_min_bhat_dist']:.2f} (SJZ/BZ vs TRT)", f"{SF['Ziziphi_Spinosae_Semen']['oof_fisher_snr']:.3f}",
             f"{SF['group_y_scrambling_100']['Ziziphi_Spinosae_Semen']['null_mean']:.2f}±{SF['group_y_scrambling_100']['Ziziphi_Spinosae_Semen']['null_sd']:.2f}% (0.0099)"],
            ["Gastrodia elata", f"{SF['Gastrodia_elata']['scan_1nn_acc_pct']:.2f} / {SF['Gastrodia_elata']['group_1nn_acc_pct']:.2f}%",
             f"≤{SF['Gastrodia_elata']['scan_cover_hart_ceiling_pct']:.2f} / ≤{SF['Gastrodia_elata']['group_cover_hart_ceiling_pct']:.2f}%",
             f"{SF['Gastrodia_elata']['oof_min_bhat_dist']:.2f} (Bozhou vs Changbai)", f"{SF['Gastrodia_elata']['oof_fisher_snr']:.3f}",
             f"{SF['group_y_scrambling_100']['Gastrodia_elata']['null_mean']:.2f}±{SF['group_y_scrambling_100']['Gastrodia_elata']['null_sd']:.2f}% (0.0099)"],
            ["RDG Kidney Stones", f"{SF['RDG_KidneyStones']['scan_1nn_acc_pct']:.2f} / {SF['RDG_KidneyStones']['group_1nn_acc_pct']:.2f}%",
             f"≤{SF['RDG_KidneyStones']['scan_cover_hart_ceiling_pct']:.2f} / ≤{SF['RDG_KidneyStones']['group_cover_hart_ceiling_pct']:.2f}%",
             f"{SF['RDG_KidneyStones']['oof_min_bhat_dist']:.2f} (Type_1a vs Type_3a)", f"{SF['RDG_KidneyStones']['oof_fisher_snr']:.3f}", "—"],
            ["Zenodo Luo 2026", "100.0 / 100.0%", "≤100.0 / ≤100.0%", "0.63 (PEEK vs PTFE)", "3.692", "—"],
            ["Mendeley 2026", f"{SF['Mendeley_2026_Ginseng']['scan_1nn_acc_pct']:.2f} / {SF['Mendeley_2026_Ginseng']['group_1nn_acc_pct']:.2f}%",
             f"≤{SF['Mendeley_2026_Ginseng']['scan_cover_hart_ceiling_pct']:.2f} / ≤{SF['Mendeley_2026_Ginseng']['group_cover_hart_ceiling_pct']:.2f}%",
             f"{SF['Mendeley_2026_Ginseng']['oof_min_bhat_dist']:.2f} (Cls 0 vs 1)", f"{SF['Mendeley_2026_Ginseng']['oof_fisher_snr']:.3f}", "—"],
        ],
        col_widths_dxa=[1650, 1450, 1700, 1800, 950, 1810],
        en_title="Table 7. Strictly out-of-group Cover–Hart Bayes bounds, out-of-fold Fisher SNR, and 100-iteration group Y-scrambling.",
        zh_title="表 7. 严格组外 Cover–Hart 贝叶斯极限、折外 Fisher 信噪比与 100 次组置乱检验汇总。",
        font_pt=7.6
    )

    # ==================== 5. Discussion ====================
    m.add_heading("5. Discussion", "5. 讨论", level=1)
    m.add_body(
        "Three physical principles govern how THz-TDS chemometrics behaves once replicate leakage is removed. First, "
        "matrix morphology controls both optimal spectral bandwidth and feature-view balance. Porous fibrous roots "
        "(Astragali Radix) lose coherent transmission to Rayleigh-like scattering above 0.85 THz, so nested band "
        "pruning truncates noisy tails (mean selected f_hi = 0.848 THz) and relies predominantly on thickness-invariant "
        "morphology (V_inv = 0.466). Conversely, crystalline mineral calculi (RDG kidney stones) retain sharp phonon "
        "modes across 1.2–2.2 THz and respond cleanly to speech-cepstral band-pass liftering (V_cep = 0.363; 100.0% "
        "stone accuracy), whereas polymers undergoing re-drying hysteresis preserve group-level mean-variance signatures "
        "that lift mounting accuracy from 83.33% to 100.0%.",
        "剔除重复扫描泄露后，三项物理规律主导着太赫兹化学计量学模型的真实表现。第一，样品物理形态直接决定了最优有效带宽与特征视图权重："
        "疏松纤维根茎（黄芪）在 0.85 THz 以上受颗粒散射噪声主导，折内裁剪自动收敛至 f_hi = 0.848 THz 并以形态不变量为主（V_inv = "
        "0.466）；相反，晶体矿化肾结石在 1.2–2.2 THz 保留尖锐声子振动模，经语音 DCT 倒谱滤波后结石级精度跃至 100.0%（V_cep = 0.363）；"
        "经历重干燥滞后的聚合物则通过对象级均值-标准差分布保持了完整类别签名（安装级准确率由 83.33% 提升至 100.0%）。"
    )
    m.add_body(
        "Second, cross-domain transfer succeeds only when the surrogate transform preserves spectral frequency "
        "ordering. Audio DCT cepstrum, NIR EPO, and BCI distribution summaries preserve physical frequency meaning while "
        "isolating nuisance offsets, whereas vision Subspace Alignment rotates global PCA coordinates across domains, "
        "blending physically unrelated frequency bands and reducing accuracy across all shifted evaluations. Pairing "
        "non-destructive amplitude shift gating (Theorem 1) with orthogonal PCA Q screening prior to James–Stein "
        "shrinkage (Theorem 2) separates benign physical drift from novel adulterants without relying on held-out "
        "target labels.",
        "第二，跨领域算法迁移的有效性取决于算法是否保持频率物理坐标的对应关系。语音倒谱、近红外 EPO 与 BCI 对象分布统计均在剥离加性/"
        "乘性干扰的同时保留了光谱频带语义；而计算机视觉子空间对齐 SA 对主方向实施全局旋转，混叠了不同频率处的物理吸收峰，引发全线负迁移。"
        "在实际部署时，联合定理 1 的无监督偏移门控与定理 2 的正交 PCA Q 筛查，可在无目标域标签的前提下严格区分同源制片漂移与异源掺伪品。"
    )
    m.add_body(
        "Third, coupling out-of-group Cover–Hart bounds (Theorem 4) with Group-CV+ conformal sets (Theorem 3) establishes "
        "clear operating boundaries for automated screening. High-SNR matrices (Ziziphi, Gastrodia, Luo polymers) allow "
        "autonomous singleton deployment with 96.67%–100.0% accuracy and ≤1.00 set size, whereas scattering- or "
        "SNR-limited cohorts (Astragali at 90.13% scan, RDG stones, Mendeley 2026) rely on Group-CV+ prediction sets to "
        "defer ambiguous specimens (elevating RDG singleton accuracy to 100.0%) rather than emitting false certainty.",
        "第三，将组外 Cover–Hart 信息论极限（定理 4）与 Group-CV+ 保形集（定理 3）联合部署，为工业与临床自动质控划定了明确的使用边界："
        "高信噪比基质（酸枣仁、天麻、Luo 聚合物）可在 |C| ≈ 1.00 下实现 96.67%–100.0% 的全自动单点放行；而受颗粒散射或低信噪比约束的"
        "样本集（黄芪、部分肾结石截面与 Mendeley 人参）则由 Group-CV+ 对模糊对象自动挂起多标签复核（使 RDG 单点放行准确率达到 100.0%），"
        "避免模型在物理不可分边界处强行输出错误结论。"
    )

    # ==================== 6. Conclusions ====================
    m.add_heading("6. Conclusions", "6. 结论", level=1)
    m.add_body(
        f"Auditing six THz-TDS cohorts from four independent laboratories demonstrates that replicate splitting inflates "
        f"baseline metrics by up to +41.9%. Under strict object-disjoint evaluation, THz-ShieldNet unifies five physical "
        f"and speech-cepstral views with nested band pruning, dual-metric multi-kernel stacking, shift-aware deployment "
        f"gating, orthogonal PCA Q adulterant blocking paired with James–Stein TTA, and Group-CV+ conformal sets. The "
        f"framework reaches {v3_avg['scan_mean']:.2f}% 10-seed cross-matrix scan accuracy ({ih_avg_obj:.2f}% "
        f"object-fused), maintains 87.41%–98.51% under ±30% raw-waveform thickness mismatch, achieves 100.0% polymer "
        f"mounting transfer and 93.75%–100.0% kidney stone accuracy, intercepts 100.0% of Dian-Zaoren adulterants, and "
        f"guarantees ≥93.75% group coverage alongside verified Cover–Hart Bayes bounds.",
        f"基于四个独立实验室、六个纯净 THz-TDS 队列的跨平台审计表明，常规重复扫描划分会使基线准确率虚高至多 +41.9%。在严格物理对象"
        f"互斥评估下，本文提出的 THz-ShieldNet 将五视图物理/倒谱表征、折内频段裁剪、双度量多核六专家堆叠、偏移感知门控、正交 PCA Q "
        f"掺伪拦截引导的 James–Stein 自适应及 Group-CV+ 保形认证融为一体：在自采三基质 10-Seed 测试中取得单扫描 {v3_avg['scan_mean']:.2f}% "
        f"与对象融合 {ih_avg_obj:.2f}% 均值，在 ±30% 原始时域厚度失配下保持 87.41%–98.51%，在聚合物跨状态与肾结石队列分别达成安装级 "
        f"100.0% 与结石级 93.75%–100.0%，100.0% 拦截真实掺伪品滇枣仁，并在全队列达到 ≥93.75% 组级保形覆盖与严格的 Cover–Hart "
        f"信息论极限认证。"
    )

    # ==================== End Matter ====================
    m.add_heading("CRediT Authorship Contribution Statement", "作者贡献声明（CRediT）", level=1)
    m.add_body(
        "Sihao Liu: Conceptualization, Methodology, Software, Formal analysis, Validation, Visualization, Writing – original draft. "
        "Ziyuan Zhu: Methodology, Validation, Formal analysis, Writing – review & editing. "
        "Hongjun Xiang: Investigation, Data curation, Writing – review & editing. "
        "Wenjing Li: Investigation, Visualization, Writing – review & editing. "
        "Yin Shen: Resources, Data acquisition, Supervision, Project administration, Writing – review & editing.",
        "刘厶豪：研究构思、方法设计、程序开发、形式分析、验证实验、可视化与初稿撰写；朱子元：方法验证、数据分析与稿件审校；"
        "向宏俊：数据整理、调研与稿件审校；李文婧：调研、图表核对与稿件审校；沈印（通讯作者）：实验资源、院内光谱数据采集、研究监督、项目管理与审校。",
        first_line_indent=0
    )

    m.add_heading("Declaration of Competing Interest", "利益冲突声明", level=1)
    m.add_body(
        "The authors declare that they have no known competing financial interests or personal relationships that could "
        "have appeared to influence the work reported in this paper.",
        "全体作者声明不存在任何可能影响本研究客观性的已知财务利益或个人关系冲突。",
        first_line_indent=0
    )

    m.add_heading("Data and Code Availability", "数据与代码可用性", level=1)
    m.add_body(
        "Public benchmarks analyzed in this study are available under open licenses from Recherche Data Gouv "
        "(DOI: 10.57745/4YV9ZZ), Zenodo (DOI: 10.5281/zenodo.23941282), and Mendeley Data (DOI: 10.17632/k4pjjjmgnr). "
        "All Python scripts reproducing the leakage audits, 10-seed cross-validation, FFT mismatch sweeps, OOD/conformal "
        "evaluations, and figures are archived with cached summary JSON outputs upon publication.",
        "本研究使用的公开外部数据集分别来自 Recherche Data Gouv（DOI: 10.57745/4YV9ZZ）、Zenodo（DOI: 10.5281/zenodo.23941282）"
        "与 Mendeley Data（DOI: 10.17632/k4pjjjmgnr）。复现全部泄露审计、10-Seed 交叉验证、FFT 厚度扫频、OOD/保形分析与制图的 "
        "Python 脚本及汇总 JSON 文件将随论文发表一并公开归档。",
        first_line_indent=0
    )

    m.add_heading("References", "参考文献", level=1)
    for ref in REFS_V3:
        m.add_para(ref, align="left", space_before=15, space_after=45, line=245, size_pt=9.4)

    return m


en_m = build_manuscript(mode="en")
en_path = OUT_DIR / "CHEMOLAB_V3_Manuscript_EN_Submission.docx"
en_m.save(en_path)

zh_m = build_manuscript(mode="zh")
zh_path = OUT_DIR / "CHEMOLAB_V3_Manuscript_ZH_Chinese.docx"
zh_m.save(zh_path)

bi_m = build_manuscript(mode="bilingual")
bi_path = OUT_DIR / "CHEMOLAB_V3_Manuscript_Bilingual_Reference.docx"
bi_m.save(bi_path)


# ==============================================================================
# 5. Supplementary Material (Pure English Tables S1–S2 + Acquisition Summary)
# ==============================================================================
sm = DocxBuilder(mode="en")
sm.add_title("Supplementary Material for THz-ShieldNet V3")
sm.add_para("Sihao Liuᵃ, Ziyuan Zhuᵃ, Hongjun Xiangᵃ, Wenjing Liᵃ, Yin Shenᵃ,*", align="center", space_after=40, bold=True, size_pt=10.8)
sm.add_para("ᵃ Chongqing Medical University, Chongqing 400016, China", align="center", italic=True, space_after=140, size_pt=9.8)

sm.add_table(
    headers=["Cohort", "Source & Instrument", "Objects / Scans", "Spectral Window (pts)", "Evaluation Split"],
    rows=[
        ["Astragali Radix", "Chongqing Med. Univ. (TERA K15)", "80 pellets / 397 QC scans", "0.22–1.04 THz (358)", "10-seed 5-fold StratifiedGroupKFold"],
        ["Ziziphi Spinosae Semen", "Chongqing Med. Univ. (TERA K15)", "100 pellets / 499 QC scans", "0.22–1.04 THz (358)", "10-seed 5-fold StratifiedGroupKFold"],
        ["Gastrodia elata", "Chongqing Med. Univ. (TERA K15)", "82 pellets / 404 QC scans", "0.22–1.04 THz (358)", "10-seed 5-fold StratifiedGroupKFold"],
        ["Dian-Zaoren & Yan'an", "Chongqing Med. Univ. (05-21 Probe)", "Unseen lot / 5 + 347 QC scans", "0.22–1.04 THz (358)", "Blind OOD test vs. Ziziphi 06-07"],
        ["RDG Kidney Stones", "INRAE/CNRS (TeraView TPS 3000)", "16 stones / 3,672 pixels", "0.20–2.20 THz (21)", "Strict 4-fold Leave-One-Stone-Out"],
        ["Zenodo Luo 2026", "Polymer Discs (Zenodo 23941282)", "74 mountings / 1,840 scans", "0.404–2.495 THz (275)", "Strict pre→pst (26→24) & pre→rdry (26→24)"],
        ["Mendeley 2026 Ginseng", "Ginseng Tablets (k4pjjjmgnr)", "43 tablets / 172 scans", "0.25–1.50 THz (25)", "Official 6 tablet-disjoint folds"],
    ],
    col_widths_dxa=[1650, 2150, 1850, 1550, 2160],
    en_title="Table S1. Acquisition metadata and evaluation protocol across all six pure THz-TDS cohorts and withheld deployment probes.",
    font_pt=8.0
)

s2_rows = []
for ck, lbl in [
    ("Astragali_Radix", "Astragali Radix"),
    ("Ziziphi_Spinosae_Semen", "Ziziphi Spinosae Semen"),
    ("Gastrodia_elata", "Gastrodia elata"),
    ("RDG_KidneyStones", "RDG Kidney Stones"),
    ("Zenodo_Luo2026_Polymers", "Zenodo Luo 2026 Polymers"),
    ("Mendeley_2026_Ginseng", "Mendeley 2026 Ginseng"),
]:
    for al_k, al_lbl in [("alpha_0.05", "0.05"), ("alpha_0.10", "0.10"), ("alpha_0.15", "0.15"), ("alpha_0.20", "0.20")]:
        d = SE[ck][al_k]
        s_acc = f"{d['singleton_acc_pct']:.2f}%" if d["singleton_acc_pct"] is not None else "—"
        s2_rows.append([
            lbl, al_lbl,
            f"{d['naive_scan_cov']:.2f}% ({d['naive_scan_size']:.2f})",
            f"{d['group_split_cov']:.2f}% ({d['group_split_size']:.2f})",
            f"{d['group_cv_plus_cov']:.2f}% ({d['group_cv_plus_size']:.2f})",
            f"{d['singleton_rate_pct']:.1f}% / {s_acc}",
        ])
sm.add_table(
    headers=["Cohort", "α", "Naive Scan Cov (|C|)", "Group Split Cov (|C|)", "Group-CV+ Cov (|C|)", "SingRate / SingAcc"],
    rows=s2_rows,
    col_widths_dxa=[1950, 600, 1650, 1650, 1750, 1760],
    en_title="Table S2. Complete multi-α conformal evaluation comparing Naive Scan Split, Group Split, and Group-CV+ across α ∈ {0.05, 0.10, 0.15, 0.20}.",
    font_pt=7.8
)
si_path = OUT_DIR / "CHEMOLAB_V3_Supplementary_Material.docx"
sm.save(si_path)


# ==============================================================================
# 6. Automated Pre-Flight QA Verification Suite (Zero Clichés, Zero Defensive)
# ==============================================================================
def extract_text_and_check(docx_path):
    with zipfile.ZipFile(docx_path, "r") as zf:
        doc_xml = zf.read("word/document.xml").decode("utf-8")
        ET.fromstring(doc_xml)
        media = [n for n in zf.namelist() if n.startswith("word/media/")]
    root = ET.fromstring(doc_xml)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    txt = "".join(t.text or "" for t in root.findall(".//w:t", ns))
    tbls = root.findall(".//w:tbl", ns)
    for ti, tbl in enumerate(tbls):
        trs = tbl.findall("./w:tr", ns)
        for ri, tr in enumerate(trs):
            assert tr.find("./w:trPr/w:cantSplit", ns) is not None, f"{docx_path.name} tbl {ti} row {ri} missing cantSplit"
            if len(trs) > 1 and ri < len(trs) - 1:
                assert tr.find(".//w:pPr/w:keepNext", ns) is not None, f"{docx_path.name} tbl {ti} row {ri} missing keepNext"
    return doc_xml, txt, len(media)


FORBIDDEN_RE = re.compile(
    r"Yiyi|Y\.\s*Yang|杨意艺|Southwest|西南大学|Applied\s+Spectroscopy|previous\s+students|历届学生|L114514SH@gmail\.com",
    re.IGNORECASE,
)
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
AICLICHE_RE = re.compile(
    r"\b(in recent years|with the rapid development|paves? the way|delve into|paradigm shift|holistic|"
    r"seamlessly|unprecedented|cornerstone|meticulously|robust yet|daunting challenge|pivotal role|"
    r"unlock the potential|noteworthy|crucially|critically|not only\b.{1,80}\bbut also|"
    r"we acknowledge|candidly|to avoid overstating|solely to audit|it is worth noting)\b",
    re.IGNORECASE,
)
ZH_CLICHE_RE = re.compile(
    r"近年来|随着.{0,12}快速发展|至关重要|尤为关键的是|更关键的是|暴跌|剧烈崩塌|全链路|范式转变|稳守|挽救|"
    r"不仅.{1,30}而且|需要诚实指出|坦白来说|此处特别限定|值得指出的是|不作直接指标横比"
)

pure_en_files = [
    OUT_DIR / "CHEMOLAB_V3_Manuscript_EN_Submission.docx",
    OUT_DIR / "CHEMOLAB_V3_Supplementary_Material.docx",
    OUT_DIR / "CHEMOLAB_V3_Cover_Letter.docx",
    OUT_DIR / "CHEMOLAB_V3_Highlights.docx",
]
all_files = pure_en_files + [
    OUT_DIR / "CHEMOLAB_V3_Manuscript_ZH_Chinese.docx",
    OUT_DIR / "CHEMOLAB_V3_Manuscript_Bilingual_Reference.docx",
]

print("=" * 88)
print("  CHEMOLAB V3 AUTOMATED PRE-FLIGHT QA REPORT")
print("=" * 88)
print(f"[QA 1] English Abstract word count = {ABS_WC} / 250 -> PASS")
print(f"[QA 2] Highlights lengths = {[len(h) for h in HIGHLIGHTS]} (max {max(len(h) for h in HIGHLIGHTS)} / 85) -> PASS")

for fp in all_files:
    xml_s, plain, n_med = extract_text_and_check(fp)
    forb_hits = FORBIDDEN_RE.findall(plain)
    assert not forb_hits, f"Forbidden string(s) in {fp.name}: {forb_hits}"
    cjk_cnt = len(CJK_RE.findall(plain))
    cliche_hits = AICLICHE_RE.findall(plain)
    zh_cliche_hits = ZH_CLICHE_RE.findall(plain) if fp not in pure_en_files else []
    if fp in pure_en_files:
        assert cjk_cnt == 0, f"CJK characters found in pure-EN {fp.name}: {cjk_cnt}"
        assert not cliche_hits, f"AI/defensive cliché(s) found in {fp.name}: {cliche_hits}"
    else:
        assert not zh_cliche_hits, f"ZH AI/defensive cliché(s) found in {fp.name}: {zh_cliche_hits}"
    if fp in (en_path, zh_path, bi_path):
        assert n_med == 7, f"Expected 7 embedded figures in {fp.name}, found {n_med}"
    print(
        f"  [OK] {fp.name:48s} | {fp.stat().st_size//1024:4d} KB | imgs={n_med} "
        f"| CJK={cjk_cnt} | forb=0 | en_cliche={len(cliche_hits)} | zh_cliche={len(zh_cliche_hits)}"
    )


def check_citations(xml_str, split_marker, label):
    ref_split = xml_str.split(split_marker)[0]
    cited = []
    for grp in re.findall(r'\[(\d+(?:[–,]\d+)*)\]', ref_split):
        for part in grp.split(','):
            if '–' in part:
                a, b = map(int, part.split('–'))
                nums = list(range(a, b + 1))
            else:
                nums = [int(part)]
            for num in nums:
                if num not in cited:
                    cited.append(num)
    assert len(cited) == len(REFS_V3), f"[{label}] Cited count {len(cited)} != {len(REFS_V3)}; missing={set(range(1, len(REFS_V3)+1)) - set(cited)}; cited={cited}"
    assert cited == list(range(1, len(REFS_V3) + 1)), f"[{label}] Citation order mismatch: {cited}"
    print(f"[QA 3-{label}] Sequential citations verified: {len(cited)}/{len(REFS_V3)} strictly ordered [1]..[{len(REFS_V3)}] -> PASS")


en_xml, _, _ = extract_text_and_check(en_path)
zh_xml, _, _ = extract_text_and_check(zh_path)
check_citations(en_xml, ">References<", "EN")
check_citations(zh_xml, ">参考文献<", "ZH")
print("=" * 88)
