from pathlib import Path
import re
from fpdf import FPDF

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "VeriMedX_System_Guide.md"
TARGET = ROOT / "VeriMedX_System_Guide.pdf"
raw = SOURCE.read_text(encoding="utf-8")

def plain(s):
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = s.replace("**", "").replace("*", "")
    return s

class GuidePDF(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font("Arial", "B", 8)
            self.set_text_color(70, 95, 115)
            self.cell(0, 7, "VERIMED-X  /  SYSTEM GUIDE", new_x="LMARGIN", new_y="NEXT")
            self.set_draw_color(215, 225, 233)
            self.line(15, 15, 195, 15)
            self.ln(2)
    def footer(self):
        self.set_y(-13)
        self.set_draw_color(215, 225, 233)
        self.line(15, self.get_y(), 195, self.get_y())
        self.set_font("Arial", "", 8)
        self.set_text_color(80, 95, 110)
        self.cell(0, 8, f"VeriMed-X System Guide  |  Page {self.page_no()}", align="C")

    def chapter_body(self, text, h=4.8):
        self.set_x(self.l_margin)
        self.multi_cell(self.epw, h, text)

pdf=GuidePDF(format="A4")
pdf.set_margins(15, 18, 15)
pdf.add_page()
pdf.set_auto_page_break(auto=True, margin=19)
pdf.add_font("Arial", "", r"C:\Windows\Fonts\arial.ttf")
pdf.add_font("Arial", "B", r"C:\Windows\Fonts\arialbd.ttf")
pdf.add_font("Arial", "I", r"C:\Windows\Fonts\ariali.ttf")
pdf.set_title("VeriMed-X System Guide")
pdf.set_author("VeriMed-X project")

# Cover and contents page
pdf.ln(23)
pdf.set_font("Arial", "B", 23); pdf.set_text_color(18,54,90)
pdf.multi_cell(pdf.epw, 13, "VeriMed-X System Guide", align="C")
pdf.set_font("Arial", "", 11); pdf.set_text_color(75,95,115)
pdf.multi_cell(pdf.epw, 7, "End-to-end architecture, request flow, components, and storage", align="C")
pdf.ln(8); pdf.set_font("Arial", "", 9)
pdf.multi_cell(pdf.epw, 6, "Code reviewed: repository contents on 9 December 2026", align="C")
pdf.ln(17); pdf.set_font("Arial", "B", 16); pdf.set_text_color(18,54,90)
pdf.cell(0, 10, "Contents", new_x="LMARGIN", new_y="NEXT")
pdf.set_font("Arial", "", 11); pdf.set_text_color(23,93,132)
toc=["1. Overview","2. Architecture","3. End-to-end request flow","4. Component deep dives","5. Data and storage","6. Running it","7. Testing","8. Current status and known issues","9. Glossary and teammate FAQ","10. Appendix"]
for item in toc:
    pdf.cell(0, 8, item, new_x="LMARGIN", new_y="NEXT")
pdf.ln(6); pdf.set_font("Arial", "", 9); pdf.set_text_color(40,50,60)
pdf.multi_cell(pdf.epw, 5, "Each section begins with a plain-language summary, followed by technical detail. This is a code-oriented guide, not a clinical certification report.")
pdf.add_page()

lines=raw.splitlines(); i=0
while i<len(lines):
    line=lines[i]
    if not line.strip() or line.strip()=="---": i+=1; continue
    if line.startswith("# "):
        title=plain(line[2:]); i+=1
        if title=="VeriMed-X System Guide": continue
        pdf.ln(2); pdf.set_font("Arial","B",16); pdf.set_text_color(18,54,90)
        pdf.multi_cell(0,8,title); pdf.set_text_color(30,40,50); continue
    if line.startswith("## "):
        pdf.ln(2); pdf.set_font("Arial","B",15); pdf.set_text_color(18,54,90)
        pdf.multi_cell(0,8,plain(line[3:])); pdf.set_text_color(30,40,50); i+=1; continue
    if line.startswith("### "):
        pdf.ln(2); pdf.set_font("Arial","B",12); pdf.set_text_color(23,93,132)
        pdf.multi_cell(0,7,plain(line[4:])); pdf.set_text_color(30,40,50); i+=1; continue
    if line.startswith("#### "):
        pdf.ln(1); pdf.set_font("Arial","B",10); pdf.set_text_color(36,68,94)
        pdf.multi_cell(0,6,plain(line[5:])); pdf.set_text_color(30,40,50); i+=1; continue
    if line.startswith("```mermaid") or line.startswith("```"):
        i+=1; block=[]
        while i<len(lines) and not lines[i].startswith("```"):
            block.append(lines[i]); i+=1
        i+=1
        pdf.set_font("Courier","",7); pdf.set_fill_color(242,245,248); pdf.set_draw_color(210,220,230)
        pdf.chapter_body("\n".join(block),4.2)
        pdf.ln(2); continue
    if line.startswith("| "):
        rows=[]
        while i<len(lines) and lines[i].startswith("| "):
            vals=[plain(c.strip()) for c in lines[i].strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-{3,}:?",c) for c in vals): rows.append(vals)
            i+=1
        if rows:
            n=max(len(x) for x in rows); width=180/n
            for ri,row in enumerate(rows):
                row += [""]*(n-len(row))
                pdf.set_font("Arial","B" if ri==0 else "",7 if n<4 else 6.4)
                pdf.set_fill_color(220,234,243) if ri==0 else pdf.set_fill_color(247,249,251)
                y0=pdf.get_y(); x0=pdf.get_x(); maxh=5
                for j,val in enumerate(row):
                    x=x0+j*width; pdf.set_xy(x,y0)
                    h=pdf.multi_cell(width,3.6,val,border=1,fill=True,align="L",max_line_height=3.6)
                    maxh=max(maxh,h)
                pdf.set_xy(x0,y0+maxh)
                if pdf.get_y()>260: pdf.add_page()
            pdf.ln(2)
        continue
    if line.startswith("> "):
        pdf.set_font("Arial","I",8.5); pdf.set_fill_color(241,247,250)
        pdf.chapter_body(plain(line[2:]),5.2); pdf.ln(1); i+=1; continue
    if re.match(r"\d+\. ",line) or line.startswith("- "):
        pdf.set_font("Arial","",8.3)
        txt=plain(line)
        if line.startswith("- "): txt="•  "+plain(line[2:])
        pdf.chapter_body(txt); i+=1; continue
    para=[line.strip()]; i+=1
    while i<len(lines) and lines[i].strip() and not lines[i].startswith(("#","| ","```","> ","- ")) and not re.match(r"\d+\. ",lines[i]):
        para.append(lines[i].strip()); i+=1
    pdf.set_font("Arial","",8.3); pdf.set_text_color(35,45,55)
    pdf.chapter_body(plain(" ".join(para))); pdf.ln(1)

pdf.output(str(TARGET))
print(f"Created {TARGET} ({pdf.page_no()} pages)")
