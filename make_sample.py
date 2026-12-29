"""Build a fictional 3-page quality document. Every name and value is invented."""
import io
import fitz
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas

W, H = letter


def header(c, title):
    c.setFont("Helvetica-Bold", 16)
    c.drawString(inch, H - inch, "Fernvale Bioprocess (fictional company)")
    c.setFont("Helvetica", 9)
    c.drawString(inch, H - inch - 14, "SAMPLE DOCUMENT - all names and values are made up")
    c.setFont("Helvetica-Bold", 13)
    c.drawString(inch, H - inch - 46, title)


def lines(c, rows, y):
    c.setFont("Helvetica", 11)
    for row in rows:
        c.drawString(inch, y, row)
        y -= 18
    return y


def table(c, rows, y):
    widths = [2.3 * inch, 2.7 * inch, 1.2 * inch]
    for i, row in enumerate(rows):
        x = 0.9 * inch
        c.setFont("Helvetica-Bold" if i == 0 else "Helvetica", 10)
        for text, w in zip(row, widths):
            c.rect(x, y - 7, w, 22)
            c.drawString(x + 5, y, text)
            x += w
        y -= 22
    return y


def stamp(c):
    c.saveState()
    c.translate(5.6 * inch, 2.2 * inch)
    c.rotate(24)
    c.setStrokeColorRGB(0.7, 0.1, 0.1)
    c.setFillColorRGB(0.7, 0.1, 0.1)
    c.rect(-70, -18, 140, 42)
    c.setFont("Helvetica-Bold", 14)
    c.drawCentredString(0, 4, "QA APPROVED")
    c.setFont("Helvetica", 9)
    c.drawCentredString(0, -10, "DEMO ONLY")
    c.restoreState()


def build(path):
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)

    header(c, "Storage Conditions Statement: TransferLine Assemblies")
    lines(c, [
        "This statement covers TransferLine single-use tubing assemblies.",
        "Recommended storage: 15 to 25 degrees C in the original sealed bag.",
        "Permitted operating range: 4 to 37 degrees C.",
        "Keep away from direct sunlight and sources of ozone.",
        "Shelf life: 24 months from the date of manufacture.",
        "Handling instructions are given in Section 4.2 of the user guide.",
    ], H - 2.0 * inch)
    c.showPage()

    header(c, "Certificate of Quality: MixPath Manifold")
    lines(c, ["Part number: FV-MP-200", "Lot number: L26-0417",
              "Quality system: ISO 9001 certified site"], H - 2.0 * inch)
    table(c, [("Test", "Specification", "Result"),
              ("Autoclave", "123 C for at least 20 min", "Pass"),
              ("Gamma irradiation", "27.0 to 45.0 kGy", "Pass"),
              ("Endotoxin", "Below 0.25 EU/mL", "Pass")], H - 3.2 * inch)
    stamp(c)
    c.showPage()

    header(c, "Certificate of Quality: MicroDose Kit")
    lines(c, ["Part number: FV-MD-050", "Lot number: L26-0522",
              "Quality system: ISO 9001 certified site"], H - 2.0 * inch)
    table(c, [("Test", "Specification", "Result"),
              ("Flow rate", "Per procedure FV-SOP-031", "Pass"),
              ("Pressure hold", "0.8 bar maximum for 3 min", "Pass"),
              ("Visual inspection", "No kinks or particles", "Pass"),
              ("Package integrity", "Seal intact", "Pass"),
              ("Gamma irradiation", "27.0 to 45.0 kGy", "Pass")], H - 3.2 * inch)
    stamp(c)
    c.showPage()
    c.save()
    with open(path, "wb") as f:
        f.write(buf.getvalue())


def rasterize(src, dst):
    """Flatten to page images so OCR has something to read, like a scan."""
    out = fitz.open()
    for page in fitz.open(src):
        pix = page.get_pixmap(dpi=200)
        new = out.new_page(width=page.rect.width, height=page.rect.height)
        new.insert_image(new.rect, stream=pix.tobytes("png"))
    out.save(dst, deflate=True)


if __name__ == "__main__":
    build("sample_document.pdf")
    rasterize("sample_document.pdf", "sample_document_scanned.pdf")
