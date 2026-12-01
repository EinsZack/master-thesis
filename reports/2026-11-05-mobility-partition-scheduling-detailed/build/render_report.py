from pathlib import Path
import pypdfium2 as pdfium
r=Path(__file__).resolve().parent.parent
p=pdfium.PdfDocument(str(r/'build/report.pdf'))
for i in range(len(p)): p[i].render(scale=1.5).to_pil().save(r/f'qa/report/page-{i+1:02d}.png')
print('rendered',len(p),'report pages')
