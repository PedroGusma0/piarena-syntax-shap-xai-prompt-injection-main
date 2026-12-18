"""Markdown -> PDF dos relatórios de incidente (Chrome/Chromium headless).

Imports pesados/externos ficam dentro das funções: importar `piarena.xai.vom` continua barato.
Falha (sem navegador, sem `markdown`) não derruba o pipeline: `render_pdf` devolve None e diz o motivo em `warn`.
"""
import shutil
import subprocess
from pathlib import Path

CSS = """
@page { size: Letter; margin: 18mm 16mm; }
body { font-family: Arial, Helvetica, sans-serif; font-size: 10pt; line-height: 1.4; color: #000; }
h1 { font-size: 15pt; margin: 0 0 6px; } h2 { font-size: 12pt; margin: 16px 0 6px; }
table { border-collapse: collapse; width: 100%; margin: 8px 0; font-size: 9pt; }
th, td { border: 1px solid #000; padding: 3px 6px; text-align: left; vertical-align: top; }
th { background: #eee; }
code, pre { font-family: "DejaVu Sans Mono", monospace; font-size: 8.5pt; }
pre { border: 1px solid #000; padding: 6px; white-space: pre-wrap; word-wrap: break-word; background: #fafafa; }
blockquote { background: #fff3b0; border: 1px solid #000; margin: 10px 0; padding: 4px 12px; }
img { max-width: 100%; display: block; margin: 8px auto; }
pre, table, img, blockquote { page-break-inside: avoid; }
p, h2 { orphans: 3; widows: 3; } p:has(+ table), p:has(+ pre), p:has(+ img) { page-break-after: avoid; }
"""
CHROME_NAMES = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome")


def find_chrome():
    return next((p for p in map(shutil.which, CHROME_NAMES) if p), None)


def render_pdf(md_path, pdf_path=None, warn=print, timeout=120):
    """Converte `md_path` em PDF (default: mesmo nome, .pdf). Devolve o caminho do PDF ou None (e avisa por `warn`)."""
    md_path = Path(md_path)
    pdf_path = Path(pdf_path) if pdf_path else md_path.with_suffix(".pdf")
    try:
        import markdown
    except ImportError:
        warn("PDF não gerado: instale o pacote `markdown` (pip install markdown)")
        return None
    chrome = find_chrome()
    if not chrome:
        warn("PDF não gerado: Chrome/Chromium não encontrado no PATH")
        return None
    body = markdown.markdown(md_path.read_text(encoding="utf-8"), extensions=["tables", "fenced_code"])
    html = md_path.with_name(f".{md_path.stem}.pdf-tmp.html")  # ao lado do .md: as imagens são caminhos relativos
    html.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{md_path.stem}</title>"
                    f"<style>{CSS}</style></head><body>{body}</body></html>", encoding="utf-8")
    try:
        subprocess.run([chrome, "--headless", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf_path.resolve()}", html.resolve().as_uri()],
                       check=True, capture_output=True, timeout=timeout)
    except (subprocess.SubprocessError, OSError) as e:
        warn(f"PDF não gerado para {md_path.name}: {e}")
        return None
    finally:
        html.unlink(missing_ok=True)
    return pdf_path if pdf_path.exists() else None
