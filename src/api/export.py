"""Analiz raporunu indirilebilir HTML ve PDF biçimine dönüştürme modülü (Faz 6 Bonus)."""

from __future__ import annotations

import html
from io import BytesIO
from typing import Dict

import pymupdf

from src.hybrid_engine.schema import AnalysisReport

_RISK_LABELS_TR: Dict[str, str] = {
    "high": "Yüksek Risk",
    "medium": "Orta Risk",
    "low": "Düşük Risk / Güvenli",
}

_RISK_COLORS: Dict[str, str] = {
    "high": "#dc2626",
    "medium": "#d97706",
    "low": "#16a34a",
}

_RISK_BG: Dict[str, str] = {
    "high": "#fef2f2",
    "medium": "#fffbeb",
    "low": "#f0fdf4",
}

_CATEGORY_LABELS_TR: Dict[str, str] = {
    "duration": "Süre Çelişkisi",
    "amount": "Tutar Çelişkisi",
    "jurisdiction": "Yetki / Hukuk Çelişkisi",
    "termination": "Fesih Çelişkisi",
    "date": "Tarih Çelişkisi",
}

_SOURCE_LABELS_TR: Dict[str, str] = {
    "rule": "Kural Motoru",
    "ner": "Derin Öğrenme (NER)",
    "hybrid": "Hibrit (Kural + NER)",
}


def _esc(value: object) -> str:
    return html.escape(str(value or ""))


def render_report_html(report: AnalysisReport) -> str:
    """`AnalysisReport` nesnesini kendi kendine yeten, yazdırılabilir Türkçe HTML rapora çevirir."""
    overall_color = _RISK_COLORS.get(report.overall_risk_level, "#334155")
    overall_label = _RISK_LABELS_TR.get(report.overall_risk_level, report.overall_risk_level)

    # Eksik maddeler
    if report.missing_clauses:
        missing_rows = "".join(
            f"""
            <tr>
              <td><span class="badge" style="background:{_RISK_COLORS.get(m.severity, '#475569')}">
                {_esc(_RISK_LABELS_TR.get(m.severity, m.severity))}</span></td>
              <td><strong>{_esc(m.title)}</strong></td>
              <td>{_esc(m.reason)}</td>
              <td>{_esc(m.recommendation)}</td>
            </tr>
            """
            for m in report.missing_clauses
        )
        missing_html = f"""
        <table>
          <thead>
            <tr><th>Önem</th><th>Eksik Madde</th><th>Tespit Nedeni</th><th>Öneri</th></tr>
          </thead>
          <tbody>{missing_rows}</tbody>
        </table>
        """
    else:
        missing_html = '<p class="ok-note">Zorunlu madde şablonuna göre eksik madde tespit edilmedi.</p>'

    # Mantıksal çelişkiler
    if report.contradictions:
        contra_cards = "".join(
            f"""
            <div class="card" style="border-left:4px solid {_RISK_COLORS.get(c.severity, '#dc2626')};">
              <div class="card-head">
                <span class="badge" style="background:{_RISK_COLORS.get(c.severity, '#dc2626')}">
                  {_esc(_CATEGORY_LABELS_TR.get(c.category, c.category))}</span>
                <strong>Madde {_esc(c.clause_a.madde_no)} ↔ Madde {_esc(c.clause_b.madde_no)}</strong>
              </div>
              <table class="compare-table">
                <tr>
                  <td style="width:50%;">
                    <div class="mini-title">Madde {_esc(c.clause_a.madde_no)} — {_esc(c.clause_a.baslik)}</div>
                    <p>{_esc(c.clause_a.excerpt)}</p>
                  </td>
                  <td style="width:50%;">
                    <div class="mini-title">Madde {_esc(c.clause_b.madde_no)} — {_esc(c.clause_b.baslik)}</div>
                    <p>{_esc(c.clause_b.excerpt)}</p>
                  </td>
                </tr>
              </table>
              <p class="explain"><strong>Açıklama:</strong> {_esc(c.explanation)}</p>
            </div>
            """
            for c in report.contradictions
        )
    else:
        contra_cards = '<p class="ok-note">Maddeler arasında mantıksal çelişki tespit edilmedi.</p>'

    # Riskli ifadeler
    if report.risky_clauses:
        risky_rows = "".join(
            f"""
            <tr>
              <td>Madde {_esc(r.madde_no)}</td>
              <td><span class="badge" style="background:{_RISK_COLORS.get(r.risk_level, '#475569')}">
                {_esc(r.risk_score)} / 100</span></td>
              <td>{_esc(_SOURCE_LABELS_TR.get(r.source, r.source))}</td>
              <td><code>{_esc(r.matched_text)}</code></td>
              <td>{_esc(r.explanation)}</td>
            </tr>
            """
            for r in report.risky_clauses
        )
        risky_html = f"""
        <table>
          <thead>
            <tr><th>Madde</th><th>Skor</th><th>Kaynak</th><th>Eşleşen İfade</th><th>Açıklama</th></tr>
          </thead>
          <tbody>{risky_rows}</tbody>
        </table>
        """
    else:
        risky_html = '<p class="ok-note">Yüksek veya orta dereceli riskli ifade tespit edilmedi.</p>'

    # Standart QA denetimi
    audit_items = report.audit_summary.get("items", []) if isinstance(report.audit_summary, dict) else []
    if audit_items:
        audit_rows = "".join(
            f"""
            <tr>
              <td>{_esc(item.get('question'))}</td>
              <td><strong>{_esc(item.get('answer') if item.get('is_found') else 'Bulunamadı')}</strong></td>
              <td>{('Madde ' + _esc(item.get('madde_no'))) if item.get('madde_no') else '—'}</td>
            </tr>
            """
            for item in audit_items
        )
        audit_html = f"""
        <table>
          <thead>
            <tr><th>Denetim Sorusu</th><th>Yanıt</th><th>Kaynak Madde</th></tr>
          </thead>
          <tbody>{audit_rows}</tbody>
        </table>
        """
    else:
        audit_html = '<p class="muted">Bu belge için standart QA denetim sorusu çalıştırılmadı.</p>'

    # Madde madde sözleşme görünümü
    clause_blocks = "".join(
        f"""
        <div class="clause" style="border-left:4px solid {_RISK_COLORS.get(cl.risk_level, '#16a34a')}; background:{_RISK_BG.get(cl.risk_level, '#ffffff')};">
          <div class="clause-head">
            <strong>MADDE {_esc(cl.madde_no)}{(' — ' + _esc(cl.baslik)) if cl.baslik else ''}</strong>
            <span class="badge" style="background:{_RISK_COLORS.get(cl.risk_level, '#16a34a')}">
              {_esc(_RISK_LABELS_TR.get(cl.risk_level, cl.risk_level))} ({_esc(cl.risk_score)})</span>
          </div>
          <p>{_esc(cl.metin)}</p>
        </div>
        """
        for cl in report.clauses
    )

    warnings_html = ""
    if report.warnings:
        warn_items = "".join(f"<li>{_esc(w)}</li>" for w in report.warnings)
        warnings_html = f'<div class="warn-box"><strong>Sistem Uyarıları:</strong><ul>{warn_items}</ul></div>'

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="UTF-8" />
  <title>Sözleşme Analiz Raporu — {_esc(report.document.filename)}</title>
  <style>
    body {{ font-family: "DejaVu Sans", Arial, sans-serif; color: #0f172a; margin: 24px; line-height: 1.5; font-size: 12px; }}
    h1 {{ font-size: 20px; margin: 0 0 6px 0; color: #0f172a; }}
    h2 {{ font-size: 15px; margin: 22px 0 8px 0; border-bottom: 2px solid #e2e8f0; padding-bottom: 4px; color: #1e293b; }}
    .meta {{ color: #475569; font-size: 11px; margin-bottom: 14px; }}
    .summary-bar {{ display: table; width: 100%; border: 1px solid #cbd5e1; border-radius: 6px; padding: 12px; background: #f8fafc; margin-bottom: 14px; }}
    .summary-cell {{ display: table-cell; width: 25%; text-align: center; vertical-align: middle; }}
    .score-big {{ font-size: 26px; font-weight: bold; color: {overall_color}; }}
    .badge {{ display: inline-block; padding: 2px 7px; border-radius: 4px; color: #ffffff; font-size: 10px; font-weight: bold; }}
    table {{ width: 100%; border-collapse: collapse; margin: 8px 0 14px 0; font-size: 11px; }}
    th, td {{ border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; vertical-align: top; }}
    th {{ background: #f1f5f9; font-weight: bold; }}
    .card {{ border: 1px solid #cbd5e1; border-radius: 6px; padding: 10px; margin-bottom: 10px; background: #ffffff; }}
    .card-head {{ margin-bottom: 6px; }}
    .mini-title {{ font-weight: bold; font-size: 11px; color: #334155; margin-bottom: 4px; }}
    .explain {{ margin: 6px 0 0 0; }}
    .clause {{ border: 1px solid #e2e8f0; border-radius: 5px; padding: 8px 10px; margin-bottom: 8px; }}
    .clause-head {{ margin-bottom: 4px; }}
    .ok-note {{ color: #15803d; background: #f0fdf4; border: 1px solid #bbf7d0; padding: 8px; border-radius: 4px; }}
    .warn-box {{ background: #fffbeb; border: 1px solid #fde68a; padding: 8px 12px; border-radius: 4px; margin-bottom: 12px; }}
    .muted {{ color: #64748b; }}
    code {{ background: #f1f5f9; padding: 1px 4px; border-radius: 3px; }}
  </style>
</head>
<body>
  <h1>Hukukta YZ — Sözleşme Analiz ve Risk Raporu</h1>
  <div class="meta">
    <strong>Belge:</strong> {_esc(report.document.title)} ({_esc(report.document.filename)}) &nbsp;|&nbsp;
    <strong>Tür:</strong> {_esc(report.document.contract_type.upper())} &nbsp;|&nbsp;
    <strong>Sayfa:</strong> {_esc(report.document.page_count)} &nbsp;|&nbsp;
    <strong>Madde:</strong> {_esc(report.document.clause_count)} &nbsp;|&nbsp;
    <strong>Analiz Süresi:</strong> {_esc(report.timings_ms.total)} ms
  </div>

  <div class="summary-bar">
    <div class="summary-cell">
      <div class="score-big">{_esc(report.overall_risk_score)} / 100</div>
      <div><span class="badge" style="background:{overall_color}">{_esc(overall_label)}</span></div>
    </div>
    <div class="summary-cell">
      <div style="font-size:18px;font-weight:bold;color:#dc2626;">{_esc(report.risk_summary.high_count)}</div>
      <div>Yüksek Riskli Madde</div>
    </div>
    <div class="summary-cell">
      <div style="font-size:18px;font-weight:bold;color:#d97706;">{_esc(report.risk_summary.medium_count)}</div>
      <div>Orta Riskli Madde</div>
    </div>
    <div class="summary-cell">
      <div style="font-size:18px;font-weight:bold;color:#16a34a;">{_esc(report.risk_summary.low_count)}</div>
      <div>Düşük Riskli Madde</div>
    </div>
  </div>

  {warnings_html}

  <h2>1. Tespit Edilen Mantıksal Çelişkiler ({len(report.contradictions)})</h2>
  {contra_cards}

  <h2>2. Eksik Zorunlu Maddeler ({len(report.missing_clauses)})</h2>
  {missing_html}

  <h2>3. Riskli İfadeler ({len(report.risky_clauses)})</h2>
  {risky_html}

  <h2>4. Standart Hukuk Denetim Özeti</h2>
  {audit_html}

  <h2>5. Madde Bazlı Sözleşme İncelemesi</h2>
  {clause_blocks}
</body>
</html>
"""


def render_report_pdf(report: AnalysisReport) -> bytes:
    """`AnalysisReport` HTML raporunu PyMuPDF `Story` + `DocumentWriter` ile çok sayfalı Türkçe PDF baytlarına çevirir."""
    html_content = render_report_html(report)
    story = pymupdf.Story(html=html_content)
    mediabox = pymupdf.paper_rect("a4")
    where = mediabox + (36, 36, -36, -36)

    buf = BytesIO()
    writer = pymupdf.DocumentWriter(buf)
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()
    return buf.getvalue()
