"""
tests/create_multi_company_pdfs.py

Creates 3 additional synthetic company financial reports.
After creation, drag & drop them into the Streamlit UI to test multi-PDF.

Companies created:
  1. techcorp_2023.pdf     — Large tech company
  2. retailplus_2023.pdf   — Retail chain (thin margins)
  3. pharma_inc_2023.pdf   — Pharma company (high R&D)

Combined with your existing ACME reports, you'll have 5 PDFs to test
multi-company comparison queries.

Run: python tests/create_multi_company_pdfs.py

After creation:
  → Files appear in data/ folder
  → Open Streamlit app
  → Drag & drop from data/ folder into UI uploader
  → Click "Ingest Documents"
  → Test with cross-company queries
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
)
from reportlab.lib.enums import TA_CENTER

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data"
)


def build_company_pdf(
    filename,
    company_name,
    ticker,
    exchange,
    year,
    revenue,
    net_income,
    gross_margin,
    operating_margin,
    eps,
    free_cash_flow,
    total_assets,
    total_liabilities,
    cash_equivalents,
    rd_expense,
    business_description,
    key_products,
    competitors,
    outlook_next_year,
    risk_notes,
):
    """Build a complete synthetic financial PDF for one company."""

    file_path = os.path.join(OUTPUT_DIR, filename)
    doc = SimpleDocTemplate(
        file_path,
        pagesize=letter,
        rightMargin=inch,
        leftMargin=inch,
        topMargin=inch,
        bottomMargin=inch,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        fontSize=22,
        spaceAfter=20,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#0d47a1")
    )

    h1_style = ParagraphStyle(
        "CustomH1",
        parent=styles["Heading1"],
        fontSize=15,
        spaceAfter=10,
        spaceBefore=18,
        textColor=colors.HexColor("#0d47a1")
    )

    h2_style = ParagraphStyle(
        "CustomH2",
        parent=styles["Heading2"],
        fontSize=12,
        spaceAfter=6,
        spaceBefore=12,
        textColor=colors.HexColor("#1565c0")
    )

    body = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=10,
        spaceAfter=6,
        leading=14,
    )

    caption = ParagraphStyle(
        "Caption",
        parent=styles["Normal"],
        fontSize=9,
        alignment=TA_CENTER,
        textColor=colors.grey,
        spaceAfter=8,
    )

    story = []

    # ---- COVER PAGE ----
    story.append(Spacer(1, 1.5 * inch))
    story.append(Paragraph(company_name.upper(), title_style))
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph(
        f"Annual Financial Report {year}",
        ParagraphStyle("s1", parent=styles["Heading2"],
                       fontSize=14, alignment=TA_CENTER)
    ))
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph(
        f"Fiscal Year Ended December 31, {year}",
        ParagraphStyle("s2", parent=styles["Normal"],
                       fontSize=11, alignment=TA_CENTER)
    ))
    story.append(Spacer(1, 0.5 * inch))
    story.append(Paragraph(
        f"Ticker: {ticker} | Exchange: {exchange}",
        ParagraphStyle("s3", parent=styles["Normal"],
                       fontSize=10, alignment=TA_CENTER,
                       textColor=colors.grey)
    ))
    story.append(PageBreak())

    # ---- PAGE 2: EXECUTIVE SUMMARY ----
    story.append(Paragraph("1. Executive Summary", h1_style))
    story.append(Paragraph(business_description, body))

    rev_current = revenue.get(year, 0)
    rev_prior = revenue.get(str(int(year) - 1), 0)
    growth = ((rev_current - rev_prior) / rev_prior * 100) if rev_prior else 0

    ni_current = net_income.get(year, 0)
    ni_prior = net_income.get(str(int(year) - 1), 0)
    ni_growth = ((ni_current - ni_prior) / ni_prior * 100) if ni_prior else 0

    story.append(Paragraph(
        f"{company_name} delivered financial performance in fiscal year "
        f"{year}, with total revenue reaching ${rev_current:,} million, "
        f"representing a {growth:+.1f}% change compared to ${rev_prior:,} million "
        f"in fiscal year {int(year) - 1}. Net income was ${ni_current:,} million, "
        f"a {ni_growth:+.1f}% change from ${ni_prior:,} million in the prior year.",
        body
    ))

    story.append(Paragraph(
        f"The company generated ${free_cash_flow.get(year, 0):,} million in "
        f"free cash flow during {year}. Research and development investment "
        f"totaled ${rd_expense.get(year, 0):,} million, reflecting our commitment "
        f"to innovation and long-term growth.",
        body
    ))

    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph("Key Financial Highlights", h2_style))

    highlights_data = [
        ["Metric", f"FY {year}", f"FY {int(year) - 1}", "Change"],
        [
            "Total Revenue ($M)",
            f"${revenue.get(year, 0):,}",
            f"${revenue.get(str(int(year) - 1), 0):,}",
            f"{growth:+.1f}%"
        ],
        [
            "Net Income ($M)",
            f"${net_income.get(year, 0):,}",
            f"${net_income.get(str(int(year) - 1), 0):,}",
            f"{ni_growth:+.1f}%"
        ],
        [
            "EPS (Diluted)",
            f"${eps.get(year, 0):.2f}",
            f"${eps.get(str(int(year) - 1), 0):.2f}",
            "—"
        ],
        [
            "Free Cash Flow ($M)",
            f"${free_cash_flow.get(year, 0):,}",
            f"${free_cash_flow.get(str(int(year) - 1), 0):,}",
            "—"
        ],
        [
            "Gross Margin %",
            f"{gross_margin.get(year, 0):.1f}%",
            f"{gross_margin.get(str(int(year) - 1), 0):.1f}%",
            "—"
        ],
        [
            "Operating Margin %",
            f"{operating_margin.get(year, 0):.1f}%",
            f"{operating_margin.get(str(int(year) - 1), 0):.1f}%",
            "—"
        ],
        [
            "R&D Expense ($M)",
            f"${rd_expense.get(year, 0):,}",
            f"${rd_expense.get(str(int(year) - 1), 0):,}",
            "—"
        ],
    ]

    highlights_table = Table(
        highlights_data,
        colWidths=[2.3 * inch, 1.3 * inch, 1.3 * inch, 1.1 * inch]
    )
    highlights_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0d47a1")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 10),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.HexColor("#e3f2fd"), colors.white]),
        ("FONTSIZE", (0, 1), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#90caf9")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(highlights_table)
    story.append(Paragraph(
        f"Table 1: {company_name} Key Financial Highlights FY{year}",
        caption
    ))
    story.append(PageBreak())

    # ---- PAGE 3: INCOME STATEMENT ----
    story.append(Paragraph("2. Consolidated Income Statement", h1_style))
    story.append(Paragraph(
        f"The following table presents the consolidated income statement for "
        f"fiscal years {year}, {int(year) - 1}, and {int(year) - 2}.",
        body
    ))

    y1, y2, y3 = year, str(int(year) - 1), str(int(year) - 2)
    r_curr = revenue.get(y1, 0)
    r_prior1 = revenue.get(y2, 0)
    r_prior2 = revenue.get(y3, 0)

    gross_curr = int(r_curr * gross_margin.get(y1, 40) / 100)
    gross_prior1 = int(r_prior1 * gross_margin.get(y2, 40) / 100)
    gross_prior2 = int(r_prior2 * gross_margin.get(y1, 40) / 100)

    cogs_curr = r_curr - gross_curr
    cogs_prior1 = r_prior1 - gross_prior1
    cogs_prior2 = r_prior2 - gross_prior2

    op_curr = int(r_curr * operating_margin.get(y1, 20) / 100)
    op_prior1 = int(r_prior1 * operating_margin.get(y2, 20) / 100)
    op_prior2 = int(r_prior2 * operating_margin.get(y1, 20) / 100)

    opex_curr = gross_curr - op_curr
    opex_prior1 = gross_prior1 - op_prior1
    opex_prior2 = gross_prior2 - op_prior2

    ni_curr = net_income.get(y1, 0)
    ni_prior1 = net_income.get(y2, 0)
    ni_prior2 = net_income.get(y3, 0)

    tax_curr = op_curr - ni_curr
    tax_prior1 = op_prior1 - ni_prior1
    tax_prior2 = op_prior2 - ni_prior2

    income_data = [
        ["Item", f"FY {y1} ($M)", f"FY {y2} ($M)", f"FY {y3} ($M)"],
        ["Total Revenue", f"{r_curr:,}", f"{r_prior1:,}", f"{r_prior2:,}"],
        ["Cost of Goods Sold", f"({cogs_curr:,})", f"({cogs_prior1:,})", f"({cogs_prior2:,})"],
        ["Gross Profit", f"{gross_curr:,}", f"{gross_prior1:,}", f"{gross_prior2:,}"],
        [
            "  Research & Development",
            f"({rd_expense.get(y1, 0):,})",
            f"({rd_expense.get(y2, 0):,})",
            f"({rd_expense.get(y3, 0):,})"
        ],
        [
            "  Sales & Marketing",
            f"({int(opex_curr * 0.5):,})",
            f"({int(opex_prior1 * 0.5):,})",
            f"({int(opex_prior2 * 0.5):,})"
        ],
        [
            "  General & Administrative",
            f"({int(opex_curr * 0.2):,})",
            f"({int(opex_prior1 * 0.2):,})",
            f"({int(opex_prior2 * 0.2):,})"
        ],
        ["Total Operating Expenses", f"({opex_curr:,})", f"({opex_prior1:,})", f"({opex_prior2:,})"],
        ["Operating Income", f"{op_curr:,}", f"{op_prior1:,}", f"{op_prior2:,}"],
        ["Income Tax Expense", f"({tax_curr:,})", f"({tax_prior1:,})", f"({tax_prior2:,})"],
        ["Net Income", f"{ni_curr:,}", f"{ni_prior1:,}", f"{ni_prior2:,}"],
    ]

    income_table = Table(
        income_data,
        colWidths=[2.6 * inch, 1.3 * inch, 1.3 * inch, 1.3 * inch]
    )
    income_style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0d47a1")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#bbdefb")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]

    bold_rows = [3, 7, 8, 10]
    for r in bold_rows:
        income_style.append(("FONTNAME", (0, r), (-1, r), "Helvetica-Bold"))
        income_style.append(
            ("BACKGROUND", (0, r), (-1, r), colors.HexColor("#e3f2fd"))
        )

    income_table.setStyle(TableStyle(income_style))
    story.append(income_table)
    story.append(Paragraph(
        f"Table 2: {company_name} Consolidated Income Statement",
        caption
    ))
    story.append(PageBreak())

    # ---- PAGE 4: BALANCE SHEET ----
    story.append(Paragraph("3. Consolidated Balance Sheet", h1_style))
    story.append(Paragraph(
        f"The balance sheet below reflects the financial position of "
        f"{company_name} as of December 31, {year} and December 31, {int(year) - 1}.",
        body
    ))

    ta_curr = total_assets.get(y1, 0)
    ta_prior = total_assets.get(y2, 0)
    tl_curr = total_liabilities.get(y1, 0)
    tl_prior = total_liabilities.get(y2, 0)
    cash_curr = cash_equivalents.get(y1, 0)
    cash_prior = cash_equivalents.get(y2, 0)
    equity_curr = ta_curr - tl_curr
    equity_prior = ta_prior - tl_prior

    balance_data = [
        ["Item", f"Dec 31, {y1} ($M)", f"Dec 31, {y2} ($M)"],
        ["Cash and Cash Equivalents", f"{cash_curr:,}", f"{cash_prior:,}"],
        ["Accounts Receivable, net", f"{int(ta_curr * 0.10):,}", f"{int(ta_prior * 0.10):,}"],
        ["Inventory", f"{int(ta_curr * 0.08):,}", f"{int(ta_prior * 0.08):,}"],
        ["Total Current Assets", f"{int(ta_curr * 0.40):,}", f"{int(ta_prior * 0.40):,}"],
        ["Property, Plant & Equipment", f"{int(ta_curr * 0.35):,}", f"{int(ta_prior * 0.35):,}"],
        ["Goodwill & Intangibles", f"{int(ta_curr * 0.20):,}", f"{int(ta_prior * 0.20):,}"],
        ["Total Non-Current Assets", f"{int(ta_curr * 0.60):,}", f"{int(ta_prior * 0.60):,}"],
        ["TOTAL ASSETS", f"{ta_curr:,}", f"{ta_prior:,}"],
        ["Accounts Payable", f"{int(tl_curr * 0.20):,}", f"{int(tl_prior * 0.20):,}"],
        ["Short-term Debt", f"{int(tl_curr * 0.15):,}", f"{int(tl_prior * 0.15):,}"],
        ["Total Current Liabilities", f"{int(tl_curr * 0.45):,}", f"{int(tl_prior * 0.45):,}"],
        ["Long-term Debt", f"{int(tl_curr * 0.50):,}", f"{int(tl_prior * 0.50):,}"],
        ["Total Non-Current Liabilities", f"{int(tl_curr * 0.55):,}", f"{int(tl_prior * 0.55):,}"],
        ["TOTAL LIABILITIES", f"{tl_curr:,}", f"{tl_prior:,}"],
        ["Total Shareholders Equity", f"{equity_curr:,}", f"{equity_prior:,}"],
        ["TOTAL LIABILITIES + EQUITY", f"{ta_curr:,}", f"{ta_prior:,}"],
    ]

    balance_table = Table(
        balance_data,
        colWidths=[3.0 * inch, 1.6 * inch, 1.6 * inch]
    )
    balance_style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0d47a1")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#bbdefb")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]

    balance_bold = [4, 7, 8, 11, 13, 14, 15, 16]
    for r in balance_bold:
        balance_style.append(("FONTNAME", (0, r), (-1, r), "Helvetica-Bold"))
        balance_style.append(
            ("BACKGROUND", (0, r), (-1, r), colors.HexColor("#e3f2fd"))
        )

    balance_table.setStyle(TableStyle(balance_style))
    story.append(balance_table)
    story.append(Paragraph(
        f"Table 3: {company_name} Consolidated Balance Sheet",
        caption
    ))
    story.append(PageBreak())

    # ---- PAGE 5: BUSINESS + COMPETITORS ----
    story.append(Paragraph("4. Business Overview", h1_style))
    story.append(Paragraph(business_description, body))

    story.append(Paragraph("Key Products and Services", h2_style))
    for product in key_products:
        story.append(Paragraph(f"• {product}", body))

    story.append(Paragraph("Competitive Landscape", h2_style))
    story.append(Paragraph(
        f"{company_name} operates in a competitive market. "
        f"Our primary competitors include:",
        body
    ))
    for comp in competitors:
        story.append(Paragraph(f"• {comp}", body))

    story.append(PageBreak())

    # ---- PAGE 6: RISK FACTORS ----
    story.append(Paragraph("5. Risk Factors", h1_style))

    for risk_type, description in risk_notes.items():
        story.append(Paragraph(f"5.{risk_type.title()} Risk", h2_style))
        story.append(Paragraph(description, body))

    story.append(PageBreak())

    # ---- PAGE 7: OUTLOOK ----
    story.append(Paragraph(f"6. Outlook for FY{int(year) + 1}", h1_style))
    story.append(Paragraph(outlook_next_year, body))

    doc.build(story)
    file_size_kb = os.path.getsize(file_path) / 1024
    print(f"  ✅ Created: {filename}  ({file_size_kb:.1f} KB)")


# ---------------------------------------------------------------------------
# COMPANY 1: TECHCORP — Large tech company
# ---------------------------------------------------------------------------
def create_techcorp():
    build_company_pdf(
        filename="techcorp_2023.pdf",
        company_name="TechCorp Industries Inc.",
        ticker="TECH",
        exchange="NASDAQ",
        year="2023",
        revenue={"2023": 12500, "2022": 10800, "2021": 9200},
        net_income={"2023": 2450, "2022": 1980, "2021": 1620},
        gross_margin={"2023": 62.5, "2022": 60.0, "2021": 58.0},
        operating_margin={"2023": 28.5, "2022": 26.0, "2021": 24.0},
        eps={"2023": 12.85, "2022": 10.40, "2021": 8.50},
        free_cash_flow={"2023": 2200, "2022": 1800, "2021": 1500},
        total_assets={"2023": 18500, "2022": 16200},
        total_liabilities={"2023": 7200, "2022": 6800},
        cash_equivalents={"2023": 3450, "2022": 2900},
        rd_expense={"2023": 1875, "2022": 1620, "2021": 1380},
        business_description=(
            "TechCorp Industries Inc. is a leading global technology company "
            "specializing in cloud computing platforms, enterprise software, "
            "and artificial intelligence solutions. Founded in 2005, TechCorp "
            "serves over 50,000 enterprise customers across 120 countries. "
            "Our mission is to democratize AI-powered enterprise tools."
        ),
        key_products=[
            "TechCloud Platform — Enterprise cloud infrastructure",
            "TechAI Suite — Machine learning tools for developers",
            "TechFlow — Business process automation software",
            "TechShield — Cybersecurity and threat detection",
        ],
        competitors=[
            "MegaSoft Corporation (largest competitor, cloud market)",
            "CloudGiant Inc. (AI/ML competitor)",
            "SecureNet Systems (cybersecurity competitor)",
            "DataStream Technologies (emerging competitor)",
        ],
        outlook_next_year=(
            "Management expects total revenue in the range of $14,500 million "
            "to $15,200 million for fiscal year 2024, representing growth of "
            "16.0% to 21.6% over FY2023. Operating margin is expected to "
            "improve to 29.5-30.5%. R&D investment planned at $2,200 million. "
            "The board approved a $1.5 billion share buyback program."
        ),
        risk_notes={
            "market": (
                "TechCorp is exposed to significant market risk from AI "
                "regulation changes. Approximately 45% of revenue comes from "
                "international markets, making us susceptible to currency "
                "fluctuations. A 10% adverse FX movement would reduce annual "
                "revenue by approximately $562 million."
            ),
            "competition": (
                "The cloud computing market is highly competitive. Our market "
                "share in enterprise cloud stands at 18.5% as of December 2023, "
                "up from 17.2% in December 2022. MegaSoft Corporation remains "
                "the market leader with 32% share."
            ),
            "operational": (
                "Data center operations face risks from natural disasters and "
                "cyberattacks. We maintain 99.99% uptime SLA across 45 global "
                "data centers with full redundancy."
            ),
            "regulatory": (
                "AI regulatory frameworks (EU AI Act, US executive orders) "
                "may increase compliance costs. Regulatory compliance costs "
                "were $85 million in FY2023, up 32% from $64 million in FY2022."
            ),
        },
    )


# ---------------------------------------------------------------------------
# COMPANY 2: RETAILPLUS — Retail chain
# ---------------------------------------------------------------------------
def create_retailplus():
    build_company_pdf(
        filename="retailplus_2023.pdf",
        company_name="RetailPlus Corporation",
        ticker="RTLP",
        exchange="NYSE",
        year="2023",
        revenue={"2023": 28500, "2022": 27200, "2021": 25100},
        net_income={"2023": 850, "2022": 920, "2021": 780},
        gross_margin={"2023": 24.5, "2022": 26.0, "2021": 25.5},
        operating_margin={"2023": 4.8, "2022": 5.5, "2021": 5.0},
        eps={"2023": 3.42, "2022": 3.68, "2021": 3.12},
        free_cash_flow={"2023": 1100, "2022": 1250, "2021": 1050},
        total_assets={"2023": 15200, "2022": 14800},
        total_liabilities={"2023": 9800, "2022": 9500},
        cash_equivalents={"2023": 1850, "2022": 2100},
        rd_expense={"2023": 145, "2022": 128, "2021": 112},
        business_description=(
            "RetailPlus Corporation is a leading omnichannel retailer operating "
            "over 3,200 stores across North America and Europe. Founded in "
            "1988, RetailPlus serves 85 million customers annually through "
            "physical stores, e-commerce platforms, and mobile applications. "
            "We specialize in consumer electronics, home goods, and apparel."
        ),
        key_products=[
            "Consumer Electronics — TVs, laptops, smartphones",
            "Home Goods — Furniture, appliances, decor",
            "Apparel — Own-brand clothing and accessories",
            "RetailPlus+ — Membership subscription service",
        ],
        competitors=[
            "SuperMart Global (largest competitor by revenue)",
            "OnlineGiant Inc. (e-commerce competitor)",
            "ValueChain Stores (discount retail competitor)",
            "PremiumRetail Group (higher-end competitor)",
        ],
        outlook_next_year=(
            "Management expects total revenue in the range of $29,500 million "
            "to $30,800 million for fiscal year 2024, representing growth of "
            "3.5% to 8.1%. Operating margin expected to remain challenged at "
            "4.5-5.2% due to continued price competition. E-commerce revenue "
            "expected to grow 15%. Store count to remain flat at 3,200."
        ),
        risk_notes={
            "market": (
                "RetailPlus faces significant consumer spending sensitivity. "
                "Approximately 15% of revenue comes from international markets. "
                "Consumer discretionary spending is highly correlated with "
                "macroeconomic conditions and interest rates."
            ),
            "competition": (
                "Retail market share stands at 8.2% in North America as of "
                "December 2023, down from 8.7% in December 2022, primarily "
                "due to online competition. E-commerce competition from "
                "OnlineGiant Inc. remains our biggest challenge."
            ),
            "operational": (
                "Supply chain disruptions and inventory management are "
                "critical. We maintain 45-60 days of inventory across our "
                "distribution network. Shipping and logistics costs increased "
                "12% year-over-year."
            ),
            "regulatory": (
                "Labor regulations, minimum wage increases, and consumer "
                "protection laws impact our operations. Regulatory compliance "
                "costs were $52 million in FY2023, up 8% from $48 million."
            ),
        },
    )


# ---------------------------------------------------------------------------
# COMPANY 3: PHARMA INC — Pharma company
# ---------------------------------------------------------------------------
def create_pharma_inc():
    build_company_pdf(
        filename="pharma_inc_2023.pdf",
        company_name="Pharma Innovations Inc.",
        ticker="PHRM",
        exchange="NYSE",
        year="2023",
        revenue={"2023": 6800, "2022": 6200, "2021": 5500},
        net_income={"2023": 1420, "2022": 1180, "2021": 950},
        gross_margin={"2023": 78.5, "2022": 76.0, "2021": 74.0},
        operating_margin={"2023": 30.5, "2022": 28.5, "2021": 26.0},
        eps={"2023": 15.60, "2022": 12.85, "2021": 10.40},
        free_cash_flow={"2023": 1850, "2022": 1580, "2021": 1320},
        total_assets={"2023": 12800, "2022": 11500},
        total_liabilities={"2023": 5400, "2022": 5100},
        cash_equivalents={"2023": 2650, "2022": 2200},
        rd_expense={"2023": 1620, "2022": 1420, "2021": 1250},
        business_description=(
            "Pharma Innovations Inc. is a global biopharmaceutical company "
            "focused on discovering, developing, and commercializing novel "
            "therapies in oncology, immunology, and rare diseases. Founded "
            "in 1998, Pharma Innovations has a pipeline of 42 drug candidates "
            "in various stages of clinical development, including 12 in Phase III."
        ),
        key_products=[
            "OncoTarget-X — Approved cancer immunotherapy",
            "ImmunoShield — Autoimmune disease treatment",
            "RareGene Program — Gene therapy for rare diseases",
            "NeuroPath — Alzheimer's disease research pipeline",
        ],
        competitors=[
            "BigPharma Global (largest oncology competitor)",
            "BioTech Leaders (immunology competitor)",
            "GeneMed Corporation (gene therapy competitor)",
            "SpecialtyMeds Inc. (rare disease competitor)",
        ],
        outlook_next_year=(
            "Management expects total revenue in the range of $7,500 million "
            "to $8,000 million for fiscal year 2024, representing growth of "
            "10.3% to 17.6%. Operating margin expected to improve to 31-33%. "
            "R&D investment will increase to $1,850 million as we advance "
            "our pipeline. Two new drug approvals expected in H2 2024."
        ),
        risk_notes={
            "market": (
                "Pharma Innovations is exposed to significant regulatory risk. "
                "Approximately 55% of revenue comes from international markets. "
                "Drug pricing pressure from government payers is a major concern. "
                "Recent inflation reduction act may reduce Medicare drug prices."
            ),
            "competition": (
                "Patent expirations create competitive pressure. Our lead "
                "product OncoTarget-X faces generic competition starting 2026. "
                "Market share in target oncology segments stands at 12.5%."
            ),
            "operational": (
                "Clinical trial risks are significant. 30% of Phase III trials "
                "historically fail. We invest heavily in R&D ($1,620M in FY2023) "
                "but success is uncertain. Manufacturing complexity requires "
                "specialized facilities."
            ),
            "regulatory": (
                "FDA, EMA, and international regulatory approvals are critical. "
                "Regulatory compliance costs were $145 million in FY2023, up "
                "18% from $123 million in FY2022. Any regulatory setback could "
                "materially impact revenue."
            ),
        },
    )


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("  CREATING 3 SYNTHETIC COMPANY PDFs")
    print("=" * 60)
    print()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Building PDFs (this takes ~5 seconds):")
    print()
    create_techcorp()
    create_retailplus()
    create_pharma_inc()

    print()
    print("=" * 60)
    print("  ✅ ALL PDFs CREATED SUCCESSFULLY")
    print("=" * 60)
    print()
    print("Location: data/ folder")
    print()
    print("Files ready to drag & drop:")
    print("  • data/techcorp_2023.pdf     (Tech company)")
    print("  • data/retailplus_2023.pdf   (Retail chain)")
    print("  • data/pharma_inc_2023.pdf   (Pharma company)")
    print()
    print("NEXT STEPS:")
    print("  1. Open Streamlit app: streamlit run app/streamlit_app.py")
    print("  2. Open your 'data/' folder in File Explorer")
    print("  3. Drag & drop these 3 PDFs into the app uploader")
    print("  4. Click 'Ingest Documents'")
    print("  5. Test with cross-company queries")
    print()

