"""
tests/create_test_pdfs.py

PURPOSE:
    Generate two synthetic financial PDF test files:
    1. clean_financial_report.pdf  — well structured, clean tables, proper headings
    2. noisy_financial_report.pdf  — broken layout, repeated headers/footers,
                                     OCR-like noise, messy tables

WHY SYNTHETIC:
    We cannot rely on real PDFs being available during development.
    Synthetic PDFs give us full control over what we test.

USAGE:
    python tests/create_test_pdfs.py

OUTPUT:
    data/clean_financial_report.pdf
    data/noisy_financial_report.pdf
"""

import os
import sys

# ---------------------------------------------------------------------------
# PATH SETUP — so we can import from project root
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT


# ---------------------------------------------------------------------------
# OUTPUT PATHS
# ---------------------------------------------------------------------------
OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data"
)
CLEAN_PDF_PATH = os.path.join(OUTPUT_DIR, "clean_financial_report.pdf")
NOISY_PDF_PATH = os.path.join(OUTPUT_DIR, "noisy_financial_report.pdf")


# ===========================================================================
# CLEAN PDF GENERATOR
# ===========================================================================

def build_clean_pdf():
    """
    Build a well-structured annual financial report PDF.
    Contains:
    - Cover page
    - Table of contents
    - Executive summary
    - Income statement table
    - Balance sheet table
    - Cash flow table
    - Risk factors section
    - Year-over-year comparison table
    - Multi-page content
    """

    doc = SimpleDocTemplate(
        CLEAN_PDF_PATH,
        pagesize=letter,
        rightMargin=inch,
        leftMargin=inch,
        topMargin=inch,
        bottomMargin=inch
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        fontSize=24,
        spaceAfter=20,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#1a237e")
    )

    h1_style = ParagraphStyle(
        "CustomH1",
        parent=styles["Heading1"],
        fontSize=16,
        spaceAfter=12,
        spaceBefore=20,
        textColor=colors.HexColor("#1a237e")
    )

    h2_style = ParagraphStyle(
        "CustomH2",
        parent=styles["Heading2"],
        fontSize=13,
        spaceAfter=8,
        spaceBefore=14,
        textColor=colors.HexColor("#283593")
    )

    body_style = ParagraphStyle(
        "CustomBody",
        parent=styles["Normal"],
        fontSize=10,
        spaceAfter=8,
        leading=16
    )

    caption_style = ParagraphStyle(
        "Caption",
        parent=styles["Normal"],
        fontSize=9,
        spaceAfter=6,
        alignment=TA_CENTER,
        textColor=colors.grey
    )

    story = []

    # -----------------------------------------------------------------------
    # PAGE 1 — COVER PAGE
    # -----------------------------------------------------------------------
    story.append(Spacer(1, 1.5 * inch))
    story.append(Paragraph("ACME CORPORATION", title_style))
    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph("Annual Financial Report 2023", styles["Heading2"]))
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph(
        "Fiscal Year Ended December 31, 2023",
        ParagraphStyle("sub", parent=styles["Normal"],
                       fontSize=12, alignment=TA_CENTER)
    ))
    story.append(Spacer(1, 0.5 * inch))
    story.append(Paragraph(
        "Ticker: ACME | Exchange: NASDAQ | CIK: 0001234567",
        ParagraphStyle("sub2", parent=styles["Normal"],
                       fontSize=10, alignment=TA_CENTER,
                       textColor=colors.grey)
    ))
    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # PAGE 2 — EXECUTIVE SUMMARY
    # -----------------------------------------------------------------------
    story.append(Paragraph("1. Executive Summary", h1_style))
    story.append(Paragraph(
        "ACME Corporation delivered strong financial performance in fiscal year 2023, "
        "with total revenue reaching $4,820 million, representing a 12.3% increase "
        "compared to $4,292 million in fiscal year 2022. Net income grew by 18.5% "
        "to $724 million from $611 million in the prior year.",
        body_style
    ))
    story.append(Paragraph(
        "Gross profit margin improved to 38.4% in 2023 from 36.1% in 2022, driven by "
        "operational efficiency programs and favorable product mix. Operating expenses "
        "were well-controlled at $1,124 million, up only 5.2% year-over-year.",
        body_style
    ))
    story.append(Paragraph(
        "The company generated $892 million in free cash flow during 2023, enabling "
        "continued investment in research and development ($345 million), strategic "
        "acquisitions ($210 million), and return of capital to shareholders through "
        "dividends ($180 million) and share buybacks ($250 million).",
        body_style
    ))
    story.append(Spacer(1, 0.2 * inch))

    # -----------------------------------------------------------------------
    # PAGE 2 — KEY FINANCIAL HIGHLIGHTS TABLE
    # -----------------------------------------------------------------------
    story.append(Paragraph("Key Financial Highlights", h2_style))

    highlights_data = [
        ["Metric", "FY 2023", "FY 2022", "Change %"],
        ["Total Revenue ($M)", "$4,820", "$4,292", "+12.3%"],
        ["Gross Profit ($M)", "$1,851", "$1,549", "+19.5%"],
        ["Operating Income ($M)", "$984", "$823", "+19.6%"],
        ["Net Income ($M)", "$724", "$611", "+18.5%"],
        ["EPS (Diluted)", "$8.42", "$7.11", "+18.4%"],
        ["Free Cash Flow ($M)", "$892", "$743", "+20.1%"],
        ["Gross Margin %", "38.4%", "36.1%", "+230 bps"],
        ["Operating Margin %", "20.4%", "19.2%", "+120 bps"],
        ["Net Margin %", "15.0%", "14.2%", "+80 bps"],
    ]

    highlights_table = Table(
        highlights_data,
        colWidths=[2.5 * inch, 1.2 * inch, 1.2 * inch, 1.1 * inch]
    )
    highlights_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a237e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 10),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.HexColor("#e8eaf6"), colors.white]),
        ("FONTSIZE", (0, 1), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#9fa8da")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(highlights_table)
    story.append(Paragraph(
        "Table 1: Key Financial Highlights — FY2023 vs FY2022",
        caption_style
    ))
    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # PAGE 3 — INCOME STATEMENT
    # -----------------------------------------------------------------------
    story.append(Paragraph("2. Consolidated Income Statement", h1_style))
    story.append(Paragraph(
        "The following table presents the consolidated income statement for "
        "fiscal years 2023, 2022, and 2021.",
        body_style
    ))

    income_data = [
        ["Item", "FY 2023 ($M)", "FY 2022 ($M)", "FY 2021 ($M)"],
        ["Revenue"],
        ["  Product Revenue", "3,614", "3,215", "2,890"],
        ["  Service Revenue", "1,206", "1,077", "943"],
        ["Total Revenue", "4,820", "4,292", "3,833"],
        ["Cost of Goods Sold", "(2,969)", "(2,743)", "(2,501)"],
        ["Gross Profit", "1,851", "1,549", "1,332"],
        ["Operating Expenses"],
        ["  Research & Development", "(345)", "(298)", "(261)"],
        ["  Sales & Marketing", "(412)", "(391)", "(358)"],
        ["  General & Administrative", "(110)", "(98)", "(87)"],
        ["  Restructuring Charges", "(0)", "(27)", "(0)"],
        ["Total Operating Expenses", "(867)", "(814)", "(706)"],
        ["Operating Income", "984", "735", "626"],
        ["Other Income / (Expense)"],
        ["  Interest Income", "42", "28", "19"],
        ["  Interest Expense", "(68)", "(52)", "(41)"],
        ["  Other, net", "14", "8", "(3)"],
        ["Income Before Tax", "972", "719", "601"],
        ["Income Tax Expense", "(248)", "(108)", "(132)"],
        ["Net Income", "724", "611", "469"],
    ]

    # Style rows
    income_table = Table(
        income_data,
        colWidths=[2.8 * inch, 1.2 * inch, 1.2 * inch, 1.2 * inch]
    )

    income_style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a237e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 10),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("FONTSIZE", (0, 1), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#c5cae9")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]

    # Bold subtotal rows
    bold_rows = [4, 6, 12, 13, 18, 19]
    for row in bold_rows:
        income_style.append(
            ("FONTNAME", (0, row), (-1, row), "Helvetica-Bold")
        )
        income_style.append(
            ("BACKGROUND", (0, row), (-1, row), colors.HexColor("#e8eaf6"))
        )

    # Section header rows
    section_rows = [1, 7, 14]
    for row in section_rows:
        income_style.append(
            ("BACKGROUND", (0, row), (-1, row), colors.HexColor("#3949ab"))
        )
        income_style.append(
            ("TEXTCOLOR", (0, row), (-1, row), colors.white)
        )
        income_style.append(
            ("FONTNAME", (0, row), (-1, row), "Helvetica-Bold")
        )
        income_style.append(("SPAN", (0, row), (-1, row)))

    income_table.setStyle(TableStyle(income_style))
    story.append(income_table)
    story.append(Paragraph(
        "Table 2: Consolidated Income Statement (in USD millions)",
        caption_style
    ))
    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # PAGE 4 — BALANCE SHEET
    # -----------------------------------------------------------------------
    story.append(Paragraph("3. Consolidated Balance Sheet", h1_style))
    story.append(Paragraph(
        "The balance sheet below reflects the financial position of "
        "ACME Corporation as of December 31, 2023 and December 31, 2022.",
        body_style
    ))

    balance_data = [
        ["Item", "Dec 31, 2023 ($M)", "Dec 31, 2022 ($M)"],
        ["ASSETS"],
        ["Current Assets"],
        ["  Cash and Cash Equivalents", "1,243", "987"],
        ["  Short-term Investments", "456", "312"],
        ["  Accounts Receivable, net", "634", "578"],
        ["  Inventory", "289", "301"],
        ["  Prepaid Expenses", "87", "74"],
        ["Total Current Assets", "2,709", "2,252"],
        ["Non-Current Assets"],
        ["  Property, Plant & Equipment, net", "1,834", "1,712"],
        ["  Goodwill", "923", "923"],
        ["  Intangible Assets, net", "412", "487"],
        ["  Long-term Investments", "234", "198"],
        ["  Other Assets", "156", "134"],
        ["Total Non-Current Assets", "3,559", "3,454"],
        ["TOTAL ASSETS", "6,268", "5,706"],
        ["LIABILITIES"],
        ["Current Liabilities"],
        ["  Accounts Payable", "412", "389"],
        ["  Short-term Debt", "200", "150"],
        ["  Accrued Liabilities", "287", "261"],
        ["  Deferred Revenue", "143", "128"],
        ["Total Current Liabilities", "1,042", "928"],
        ["Non-Current Liabilities"],
        ["  Long-term Debt", "1,200", "1,350"],
        ["  Deferred Tax Liabilities", "178", "154"],
        ["  Other Long-term Liabilities", "89", "76"],
        ["Total Non-Current Liabilities", "1,467", "1,580"],
        ["TOTAL LIABILITIES", "2,509", "2,508"],
        ["SHAREHOLDERS EQUITY"],
        ["  Common Stock", "12", "12"],
        ["  Additional Paid-in Capital", "1,834", "1,756"],
        ["  Retained Earnings", "2,143", "1,599"],
        ["  Treasury Stock", "(230)", "(169)"],
        ["Total Shareholders Equity", "3,759", "3,198"],
        ["TOTAL LIABILITIES AND EQUITY", "6,268", "5,706"],
    ]

    balance_table = Table(
        balance_data,
        colWidths=[3.2 * inch, 1.5 * inch, 1.5 * inch]
    )

    balance_style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a237e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 10),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("FONTSIZE", (0, 1), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#c5cae9")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]

    # Section headers
    section_rows_b = [1, 17, 30]
    for row in section_rows_b:
        balance_style.extend([
            ("BACKGROUND", (0, row), (-1, row), colors.HexColor("#283593")),
            ("TEXTCOLOR", (0, row), (-1, row), colors.white),
            ("FONTNAME", (0, row), (-1, row), "Helvetica-Bold"),
            ("SPAN", (0, row), (-1, row)),
        ])

    # Sub-section headers
    sub_rows = [2, 9, 18, 24]
    for row in sub_rows:
        balance_style.extend([
            ("BACKGROUND", (0, row), (-1, row), colors.HexColor("#3949ab")),
            ("TEXTCOLOR", (0, row), (-1, row), colors.white),
            ("FONTNAME", (0, row), (-1, row), "Helvetica-Bold"),
            ("SPAN", (0, row), (-1, row)),
        ])

    # Subtotal rows bold
    subtotal_rows = [8, 15, 16, 23, 28, 29, 34, 35]
    for row in subtotal_rows:
        balance_style.extend([
            ("FONTNAME", (0, row), (-1, row), "Helvetica-Bold"),
            ("BACKGROUND", (0, row), (-1, row), colors.HexColor("#e8eaf6")),
        ])

    balance_table.setStyle(TableStyle(balance_style))
    story.append(balance_table)
    story.append(Paragraph(
        "Table 3: Consolidated Balance Sheet (in USD millions)",
        caption_style
    ))
    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # PAGE 5 — CASH FLOW + RISK FACTORS
    # -----------------------------------------------------------------------
    story.append(Paragraph("4. Cash Flow Statement", h1_style))

    cashflow_data = [
        ["Item", "FY 2023 ($M)", "FY 2022 ($M)"],
        ["Operating Activities"],
        ["  Net Income", "724", "611"],
        ["  Depreciation & Amortization", "312", "287"],
        ["  Changes in Working Capital", "(89)", "(67)"],
        ["  Other Operating Items", "45", "38"],
        ["Net Cash from Operations", "992", "869"],
        ["Investing Activities"],
        ["  Capital Expenditures", "(100)", "(126)"],
        ["  Acquisitions", "(210)", "(0)"],
        ["  Purchase of Investments", "(156)", "(98)"],
        ["  Sale of Investments", "89", "67"],
        ["Net Cash from Investing", "(377)", "(157)"],
        ["Financing Activities"],
        ["  Debt Repayment", "(150)", "(100)"],
        ["  Dividends Paid", "(180)", "(160)"],
        ["  Share Buybacks", "(250)", "(200)"],
        ["  Stock Options Exercised", "48", "39"],
        ["Net Cash from Financing", "(532)", "(421)"],
        ["Net Change in Cash", "83", "291"],
        ["Beginning Cash Balance", "987", "696"],
        ["Ending Cash Balance", "1,243", "987"],
    ]

    cashflow_table = Table(
        cashflow_data,
        colWidths=[3.2 * inch, 1.5 * inch, 1.5 * inch]
    )

    cf_style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a237e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 10),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("FONTSIZE", (0, 1), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#c5cae9")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]

    cf_section_rows = [1, 7, 13]
    for row in cf_section_rows:
        cf_style.extend([
            ("BACKGROUND", (0, row), (-1, row), colors.HexColor("#3949ab")),
            ("TEXTCOLOR", (0, row), (-1, row), colors.white),
            ("FONTNAME", (0, row), (-1, row), "Helvetica-Bold"),
            ("SPAN", (0, row), (-1, row)),
        ])

    cf_bold_rows = [6, 12, 18, 19, 20, 21]
    for row in cf_bold_rows:
        cf_style.extend([
            ("FONTNAME", (0, row), (-1, row), "Helvetica-Bold"),
            ("BACKGROUND", (0, row), (-1, row), colors.HexColor("#e8eaf6")),
        ])

    cashflow_table.setStyle(TableStyle(cf_style))
    story.append(cashflow_table)
    story.append(Paragraph(
        "Table 4: Consolidated Cash Flow Statement (in USD millions)",
        caption_style
    ))
    story.append(Spacer(1, 0.3 * inch))

    # -----------------------------------------------------------------------
    # PAGE 5 continued — RISK FACTORS
    # -----------------------------------------------------------------------
    story.append(Paragraph("5. Risk Factors", h1_style))

    risks = [
        ("5.1 Market Risk",
         "ACME Corporation is exposed to market risk primarily through changes "
         "in interest rates and foreign currency exchange rates. Approximately "
         "32% of our revenue is generated outside the United States, making us "
         "susceptible to currency fluctuation impacts. A 10% adverse movement "
         "in foreign exchange rates would reduce annual revenue by approximately "
         "$154 million based on FY2023 revenue levels."),

        ("5.2 Competition Risk",
         "The markets in which we operate are highly competitive and rapidly "
         "evolving. Key competitors include TechGiant Corp, Innovate Inc, and "
         "several emerging companies. Increased competition could result in "
         "pricing pressure, reduced margins, and loss of market share. "
         "Our market share in the core product segment stands at 23.4% as of "
         "December 2023, down from 24.1% in December 2022."),

        ("5.3 Operational Risk",
         "Our operations depend on complex global supply chains. Disruptions "
         "due to geopolitical events, natural disasters, or supplier failures "
         "could materially impact our ability to deliver products. We maintain "
         "safety stock equivalent to approximately 45 days of production to "
         "mitigate short-term disruptions."),

        ("5.4 Regulatory Risk",
         "We operate in multiple jurisdictions subject to varying regulatory "
         "requirements including data privacy laws (GDPR, CCPA), environmental "
         "regulations, and trade compliance. Non-compliance could result in "
         "fines, sanctions, or reputational damage. Regulatory compliance costs "
         "were $34 million in FY2023, up 15% from $29.6 million in FY2022."),
    ]

    for title, content in risks:
        story.append(Paragraph(title, h2_style))
        story.append(Paragraph(content, body_style))

    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # PAGE 6 — SEGMENT ANALYSIS
    # -----------------------------------------------------------------------
    story.append(Paragraph("6. Segment Analysis", h1_style))
    story.append(Paragraph(
        "ACME Corporation operates through three reportable business segments: "
        "Products, Services, and Licensing. The following table presents "
        "segment revenue and operating income for FY2023 and FY2022.",
        body_style
    ))

    segment_data = [
        ["Segment", "Revenue 2023\n($M)", "Revenue 2022\n($M)",
         "Op. Income 2023\n($M)", "Op. Income 2022\n($M)", "Margin 2023"],
        ["Products", "3,614", "3,215", "652", "548", "18.0%"],
        ["Services", "1,206", "1,077", "289", "241", "24.0%"],
        ["Licensing", "0", "0", "43", "34", "N/A"],
        ["Corporate / Other", "0", "0", "(0)", "(0)", "—"],
        ["Total", "4,820", "4,292", "984", "823", "20.4%"],
    ]

    segment_table = Table(
        segment_data,
        colWidths=[1.3 * inch, 1.1 * inch, 1.1 * inch,
                   1.2 * inch, 1.2 * inch, 1.0 * inch]
    )
    segment_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a237e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 9),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -4),
         [colors.HexColor("#e8eaf6"), colors.white]),
        ("FONTSIZE", (0, 1), (-1, -1), 9),
        ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
        ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#e8eaf6")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#9fa8da")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(segment_table)
    story.append(Paragraph(
        "Table 5: Segment Revenue and Operating Income (in USD millions)",
        caption_style
    ))

    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph("7. Outlook for FY2024", h1_style))
    story.append(Paragraph(
        "Management expects total revenue in the range of $5,200 million to "
        "$5,400 million for fiscal year 2024, representing growth of 7.9% to "
        "12.0% over FY2023. Operating margin is expected to remain stable at "
        "approximately 20% to 21%. Capital expenditure is planned at $120 million "
        "to $140 million to support capacity expansion in the Products segment.",
        body_style
    ))
    story.append(Paragraph(
        "The Board of Directors has approved a new share buyback program of up to "
        "$300 million to be executed over the next 18 months. Quarterly dividend "
        "is expected to increase by 8% to $0.54 per share beginning Q1 2024.",
        body_style
    ))

    # Build PDF
    doc.build(story)
    print(f"  CLEAN PDF created: {CLEAN_PDF_PATH}")


# ===========================================================================
# NOISY PDF GENERATOR
# ===========================================================================

def build_noisy_pdf():
    """
    Build a noisy, poorly-formatted financial PDF simulating:
    - Repeated headers and footers on every section
    - OCR-like character noise
    - Inconsistent spacing and line breaks
    - Mixed formatting in tables
    - Duplicate boilerplate text
    - Garbled section headers
    - Numbers mixed with noise characters
    """

    doc = SimpleDocTemplate(
        NOISY_PDF_PATH,
        pagesize=letter,
        rightMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch
    )

    styles = getSampleStyleSheet()

    noisy_body = ParagraphStyle(
        "NoisyBody",
        parent=styles["Normal"],
        fontSize=9,
        spaceAfter=4,
        leading=13
    )

    noisy_header = ParagraphStyle(
        "NoisyHeader",
        parent=styles["Normal"],
        fontSize=7,
        textColor=colors.grey,
        spaceAfter=2
    )

    noisy_h1 = ParagraphStyle(
        "NoisyH1",
        parent=styles["Heading1"],
        fontSize=13,
        spaceAfter=6,
        spaceBefore=10
    )

    story = []

    # Repeated header boilerplate (simulates scanner header on every page)
    def add_noisy_header():
        story.append(Paragraph(
            "CONFIDENTIAL | ACME CORP | FY2023 | Page X of Y | "
            "DRAFT v3.2 | NOT FOR DISTRIBUTION | CONFIDENTIAL",
            noisy_header
        ))
        story.append(Paragraph(
            "--------------------------------------------------------------------"
            "--------------------------------------------------------------------",
            noisy_header
        ))

    def add_noisy_footer():
        story.append(Paragraph(
            "--------------------------------------------------------------------"
            "--------------------------------------------------------------------",
            noisy_header
        ))
        story.append(Paragraph(
            "This document is confidential. ACME Corporation. All rights reserved. "
            "FY2023 Annual Report DRAFT. Unauthorized reproduction prohibited. "
            "ACME Corp | CIK 0001234567 | NASDAQ: ACME | FY2023",
            noisy_header
        ))

    # -----------------------------------------------------------------------
    # SECTION 1 — Noisy Cover
    # -----------------------------------------------------------------------
    add_noisy_header()
    story.append(Paragraph(
        "A C M E   C O R P O R A T l O N   -   ANNUA1   F1NANC1AL   REPOR7   2O23",
        styles["Title"]
    ))
    story.append(Paragraph(
        "Fi$cal Year Ended Decernber 31, 2O23   ||   DRAFT COPY   ||   v3.2",
        noisy_body
    ))
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph(
        "T1cker: ACME  |  Exc hange: NASD AQ  |  ClK: OOO1234567  |  "
        "SIC Code: 3674  |  State: DE  |  Fiscal Year End: 12/31",
        noisy_body
    ))
    add_noisy_footer()
    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # SECTION 2 — Noisy Executive Summary
    # -----------------------------------------------------------------------
    add_noisy_header()
    story.append(Paragraph("1.  Executlve   Summ4ry", noisy_h1))
    story.append(Paragraph(
        "ACME Corporat1on del1vered str0ng f1nanc1al perf0rmance 1n f1scal year 2023, "
        "w1th t0tal revenue reach1ng $4,820 m1ll1on ,  represent1ng a  12.3%  1ncrease  "
        "c0mpared t0  $4,292  m1ll1on  1n  f1scal  year  2022 .  Net  1nc0me  grew  by  "
        "18.5%  t0  $724  m1ll1on  fr0m $611  m1ll1on  1n  the  pr10r  year.",
        noisy_body
    ))
    story.append(Paragraph(
        "Gr0ss pr0f1t marg1n 1mpr0ved t0 38.4% 1n 2023 fr0m 36.1% 1n 2022, dr1ven by "
        "0perat10nal eff1c1ency pr0grams and fav0rable pr0duct m1x.",
        noisy_body
    ))
    story.append(Paragraph(
        "CONFIDENTIAL | ACME CORP | FY2023 | DRAFT",
        noisy_header
    ))
    story.append(Paragraph(
        "The c0mpany generated $892 m1ll10n 1n free cash fl0w dur1ng 2023, enab l1ng "
        "c0nt1nued 1nvestment 1n research  and  devel0pment  ($345  m1ll10n) ,  strate g1c "
        "acqu1s1t10ns ($210 m1ll10n) ,  and  return  0f  cap1tal  t0  sharehold ers.",
        noisy_body
    ))

    # Noisy table — misaligned, mixed spacing
    story.append(Paragraph("Key   F1nanc1al   H1ghl1ghts  (DRAFT)", noisy_h1))

    noisy_highlights = [
        ["Metr1c", "FY  2O23", "FY 2O22", "Chng"],
        ["T0tal Rev ($M)", "$ 4,82O", "  $4,292", "+12.3 %"],
        ["Gr0ss Prft ($M)", "1 ,851", "1,549", " +19.5%"],
        ["Op Inc0me  ($M)", "984", "823", "+19.6%"],
        ["Net  Inc ($M)", "724", " 611", "18.5%"],
        ["EPS (Di l)", "$8.42", "7.11", "+18.4 %"],
        ["FCF   ($M)", "892", "743", " +20.1%"],
        ["Gr Mgn%", "38.4 %", "36.1%", "+230bp s"],
    ]

    noisy_table = Table(
        noisy_highlights,
        colWidths=[2.3 * inch, 1.2 * inch, 1.2 * inch, 1.0 * inch]
    )
    noisy_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.HexColor("#f5f5f5"), colors.white]),
    ]))
    story.append(noisy_table)
    story.append(Paragraph(
        "Tabl e 1: Key H1ghl1ghts -- FY2O23 vs FY2O22 (see note s on p. 47)",
        noisy_header
    ))
    add_noisy_footer()
    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # SECTION 3 — Noisy Income Statement
    # -----------------------------------------------------------------------
    add_noisy_header()
    story.append(Paragraph("2.  C0ns0l1dated   Inc0me   Statement", noisy_h1))
    story.append(Paragraph(
        "CONFIDENTIAL | ACME CORP | FY2023 | Page X of Y | DRAFT v3.2",
        noisy_header
    ))
    story.append(Paragraph(
        "The f0ll0w1ng presents c0ns0l1dated  1nc0me  statem ent  f0r  f1scal  "
        "years  2023,  2022,  and  2021.  F1gures  1n  USD  m1ll10ns  unless  "
        "0therw1se  stated.  See  N0tes  t0  F1nanc1al  Statements  0n  pages  "
        "48-72  f0r  additi0nal  1nf0rmat10n.",
        noisy_body
    ))

    noisy_income = [
        ["1tem", "FY 2O23\n($M)", "FY 2O22\n($M)", "FY 2O21\n($M)"],
        ["Pr0duct Rev", "3,614", "3,21 5", "2,89O"],
        ["Serv1ce Rev", "1,2O6", "1,O77", "943"],
        ["T0tal  Revenue", "4,82O", "4,292", "3,833"],
        ["C0GS", "( 2,969)", "(2,743 )", "(2,5O1)"],
        ["Gr0ss  Pr0f1t", "1,851", "1,549", "1,332"],
        ["R&D Exp", "(345)", "( 298)", "(261)"],
        ["S&M Exp", "(412)", "(391)", "(358)"],
        ["G&A", "(11O)", "(98)", "(87)"],
        ["Restructur1ng", "—", "(27)", "—"],
        ["Op  Inc0me", "984", "735", "626"],
        ["Interest Inc", "42", "28", "19"],
        ["Interest Exp", "(68)", "( 52)", "(41)"],
        ["Tax Exp", "(248)", "(1O8)", "(132)"],
        ["Net   Inc0me", "724", "611", "469"],
    ]

    noisy_income_table = Table(
        noisy_income,
        colWidths=[2.5 * inch, 1.1 * inch, 1.1 * inch, 1.1 * inch]
    )
    noisy_income_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#555555")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#fafafa")]),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(noisy_income_table)
    story.append(Paragraph(
        "Tabl e 2: 1nc0me  Stat ement  -- see  als0  exh1b1t  A  and  B  and  n0te s  48-52",
        noisy_header
    ))

    add_noisy_footer()
    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # SECTION 4 — Noisy Risk Factors (duplicate boilerplate)
    # -----------------------------------------------------------------------
    add_noisy_header()
    story.append(Paragraph("5.  R1sk   Fact0rs", noisy_h1))

    boilerplate = (
        "Th1s sect10n c0nta1ns f0rward-l00k1ng statements. "
        "Actual results may d1ffer mater1ally. "
        "ACME Corp. All r1ghts reserved. DRAFT COPY. NOT FOR DISTRIBUTION. "
    )

    story.append(Paragraph(boilerplate, noisy_header))

    story.append(Paragraph(
        "5.1   Market   R1sk",
        ParagraphStyle("nh2", parent=styles["Heading2"], fontSize=11)
    ))
    story.append(Paragraph(
        "ACME C0rp0rat10n 1s exp0sed t0 market r1sk pr1mar1ly thr0ugh changes "
        "1n 1nterest rates and f0re1gn currency exchange rates. Appr0x1mately "
        "32% 0f 0ur revenue 1s generated 0uts1de the Un1ted States ,  mak1ng us "
        "suscept1ble t0 currency fluctuat10n 1mpacts. A 10% adverse m0vement "
        "1n f0re1gn exchange rates w0uld reduce annual revenue by appr0x1mately "
        "$154 m1ll10n based 0n FY2023 revenue levels.",
        noisy_body
    ))

    story.append(Paragraph(boilerplate, noisy_header))

    story.append(Paragraph(
        "5.2   C0mpet1t10n   R1sk",
        ParagraphStyle("nh2b", parent=styles["Heading2"], fontSize=11)
    ))
    story.append(Paragraph(
        "The markets 1n wh1ch we 0perate are h1ghly c0mpet1t1ve and rap1dly "
        "ev0lv1ng. Key c0mpet1t0rs 1nclude TechG1ant C0rp, Inn0vate 1nc, and "
        "several emerg1ng c0mpan1es. 0ur market share 1n the c0re pr0duct "
        "segment stands at 23.4% as 0f December 2023, d0wn fr0m 24.1% "
        "1n December 2022.",
        noisy_body
    ))

    story.append(Paragraph(boilerplate, noisy_header))

    story.append(Paragraph(
        "5.3   0perat10nal   R1sk",
        ParagraphStyle("nh2c", parent=styles["Heading2"], fontSize=11)
    ))
    story.append(Paragraph(
        "0ur 0perat10ns depend 0n c0mplex gl0bal supply cha1ns. D1srupt10ns "
        "due t0 ge0p0l1t1cal events, natural d1sasters, 0r suppl1er fa1lures "
        "c0uld mater1ally 1mpact 0ur ab1l1ty t0 del1ver pr0ducts. We ma1nta1n "
        "safety st0ck equ1valent t0 appr0x1mately 45 days 0f pr0duct10n.",
        noisy_body
    ))

    story.append(Paragraph(boilerplate, noisy_header))
    add_noisy_footer()
    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # SECTION 5 — Noisy Balance Sheet
    # -----------------------------------------------------------------------
    add_noisy_header()
    story.append(Paragraph("3.  Bal ance   Sheet   (Sel ected)", noisy_h1))
    story.append(Paragraph(
        "CONFIDENTIAL | ACME CORP | FY2023 | DRAFT v3.2 | NOT FOR DISTRIBUTION",
        noisy_header
    ))

    noisy_balance = [
        ["1tem", "Dec 31, 2O23", "Dec 31, 2O22"],
        ["Cash & Equ1v", "1,243", "987"],
        ["Sh0rt-term 1nv", "456", "312"],
        ["Accts Rec, net", "634", "578"],
        ["1nvent0ry", "289", "3O1"],
        ["T0tal  Curr  Assets", "2,7O9", "2,252"],
        ["PP&E, net", "1,834", "1,712"],
        ["G00dw1ll", "923", "923"],
        ["1ntang1bles, net", "412", "487"],
        ["T0TAL   ASSETS", "6,268", "5,7O6"],
        ["Accts Pay", "412", "389"],
        ["Sh0rt-term Debt", "2OO", "15O"],
        ["T0tal  Curr  L1ab", "1,042", "928"],
        ["L0ng-term Debt", "1,2OO", "1,35O"],
        ["T0TAL   L1AB1L1T1ES", "2,5O9", "2,5O8"],
        ["Reta1ned  Earn1ngs", "2,143", "1,599"],
        ["T0TAL   EQU1TY", "3,759", "3,198"],
        ["T0T  L1AB  +  EQU1TY", "6,268", "5,7O6"],
    ]

    noisy_bal_table = Table(
        noisy_balance,
        colWidths=[3.0 * inch, 1.4 * inch, 1.4 * inch]
    )
    noisy_bal_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#444444")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#f5f5f5")]),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(noisy_bal_table)
    story.append(Paragraph(
        "Tabl e 3: Bal ance Sheet (sel ected l1nes) -- f0r f ull det a1ls see pp. 38-44",
        noisy_header
    ))

    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph(boilerplate * 2, noisy_header))
    story.append(Paragraph(
        "ACME Corporation Annual Report FY2023 DRAFT | "
        "This document contains forward-looking statements | "
        "ACME Corp | NASDAQ: ACME | CIK 0001234567 | "
        "All figures in USD millions unless noted | CONFIDENTIAL DRAFT",
        noisy_header
    ))

    add_noisy_footer()

    doc.build(story)
    print(f"  NOISY PDF created: {NOISY_PDF_PATH}")


# ===========================================================================
# MAIN
# ===========================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  CREATING SYNTHETIC TEST PDFs")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\n[1/2] Building CLEAN financial report PDF...")
    try:
        build_clean_pdf()
        print("      STATUS: SUCCESS")
    except Exception as e:
        print(f"      STATUS: FAILED — {e}")

    print("\n[2/2] Building NOISY financial report PDF...")
    try:
        build_noisy_pdf()
        print("      STATUS: SUCCESS")
    except Exception as e:
        print(f"      STATUS: FAILED — {e}")

    print("\n" + "=" * 60)
    print("  VERIFICATION")
    print("=" * 60)

    for label, path in [
        ("CLEAN PDF", CLEAN_PDF_PATH),
        ("NOISY PDF", NOISY_PDF_PATH)
    ]:
        if os.path.exists(path):
            size_kb = os.path.getsize(path) / 1024
            print(f"  {label:<12} EXISTS | Size: {size_kb:.1f} KB | Path: {path}")
        else:
            print(f"  {label:<12} MISSING — check errors above")

    print("\n  DONE — ready for BATCH 1\n")

