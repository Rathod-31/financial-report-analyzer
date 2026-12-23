"""Real-browser smoke. Start app on port 8505; optionally set CHROMIUM_EXECUTABLE."""
from playwright.sync_api import sync_playwright, expect
from pathlib import Path
import os

ROOT=Path(__file__).resolve().parents[1]
URL=os.environ.get("FRA_TEST_URL","http://127.0.0.1:8505")
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=os.getenv("CHROMIUM_EXECUTABLE") or None,headless=True,args=["--no-sandbox","--disable-dev-shm-usage","--no-proxy-server"])
    context=browser.new_context(viewport={"width":1440,"height":1060})
    page=context.new_page()
    page.goto(URL,wait_until="domcontentloaded")
    expect(page.get_by_text("Turn financial reports",exact=False)).to_be_visible(timeout=30000)
    expect(page.get_by_role("link",name="View on GitHub")).to_have_attribute("href","https://github.com/Rathod-31/financial-report-analyzer")
    page.screenshot(path="/tmp/fra-v2-landing.jpg",type="jpeg",quality=87)
    page.get_by_role("button",name="Open chat workspace").click()
    expect(page.get_by_text("You can ask general questions now",exact=False)).to_be_visible(timeout=30000)
    chat=page.locator('[data-testid="stChatInput"] textarea')
    def ask(question,expected):
        chat.fill(question); chat.press("Enter")
        expect(page.get_by_text(expected,exact=False).last).to_be_visible(timeout=45000)
    ask("Explain working capital","current assets minus current liabilities")
    page.locator('input[type="file"]').set_input_files([str(ROOT/"data/retailplus_2023.pdf"),str(ROOT/"data/techcorp_2023.pdf")])
    page.get_by_role("button",name="Index selected PDFs").click(timeout=30000)
    expect(page.get_by_text("Indexed retailplus_2023.pdf",exact=False)).to_be_visible(timeout=30000)
    ask("Compare revenue and net income for TechCorp and RetailPlus in 2023","28,500")
    expect(page.get_by_text("2,450",exact=False).last).to_be_visible()
    expect(page.get_by_text("12,500",exact=False).last).to_be_visible()
    expect(page.get_by_text("Absolute gap",exact=False).last).to_be_visible()
    page.screenshot(path="/tmp/fra-v2-comparison.jpg",type="jpeg",quality=87)
    ask("What was TechCorp's operating income in 2023?","3,562")
    ask("And 2022?","FY 2022")
    ask("Explain EBITDA","earnings before interest")
    ask("What was Apple's revenue in 2023?","Insufficient information")
    ask("What were the major business challenges and future plans?","Retrieved evidence")
    fresh=browser.new_context(viewport={"width":1440,"height":1060})
    page2=fresh.new_page(); page2.goto(URL)
    page2.get_by_role("button",name="Open chat workspace").click(timeout=30000)
    expect(page2.get_by_text("You can ask general questions now",exact=False)).to_be_visible(timeout=30000)
    page.get_by_role("button",name="Clear session documents & chat").click()
    expect(page.get_by_text("You can ask general questions now",exact=False)).to_be_visible(timeout=30000)
    browser.close()
    print("Browser smoke passed: chat with no PDF, two PDF upload, multi-company/multi-metric, follow-up, general, unsupported entity, narrative, fresh session, reset.")
