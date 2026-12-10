import { chromium } from 'playwright';
import fs from 'fs';
import path from 'path';

const outDir = path.resolve('assets/ui_live');
fs.mkdirSync(outDir, { recursive: true });

const browser = await chromium.launch({ headless: true });
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });

await page.goto('http://localhost:5174', { waitUntil: 'networkidle' });
await page.waitForTimeout(1000);

// 1. Medical Query first so DB/session metrics are populated
await page.locator('a:has-text("Medical Query")').first().click();
await page.waitForTimeout(600);
await page.screenshot({ path: path.join(outDir, '02_query_empty.png') });

const qInput = page.locator('textarea, input[type="text"]').first();
await qInput.fill('Can Metformin cause Vitamin B12');
await page.waitForTimeout(200);
await page.screenshot({ path: path.join(outDir, '03a_query_typing.png') });
await qInput.fill('Can Metformin cause Vitamin B12 deficiency?');
await page.waitForTimeout(200);
await page.screenshot({ path: path.join(outDir, '03_query_typed.png') });

await page.locator('button[type="submit"], button:has-text("Verify")').first().click();
await page.waitForSelector('text=/SUPPORTED|CONTRADICTED|INSUFFICIENT/i', { timeout: 90000 });
await page.waitForTimeout(1200);
await page.screenshot({ path: path.join(outDir, '04_query_result.png') });

// Expand first claim card button
const expandBtn = page.locator('button:has-text("C001"), div:has-text("C001") >> xpath=ancestor::div[contains(@class,"card") or contains(@class,"border")]//button').first();
if (await expandBtn.count() > 0) {
  await expandBtn.click();
  await page.waitForTimeout(700);
} else {
  // Fallback: click the C001 card header row
  await page.locator('text=C001').first().click();
  await page.waitForTimeout(700);
}
await page.screenshot({ path: path.join(outDir, '05_query_claim_expanded.png') });

// 2. Dashboard (now populated!)
await page.locator('a:has-text("Dashboard")').first().click();
await page.waitForTimeout(1500);
await page.screenshot({ path: path.join(outDir, '01_dashboard.png') });

// 3. Claim Explorer -> wait for results
await page.locator('a:has-text("Claim Explorer")').first().click();
await page.waitForTimeout(600);
const ceInput = page.locator('input[type="text"], input[type="search"]').first();
if (await ceInput.count() > 0) {
  await ceInput.fill('metformin');
  await ceInput.press('Enter');
  await page.waitForTimeout(4500);
}
await page.screenshot({ path: path.join(outDir, '06_claim_explorer.png') });

// 4. Evaluation
await page.locator('a:has-text("Evaluation")').first().click();
await page.waitForTimeout(2000);
await page.screenshot({ path: path.join(outDir, '07_evaluation.png') });

// 5. Session History -> wait for sessions to load
await page.locator('a:has-text("Session History")').first().click();
await page.waitForTimeout(3500);
await page.screenshot({ path: path.join(outDir, '08_session_history.png') });

// 6. Source Explorer
await page.locator('a:has-text("Source Explorer")').first().click();
await page.waitForTimeout(1500);
await page.screenshot({ path: path.join(outDir, '09_source_explorer.png') });

// 7. System Monitor
await page.locator('a:has-text("System Monitor")').first().click();
await page.waitForTimeout(1500);
await page.screenshot({ path: path.join(outDir, '10_system_monitor.png') });

await browser.close();
console.log('All live UI screenshots updated');
