import sys, asyncio
from playwright.async_api import async_playwright
async def main(html, png, scale):
    async with async_playwright() as p:
        b = await p.chromium.launch(channel="chrome")
        pg = await b.new_page(device_scale_factor=float(scale), viewport={"width": 1100, "height": 900})
        await pg.goto("file:///" + html.replace("\\", "/"))
        await pg.wait_for_timeout(300)
        await (await pg.query_selector("#fig")).screenshot(path=png)
        await b.close()
asyncio.run(main(*sys.argv[1:4]))
