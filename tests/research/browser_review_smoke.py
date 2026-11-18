"""Manual browser smoke: run with the development environment, not the CPU lock."""

import json
import io
from pathlib import Path

from playwright.sync_api import sync_playwright
from PIL import Image, ImageStat

ROOT=Path(__file__).resolve().parents[2]
PACKET=ROOT/'data/reviews/regions_v3_20261115'
OUTPUT=ROOT/'data/reports/method_freeze/browser_smoke'


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,args=['--no-sandbox'])
        page=browser.new_page(viewport={'width':1280,'height':900})
        errors=[]
        page.on('pageerror',lambda error:errors.append(str(error)))
        page.goto((PACKET/'index.html').as_uri())
        page.wait_for_function("document.querySelector('canvas').width>300")
        assert page.evaluate('state.frames.every(f=>f.faces.length===0&&f.persons.length===0&&!f.reviewed)')
        page.locator('#reviewer').fill('Browser smoke only; not a human annotation')
        box=page.locator('canvas').bounding_box()
        page.mouse.move(box['x']+40,box['y']+40);page.mouse.down()
        page.mouse.move(box['x']+120,box['y']+140);page.mouse.up()
        page.locator('input[value="person"]').check()
        for x,y in [(30,30),(140,30),(140,180),(30,180)]:
            page.mouse.click(box['x']+x,box['y']+y)
        page.locator('#close').click();page.locator('#reviewed').check()
        with page.expect_download() as download:
            page.locator('#export').click()
        exported=OUTPUT/'synthetic_browser_test_NOT_HUMAN.json'
        download.value.save_as(exported)
        value=json.loads(exported.read_text())
        assert value['frames'][0]['reviewed'] and len(value['frames'][0]['faces'])==1
        assert len(value['frames'][0]['persons'])==1
        page.reload();page.wait_for_function("document.querySelector('canvas').width>300")
        assert page.locator('#reviewed').is_checked()
        page.screenshot(path=str(OUTPUT/'desktop.png'),full_page=True)
        page.locator('#next').click()
        assert not page.locator('#reviewed').is_checked()
        page.locator('#import').set_input_files(exported)
        assert page.evaluate('state.frames[0].faces.length')==1
        page.set_viewport_size({'width':390,'height':844})
        page.screenshot(path=str(OUTPUT/'mobile.png'),full_page=True)
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        pixels=Image.open(io.BytesIO(page.locator('canvas').screenshot())).convert('RGB')
        assert max(ImageStat.Stat(pixels).stddev)>5
        assert not errors,errors
        # Synthetic evidence must not contaminate the user's local review state.
        page.evaluate('localStorage.clear()')
        browser.close()
    print('Browser smoke passed: desktop/mobile, drawing, persistence, export/import, no prefilled labels')


if __name__=='__main__':main()
