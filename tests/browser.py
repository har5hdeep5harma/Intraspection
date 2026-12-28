import csv
import logging
import os
import sys
import threading
from base64 import b64decode
from pathlib import Path

sys.path.insert(0, ".")

from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server

from app import app, models

logging.getLogger("werkzeug").disabled = True
print(list(models))
server = make_server("127.0.0.1", 5127, app)
threading.Thread(target=server.serve_forever, daemon=True).start()

out = Path("docs/visual-assets")
out.mkdir(exist_ok=True)
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROMIUM"))

    errors = []
    for device, width, height, scale in [
        ("desktop", 1440, 960, 2),
        ("mobile", 390, 844, 2),
    ]:
        page = b.new_page(
            viewport={"width": width, "height": height},
            device_scale_factor=scale,
            reduced_motion="reduce",
        )
        page.set_default_timeout(6500)
        page.on("pageerror", lambda e: errors.append(str(e)))

        def capture(name, full=True, page=page, device=device):
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), (
                name
            )
            page.evaluate("document.fonts.ready")
            page.screenshot(path=out / (name + "-" + device + ".png"), full_page=full)
            if Path("venv/node_modules/axe-core/axe.min.js").exists():
                page.add_script_tag(path="venv/node_modules/axe-core/axe.min.js")
                violations = page.evaluate(
                    "async()=> (await axe.run()).violations.map(v=>[v.id,v.nodes[0].target])"
                )
                if violations:
                    errors.append([name, violations])

        for route, count in [
            ("", 0),
            ("predict", 5),
            ("disparity", 6),
            ("profiling", 10),
        ]:
            assert page.goto("http://127.0.0.1:5127/" + route).ok
            print(
                device,
                route,
                page.evaluate(
                    "performance.getEntriesByType('navigation')[0].loadEventEnd"
                ),
                page.evaluate("document.body.scrollHeight"),
                flush=True,
            )
            assert page.evaluate("document.compatMode") == "CSS1Compat"
            capture(route or "home")
            if not route:
                capture("landing", False)
                assert page.get_by_label("Play animation").is_visible()
                page.click("#menu summary")
                assert page.locator("nav > a").all_text_contents() == [
                    "Home",
                    "Anxiety Prediction",
                ]
                assert page.locator("#menu a:visible").all_text_contents() == [
                    "Disparity Calculator",
                    "Psychological Profiling",
                ]
                assert (
                    page.locator(".hero .primary").get_attribute("href") == "/predict"
                )
                page.keyboard.press("Escape")
                assert not page.locator("#menu").evaluate("el=>el.open")
                page.click("#theme")
                assert page.locator("html.dark").count()
                if device == "desktop":
                    capture("dark")
                page.click("#pause")
                page.wait_for_timeout(250)
                page.get_by_label("Pause animation").click()
                assert page.get_by_label("Play animation").is_visible()
                page.click("#theme")
                assert page.locator("#about tbody a").count() == 5
                page.locator("#about tbody a").filter(has_text="XGBoost").click()
                assert (
                    page.locator("input[name=model]:checked").input_value() == "xgboost"
                )
                page.locator('nav > a[href="/predict"]').click()
                assert (
                    page.locator("input[name=model]:checked").input_value()
                    == "random_forest"
                )
                continue
            if route == "predict" and device == "desktop":
                with open("data/anxiety_dataset.csv", encoding="utf-8-sig") as f:
                    expected = sorted({row["Occupation"] for row in csv.DictReader(f)})
                assert (
                    expected
                    == page.locator("#occupation_encoded option").all_text_contents()
                )
                assert len(models) == 5
                for name in models:
                    result = page.evaluate(
                        """async name=>{
      const data=Object.fromEntries(new FormData(document.querySelector('form')))
      data.model=name
      return (await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)})).json()
      }""",
                        name,
                    )
                    assert result.get("model_used") == name and isinstance(
                        result["prediction"], (float, int)
                    ), result
                    print(name, result["prediction"])
            for i in range(count):
                if route == "profiling":
                    page.locator("section:visible input").first.press("ArrowRight")
                if route == "disparity" and i == 3:
                    page.locator("#desired_intelligence").press("End")
                if i == 2:
                    page.click("#prev")
                    page.click("[type=submit]")
                    capture(route + "-step")
                if route == "predict" and i == 1:
                    page.fill("#age", "12")
                    page.click("[type=submit]")
                    assert page.locator("#age:invalid").count()
                    page.fill("#age", "30")
                if i == count - 1 and route == "predict":
                    page.route(
                        "**/api/predict", lambda r: r.fulfill(status=503), times=1
                    )
                    page.click("[type=submit]")
                    page.wait_for_selector("[role=alert]:visible")
                page.click("[type=submit]")
            page.wait_for_selector("#results:visible")
            if route == "disparity":
                assert "1.14 points" in page.inner_text("#report")
                assert page.locator("tr").count() == 15
            if route == "profiling":
                assert "110 pts" in page.text_content("#report"), page.inner_text(
                    ".barlabel"
                )
            capture(route + "-results")
            page.click("#edit")
            for _ in range(count):
                page.click("[type=submit]")
            page.click("#reset")
            assert page.locator("form section").first.is_visible()
        page.close()
    page = b.new_page()
    page.on("pageerror", lambda e: errors.append(str(e)))
    for route in ["", "predict", "disparity", "profiling"]:
        page.goto("http://127.0.0.1:5127/" + route)
        if not route:
            page.get_by_label("Pause animation").click()
            page.evaluate(
                """()=>{const c=document.querySelector('canvas');c.width=2520;c.height=2160;draw(c)}"""
            )

            (out / "reflection.png").write_bytes(
                b64decode(
                    page.evaluate(
                        "document.querySelector('canvas').toDataURL().split(',')[1]"
                    )
                )
            )
            (Path("static") / "reflection.webp").write_bytes(
                b64decode(
                    page.evaluate("""()=>{
            const c=document.querySelector('canvas'); c.width=840;c.height=720;draw(c);
            return c.toDataURL('image/webp',.84).split(',')[1]}""")
                )
            )
        page.evaluate("document.fonts.ready")
        for width in [320, 375, 768, 821, 1024, 1280]:
            page.set_viewport_size({"width": width, "height": 850})
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), (
                width,
                route,
            )
    page.add_init_script("HTMLCanvasElement.prototype.getContext=()=>null")
    page.goto("http://127.0.0.1:5127/")
    assert page.locator("figure img").evaluate("img=>img.naturalWidth>0")
    print("issues", errors)
    b.close()
    assert not errors
