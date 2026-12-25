"""Drives the editor in a browser: python test_app.py AGREE_SERVICE [SCREENSHOT_DIR]. Needs playwright and a Chrome; checks that the two editors follow each other and that errors show in both."""
import pathlib, subprocess, sys
from playwright.sync_api import sync_playwright

here = pathlib.Path(__file__).resolve().parent; service = sys.argv[1]; shots = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else None
server = subprocess.Popen([sys.executable, "-I", str(here.parent / "server.py"), "--service", service, "--port", "0"], stdout=subprocess.PIPE, text=True)
url = server.stdout.readline().split()[-1]; passed = 0


def ok(name, cond, detail=""):
    global passed
    if not cond:
        raise AssertionError(f"{name} {detail}")
    passed += 1; print("ok", name)


try:
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome"); page = b.new_page(viewport={"width": 1500, "height": 860}); errors = []
        page.on("pageerror", lambda e: errors.append(str(e))); page.on("console", lambda m: errors.append(m.text) if m.type == "error" and "favicon" not in m.text else None)
        page.goto(url); page.wait_for_selector(".node"); page.wait_for_function("document.querySelector('#status').textContent !== ''")
        text = lambda: page.evaluate("agree.editor.state.doc.toString()"); model = lambda: page.evaluate("agree.state.model"); shot = lambda n: shots and page.screenshot(path=str(shots / f"{n}.png"))
        def write(t):
            page.evaluate("t => agree.editor.dispatch({changes:{from:0,to:agree.editor.state.doc.length,insert:t}})", t); page.wait_for_timeout(500)
        start = text(); shot("1_both")
        ok("the demo has no errors", page.inner_text("#status") == "No errors", page.inner_text("#status"))
        ok("X W + B is a Linear", any(o["type"] == "Linear" for o in model()["operations"]))
        # program -> graph
        write(start.replace("out: AdamW", "extra := max_b (y - target)[b,k]\nout: AdamW")); ok("a statement typed in the program is a node of the graph", page.locator('.node[data-name="extra"]').count() == 1, page.inner_text("#problems"))
        # errors in both
        write(start.replace("hidden V", "hidden W")); shot("2_error")
        ok("a shape error marks the node", page.locator('.node.error[data-name="y"], .node.error').count() >= 1); ok("and the line", page.locator(".line-error").count() >= 1); ok("and the list", page.locator("#problems button").count() >= 1)
        write(start.replace("(y - target)²", "(y / target)²")); ok("dividing by a tensor marks the statement and its node", "division by a tensor" in page.inner_text("#problems") and page.locator('.node.error[data-name="loss"]').count() == 1 and page.locator(".line-error").count() == 1)
        write(start); ok("correcting it clears both", page.locator(".line-error").count() == 0 and page.locator(".node.error").count() == 0 and page.inner_text("#status") == "No errors")
        # graph -> program
        page.click('[data-tab=graph]'); page.wait_for_timeout(200); page.click('.node[data-name="hidden"] rect'); page.click('#operators button:text-is("Square")'); page.wait_for_timeout(500)
        ok("an operator added in the graph is a statement of the program", "squareOut := hidden²" in text(), text()); shot("3_graph")
        page.fill('#inspector label:has-text("Name") input', "energy"); page.press('#inspector label:has-text("Name") input', "Enter"); page.wait_for_timeout(500); ok("renaming a node renames it in the program", "energy := hidden²" in text(), text())
        page.fill('#inspector label:has-text("Name") input', "bad_name"); page.press('#inspector label:has-text("Name") input', "Enter"); page.wait_for_timeout(200); ok("a name with an underscore is refused", "variablesLikeThis" in page.inner_text("#inspector"))
        src = page.locator('.node[data-name="V"] .port').bounding_box(); dst = page.locator('.node[data-name="energy"] rect').bounding_box()
        page.mouse.move(src["x"] + 5, src["y"] + 5); page.mouse.down(); page.mouse.move(dst["x"] + 30, dst["y"] + 15, steps=6); page.mouse.up(); page.wait_for_timeout(500)
        ok("an edge drawn in the graph reaches the program, and its error shows in both", "energy := Square(hidden, V)" in text() and page.locator('.node.error[data-name="energy"]').count() == 1 and page.locator("#problems button").count() >= 1, text() + page.inner_text("#problems"))
        page.locator('.node[data-name="energy"] rect').click(); page.focus("#graph"); page.keyboard.press("Delete"); page.wait_for_timeout(500); ok("deleting the node restores the program", "energy" not in text() and page.inner_text("#status") == "No errors", text())
        page.evaluate("agree.graph.select({name:'loss'})"); page.evaluate("agree.graph.select(null)"); page.click("text=Add an optimizer"); page.wait_for_timeout(500); ok("several optimizers, each with its own name", "AdamW(loss)" in text() and "AdamW2 := AdamW(loss)" in text(), text())
        name = page.locator('#inspector label:has-text("Name") input').nth(2); name.fill("slow"); name.press("Enter"); page.wait_for_timeout(500); ok("renaming an optimizer", "slow := AdamW(loss)" in text(), text()); page.click("text=Remove slow"); page.wait_for_timeout(400); ok("removing it", "slow" not in text())
        # axis sizes and constants, on the right
        write("program axes:\nin: static X [b,m];\npar: rand W [m,h]\n     zero gradless C [1,h];\nY := X W + C\nout: Y\n"); ok("an axis without a size is an error", "size of the axis" in page.inner_text("#problems"))
        for axis, size in (("m", 2), ("h", 3)):
            page.fill(f'input[aria-label="size of {axis}"]', str(size)); page.press(f'input[aria-label="size of {axis}"]', "Enter"); page.wait_for_timeout(400)
        ok("sizes given in the palette", page.inner_text("#status") == "No errors" and model()["axes"] == {"m": 2, "h": 3}, page.inner_text("#problems")); ok("the names stay in the shapes", model()["parameters"][0]["shape"] == ["m", "h"])
        page.click('.node[data-name="C"] rect'); page.click('#inspector >> text="Zeros"'); page.wait_for_timeout(400); page.fill('input[aria-label="cell 0, 1"]', "2.5"); page.press('input[aria-label="cell 0, 1"]', "Enter"); page.wait_for_timeout(400)
        ok("a cell of a constant", model()["data"]["C"] == [[0, 2.5, 0]], model().get("data")); shot("10_constant"); ok("the program is untouched", "C [1,h]" in text())
        page.set_input_files('#inspector input[type=file]', {"name": "c.csv", "mimeType": "text/csv", "buffer": b"0,0,1.5\n0, 2, -3\n"}); page.wait_for_timeout(500); ok("cells from a coordinate CSV", model()["data"]["C"] == [[1.5, 0, -3]], model()["data"])
        # run and compiled view
        write(start); page.click('[data-tab=graph]')
        for n in ("X", "target"):
            page.evaluate("n => agree.graph.select({name:n})", n); page.click("text=Random values"); page.wait_for_timeout(400)
        page.click("#run"); page.wait_for_function("document.querySelector('#run').textContent === 'Run' && document.querySelector('#log').textContent.includes('run finished')", timeout=20000)
        ok("the dashboard draws the loss, the gradient norm and the histograms", page.locator("#pane-dashboard .card").count() == 4, page.locator("#pane-dashboard .card").count()); page.click("#run"); page.wait_for_function("document.querySelector('#run').textContent === 'Run' && agree.dashboard.runs.length === 2 && !agree.dashboard.runs[1].live", timeout=20000); page.wait_for_timeout(300)
        page.locator("#pane-dashboard .card svg").first.hover(); page.wait_for_timeout(100); ok("a second run is compared with the first, and hovering reads both", page.locator(".chart-tip tr").count() == 3, page.inner_text(".chart-tip")); ok("in every card at once", page.locator('.cross[visibility="visible"]').count() == 2); shot("9_dashboard")
        with page.expect_download() as d:
            page.click("text=Save shown runs")
        csv = d.value.path(); before = page.evaluate("agree.dashboard.runs.map(r => r.points.length)"); page.set_input_files("#pane-dashboard input[type=file]", {"name": "runs.csv", "mimeType": "text/csv", "buffer": pathlib.Path(csv).read_bytes()}); page.wait_for_timeout(400)
        ok("runs saved as CSV load again", page.evaluate("agree.dashboard.runs.map(r => r.points.length)") == before * 2)
        page.click('[data-tab=compiled]'); page.wait_for_selector("#compiled svg"); ok("the compiled graph shows the nodes", page.locator("#compiled g.node").count() >= 5)
        page.hover('#compiled g.node[data-name="hidden"]'); page.wait_for_selector("#preview canvas"); shot("4_compiled"); page.wait_for_timeout(100); ok("hovering a tracked tensor shows its values", "step 199" in page.inner_text("#preview"), page.inner_text("#preview"))
        page.click('#compiled g.node[data-name="hidden"]'); ok("clicking keeps it open with the cell table", page.locator("#preview .boxed th").all_inner_texts() == ["Dimension 0", "Dimension 1", "Cell value"]); page.locator("#preview input[type=range]").fill("0"); ok("and the values of another step", "step 0" in page.inner_text("#preview")); shot("11_pinned"); page.click("#preview >> text=Close")
        page.hover('#compiled g.node[data-name="X"]'); ok("hovering a constant shows its values", "constant" in page.inner_text("#preview")); page.click('[data-tab=log]'); shot("5_log")
        # a YAML file
        page.click('[data-tab=both]'); page.set_input_files("#file", str(here.parents[4] / "config" / "recurrence.yaml")); page.wait_for_timeout(900)
        ok("a YAML file opens as a program and as a graph", "  hs[t] := tanh(hs[t-1] W + Xs[t] U)" in text() and page.locator(".edge.feedback").count() == 1 and page.inner_text("#status") == "No errors", text() + page.inner_text("#problems")); shot("6_yaml")
        page.set_input_files("#file", str(here.parents[4] / "config" / "model.yaml")); page.wait_for_timeout(900); ok("names with underscores are renamed", "SharedLinear := Conv1D(XInput, KConvHidden) WShared + BShared" in text(), text()); shot("7_model")
        # typing
        write("program p:\nin: static A [i,j];\n"); page.click(".cm-content"); page.keyboard.press("Control+End"); page.keyboard.type("Y := \\sum "); ok("a LaTeX spelling becomes its symbol", "Y := Σ " in text(), text())
        page.keyboard.type("A"); page.wait_for_timeout(700); ok("suggestions drop down while typing", page.locator(".cm-tooltip-autocomplete li").count() > 0); shot("8_typing")
        ok("no script errors", not errors, str(errors)); b.close()
    print(passed, "checks passed")
finally:
    server.terminate()
