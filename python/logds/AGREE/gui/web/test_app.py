"""Drives the editor in a browser: python test_app.py AGREE_SERVICE [SCREENSHOT_DIR]. With TABLE=route_table.csv, BUILD (a CMake build with tune_routes) and PYTHON (with pandas, scikit-learn, torch) in the
environment, the decision model is also trained from that table (about 2 minutes). Needs playwright and a Chrome; checks that the two editors follow each other and that errors show in both."""
import json, os, pathlib, re, subprocess, sys, tempfile
from playwright.sync_api import sync_playwright

here = pathlib.Path(__file__).resolve().parent; service = sys.argv[1]; shots = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else None
state = tempfile.mkdtemp(); more = ["--build", os.environ["BUILD"]] if "BUILD" in os.environ else []
server = subprocess.Popen([sys.executable, "-I", str(here.parent / "server.py"), "--service", service, "--port", "0", *more], stdout=subprocess.PIPE, text=True, env={**os.environ, "XDG_STATE_HOME": state})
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
        start = text(); shot("1_both"); core = int((pathlib.Path(state) / "agree_editor/timing_core").read_text().split()[0]); ok("the timing core is shown", page.inner_text("#core") == f"core {core}", page.inner_text("#core"))
        rest = os.sched_getaffinity(server.pid); ok("and the server keeps off it", core not in rest or os.cpu_count() == 1, rest)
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
        write("program axes:\nin: static X [b,m];\npar: rand W [m,h]\n     zero gradless C [1,h];\nY := X W + C\nout: Y\n"); ok("an axis without a size compiles: the tensors give it", page.inner_text("#status") == "No errors" and model()["parameters"][0]["shape"] == ["m", "h"], page.inner_text("#problems")); ok("and its size is offered", page.locator('input[aria-label="size of m"]').get_attribute("placeholder") == "from the tensors")
        for axis, size in (("m", 2), ("h", 3)):
            page.fill(f'input[aria-label="size of {axis}"]', str(size)); page.press(f'input[aria-label="size of {axis}"]', "Enter"); page.wait_for_timeout(400)
        ok("sizes given in the palette", page.inner_text("#status") == "No errors" and model()["axes"] == {"m": 2, "h": 3}, page.inner_text("#problems")); ok("the names stay in the shapes", model()["parameters"][0]["shape"] == ["m", "h"])
        page.click('.node[data-name="C"] rect'); page.click('#inspector >> text="Zeros"'); page.wait_for_timeout(400); page.fill('input[aria-label="cell 0, 1"]', "2.5"); page.press('input[aria-label="cell 0, 1"]', "Enter"); page.wait_for_timeout(400)
        ok("a cell of a constant", model()["data"]["C"] == [[0, 2.5, 0]], model().get("data")); shot("10_constant"); ok("and shown in the program", "C [1,h] := [0, 2.5, 0]" in text(), text())
        page.set_input_files('#inspector input[type=file]', {"name": "c.csv", "mimeType": "text/csv", "buffer": b"0,0,1.5\n0, 2, -3\n"}); page.wait_for_timeout(500); ok("cells from a coordinate CSV", model()["data"]["C"] == [[1.5, 0, -3]], model()["data"])
        # fractions and matrices drawn in place
        page.click("[data-tab=both]")
        write("program m:\nin: static X [b,2];\npar: M := [1, 2; 3, 4]\n     zero B [1,2];\nh := (X M + B) / 2\ny := tanh(h) / 4 + 1\nout: y\n"); page.evaluate("agree.editor.contentDOM.blur()"); page.wait_for_timeout(300); shot("20_maths")
        ok("quotients are drawn as fractions", page.locator(".m-frac").count() == 2 and page.locator(".m-num").first.inner_text() == "X M + B", page.locator(".m-frac").all_inner_texts()); ok("cells as a matrix", page.locator(".m-cells > span").all_inner_texts() == ["1", "2", "3", "4"] and model()["data"]["M"] == [[1, 2], [3, 4]])
        page.locator(".m-matrix").click(); page.wait_for_timeout(200); ok("the text shows where the cursor is", page.locator(".m-matrix").count() == 0 and page.locator(".m-frac").count() == 2)
        page.evaluate("agree.editor.dispatch({changes:{from:agree.editor.state.doc.toString().indexOf('out:'),insert:'z := \\\\frac{y + 1}{8}\\n'}})"); page.wait_for_timeout(500); ok("LaTeX becomes the notation", "z := (y + 1) / 8\n" in text() and page.inner_text("#status") == "No errors", text())
        # run and compiled view
        write(start); page.click('[data-tab=graph]')
        for n in ("X", "target"):
            page.evaluate("n => agree.graph.select({name:n})", n); page.click("text=Random values"); page.wait_for_timeout(400)
        page.click("#run"); page.wait_for_function("document.querySelector('#run').textContent === 'Run' && document.querySelector('#log').textContent.includes('run finished')", timeout=20000); page.wait_for_timeout(1200)
        ok("the dashboard draws the loss, the gradient norm and the histograms", page.locator("#pane-dashboard .card").count() == 4, page.locator("#pane-dashboard .card").count()); page.click("#run"); page.wait_for_function("document.querySelector('#run').textContent === 'Run' && agree.dashboard.runs.length === 2 && !agree.dashboard.runs[1].live", timeout=20000); page.wait_for_timeout(300)
        page.locator("#pane-dashboard .card svg").first.hover(); page.wait_for_timeout(100); ok("a second run is compared with the first, and hovering reads both", page.locator(".chart-tip tr").count() == 3, page.inner_text(".chart-tip")); ok("in every card at once", page.locator('.cross[visibility="visible"]').count() == 2); shot("9_dashboard")
        with page.expect_download() as d:
            page.click("text=Save shown runs")
        csv = d.value.path(); before = page.evaluate("agree.dashboard.runs.map(r => r.points.length)"); page.set_input_files("#pane-dashboard input[type=file]", {"name": "runs.csv", "mimeType": "text/csv", "buffer": pathlib.Path(csv).read_bytes()}); page.wait_for_timeout(400)
        ok("runs saved as CSV load again", page.evaluate("agree.dashboard.runs.map(r => r.points.length)") == before * 2)
        page.click('[data-tab=compiled]'); page.wait_for_selector("#compiled svg"); ok("the compiled graph shows the nodes", page.locator("#compiled g.node").count() >= 5)
        log = page.evaluate("document.querySelector('#log').textContent"); ok("the run reports its core and the time of a step", f"runs on core {core}" in log and "per training step" in log and f"core {core}" in page.inner_text("#core"), log[:600])
        page.hover('#compiled g.node[data-name="hidden"]'); page.wait_for_selector("#preview canvas"); shot("4_compiled"); page.wait_for_timeout(100); ok("hovering a tracked tensor shows its values", "step 199" in page.inner_text("#preview"), page.inner_text("#preview"))
        page.click('#compiled g.node[data-name="hidden"]'); ok("clicking keeps it open with the cell table", page.locator("#preview .boxed th").all_inner_texts() == ["Dimension 0", "Dimension 1", "Cell value"]); page.locator("#preview input[type=range]").fill("0"); ok("and the values of another step", "step 0" in page.inner_text("#preview")); shot("11_pinned"); page.click("#preview >> text=Close")
        page.hover('#compiled g.node[data-name="X"]'); ok("hovering a constant shows its values", "constant" in page.inner_text("#preview")); page.click('[data-tab=log]'); shot("5_log")
        # tensors: a run needs every input; a file for each, chosen in a selector; what the run returns
        folder = pathlib.Path(tempfile.mkdtemp()); page.evaluate("agree.open('new.agree', 'program n:\\n')"); page.wait_for_timeout(500); (folder / "x.csv").write_text("0,0,1\n1,1,-2\n2,0,0.5\n"); (folder / "bad.csv").write_text("0,0,0,1\n"); write("program files:\nin: static X [b,2];\npar: rand with seed 1 W [2,3];\nlin := X W\ny := tanh(lin)\nloss := Σ y²\nout: AdamW(loss){lr=0.01}\n     lin\ntraining with 5 steps\n")
        page.click("#run"); page.wait_for_timeout(300); ok("a run without values asks for the tensors", page.get_attribute("body", "data-tab") == "tensors" and "X: no values" in page.inner_text("#status"), page.inner_text("#status"))
        path = page.locator('input[aria-label="file of X"]'); path.fill(str(folder / "bad.csv")); path.press("Enter"); page.locator("#pane-tensors h2").first.click(); page.wait_for_timeout(600); ok("a file that does not fit is refused with its reason", "line 1" in page.inner_text("#pane-tensors"), page.inner_text("#pane-tensors"))
        page.locator("#pane-tensors >> text=Choose").first.click(); page.wait_for_selector("#files .file"); page.click('#files .file:has-text("x.csv")'); page.wait_for_timeout(700); ok("a file chosen in the selector", "[3, 2], 3 cells" in page.inner_text("#pane-tensors") and model()["tensors"] == {"X": str(folder / "x.csv")}, page.inner_text("#pane-tensors")); shot("13_tensors")
        page.select_option('select[aria-label="return a tensor"]', "y"); page.wait_for_timeout(500); ok("any tensor can be returned", "     y\n" in text() and model()["outputs"] == ["lin", "y"], text())
        page.click("#run"); page.wait_for_function("!agree.state.running && Object.keys(agree.state.returned).length === 2", timeout=20000); page.click("[data-tab=tensors]"); page.wait_for_timeout(300); page.locator('#pane-tensors tr:has(th:text-is("lin")) >> text=View').click(); ok("and is seen after the run", "lin [3, 3]" in page.inner_text("#preview"), page.inner_text("#preview")); shot("14_returned"); page.click("#preview >> text=Close")
        # testing: the forward pass with the trained parameters
        trained = page.evaluate("agree.state.returned.lin.data"); runs = page.evaluate("agree.dashboard.runs.length"); page.uncheck("#train"); page.click("#run"); page.wait_for_function("!agree.state.running && document.querySelector('#status').textContent.startsWith('test')", timeout=20000)
        ok("testing uses the trained model and trains nothing", page.evaluate("agree.state.returned.lin.data") == trained and page.evaluate("agree.dashboard.runs.length") == runs)
        page.click("[data-tab=tensors]"); page.select_option('select[aria-label="parameters start from"]', ""); page.click("#run"); page.wait_for_timeout(1500); ok("or the first values", page.evaluate("agree.state.returned.lin.data") != trained)
        page.check("#train"); write(text().replace("5 steps", "1000000 steps")); page.click("#run"); page.wait_for_timeout(1500)
        other = page.evaluate("async () => (await (await fetch('/api/fit', {method:'POST', body:'{}'})).text())"); ok("a second timed job is refused meanwhile", "a run of the model" in other and "one job at a time" in other, other); page.click("#run"); page.wait_for_function("!agree.state.running", timeout=20000); ok("a stopped training keeps its model", page.evaluate("agree.tensors.trained.step") > 0 and "its model is kept" in page.evaluate("document.querySelector('#log').textContent"), page.evaluate("document.querySelector('#log').lastChild.textContent"))
        # hardware and decision model
        page.click("[data-tab=hardware]"); page.wait_for_function("Object.keys(agree.machine.values).length > 100", timeout=20000); page.wait_for_timeout(300); ok("the machine shows hw.py's parameters", "48 KiB 12w" in page.inner_text(".mcanvas"), page.inner_text(".mcanvas"))
        for _ in range(12):
            page.click("#pane-hardware >> text=Step"); page.wait_for_timeout(60)
        ok("accesses run through the simulator", page.locator(".trace > div").count() >= 10); shot("15_hardware"); page.evaluate("agree.machine.apply(3)"); ok("the calibration replays constant by constant", "Sets" in page.inner_text(".when") or "No parameter changes" in page.inner_text(".when")); shot("16_replay")
        report = here.parents[1] / "train_models/cost_model/kernel_descriptors/machine_sim/portable/example_output/dev_vm_validation_report.json"
        page.evaluate("p => agree.machine.measure(p)", str(report)); page.wait_for_function("agree.machine.rows !== null && !agree.machine.fitting", timeout=170000); ok("the fit against measured times", "All patterns not used by the probes" in page.inner_text(".fit"))
        page.select_option('select[aria-label="constant"]', "mshr_entries"); page.fill('input[aria-label="value of the constant"]', "6"); page.click(".fit >> text=Try it"); page.wait_for_function("agree.machine.before !== null && !agree.machine.fitting", timeout=170000)
        ok("a refined constant is compared with the same times", "now)" in page.inner_text(".fit") and page.evaluate("agree.machine.values['mem.mshrs.max_entries']") == 6, page.inner_text(".fit")); shot("19_fit")
        with page.expect_download() as d:
            page.click("text=Save constants")
        saved = json.loads(pathlib.Path(d.value.path()).read_text()); ok("and saved in the project's format", saved["constants"]["mshr_entries"]["value"] == 6 and saved["probed"]["mshr_entries"]["value"] == 24 and "meta" in saved)
        # the kernels: measured against predicted, and the export
        box = ".fit.kernels"; ok("example constants are named as another computer's", "another computer" in page.inner_text(box), page.inner_text(box))
        page.click(box + " >> text=Time the kernels"); page.wait_for_function("agree.machine.paired && !agree.machine.pairing", timeout=600000)
        ok("every probed kernel is paired with its prediction", page.evaluate("Object.keys(agree.machine.paired.summary).length") >= 11 and page.evaluate("agree.machine.paired.summary.all.hw_ns.n") >= 25, page.inner_text(box))
        page.click(box + " tr.pick >> text=dot_rows_rand"); ok("case by case, with what the program leaves out", "leaves out" in page.inner_text(box) and "20000" in page.inner_text(box), page.inner_text(box))
        first = page.evaluate("agree.machine.paired.cases[0]"); page.click(box + " >> text=Predict again"); page.wait_for_function("!agree.machine.pairing", timeout=300000); again = page.evaluate("agree.machine.paired.cases[0]")
        ok("predicting again keeps the measured times and uses the constants as they are now", again["measured_ns"] == first["measured_ns"], (first, again)); shot("19b_kernels")
        for button, name in (("Save log", "pairing.log"), ("Save JSON", "pairing.json"), ("Save CSV", "pairing.csv")):
            with page.expect_download() as d:
                page.click(box + " >> text=" + button)
            got = pathlib.Path(d.value.path()).read_text(); called = d.value.suggested_filename; stem, ext = name.split(".")
            ok("the export " + name, "dot_rows" in got and len(got) > 500 and bool(re.fullmatch(stem + r"_[A-Za-z0-9.-]+_(sse|avx2|avx512)_\d{8}-\d{6}\." + ext, called)), (called, got[:200]))
        # the refined machine in the route decision
        page.select_option('select[aria-label="constant"]', "llc_size_bytes"); page.fill('input[aria-label="value of the constant"]', str(4 << 20)); page.evaluate("agree.machine.report = null"); page.evaluate("agree.machine.refine('llc_size_bytes', 4194304)"); page.wait_for_selector('input[aria-label="llc_cells"]:checked', timeout=60000)
        page.check(".fit >> text=Runs use these values"); page.wait_for_function("agree.machine.routeFile", timeout=20000); conf = pathlib.Path(page.evaluate("agree.machine.routeFile")).read_text(); ok("the refined cache size reaches the machine file of the runs", "param llc_cells 1048576\n" in conf and "param plan.l3_bytes 4194304" in conf); shot("21_route_machine")
        page.click('[data-tab=both]'); write("program r:\nin: static A [i,j];\npar: rand with seed 1 W [40,30];\nY[i,k] := Σ_j A[i,j] W[j,k]\nloss := Σ Y²\nout: AdamW(loss){lr=0.01}\n     Y\ntraining with 20 steps\n"); csv = pathlib.Path(tempfile.mkdtemp()) / "a.csv"; csv.write_text("".join(f"{i},{(7 * i) % 40},1\n" for i in range(50)))
        page.evaluate("p => agree.tensors.setPath('A', p)", str(csv)); page.wait_for_timeout(500); page.click("#run"); page.wait_for_function("!agree.state.running && agree.state.returned.Y", timeout=30000); page.click("[data-tab=compiled]"); page.wait_for_timeout(700)
        ok("the routes the run used", "Routes of the last run" in page.inner_text("#report") and "forward" in page.inner_text("#routes") and "gradient of input" in page.inner_text("#routes"), page.inner_text("#report") + page.evaluate("document.querySelector('#log').textContent")[:500]); shot("22_routes")
        page.click("#run"); page.wait_for_timeout(300); page.wait_for_function("!agree.state.running", timeout=30000); ok("compared with the run before", "as in the run before" in page.evaluate("document.querySelector('#log').textContent") or "changed since the run before" in page.evaluate("document.querySelector('#log').textContent"))
        page.click("[data-tab=decision]"); page.wait_for_selector(".tikz .dnode", timeout=20000); ok("the decision model", page.locator(".tikz .dnode").count() > 15); page.click('.dnode[aria-label*="Router"]'); ok("with its hyperparameters", "delta" in page.inner_text("#pane-decision aside")); shot("17_decision")
        page.select_option('select[aria-label="where the times come from"]', "table"); page.locator(".training button.primary").click(); page.wait_for_timeout(300); ok("training asks for its table", "Choose the route table" in page.inner_text(".training"), page.inner_text(".training"))
        page.evaluate("p => { agree.decision.o.table = p; agree.decision.panel(); }", str(csv)); page.locator(".training button.primary").click(); page.wait_for_timeout(800); ok("and refuses another file", "is not a route table" in page.inner_text(".training"), page.inner_text(".training"))
        if "TABLE" in os.environ:
            page.evaluate("p => { agree.decision.o.table = p; agree.decision.panel(); }", os.environ["TABLE"]); page.locator(".training button.primary").click(); page.wait_for_selector(".steps .running", timeout=20000); shot("23_training")
            page.reload(); page.wait_for_selector(".node"); page.click("[data-tab=decision]"); page.wait_for_selector(".steps .running", timeout=20000); ok("a training goes on without the page", True)
            page.wait_for_function("agree.decision.state !== 'running'", timeout=600000); page.wait_for_timeout(1500); ok("the model is trained", page.evaluate("agree.decision.state") == "done", page.inner_text(".training")); ok("scored on queries it has not seen", page.inner_text(".training").count("Student, then experts") == 2)
            ok("shown, and used by the runs", page.evaluate("agree.decision.files.student").endswith("student_fwd.txt") and page.evaluate("agree.decision.use").endswith("deploy.json") and page.locator("#pane-decision aside .message").count() == 0 and "experts = " in page.inner_text(".tikz"), page.inner_text("#pane-decision aside")); shot("24_trained")
            page.evaluate("p => agree.tensors.setPath('X', p)", ""); page.click('[data-tab=both]'); write("program r:\nin: static A [i,j];\npar: rand with seed 1 W [40,30];\nY[i,k] := Σ_j A[i,j] W[j,k]\nout: Y\n"); page.evaluate("p => agree.tensors.setPath('A', p)", str(csv)); page.wait_for_timeout(500); page.click("#run"); page.wait_for_function("!agree.state.running && agree.state.returned.Y", timeout=30000); ok("a run with the fitted model", page.evaluate("agree.state.returned.Y.shape") == [50, 30])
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
