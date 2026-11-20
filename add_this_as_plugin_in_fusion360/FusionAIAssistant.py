import adsk.core, adsk.fusion, traceback, math
import socket, threading, json

app = None
ui = None
handlers = []
customEvent = None
EVENT_ID = 'SynthaCAD_Execute_DAG'
stopFlag = threading.Event()

def find_key(obj, keys):
    if isinstance(obj, dict):
        for k in keys:
            if k in obj and obj[k] is not None:
                return obj[k]
        for v in obj.values():
            res = find_key(v, keys)
            if res is not None:
                return res
    return None

class ThreadEventHandler(adsk.core.CustomEventHandler):
    def __init__(self):
        super().__init__()

    def notify(self, args):
        try:
            raw_json = json.loads(args.additionalInfo)
            design = adsk.fusion.Design.cast(app.activeProduct)
            rootComp = design.rootComponent

            for body in list(rootComp.bRepBodies):
                body.deleteMe()
            for sk in list(rootComp.sketches):
                sk.deleteMe()

            shape_type = str(find_key(raw_json, ['shape_type', 'topology', 'feature_type']) or 'rectangular_plate').lower()
            w_mm = float(find_key(raw_json, ['width_mm', 'width', 'flange_od']) or 140)
            l_mm = float(find_key(raw_json, ['length_mm', 'length']) or 90)
            d_mm = float(find_key(raw_json, ['depth_mm', 'depth', 'thickness']) or 15)
            bore_mm = float(find_key(raw_json, ['hole_diameter_mm', 'center_bore']) or 0)
            fillet_mm = float(find_key(raw_json, ['fillet_mm', 'fillet']) or 0)
            bolt_count = int(find_key(raw_json, ['bolt_count']) or 4)

            # Log received payload to Fusion 360 Text Commands palette for verification
            app.log(f"[SynthaCAD] Building {shape_type}: {w_mm}x{l_mm}x{d_mm}mm, bore={bore_mm}mm, bolts={bolt_count}")

            w, h, depth = w_mm / 10.0, l_mm / 10.0, d_mm / 10.0
            hole_r = (bore_mm / 2.0) / 10.0
            fillet_r = fillet_mm / 10.0

            sketch = rootComp.sketches.add(rootComp.xYConstructionPlane)
            lines = sketch.sketchCurves.sketchLines
            circles = sketch.sketchCurves.sketchCircles

            if 'flange' in shape_type or 'circular' in shape_type or 'pulley' in shape_type:
                # Circular Disc / Flange with Center Bore + Bolt Circle
                outer_r = w / 2.0
                center = adsk.core.Point3D.create(0, 0, 0)
                circles.addByCenterRadius(center, outer_r)
                if hole_r > 0 and hole_r < outer_r * 0.8:
                    circles.addByCenterRadius(center, hole_r)
                pcd_r = (outer_r + max(hole_r, outer_r * 0.25)) / 2.0
                bolt_r = max(0.25, outer_r * 0.08)
                for i in range(bolt_count):
                    ang = 2 * math.pi * i / bolt_count
                    bx = pcd_r * math.cos(ang)
                    by = pcd_r * math.sin(ang)
                    circles.addByCenterRadius(adsk.core.Point3D.create(bx, by, 0), bolt_r)

            elif 'bracket' in shape_type or 'l_bracket' in shape_type:
                # L-Shaped Extruded Profile
                t = max(0.8, min(w, h) * 0.25)
                pts = [
                    adsk.core.Point3D.create(0, 0, 0),
                    adsk.core.Point3D.create(w, 0, 0),
                    adsk.core.Point3D.create(w, t, 0),
                    adsk.core.Point3D.create(t, t, 0),
                    adsk.core.Point3D.create(t, h, 0),
                    adsk.core.Point3D.create(0, h, 0),
                ]
                for i in range(len(pts)):
                    lines.addByTwoPoints(pts[i], pts[(i + 1) % len(pts)])

            elif 'slot' in shape_type:
                # Rectangular Plate with Dual Adjustment Slots
                lines.addTwoPointRectangle(adsk.core.Point3D.create(0, 0, 0), adsk.core.Point3D.create(w, h, 0))
                slot_w, slot_h = w * 0.5, max(0.4, h * 0.14)
                x0, x1 = (w - slot_w) / 2.0, (w + slot_w) / 2.0
                for y_mid in [h * 0.3, h * 0.7]:
                    lines.addTwoPointRectangle(
                        adsk.core.Point3D.create(x0, y_mid - slot_h / 2.0, 0),
                        adsk.core.Point3D.create(x1, y_mid + slot_h / 2.0, 0)
                    )
            else:
                # Standard Rectangular Plate + Center Bore
                lines.addTwoPointRectangle(adsk.core.Point3D.create(0, 0, 0), adsk.core.Point3D.create(w, h, 0))
                if hole_r > 0:
                    circles.addByCenterRadius(adsk.core.Point3D.create(w / 2.0, h / 2.0, 0), hole_r)

            # Extrude largest outer profile
            prof = max(sketch.profiles, key=lambda p: p.areaProperties().area)
            extrudes = rootComp.features.extrudeFeatures
            extInput = extrudes.createInput(prof, adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
            extInput.setDistanceExtent(False, adsk.core.ValueInput.createByReal(depth))
            ext = extrudes.add(extInput)
            body = ext.bodies.item(0)

            # Apply vertical edge fillets on rectangular plates
            if 'rectangular' in shape_type and fillet_r > 0:
                edgeCollection = adsk.core.ObjectCollection.create()
                for edge in body.edges:
                    p1, p2 = edge.startVertex.geometry, edge.endVertex.geometry
                    if abs(p1.x - p2.x) < 1e-4 and abs(p1.y - p2.y) < 1e-4 and abs(p1.z - p2.z) > 1e-4:
                        edgeCollection.add(edge)
                if edgeCollection.count > 0:
                    fillets = rootComp.features.filletFeatures
                    filletInput = fillets.createInput()
                    filletInput.addConstantRadiusEdgeSet(edgeCollection, adsk.core.ValueInput.createByReal(fillet_r), True)
                    fillets.add(filletInput)

            # Auto-fit camera so the newly generated 3D model is centered on screen
            app.activeViewport.fit()

        except Exception:
            if ui:
                ui.messageBox(f'Execution Error:\n{traceback.format_exc()}')

def socket_listener():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(('127.0.0.1', 9876))
    server.listen(5)
    server.settimeout(1.0)
    while not stopFlag.is_set():
        try:
            conn, _ = server.accept()
            chunks = []
            while True:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                chunks.append(chunk)
                if len(chunk) < 4096:
                    break
            data = b''.join(chunks).decode('utf-8')
            if data:
                app.fireCustomEvent(EVENT_ID, data)
                conn.sendall(b'{"status": "dispatched_to_ui_thread"}')
            conn.close()
        except socket.timeout:
            continue
        except Exception:
            break
    server.close()

def run(context):
    global app, ui, customEvent
    app = adsk.core.Application.get()
    ui = app.userInterface
    customEvent = app.registerCustomEvent(EVENT_ID)
    onThreadEvent = ThreadEventHandler()
    customEvent.add(onThreadEvent)
    handlers.append(onThreadEvent)
    stopFlag.clear()
    threading.Thread(target=socket_listener, daemon=True).start()
    ui.messageBox('SynthaCAD v3 Multi-Shape Bridge Active on 127.0.0.1:9876')

def stop(context):
    stopFlag.set()
    if customEvent:
        app.unregisterCustomEvent(EVENT_ID)