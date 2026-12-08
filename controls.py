"""Control definitions shared by the UI: every slider / switch lives in self.ctrl under a path like
"eyes.whiten"; flat() / apply_flat() / settings() turn them into dictionaries (presets, per photo settings)."""
import json
import os
import looks
import adjust
from PySide6 import QtWidgets

ASPECTS = ["Original", "1:1", "4:5", "5:4", "3:2", "2:3", "16:9", "9:16", "3:4", "4:3"]


def nest(flat):
    out = {}
    for path, v in flat.items():
        d = out
        parts = path.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = v
    return out


class ControlsMixin:
    def build_tabs(self):
        # Match
        v = self.new_tab("Match")
        f = self.group(v, "Reference color match")
        self.add_combo(f, "mode", "Apply to (AI auto mask)", ["Both", "Subject", "Background"])
        self.add_slider(f, "match.strength", "Match strength %", 0, 100, 100)
        self.add_slider(f, "match.tone", "Tone match %", 0, 100, 60)
        self.add_slider(f, "match.hue", "Max hue shift °", 2, 45, 20)
        self.add_check(f, "match.skin", "Skin protect", True)
        v.addStretch(1)

        # Retouch
        v = self.new_tab("Retouch")
        f = self.group(v, "Skin retouch")
        self.add_check(f, "rt.on", "Enable skin retouch", False)
        self.add_slider(f, "rt.smooth", "Skin smooth %", 0, 100, 40)
        self.add_slider(f, "rt.texture", "Texture keep %", 0, 100, 70)
        self.add_slider(f, "rt.blemish", "Blemish removal %", 0, 100, 50)
        self.add_slider(f, "rt.pores", "Scar / pore softening %", 0, 100, 50)
        self.add_slider(f, "rt.even", "Tone even %", 0, 100, 40)
        self.add_slider(f, "rt.redness", "Redness reduce %", 0, 100, 30)
        f = self.group(v, "Skin tone")
        self.add_slider(f, "skin.match", "Match skin tone to reference %", 0, 100, 0)
        self.add_slider(f, "skin.body_face", "Body skin follows face tone %", 0, 100, 0)
        self.add_slider(f, "skin.fill", "Face fill light (reduce shadows) %", 0, 100, 0)
        v.addStretch(1)

        # Eyes
        v = self.new_tab("Eyes")
        f = self.group(v, "Eyes (face landmarks)")
        for k, lbl in (("whiten", "Eye whites brighten"), ("brighten", "Eye clarity / brighten"),
                       ("iris", "Iris enhance"), ("catchlight", "Catchlight"),
                       ("dark_circles", "Dark circles reduce"), ("color_amt", "Eye color change")):
            self.add_slider(f, "eyes." + k, lbl + " %", 0, 100, 0)
        self.add_slider(f, "eyes.redeye", "Red-eye removal %", 0, 100, 0)
        self.add_color(f, "eyes.color", "New eye color", "#6b4423")
        v.addStretch(1)

        # Teeth & Lips
        v = self.new_tab("Teeth & Lips")
        f = self.group(v, "Teeth")
        self.add_slider(f, "teeth.whiten", "Teeth whitening %", 0, 100, 0)
        f = self.group(v, "Lips")
        self.add_slider(f, "lips.amt", "Lip color amount %", 0, 100, 0)
        self.add_color(f, "lips.color", "Lip color", "#c2185b")
        self.add_slider(f, "lips.brightness", "Lip brightness %", 0, 100, 0)
        self.add_slider(f, "lips.gloss", "Lip gloss %", 0, 100, 0)
        v.addStretch(1)

        # Makeup
        v = self.new_tab("Makeup")
        f = self.group(v, "Makeup (face landmarks)")
        self.add_slider(f, "makeup.foundation", "Foundation (even + brighten) %", 0, 100, 0)
        self.add_slider(f, "makeup.blush", "Blush %", 0, 100, 0)
        self.add_color(f, "makeup.blush_color", "Blush color", "#e57373")
        self.add_slider(f, "makeup.contour", "Contour %", 0, 100, 0)
        self.add_slider(f, "makeup.shadow", "Eyeshadow %", 0, 100, 0)
        self.add_color(f, "makeup.shadow_color", "Eyeshadow color", "#8d6e63")
        self.add_slider(f, "makeup.liner", "Eyeliner %", 0, 100, 0)
        self.add_slider(f, "makeup.lashes", "Eyelashes %", 0, 100, 0)
        self.add_slider(f, "makeup.brows", "Eyebrows %", 0, 100, 0)
        v.addStretch(1)

        # Hair
        v = self.new_tab("Hair")
        f = self.group(v, "Hair (AI mask)")
        self.add_slider(f, "hair.color_amt", "Hair color change %", 0, 100, 0)
        self.add_color(f, "hair.color", "New hair color", "#5d3a1a")
        self.add_slider(f, "hair.lum", "Hair lighter / darker", -100, 100, 0)
        self.add_slider(f, "hair.shine", "Hair detail / shine %", 0, 100, 0)
        self.add_slider(f, "hair.flyaway", "Stray hair clean %", 0, 100, 0)
        v.addStretch(1)

        # Reshape & Clothes
        v = self.new_tab("Reshape & Clothes")
        f = self.group(v, "Face reshape (small amounts look natural)")
        self.add_slider(f, "reshape.slim", "Face slim %", 0, 100, 0)
        self.add_slider(f, "reshape.jaw", "Jawline %", 0, 100, 0)
        self.add_slider(f, "reshape.chin", "Chin shorter %", -100, 100, 0)
        self.add_slider(f, "reshape.eyes", "Eyes bigger %", 0, 100, 0)
        self.add_slider(f, "reshape.nose", "Nose slim %", 0, 100, 0)
        self.add_slider(f, "reshape.lips", "Lips bigger %", -100, 100, 0)
        f = self.group(v, "Clothes")
        self.add_slider(f, "cloth.wrinkles", "Wrinkle smoothing %", 0, 100, 0)
        v.addStretch(1)

        # Background
        v = self.new_tab("Background")
        f = self.group(v, "Replace background (AI cutout)")
        self.add_combo(f, "bg.mode", "Background", ["None", "Solid color", "Gradient", "Photo"], "None")
        self.add_color(f, "bg.color", "Color / gradient top", "#ffffff")
        self.add_color(f, "bg.color2", "Gradient bottom", "#bdbdbd")
        self.add_file(f, "bg.file", "Background photo")
        self.add_slider(f, "bg.blur", "Blur new background %", 0, 100, 0)
        self.add_slider(f, "bg.feather", "Edge softness", 0, 100, 20)
        f = self.group(v, "Move subject")
        self.add_slider(f, "bg.scale", "Scale %", 30, 200, 100)
        self.add_slider(f, "bg.dx", "Move left / right", -50, 50, 0)
        self.add_slider(f, "bg.dy", "Move up / down", -50, 50, 0)
        self.add_slider(f, "bg.rotate", "Rotate °", -45, 45, 0)
        self.add_check(f, "bg.flip", "Flip horizontally", False)
        f = self.group(v, "Distractions")
        self.add_slider(f, "bg.remove_people", "Remove other people in background %", 0, 100, 0)
        v.addStretch(1)

        # Body
        v = self.new_tab("Body")
        f = self.group(v, "Body reshape (pose landmarks, keep amounts small)")
        for k, lbl in (("arms", "Arms slim"), ("waist", "Waist slim"), ("hips", "Hips slim"),
                       ("legs", "Legs slim"), ("shoulders", "Shoulders narrower")):
            self.add_slider(f, "body." + k, lbl + " %", 0, 100, 0)
        v.addStretch(1)

        # Adjust
        v = self.new_tab("Adjust")
        f = self.group(v, "Light")
        for k, lbl in (("exposure", "Exposure"), ("contrast", "Contrast"), ("highlights", "Highlights"),
                       ("shadows", "Shadows"), ("whites", "Whites"), ("blacks", "Blacks")):
            self.add_slider(f, "basic." + k, lbl, -100, 100, 0)
        f = self.group(v, "Color")
        for k, lbl in (("temp", "Temperature"), ("tint", "Tint"), ("saturation", "Saturation"),
                       ("vibrance", "Vibrance")):
            self.add_slider(f, "basic." + k, lbl, -100, 100, 0)
        v.addStretch(1)

        # HSL
        v = self.new_tab("HSL")
        for name, _, _ in adjust.HSL_BANDS:
            f = self.group(v, name.capitalize())
            self.add_slider(f, "hsl.%s.hue" % name, "Hue", -100, 100, 0)
            self.add_slider(f, "hsl.%s.sat" % name, "Saturation", -100, 100, 0)
            self.add_slider(f, "hsl.%s.lum" % name, "Luminance", -100, 100, 0)

        # Curves + grade + D&B
        v = self.new_tab("Curves & Grade")
        f = self.group(v, "Tone curve")
        for k in ("shadows", "mids", "highlights"):
            self.add_slider(f, "curve." + k, k.capitalize(), -100, 100, 0)
        for z in ("shadows", "mids", "highlights"):
            f = self.group(v, "Color grade: " + z)
            self.add_slider(f, "grade.%s.hue" % z, "Hue °", 0, 360, 0)
            self.add_slider(f, "grade.%s.amt" % z, "Amount", 0, 100, 0)
        f = self.group(v, "Auto dodge & burn")
        self.add_slider(f, "dnb.even", "Light even % (subject)", 0, 100, 0)
        self.add_slider(f, "dnb.contour", "Contour / local contrast %", 0, 100, 0)
        v.addStretch(1)

        # Effects
        v = self.new_tab("Effects")
        f = self.group(v, "Creative")
        for k, lbl in (("glow", "Soft glow"), ("black_mist", "Black mist"), ("white_mist", "White mist"),
                       ("halation", "Halation"), ("bgblur", "Background blur (AI mask)")):
            self.add_slider(f, "fx." + k, lbl, 0, 100, 0)
        f = self.group(v, "Motion / blur")
        self.add_slider(f, "fx.radial", "Radial (spin) blur", 0, 100, 0)
        self.add_slider(f, "fx.zoom", "Zoom blur", 0, 100, 0)
        f = self.group(v, "Vignette")
        self.add_slider(f, "fx.vignette", "Amount (- light / + dark)", -100, 100, 0)
        self.add_slider(f, "fx.vsize", "Size", 0, 100, 50)
        self.add_slider(f, "fx.vfeather", "Feather", 0, 100, 60)
        f = self.group(v, "Sharpen")
        self.add_slider(f, "sharp.amount", "Amount", 0, 100, 0)
        self.add_slider(f, "sharp.radius", "Radius", 1, 30, 10)
        self.add_check(f, "sharp.skinsafe", "Skin safe (less sharpening on skin)", True)
        v.addStretch(1)

        # Crop
        v = self.new_tab("Crop")
        f = self.group(v, "Crop / straighten")
        self.add_slider(f, "geo.angle", "Straighten °", -150, 150, 0, 0.1)
        self.add_combo(f, "geo.aspect", "Aspect ratio", ASPECTS, "Original")
        self.add_check(f, "geo.subject_crop", "Center crop on subject (AI)", False)
        v.addStretch(1)

        # Export
        v = self.new_tab("Export")
        f = self.group(v, "Output")
        self.add_combo(f, "out.fmt", "Format", ["Same", "JPG", "PNG", "TIFF"], "Same")
        self.add_slider(f, "out.quality", "JPEG quality", 50, 100, 100)
        self.add_spin(f, "out.long_edge", "Long edge px (0 = original size)", 0, 20000, 0)
        self.add_check(f, "out.keep16", "Keep 16-bit (TIFF/PNG)", True)
        self.add_combo(f, "out.upscale", "AI upscale (Best = very slow)", ["Off", "x2 Fast", "x3 Fast", "x4 Fast", "x2 Best"], "Off")
        self.add_check(f, "out.exif", "Keep camera info (EXIF) in JPG", True)
        self.add_text(f, "out.suffix", "File name suffix", "_edit")
        v.addStretch(1)

    # ------------------------------------------------------------ settings
    def flat(self):
        out = {}
        for p, (kind, w, scale, d) in self.ctrl.items():
            if kind == "slider":
                out[p] = w.value() * scale
            elif kind == "check":
                out[p] = w.isChecked()
            elif kind == "combo":
                out[p] = w.currentText()
            elif kind == "spin":
                out[p] = w.value()
            elif kind == "color":
                out[p] = w.text()
            else:
                out[p] = w.text()
        return out

    def settings(self):
        return nest(self.flat())

    def apply_flat(self, flat):
        for p, v in flat.items():
            if p not in self.ctrl:
                continue
            kind, w, scale, d = self.ctrl[p]
            if kind == "slider":
                w.setValue(int(round(v / scale)))
            elif kind == "check":
                w.setChecked(bool(v))
            elif kind == "combo":
                w.setCurrentText(str(v))
            elif kind == "spin":
                w.setValue(int(v))
            elif kind == "color":
                w.setText(str(v))
                w.setStyleSheet("background:%s;color:#fff;padding:4px;" % str(v))
            else:
                w.setText(str(v))

    def reset_all(self):
        self.apply_flat({p: (d * s if k == "slider" else d) for p, (k, w, s, d) in self.ctrl.items()})

    def save_preset(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save preset", "preset.json", "Preset (*.json)")
        if p:
            with open(p, "w", encoding="utf-8") as f:
                json.dump(self.flat(), f, indent=1)

    def load_preset(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load preset", "", "Preset (*.json)")
        if p:
            with open(p, encoding="utf-8") as f:
                self.apply_flat(json.load(f))

    # ------------------------------------------------------------ files
    def apply_look(self, name):
        look = looks.LOOKS.get(name)
        if not look:
            return
        base = {p: (d * sc if k == "slider" else d) for p, (k, w, sc, d) in self.ctrl.items()
                if p.startswith(looks.DOMAIN)}
        base.update(look)
        self.apply_flat(base)

