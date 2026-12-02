"""Built-in looks (one click styles). Values are control paths of the app. They only touch the
tone / colour controls, your retouch, makeup and hair settings stay as they are."""

DOMAIN = ("basic.", "hsl.", "curve.", "grade.", "fx.glow", "fx.black_mist", "fx.white_mist",
          "fx.halation", "fx.vignette", "fx.vsize", "fx.vfeather", "dnb.")

LOOKS = {
    "Natural portrait": {"basic.contrast": 8, "basic.shadows": 12, "basic.highlights": -10, "basic.vibrance": 12,
                         "curve.shadows": 4, "dnb.contour": 12},
    "Warm golden": {"basic.temp": 22, "basic.tint": 4, "basic.contrast": 10, "basic.vibrance": 15, "basic.highlights": -12,
                    "grade.highlights.hue": 40, "grade.highlights.amt": 22, "grade.shadows.hue": 28, "grade.shadows.amt": 12,
                    "fx.glow": 12},
    "Cool clean": {"basic.temp": -18, "basic.contrast": 10, "basic.saturation": -6, "basic.shadows": 10,
                   "grade.shadows.hue": 215, "grade.shadows.amt": 18, "grade.highlights.hue": 190, "grade.highlights.amt": 8},
    "Cinematic teal & orange": {"basic.contrast": 18, "basic.saturation": -8, "basic.highlights": -18, "basic.blacks": -10,
                                "grade.shadows.hue": 195, "grade.shadows.amt": 38, "grade.highlights.hue": 38, "grade.highlights.amt": 30,
                                "fx.vignette": -22, "fx.black_mist": 10, "hsl.blue.sat": -15, "hsl.orange.lum": 6},
    "Soft pastel": {"basic.contrast": -14, "basic.shadows": 25, "basic.blacks": 14, "basic.saturation": -10,
                    "basic.exposure": 12, "fx.white_mist": 25, "fx.glow": 14, "curve.shadows": 10},
    "Fashion crisp": {"basic.contrast": 24, "basic.whites": 12, "basic.blacks": -12, "basic.saturation": -4,
                      "basic.vibrance": 10, "dnb.contour": 25, "curve.highlights": 6},
    "Moody dark": {"basic.exposure": -18, "basic.contrast": 22, "basic.shadows": -10, "basic.saturation": -14,
                   "grade.shadows.hue": 205, "grade.shadows.amt": 25, "fx.vignette": -38, "fx.vsize": 45,
                   "hsl.green.sat": -25, "hsl.green.lum": -12},
    "Bright airy": {"basic.exposure": 22, "basic.contrast": -6, "basic.shadows": 30, "basic.whites": 12,
                    "basic.vibrance": 8, "fx.white_mist": 18, "fx.glow": 10},
    "Wedding soft": {"basic.contrast": 2, "basic.temp": 10, "basic.highlights": -14, "basic.shadows": 16, "basic.vibrance": 10,
                     "fx.white_mist": 20, "fx.glow": 16, "fx.halation": 12},
    "Outdoor vivid": {"basic.contrast": 14, "basic.vibrance": 24, "basic.saturation": 6, "basic.highlights": -16, "basic.shadows": 16,
                      "hsl.green.sat": 12, "hsl.blue.sat": 14, "dnb.contour": 14},
    "Black & white": {"basic.saturation": -100, "basic.contrast": 20, "basic.blacks": -8, "dnb.contour": 20, "fx.vignette": -18},
}
