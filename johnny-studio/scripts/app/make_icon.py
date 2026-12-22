"""Draws the app icon (1024 px PNG) with AppKit: a friendly robot head on a dark rounded square."""
import sys
from AppKit import (NSBitmapImageRep, NSGraphicsContext, NSColor, NSBezierPath, NSMakeRect,
                    NSPNGFileType, NSDeviceRGBColorSpace)

S = 1024
rep = NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(
    None, S, S, 8, 4, True, False, NSDeviceRGBColorSpace, 0, 0)
NSGraphicsContext.saveGraphicsState()
NSGraphicsContext.setCurrentContext_(NSGraphicsContext.graphicsContextWithBitmapImageRep_(rep))
c = lambda r, g, b, a=1.0: NSColor.colorWithDeviceRed_green_blue_alpha_(r / 255, g / 255, b / 255, a)
def rr(x, y, w, h, r, col):
    col.setFill(); NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(NSMakeRect(x, y, w, h), r, r).fill()
def ov(x, y, w, h, col):
    col.setFill(); NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(x, y, w, h)).fill()

rr(100, 100, 824, 824, 185, c(14, 17, 22))                 # macOS icon grid tile
rr(100, 100, 824, 824, 185, c(40, 120, 255, 0.10))
rr(492, 690, 40, 110, 20, c(200, 208, 220))                 # antenna
ov(462, 770, 100, 100, c(255, 170, 40))
rr(232, 290, 560, 420, 120, c(214, 222, 234))               # head
rr(282, 360, 460, 260, 80, c(22, 28, 38))                   # visor
ov(352, 430, 120, 120, c(70, 200, 255))                     # eyes
ov(552, 430, 120, 120, c(70, 200, 255))
rr(192, 430, 50, 130, 24, c(160, 170, 186))                 # ears
rr(782, 430, 50, 130, 24, c(160, 170, 186))
rr(402, 210, 220, 60, 30, c(160, 170, 186))                 # neck
NSGraphicsContext.restoreGraphicsState()
rep.representationUsingType_properties_(NSPNGFileType, {}).writeToFile_atomically_(sys.argv[1], True)
