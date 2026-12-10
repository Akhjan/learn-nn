#!/bin/zsh
# usage: render_stages.sh <Assets.xcassets dir>
# Renders the stage icons (svg/S1..S12 from gen.py) into alternate app icon sets
# AppIcon-Stage1 … AppIcon-Stage11 and AppIcon-Complete.
set -e
D=${0:A:h}; CAT=${1:A}
CH="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
shot() { # svg size out [t = transparent]
  print "<html><body style='margin:0'><img src='$D/svg/$1' width=$2 height=$2 style='display:block'></body></html>" > $D/w.html
  local bg=(); [[ $4 == t ]] && bg=(--default-background-color=00000000)
  "$CH" --headless --disable-gpu --hide-scrollbars --allow-file-access-from-files --force-device-scale-factor=1 $bg --window-size=$2,$2 --screenshot=$3 file://$D/w.html 2>/dev/null
}
for k in {1..12}; do
  name=AppIcon-Stage$k; [[ $k == 12 ]] && name=AppIcon-Complete
  OUT=$CAT/$name.appiconset; rm -rf $OUT; mkdir -p $OUT
  shot S$k.svg 1024 $OUT/icon.png
  shot S$k-dark.svg 1024 $OUT/icon-dark.png t
  shot S$k-tinted.svg 1024 $OUT/icon-tinted.png
  shot S$k.svg 512 $OUT/icon-mac-512.png
  swift $D/flatten.swift $OUT/icon.png $OUT/icon-tinted.png $OUT/icon-mac-512.png
  cat > $OUT/Contents.json <<JSON
{
  "images" : [
    { "filename" : "icon.png", "idiom" : "universal", "platform" : "ios", "size" : "1024x1024" },
    { "appearances" : [ { "appearance" : "luminosity", "value" : "dark" } ], "filename" : "icon-dark.png", "idiom" : "universal", "platform" : "ios", "size" : "1024x1024" },
    { "appearances" : [ { "appearance" : "luminosity", "value" : "tinted" } ], "filename" : "icon-tinted.png", "idiom" : "universal", "platform" : "ios", "size" : "1024x1024" },
    { "filename" : "icon-mac-512.png", "idiom" : "mac", "scale" : "1x", "size" : "512x512" },
    { "filename" : "icon.png", "idiom" : "mac", "scale" : "2x", "size" : "512x512" }
  ],
  "info" : { "author" : "xcode", "version" : 1 }
}
JSON
done
rm -f $D/w.html
