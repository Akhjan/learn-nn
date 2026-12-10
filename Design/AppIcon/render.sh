#!/bin/zsh
# usage: render.sh <concept letter> <out dir>
set -e
D=${0:A:h}; K=$1; OUT=$2; mkdir -p $D/png
CH="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
shot() { # svg size out transparent
  print "<html><body style='margin:0'><img src='$D/svg/$1' width=$2 height=$2 style='display:block'></body></html>" > $D/w.html
  local bg=(); [[ $4 == t ]] && bg=(--default-background-color=00000000)
  "$CH" --headless --disable-gpu --hide-scrollbars --allow-file-access-from-files --force-device-scale-factor=1 $bg --window-size=$2,$2 --screenshot=$3 file://$D/w.html 2>/dev/null
}
opaque() { sips -s format jpeg -s formatOptions 100 $1 --out $D/t.jpg >/dev/null; sips -s format png $D/t.jpg --out $1 >/dev/null; }
shot $K.svg 1024 $OUT/AppIcon.png; opaque $OUT/AppIcon.png
shot $K-dark.svg 1024 $OUT/AppIcon-dark.png t
shot $K-tinted.svg 1024 $OUT/AppIcon-tinted.png; opaque $OUT/AppIcon-tinted.png
shot $K.svg 512 $OUT/AppIcon-mac-512.png; opaque $OUT/AppIcon-mac-512.png
cp $OUT/AppIcon.png $OUT/AppIcon-mac-1024.png
