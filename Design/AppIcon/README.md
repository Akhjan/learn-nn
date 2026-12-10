# App icon source

Four concepts (A lighting up, B spun thread, C neural path, D still weaving), drawn from the Map's octagon web.

    python3 gen.py svg                 # writes svg/{A,B,C,D}{,-dark,-tinted}.svg
    ./render.sh D ../../LearnNN/Assets.xcassets/AppIcon.appiconset   # renders PNGs with headless Chrome

The app currently ships concept D.

## Stage icons

The app switches to an alternate icon as you move through the 11 stages: each stage weaves
more of concept D's web, from a bare frame at stage 1 to a finished web (AppIcon-Complete).

    python3 gen.py svg                                    # also writes svg/S1…S12
    ./render_stages.sh ../../LearnNN/Assets.xcassets      # AppIcon-Stage1…11 + AppIcon-Complete

`flatten.swift` strips the alpha channel from the opaque PNGs. The app picks the icon in
`LearnNN/App/ProgressMirror.swift` (StageIcon).
