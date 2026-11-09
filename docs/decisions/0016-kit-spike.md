# 0016: Kit spike: how parts keep one style, and whether a grid can work

Status: decided 9 Nov 2026, from one rental. Kit mode itself is not built yet.

## Context

Kit mode (step 10) rests on two things nobody had seen working:

- **Style.** The spec calls independently generated parts looking like "six
  different games" the principal quality risk. It asks for per-part images
  derived from the approved whole-object concept, the style anchor.
- **Fit.** A grid kit needs every side of a part sized. The generator knows
  nothing about size, and normalize has only ever fixed the longest side.

Finding F24 raised the stakes: with a reference image, FLUX.2 [klein] keeps the
composition, so "draw the thruster" might redraw the whole ship.

`studies/kit_spike.py` tested this directly against the provider, with no
pipeline code. Two kits, a ship and a castle wall, three parts each, three
drawing methods, two candidates per method: 40 images. Then six meshes at 512.

| Method | Drawn from |
|---|---|
| text | the part's prompt and a shared style phrase; no image |
| reference | the anchor image and the part's prompt (`/edit`) |
| both | the anchor image, the part's prompt and the style phrase (`/edit`) |

## What the spike found

**Reusing the anchor's seed redraws the anchor.** The anchor was candidate 0, so
it had seed 4242, and each method's candidate 0 used seed 4242 again.

| Candidates from the anchor image | Redrew the anchor |
|---|---|
| Seed 4242, the same as the anchor | 11 of 12 |
| Seed 4243, a different one | 2 of 12 |

The spec's "same-seed variants" is therefore the wrong recipe when a reference
image is used. This is two seeds on one anchor, and the cause is inferred from
the pattern, not proven by a separate test.

**A different seed is not enough for every part.** Both failures at seed 4243
were the thruster, which is drawn small in the anchor: 4 of 4 anchor-based tries
returned the whole ship. Only the text method drew it alone.

**The prompt does not always win over the anchor.** The "plain" wall came back
with the anchor's window (`both`) or as a blank slab (`reference`).

**Text keeps the palette, not the shapes.** Its thruster matched the hull's white
and orange well as a mesh. Its hull was angular where the anchor's is round. The
hull drawn with `both` matched the anchor, but still carried nozzles at the back.

**Walls come out square, and in a consistent shape:**

| Wall | Width : height : depth | Turned from the axes | Stretch to fit 3 x 2 x 0.4 m |
|---|---|---|---|
| Window ("plain") | 1 : 0.69 : 0.14 | 0° | 3.7% |
| Door | 1 : 0.75 : 0.12 | 1° | 11.7% |
| Window | 1 : 0.70 : 0.14 | 0° | 4.2% |

The stretch is what each axis needs beyond a uniform scale. The first box tried,
2 x 3 m, asked for 34-50%.

**The prompt moves proportions only part of the way.** Each is one door wall:

| Asked for | Height / width |
|---|---|
| Nothing | 0.75 |
| 3 x 3 m, "perfectly square" | 1.09 |
| 2 x 3 m, "much taller than it is wide" | 0.94 (1.5 wanted) |

**Seams are visible but acceptable.** Ends reach 98-99% of the wall's height, so
the three pieces meet along their whole edge. Set side by side, they read as one
wall from a normal distance. Up close the stones stop at each joint, and the door
piece has noticeably larger stones than its neighbours.

## Decision

- **The style anchor is the whole-object concept,** as the spec says, not the
  first part as the long plan said. No part waits for another.
- **A part's candidates mix two methods:** two by `both` and two by `text`, so
  the gate always offers an image of the part alone, even when the anchor gets
  in the way.
- **A part's seed never equals the anchor's.**
- **The planner writes one shared style phrase** for the kit, and part prompts
  say what to leave out ("without thrusters").
- **Grid stays in scope, as optional.** It suits blocky pieces, and a seamless
  look is not promised.
- **A grid box must be near what gets drawn.** The plan gate warns when a part's
  height / width is outside about 0.7 to 1.1, since the prompt cannot get further.
- **K2's limits stay as planned:** warn over 8%, hard over 15%. The door's 11.7%
  warns; the 2 x 3 m box would have failed, as it should.
- **Normalize squares up grid parts** by small turns (up to 5°) before fitting:
  1° cost the door 6% of extra depth. A larger turn is left alone, and K2 judges it.

## Not tested

- That the seed explains the redraws, beyond this pattern. The first kits at the
  gates will show it on more anchors. The same may partly explain F24, since
  Other views draws its first view with the candidate's own seed. Not changed here.
- Corner pieces, or any kit beyond these two.
- Reuse in engines: the spike used raw meshes, not normalized parts.
- The `sliver_share` figure in `fit.json` is not usable on walls: trimming by
  vertex count misreads a thin axis. F25's fix needs its own measure.

## Cost

$0.27 of the $0.60 approved, on one RTX 4090 at $0.50/h: 30 minutes up. A 3090
rented by mistake and released within a minute is included (its host charged for
downloads). 40 images took about 10 minutes; meshes took 25-64 GPU-seconds each.

Found on the way, not fixed: **Choose a card** marked 153 of 167 offers gone at
one moment, and it refuses every offer until the list has loaded after a manager
restart.
