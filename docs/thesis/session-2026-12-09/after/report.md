# SceneTIQ on ScanNet++ (val)

## Reconstruction Layer

Photos to geometry, against the ScanNet++ mesh, poses and depth (Sim(3) on camera centres, then ICP; AbsRel and δ in % after that scale).

| Run | Scenes | ATE cm | Scale | AbsRel | δ<1.25 | Acc cm | Comp cm | Chamfer cm | F@5cm |
|---|---|---|---|---|---|---|---|---|---|

## Perception Layer

Class-agnostic 3D Instance Segmentation. `gt-mesh` segments the ScanNet++ mesh with its poses and depth, the Open3DIS protocol; `da3` and `gt` segment a fused mesh and are scored after label transfer. Objects found: share of kept objects whose best Instance reaches that IoU.

| Method | AP | AP50 | AP25 | AP50 (no confidence) | Instances/scene | Mean best IoU | Objects found @25 | Objects found @50 | Scenes |
|---|---|---|---|---|---|---|---|---|---|

## Grounding Layer

Language grounding and spatial reasoning. `gt-instances` describes the ScanNet++ objects themselves, so its numbers leave out every Reconstruction and Perception error; the other runs show the same Queries end to end.

### Overview (gt-instances)

| Subset | Queries | P@25 | R@25 | F1@25 | F1@50 | Acc@25 | Acc@50 |
|---|---|---|---|---|---|---|---|
| A. Semantic / Category-based Grounding | 90 | 76.0 | 62.0 | 56.2 | 56.2 | 67.8 | 67.8 |
| B. Attribute-based Grounding | 101 | 25.2 | 57.3 | 29.8 | 29.8 | 50.5 | 50.5 |
| C. Spatial Relationship Grounding | 307 | 45.2 | 54.3 | 43.0 | 43.0 | 45.9 | 45.9 |
| D. Compositional Grounding | 90 | 31.1 | 47.2 | 31.8 | 31.8 | 45.6 | 45.6 |
| All | 588 | 43.3 | 54.9 | 41.0 | 41.0 | 50.0 | 50.0 |

### A. Semantic / Category-based Grounding (gt-instances)

| Subset | Queries | P@25 | R@25 | F1@25 | F1@50 | Acc@25 | Acc@50 |
|---|---|---|---|---|---|---|---|
| name | 30 | 77.4 | 73.0 | 64.5 | 64.5 | 83.3 | 83.3 |
| long_tail | 30 | 67.5 | 48.9 | 44.3 | 44.3 | 53.3 | 53.3 |
| synonym | 30 | 81.9 | 64.0 | 59.9 | 59.9 | 66.7 | 66.7 |

By multiplicity and class frequency:

| Subset | Queries | P@25 | R@25 | F1@25 | F1@50 | Acc@25 | Acc@50 |
|---|---|---|---|---|---|---|---|
| multiplicity=unique | 54 | 69.0 | 55.6 | 47.6 | 47.6 | 53.7 | 53.7 |
| multiplicity=multiple | 36 | 83.3 | 71.6 | 69.2 | 69.2 | 88.9 | 88.9 |
| band=head | 30 | 79.1 | 87.5 | 75.8 | 75.8 | 90.0 | 90.0 |
| band=common | 21 | 83.5 | 56.4 | 59.9 | 59.9 | 76.2 | 76.2 |
| band=tail | 9 | 59.3 | 33.3 | 22.2 | 22.2 | 22.2 | 22.2 |
| band=other | 30 | 67.5 | 48.9 | 44.3 | 44.3 | 53.3 | 53.3 |

Open-vocabulary segmentation on the 84 benchmark classes (semantic AP):

| Ranking | Classes | mAP | mAP50 | mAP25 | head | common | tail |
|---|---|---|---|---|---|---|---|
| system | 23 | 67.9 | 68.1 | 68.1 | 79.3 | 51.9 | 66.7 |
| hybrid | 23 | 73.7 | 74.3 | 74.3 | 78.0 | 69.8 | 71.4 |
| image | 23 | 77.8 | 78.5 | 78.5 | 80.9 | 71.2 | 88.8 |
| caption | 23 | 52.7 | 53.2 | 53.2 | 49.2 | 56.5 | 60.2 |

Absent objects (rejection):

| Mode | Queries | Rejected | Mean returned |
|---|---|---|---|
| system | 50 | 78.0 | 0.440 |
| no_parser | 50 | 0.0 | 32.120 |

### B. Attribute-based Grounding (gt-instances)

| Subset | Queries | P@25 | R@25 | F1@25 | F1@50 | Acc@25 | Acc@50 |
|---|---|---|---|---|---|---|---|
| color | 30 | 28.2 | 51.4 | 28.9 | 28.9 | 63.3 | 63.3 |
| size | 30 | 28.3 | 60.0 | 33.8 | 33.8 | 50.0 | 50.0 |
| shape | 25 | 26.0 | 61.9 | 33.3 | 33.3 | 52.0 | 52.0 |
| color+size | 16 | 12.5 | 56.2 | 18.4 | 18.4 | 25.0 | 25.0 |

### C. Spatial Relationship Grounding (gt-instances)

| Subset | Queries | P@25 | R@25 | F1@25 | F1@50 | Acc@25 | Acc@50 |
|---|---|---|---|---|---|---|---|
| above | 20 | 42.6 | 58.5 | 43.3 | 43.3 | 40.0 | 40.0 |
| below | 16 | 37.3 | 58.3 | 42.9 | 42.9 | 43.8 | 43.8 |
| on | 11 | 40.9 | 40.9 | 39.4 | 39.4 | 45.5 | 45.5 |
| under | 7 | 33.3 | 29.4 | 23.0 | 23.0 | 28.6 | 28.6 |
| left | 30 | 43.3 | 44.8 | 35.5 | 35.5 | 43.3 | 43.3 |
| right | 30 | 51.7 | 50.2 | 46.9 | 46.9 | 46.7 | 46.7 |
| next_to | 30 | 40.3 | 61.4 | 41.7 | 41.7 | 43.3 | 43.3 |
| near | 30 | 46.9 | 52.3 | 44.0 | 44.0 | 50.0 | 50.0 |
| far_from | 30 | 44.7 | 73.6 | 47.3 | 47.3 | 56.7 | 56.7 |
| in_front_of | 30 | 59.7 | 54.1 | 50.7 | 50.7 | 60.0 | 60.0 |
| behind | 26 | 44.4 | 46.8 | 41.5 | 41.5 | 34.6 | 34.6 |
| inside | 7 | 39.7 | 20.2 | 26.3 | 26.3 | 42.9 | 42.9 |
| on_top_of | 11 | 50.0 | 50.0 | 48.5 | 48.5 | 54.5 | 54.5 |
| between | 29 | 39.8 | 66.1 | 43.8 | 43.8 | 37.9 | 37.9 |

By relation family:

| Subset | Queries | P@25 | R@25 | F1@25 | F1@50 | Acc@25 | Acc@50 |
|---|---|---|---|---|---|---|---|
| vertical | 54 | 39.5 | 51.1 | 39.8 | 39.8 | 40.7 | 40.7 |
| horizontal | 60 | 47.6 | 47.5 | 41.2 | 41.2 | 45.0 | 45.0 |
| proximity | 90 | 44.0 | 62.4 | 44.3 | 44.3 | 50.0 | 50.0 |
| depth | 56 | 52.8 | 50.7 | 46.5 | 46.5 | 48.2 | 48.2 |
| containment | 18 | 46.0 | 38.4 | 39.8 | 39.8 | 50.0 | 50.0 |
| multi-reference | 29 | 39.8 | 66.1 | 43.8 | 43.8 | 37.9 | 37.9 |

How the parser read them:

| Kind | Queries | Relations applied | Unsupported | Parse failed |
|---|---|---|---|---|
| above | 20 | 90.0 | 0.0 | 0.0 |
| below | 16 | 81.2 | 0.0 | 0.0 |
| on | 11 | 63.6 | 0.0 | 0.0 |
| under | 7 | 42.9 | 0.0 | 0.0 |
| left | 30 | 76.7 | 0.0 | 0.0 |
| right | 30 | 80.0 | 0.0 | 0.0 |
| next_to | 30 | 83.3 | 0.0 | 0.0 |
| near | 30 | 83.3 | 0.0 | 0.0 |
| far_from | 30 | 76.7 | 0.0 | 0.0 |
| in_front_of | 30 | 66.7 | 0.0 | 0.0 |
| behind | 26 | 69.2 | 0.0 | 0.0 |
| inside | 7 | 57.1 | 0.0 | 0.0 |
| on_top_of | 11 | 81.8 | 0.0 | 0.0 |
| between | 29 | 55.2 | 0.0 | 0.0 |

### D. Compositional Grounding (gt-instances)

| Subset | Queries | P@25 | R@25 | F1@25 | F1@50 | Acc@25 | Acc@50 |
|---|---|---|---|---|---|---|---|
| attribute+spatial | 30 | 27.5 | 53.3 | 33.1 | 33.1 | 46.7 | 46.7 |
| spatial+spatial | 30 | 33.9 | 51.4 | 33.7 | 33.7 | 46.7 | 46.7 |
| attribute_anchor | 30 | 32.1 | 36.8 | 28.5 | 28.5 | 43.3 | 43.3 |

How the parser read them:

| Kind | Queries | Relations applied | Unsupported | Parse failed |
|---|---|---|---|---|
| attribute+spatial | 30 | 70.0 | 0.0 | 0.0 |
| spatial+spatial | 30 | 60.0 | 0.0 | 0.0 |
| attribute_anchor | 30 | 83.3 | 0.0 | 0.0 |

### Parser ablation (gt-instances)

| Group | F1@25 parser | F1@25 no parser | Acc@25 parser | Acc@25 no parser |
|---|---|---|---|---|
| A. Semantic / Category-based Grounding | 56.2 | 32.1 | 67.8 | 72.2 |
| B. Attribute-based Grounding | 29.8 | 13.7 | 50.5 | 25.7 |
| C. Spatial Relationship Grounding | 43.0 | 13.7 | 45.9 | 22.8 |
| D. Compositional Grounding | 31.8 | 10.7 | 45.6 | 15.6 |

## Runtime

### gt-instances

| Stage | Seconds | Peak GB |
|---|---|---|
| reconstructing | 5.1 | 20.9 |
| embedding | 25.2 | 22.3 |
| captioning | 53.7 | 29.0 |
| total | 84.1 | - |
| query (mean) | 0.37 | - |
| query (p95) | 1.25 | - |
