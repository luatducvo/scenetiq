# Purpose

SceneTIQ is a research project in 3D visual grounding: finding the objects in a 3D scene that a free-text description refers to. The application (upload photos, view the Scene, type a Query) is the testbed; the research result is the grounding method.

## The task as SceneTIQ frames it

- Input: a room photographed with an ordinary camera, with no poses, intrinsics or depth sensor, and one Query in free text, in English, Vietnamese or another language.
- Output: a ranked list of Instances (3D point sets with an axis-aligned box), possibly empty, possibly several. Not exactly one box.
- Queries name an object (`red chair`), describe its appearance, material or use (`something to sit on`), or locate it by a spatial Relation to other objects (`the lamp near the sofa`).
- Zero-shot: nothing is trained on a grounding dataset. Every model is an off-the-shelf foundation model.

## The contribution and what is reused

The research contribution is the grounding layer that works on Instances someone else produced:

- Instance description: choosing the Views that see an Instance, the crops and the masked crop for SigLIP2 image embeddings, and the schema-forced Qwen3-VL Caption (name, synonyms and one description per Aspect) embedded with Qwen3-Embedding (`pipeline/stages/embedding.py`, `pipeline/stages/captioning.py`).
- Query grounding: the schema-forced Query parser into objects, a target, Relations and unsupported parts; the fused image and Caption ranking with the name filter; the Relation scores and the assignment solver (`query/`).
