# Training Action Classes

## Short answer

The action-recognition subset uses **50 SSv2 action-template classes**, arranged as **25 curated contrast pairs** in `SYMMETRIC_PAIRS` in `build_symmetric_instructions.py`. So “25 classes” is not quite accurate: 25 is the number of pairs/groups, and each group contains two template classes.

These are not all classes in SSv2. They are a selected subset intended to contrast direction, spatial relation, or action outcome. The 3,405-record v3 training set is also not a 3,405-class dataset: it contains examples for multiple task types built from these templates.

## Curated template pairs

“A” and “B” reproduce the two templates used by the builder. Some pairs contrast opposite directions; others contrast different outcomes or action semantics.

| # | Pair key | Contrast | A: SSv2 action template | B: SSv2 action template |
|---:|---|---|---|---|
| 1 | `horizontal_push` | Push direction | `pushing something from left to right` | `pushing something from right to left` |
| 2 | `horizontal_pull` | Pull direction | `pulling something from left to right` | `pulling something from right to left` |
| 3 | `vertical_move` | Vertical direction | `moving something up` | `moving something down` |
| 4 | `camera_horizontal_pan` | Camera pan direction | `turning the camera left while filming something` | `turning the camera right while filming something` |
| 5 | `camera_vertical_tilt` | Camera tilt direction | `turning the camera upwards while filming something` | `turning the camera downwards while filming something` |
| 6 | `camera_depth_move` | Toward/away from camera | `moving something towards the camera` | `moving something away from the camera` |
| 7 | `relative_distance` | Distance to another object | `moving something closer to something` | `moving something away from something` |
| 8 | `object_pair_distance` | Distance between two objects | `moving something and something closer to each other` | `moving something and something away from each other` |
| 9 | `drop_front_back` | Drop location | `dropping something in front of something` | `dropping something behind something` |
| 10 | `put_front_back` | Placement location | `putting something in front of something` | `putting something behind something` |
| 11 | `hold_front_back` | Held spatial relation | `holding something in front of something` | `holding something behind something` |
| 12 | `open_close` | Open/close | `opening something` | `closing something` |
| 13 | `fold_unfold` | Fold/unfold | `folding something` | `unfolding something` |
| 14 | `cover_uncover` | Cover/uncover | `covering something with something` | `uncovering something` |
| 15 | `pour_into_out` | Pour direction | `pouring something into something` | `pouring something out of something` |
| 16 | `pretend_open_close` | Pretend action | `pretending to open something without actually opening it` | `pretending to close something without actually closing it` |
| 17 | `throw_catch_fall` | Catch/fall outcome | `throwing something in the air and catching it` | `throwing something in the air and letting it fall` |
| 18 | `poke_stack_collapse` | Stack-collapse outcome | `poking a stack of something so the stack collapses` | `poking a stack of something without the stack collapsing` |
| 19 | `move_fall_outcome` | Fall outcome | `moving something across a surface until it falls down` | `moving something across a surface without it falling down` |
| 20 | `push_fall_outcome` | Fall vs near-fall | `pushing something so that it falls off the table` | `pushing something so that it almost falls off but doesn't` |
| 21 | `lift_drop_outcome` | Drop outcome | `lifting up one end of something, then letting it drop down` | `lifting up one end of something without letting it drop down` |
| 22 | `plug_remove_outcome` | Insert/remove outcome | `plugging something into something` | `plugging something into something but pulling it right out as you remove your hand` |
| 23 | `poke_move_outcome` | Movement outcome | `poking something so it slightly moves` | `poking something so lightly that it doesn't or almost doesn't move` |
| 24 | `fall_speed_contrast` | Falling speed/behavior | `something falling like a feather or paper` | `something falling like a rock` |
| 25 | `pull_stretch_outcome` | Stretch outcome | `pulling two ends of something but nothing happens` | `pulling two ends of something so that it gets stretched` |

## How these classes appear in training

- The builder selects videos whose SSv2 template matches one of the 50 listed templates and samples the two members of each pair in a balanced way.
- The action-recognition record's target is the canonical template string.
- Direction-judgment records are generated only where the template has a direction mapping. Their labels are derived from the same SSv2 template, not separately annotated.
- Temporal-order and paired-video comparison are additional task types, not additional action classes.
- `prepare_ms_swift_data.py --task-specific-v3` changes prompts and output labels for training; it does not add new SSv2 action classes.

The actual number of records per class depends on the available SSv2 annotations and videos, the requested split size, and the deterministic sampling seed. The 25 pairs describe the selected class taxonomy, not the total number of training records.
